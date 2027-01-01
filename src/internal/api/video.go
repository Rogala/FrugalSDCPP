package api

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/console"
	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/output"
	"frugalsdcpp/internal/sdclient"
	"frugalsdcpp/internal/sdcpp"
	"frugalsdcpp/internal/upscale"
	"frugalsdcpp/internal/video"
)

// Video of the Upscale tab. FFmpeg cuts the chosen part into frames, the engine enlarges them 16 at a time, and FFmpeg
// makes an MP4 of them with the sound of the source. So a long video needs no more memory than a short one, the page can
// tell how long it still takes, and what is done is kept when the person stops it.
//
//	GET  /api/video                  FFmpeg (found or offered), the video in the tab and its job
//	POST /api/video/ffmpeg           downloads the offered FFmpeg
//	POST /api/video?name=...         the file itself; it takes the place of the one before
//	GET  /api/video/{id}/frame?t=3   one picture of it (JPEG)
//	POST /api/video/{id}/upscale     starts the job (VideoRequest)
//	POST /api/video/{id}/cancel      stops it
//	GET  /api/video/{id}/sound       the sound of a part as a file: ?from=1&to=3&speed=1&format=mp3
//	GET  /api/video/{id}/play        the source to look at; ?from=3: where a source that browsers cannot play (plays) begins
//	GET  /api/video/{id}/before      the same part of the source, to compare with the result
type videoClip struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	video.Info
	Job *VideoJob `json:"job,omitempty"`

	dir, src string
	stop     context.CancelFunc
}

// VideoRequest is the part of the video, in seconds, and how much larger it becomes; 1 keeps the size and only cleans.
// Without a File no model works on it: the part, the speed, the frame rate and the sound change, which takes seconds.
type VideoRequest struct {
	File  string  `json:"file"`
	VAE   string  `json:"vae"`
	From  float64 `json:"from"`
	To    float64 `json:"to"`
	Scale float64 `json:"scale"` // 1, 1.5, 2 or 4
	Speed float64 `json:"speed"` // 0.5, 1 or 2; 0 is 1
	FPS   int     `json:"fps"`   // frames per second of the result; 0 keeps those of the source
	Mute  bool    `json:"mute"`  // a result without sound
	Seed  int64   `json:"seed"`
}

// VideoJob is the page's view of the job.
type VideoJob struct {
	Status     string  `json:"status"` // running, completed, failed, cancelled
	Width      int     `json:"width"`
	Height     int     `json:"height"`
	Scale      float64 `json:"scale"`
	File       string  `json:"model"`
	From       float64 `json:"from"`
	To         float64 `json:"to"`
	Speed      float64 `json:"speed"`
	FPS        int     `json:"fps"`
	Mute       bool    `json:"mute"`
	Frames     int     `json:"frames"`
	Done       int     `json:"done"`
	FirstDone  int     `json:"first_done"` // frames and seconds of the first part, which also loads the model
	FirstTook  float64 `json:"first_took"`
	Seconds    float64 `json:"seconds"`
	Error      string  `json:"error,omitempty"`
	OutOfVRAM  bool    `json:"out_of_vram,omitempty"`
	Path       string  `json:"path,omitempty"` // the finished MP4, also of a stopped job
	Picture    string  `json:"picture,omitempty"`
	HasBefore  bool    `json:"has_before"`
	Parameters string  `json:"parameters,omitempty"`

	started time.Time
}

type videoState struct {
	mu   sync.Mutex
	clip *videoClip
	down sdcpp.Downloader
	// tools are looked for again only when they were not there.
	tools video.Tools
	found bool
}

const (
	videoWindow = 16 // frames in one job of the engine
	// Of them are done again in the next job (blend). Jump at the joint, difference to the frame before: 1 frame 1.25, 3 frames
	// 0.83, 5 frames 0.70, elsewhere 0.4 (640x268, 2026-12-25); every frame here takes time from new ones.
	videoOverlap = 3
	maxVideoSide = 1920
	maxVideoFile = 16 << 30
)

func (s *Server) videoRunning() bool {
	s.video.mu.Lock()
	defer s.video.mu.Unlock()
	return s.video.clip != nil && s.video.clip.Job != nil && s.video.clip.Job.Status == "running"
}

// notDuringVideo answers for what would take the engine from a running video.
func (s *Server) notDuringVideo(w http.ResponseWriter) bool {
	if s.videoRunning() {
		httpError(w, http.StatusConflict, errors.New("a video is being enlarged; stop it or wait until it is done"))
		return false
	}
	return true
}

func (s *Server) ffmpeg() (video.Tools, bool) {
	s.video.mu.Lock()
	defer s.video.mu.Unlock()
	if !s.video.found {
		s.video.tools, s.video.found = video.Find(filepath.Join(s.HomeDir, "ffmpeg"))
	}
	return s.video.tools, s.video.found
}

func (s *Server) videoAPI(w http.ResponseWriter, r *http.Request, path string) {
	if s.HomeDir == "" {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off: "+s.Reason))
		return
	}
	post := r.Method == http.MethodPost
	switch {
	case path == "" && r.Method == http.MethodGet:
		s.videoStatus(w)
		return
	case path == "ffmpeg" && post:
		s.fetchFFmpeg(w)
		return
	}
	tools, ok := s.ffmpeg()
	if !ok {
		httpError(w, http.StatusConflict, errors.New("FFmpeg is needed for videos"))
		return
	}
	if path == "" && post {
		s.takeVideo(w, r, tools)
		return
	}
	id, what, _ := strings.Cut(path, "/")
	s.video.mu.Lock()
	clip := s.video.clip
	s.video.mu.Unlock()
	if clip == nil || clip.ID != id {
		httpError(w, http.StatusNotFound, errors.New("this video is not open any more"))
		return
	}
	switch {
	case what == "frame" && !post:
		at, _ := strconv.ParseFloat(r.URL.Query().Get("t"), 64)
		b, err := video.Frame(r.Context(), tools, clip.src, clip.Info, at, 1280)
		if err != nil {
			httpError(w, http.StatusInternalServerError, err)
			return
		}
		w.Header().Set("Content-Type", "image/jpeg")
		_, _ = w.Write(b)
	case what == "before" && !post:
		w.Header().Set("Content-Type", "video/mp4")
		http.ServeFile(w, r, filepath.Join(clip.dir, "before.mp4"))
	case what == "play" && !post:
		s.playVideo(w, r, tools, clip)
	case what == "sound" && !post:
		s.videoSound(w, r, tools, clip)
	case what == "upscale" && post:
		s.startVideo(w, r, tools, clip)
	case what == "cancel" && post:
		s.video.mu.Lock()
		if clip.stop != nil {
			clip.stop()
		}
		running := clip.Job != nil && clip.Job.Status == "running"
		s.video.mu.Unlock()
		restarted := false
		if running && r.URL.Query().Get("now") != "" {
			var err error
			if restarted, err = s.halt(); err != nil {
				httpError(w, http.StatusInternalServerError, err)
				return
			}
		}
		writeJSON(w, map[string]any{"state": "canceling", "restarted": restarted})
	default:
		httpError(w, http.StatusNotFound, errors.New("not found"))
	}
}

func (s *Server) videoStatus(w http.ResponseWriter) {
	_, found := s.ffmpeg()
	v := map[string]any{"ffmpeg": found, "download": s.video.down.Progress()}
	if p := video.Offer(); !found && p != nil {
		v["offer"] = map[string]any{"title": p.Title, "page": p.Page, "size": p.Asset.Size}
	}
	s.video.mu.Lock()
	defer s.video.mu.Unlock()
	if c := s.video.clip; c != nil {
		view := *c
		if c.Job != nil {
			j := *c.Job
			if j.Status == "running" {
				j.Seconds = time.Since(j.started).Seconds()
			}
			view.Job = &j
		}
		v["video"] = view
	}
	writeJSON(w, v)
}

func (s *Server) fetchFFmpeg(w http.ResponseWriter) {
	p := video.Offer()
	if p == nil {
		httpError(w, http.StatusConflict, errors.New("nothing to download"))
		return
	}
	if !s.video.down.Begin(p.Asset.Size) {
		httpError(w, http.StatusConflict, errors.New("a download is running"))
		return
	}
	go func() {
		if err := video.Fetch(context.Background(), &s.video.down, *p, filepath.Join(s.HomeDir, "ffmpeg")); err != nil {
			fmt.Fprintln(os.Stderr, "download failed:", err)
		}
	}()
	writeJSON(w, map[string]string{"state": "downloading"})
}

// videoTemp holds the video that is open and what is made of it. ClearVideos removes what a crash left there.
func (s *Server) videoTemp() string { return filepath.Join(s.HomeDir, "video-temp") }

// ClearVideos deletes videos that were left behind; not fresh ones, another FrugalSDCPP may be working on them.
func (s *Server) ClearVideos() {
	dir := s.videoTemp()
	list, _ := os.ReadDir(dir)
	for _, e := range list {
		if info, err := e.Info(); err == nil && strings.HasPrefix(e.Name(), "v") && time.Since(info.ModTime()) > 48*time.Hour {
			_ = os.RemoveAll(filepath.Join(dir, e.Name()))
		}
	}
	_ = os.Remove(dir) // only when it is empty
}

func (s *Server) takeVideo(w http.ResponseWriter, r *http.Request, tools video.Tools) {
	if !s.notDuringVideo(w) {
		return
	}
	if err := os.MkdirAll(s.videoTemp(), 0o755); err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	dir, err := os.MkdirTemp(s.videoTemp(), "v")
	if err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	c := &videoClip{ID: filepath.Base(dir), Name: filepath.Base(r.URL.Query().Get("name")), dir: dir, src: filepath.Join(dir, "source")}
	fail := func(status int, err error) {
		_ = os.RemoveAll(dir)
		httpError(w, status, err)
	}
	f, err := os.Create(c.src)
	if err != nil {
		fail(http.StatusInternalServerError, err)
		return
	}
	_, err = io.Copy(f, http.MaxBytesReader(w, r.Body, maxVideoFile))
	if err = errors.Join(err, f.Close()); err != nil {
		fail(http.StatusInternalServerError, err)
		return
	}
	if c.Info, err = video.Probe(tools, c.src); err != nil {
		fail(http.StatusBadRequest, err)
		return
	}
	s.video.mu.Lock()
	old := s.video.clip
	if old != nil && old.Job != nil && old.Job.Status == "running" { // another page started it meanwhile
		s.video.mu.Unlock()
		fail(http.StatusConflict, errors.New("a video is being enlarged; stop it or wait until it is done"))
		return
	}
	s.video.clip = c
	s.video.mu.Unlock()
	if old != nil {
		_ = os.RemoveAll(old.dir)
	}
	writeJSON(w, c)
}

// playVideo sends the source, or when browsers cannot play it, the same converted from the moment "from" on, without an end known.
func (s *Server) playVideo(w http.ResponseWriter, r *http.Request, tools video.Tools, c *videoClip) {
	w.Header().Set("Content-Type", "video/mp4")
	if c.Plays {
		http.ServeFile(w, r, c.src)
		return
	}
	from, _ := strconv.ParseFloat(r.URL.Query().Get("from"), 64)
	if !(from >= 0 && from < c.Duration) {
		httpError(w, http.StatusBadRequest, errors.New("the video is shorter"))
		return
	}
	w.Header().Set("Accept-Ranges", "none")
	out := &counted{w: w}
	if err := video.Stream(r.Context(), tools, c.src, c.Info, from, out); err != nil && out.n == 0 && r.Context().Err() == nil {
		httpError(w, http.StatusInternalServerError, err)
	}
}

// counted knows if anything was sent: after that an error cannot be reported any more.
type counted struct {
	w io.Writer
	n int64
}

func (c *counted) Write(b []byte) (int, error) {
	n, err := c.w.Write(b)
	c.n += int64(n)
	return n, err
}

// videoSound sends the sound of the chosen part as a file to save.
func (s *Server) videoSound(w http.ResponseWriter, r *http.Request, tools video.Tools, c *videoClip) {
	num := func(name string, other float64) float64 {
		if v, err := strconv.ParseFloat(r.URL.Query().Get(name), 64); err == nil {
			return v
		}
		return other
	}
	from, to := max(0, num("from", 0)), min(num("to", c.Duration), c.Duration)
	tm, err := c.Time(num("speed", 1), 0)
	format := r.URL.Query().Get("format")
	kind, known := video.SoundFormats[format]
	if err == nil && !known {
		err = errors.New("the sound is saved as mp3, m4a, wav or flac")
	}
	if err == nil && !c.Audio {
		err = errors.New("this video has no sound")
	}
	if err == nil && !(to > from) {
		err = errors.New("the end must be after the start")
	}
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	f, err := os.CreateTemp(c.dir, "sound*."+format)
	if err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	f.Close()
	defer os.Remove(f.Name())
	if err := video.Sound(r.Context(), tools, c.src, tm, from, to-from, format, f.Name()); err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	name := strings.TrimSuffix(c.Name, filepath.Ext(c.Name)) + "." + format
	w.Header().Set("Content-Type", kind.Type)
	w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
	http.ServeFile(w, r, f.Name())
}

// videoSize is the size of the result: even sides (MP4 needs them), at most maxVideoSide long.
func videoSize(v video.Info, scale float64) (int, int, error) {
	w, h := int(float64(v.Width)*scale), int(float64(v.Height)*scale)
	if long := max(w, h); long > maxVideoSide {
		if scale > 1 {
			return 0, 0, fmt.Errorf("the result can be at most %d pixels long", maxVideoSide)
		}
		w, h = w*maxVideoSide/long, h*maxVideoSide/long
	}
	return max(2, w/2*2), max(2, h/2*2), nil
}

// videoModel finds the files of the request and checks that they belong together.
func videoModel(dirs engine.Dirs, q VideoRequest) (upscale.Job, error) {
	job := upscale.Job{Seed: q.Seed}
	var err error
	if job.Model, err = dirs.Find("diffusion_models", q.File); err != nil {
		return job, err
	}
	job.Kind, job.Factor = upscale.Read(job.Model)
	if job.Kind != upscale.RelayX2 && job.Kind != upscale.RelayX4 {
		return job, errors.New(q.File + ": this model does not enlarge videos")
	}
	if q.Scale > float64(job.Factor) {
		return job, fmt.Errorf("%s enlarges by %d only", q.File, job.Factor)
	}
	if job.VAE, err = dirs.Find("vae", q.VAE); err != nil {
		return job, err
	}
	if upscale.Kind(job.VAE) != upscale.VAEOf(job.Kind) {
		return job, errors.New(q.VAE + ": this VAE belongs to another model")
	}
	return job, nil
}

func (s *Server) startVideo(w http.ResponseWriter, r *http.Request, tools video.Tools, c *videoClip) {
	var q VideoRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&q); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	plain := q.File == ""
	if !plain && !s.ready(w) {
		return
	}
	bad := func(err error) { httpError(w, http.StatusBadRequest, err) }
	q.From, q.To = max(0, q.From), min(q.To, c.Duration)
	if q.To-q.From < 1/c.FPS/2 {
		bad(errors.New("the end must be after the start"))
		return
	}
	if plain && q.Scale != 1 {
		bad(errors.New("the scale is 1 without a model"))
		return
	}
	if !slices.Contains([]float64{1, 1.5, 2, 4}, q.Scale) {
		bad(errors.New("the scale is 1, 1.5, 2 or 4"))
		return
	}
	if q.Speed == 0 {
		q.Speed = 1
	}
	tm, err := c.Time(q.Speed, q.FPS)
	if err != nil {
		bad(err)
		return
	}
	outW, outH, err := videoSize(c.Info, q.Scale)
	if plain {
		outW, outH, err = max(2, c.Width/2*2), max(2, c.Height/2*2), nil // nothing limits the size
	}
	if err != nil {
		bad(err)
		return
	}
	job := upscale.Job{Seed: q.Seed, Factor: 1}
	if !plain {
		if job, err = videoModel(s.Engine.Config().Dirs, q); err != nil {
			bad(err)
			return
		}
	}
	job.Width, job.Height = outW, outH
	if s.quant.Busy() || s.generating() {
		httpError(w, http.StatusConflict, errors.New("the engine is busy; start the video when it is done"))
		return
	}
	ctx, stop := context.WithCancel(context.Background())
	s.video.mu.Lock()
	if s.video.clip != c || c.Job != nil && c.Job.Status == "running" {
		s.video.mu.Unlock()
		stop()
		httpError(w, http.StatusConflict, errors.New("a video is being enlarged; stop it or wait until it is done"))
		return
	}
	c.stop = stop
	c.Job = &VideoJob{Status: "running", Width: outW, Height: outH, Scale: q.Scale, File: q.File, From: q.From, To: q.To,
		Speed: q.Speed, FPS: q.FPS, Mute: q.Mute, Frames: tm.Frames(q.To - q.From), started: time.Now()}
	view := *c.Job
	s.video.mu.Unlock()
	run := &videoRun{s: s, clip: c, job: job, q: q, tm: tm, tools: tools, client: s.Client, engine: s.Engine}
	go func() {
		defer stop()
		run.run(ctx)
	}()
	writeJSON(w, view)
}

type videoRun struct {
	s      *Server
	clip   *videoClip
	job    upscale.Job
	q      VideoRequest
	tm     video.Timing
	tools  video.Tools
	client *sdclient.Client
	engine *engine.Engine
}

func (r *videoRun) update(f func(j *VideoJob)) {
	r.s.video.mu.Lock()
	f(r.clip.Job)
	r.s.video.mu.Unlock()
}

// show draws the frames that are ready in the program's window, with their speed and the time left.
func (j *VideoJob) show() {
	each := time.Since(j.started).Seconds() / float64(max(1, j.Done))
	left := int(each * float64(max(0, j.Frames-j.Done)))
	console.Bar(j.Done, j.Frames, fmt.Sprintf("%.2fs/frame", each), fmt.Sprintf("%02d:%02d", left/60, left%60))
}

func (r *videoRun) run(ctx context.Context) {
	console.Job("video to %dx%d, %d frames, %s", r.job.Width, r.job.Height, r.clip.Job.Frames, cmp.Or(r.q.File, "no model"))
	console.Quiet(true)
	done, err := r.frames(ctx)
	console.Quiet(false)
	stopped := ctx.Err() != nil
	path, params, before := "", "", false
	if done > 0 { // also of a job that was stopped or failed: hours of work are not thrown away
		model := strings.TrimSuffix(filepath.Base(r.q.File), filepath.Ext(r.q.File))
		params = fmt.Sprintf("Size: %dx%d, Mode: upscale", r.job.Width, r.job.Height)
		if !r.plain() {
			params += fmt.Sprintf(", Upscaler: %s, Upscale by: %g", model, r.q.Scale)
		}
		if r.q.Speed != 1 {
			params += fmt.Sprintf(", Video speed: %g", r.q.Speed)
		}
		if r.q.FPS > 0 {
			params += fmt.Sprintf(", FPS: %d", r.q.FPS)
		}
		final := filepath.Join(r.clip.dir, "final.mp4")
		ferr := video.Finish(context.Background(), r.tools, r.pictures(), r.clip.src, r.clip.Info, r.tm, r.q.From, done, !r.q.Mute, "\n"+params, final)
		if ferr == nil {
			path, ferr = r.s.Saver.SaveVideo(final, params, "upscale", r.q.Seed, time.Now())
			_ = os.Remove(final)
		}
		if ferr == nil && !r.plain() { // without a model there is nothing to compare
			before = video.Before(context.Background(), r.tools, r.clip.src, r.clip.Info, r.tm, r.q.From, done, r.job.Width, r.job.Height,
				filepath.Join(r.clip.dir, "before.mp4")) == nil
		}
		if err == nil {
			err = ferr
		}
	}
	_ = os.Remove(r.pictures())
	r.update(func(j *VideoJob) {
		j.Seconds, j.Path, j.HasBefore, j.Parameters = time.Since(j.started).Seconds(), path, before, params
		if rel, e := filepath.Rel(r.s.Saver.Dir, path); path != "" && e == nil {
			j.Picture = filepath.ToSlash(rel)
		}
		switch {
		case stopped:
			j.Status = "cancelled"
		case err != nil:
			j.Status, j.Error, j.OutOfVRAM = "failed", err.Error(), !r.plain() && r.engine.OutOfVRAM()
		default:
			j.Status, j.Frames = "completed", done
		}
		console.Line("  %s in %.1f s, %d frames", j.Status, j.Seconds, done)
		if path != "" {
			console.Line("  saved %s", path)
		}
	})
	if err != nil && !stopped {
		fmt.Fprintln(os.Stderr, "video:", err)
		if !r.plain() {
			_, _ = r.engine.RecoverLost()
		}
	}
}

func (r *videoRun) pictures() string { return filepath.Join(r.clip.dir, "pictures.mkv") }

// frames enlarges the part and writes it to pictures(); it returns how many frames are there.
func (r *videoRun) frames(ctx context.Context) (done int, err error) {
	if r.plain() {
		return r.copyFrames(ctx)
	}
	k := r.job.Factor
	w, h := (r.job.Width+k-1)/k, (r.job.Height+k-1)/k
	in, err := video.Read(ctx, r.tools, r.clip.src, r.clip.Info, r.tm, r.q.From, r.clip.Job.Frames, w, h)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	out, err := video.Write(r.tools, r.pictures(), r.tm, w*k, h*k, r.job.Width, r.job.Height)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	add := func(frames [][]byte) error {
		for _, f := range frames {
			if err := out.Add(f); err != nil {
				return err
			}
			done++
		}
		return nil
	}
	// window are the frames for the engine, tail the last large ones of the part before: they wait to be blended.
	var window, tail [][]byte
	defer func() { err = errors.Join(add(tail), err) }()
	for {
		overlap, end := len(window), false
		for len(window) < videoWindow {
			f, err := in.Next()
			if err == io.EOF {
				end = true
				break
			}
			if err != nil {
				return done, err
			}
			window = append(window, f)
		}
		if len(window) == overlap {
			break
		}
		big, err := r.window(ctx, window, w, h)
		if err != nil {
			return done, err
		}
		blend(tail, big)
		tail = nil
		keep := len(big) // frames that are ready
		if !end {
			keep -= videoOverlap
		}
		if err := add(big[:keep]); err != nil {
			return done, err
		}
		n := done
		if tail = big[keep:]; end {
			tail = nil
		}
		r.update(func(j *VideoJob) {
			j.Done = n
			if j.FirstDone == 0 {
				j.FirstDone, j.FirstTook = n, time.Since(j.started).Seconds()
			}
			j.show()
		})
		if end {
			break
		}
		window = window[keep:]
	}
	if done+len(tail) == 0 {
		return 0, errors.New("no frames in this part of the video")
	}
	return done, nil
}

func (r *videoRun) plain() bool { return r.q.File == "" }

// copyFrames writes the part as it is.
func (r *videoRun) copyFrames(ctx context.Context) (done int, err error) {
	w, h := r.job.Width, r.job.Height
	in, err := video.Read(ctx, r.tools, r.clip.src, r.clip.Info, r.tm, r.q.From, r.clip.Job.Frames, w, h)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	out, err := video.Write(r.tools, r.pictures(), r.tm, w, h, w, h)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, out.Close()) }()
	for {
		f, err := in.Next()
		if err == io.EOF && done > 0 {
			return done, nil
		}
		if err == io.EOF {
			err = errors.New("no frames in this part of the video")
		}
		if err == nil {
			err = out.Add(f)
		}
		if err != nil {
			return done, err
		}
		done++
		n := done
		r.update(func(j *VideoJob) {
			if j.Done = n; j.FirstDone == 0 {
				j.FirstDone, j.FirstTook = n, time.Since(j.started).Seconds()
			}
			if n%10 == 0 {
				j.show()
			}
		})
	}
}

// blend goes over from the end of one part to the start of the next: both show the same frames, but the net draws the small
// details a little differently in each, which would be seen as a jump.
func blend(tail, next [][]byte) {
	for i, old := range tail {
		if i >= len(next) {
			return
		}
		a := (i + 1) * 256 / (len(tail) + 1)
		for p, v := range next[i] {
			next[i][p] = uint8((int(v)*a + int(old[p])*(256-a) + 128) >> 8)
		}
	}
}

// window is one job of the engine.
func (r *videoRun) window(ctx context.Context, frames [][]byte, w, h int) ([][]byte, error) {
	files := map[string]string{}
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	for i, f := range frames {
		img := image.NewNRGBA(image.Rect(0, 0, w, h))
		for p, q := 0, 0; p < len(f); p, q = p+3, q+4 {
			img.Pix[q], img.Pix[q+1], img.Pix[q+2], img.Pix[q+3] = f[p], f[p+1], f[p+2], 255
		}
		var b bytes.Buffer
		if err := enc.Encode(&b, img); err != nil {
			return nil, err
		}
		files[fmt.Sprintf("f%d", i)] = base64.StdEncoding.EncodeToString(b.Bytes())
	}
	crashes, _ := r.engine.Crashes()
	id, err := r.client.SubmitInputs(r.job.VideoScript(len(frames)), files)
	if err != nil {
		return nil, err
	}
	r.s.jobMu.Lock()
	r.s.lastJob, r.s.halted, r.s.crashes, r.s.refs = id, "", crashes, false
	r.s.jobMu.Unlock()
	silent, stopping := 0, false
	for {
		if ctx.Err() != nil && !stopping {
			stopping = true
			_ = r.client.Cancel(id)
		}
		time.Sleep(400 * time.Millisecond)
		j, err := r.client.Job(id)
		if r.s.wasHalted(id) {
			return nil, context.Canceled
		}
		if err != nil {
			if n, oom := r.engine.Crashes(); n > crashes {
				if oom {
					return nil, errors.New("not enough memory on the graphics card")
				}
				return nil, errors.New("sd-server exited")
			}
			if silent++; silent > 25 {
				return nil, err
			}
			continue
		}
		silent = 0
		switch j.Status {
		case "completed":
			if stopping && j.Result == nil {
				return nil, ctx.Err()
			}
			return bigFrames(j.Result, len(frames), w*r.job.Factor, h*r.job.Factor)
		case "cancelled":
			return nil, context.Canceled
		case "failed":
			var e struct {
				Message string `json:"message"`
			}
			if json.Unmarshal(j.Error, &e) != nil || e.Message == "" {
				e.Message = string(j.Error)
			}
			return nil, errors.New(e.Message)
		}
	}
}

// bigFrames takes the frames "o0", "o1"... out of the engine's answer as RGB.
func bigFrames(res *sdclient.Result, n, w, h int) ([][]byte, error) {
	out := make([][]byte, n)
	if res != nil {
		for _, m := range res.Media {
			i, err := strconv.Atoi(strings.TrimPrefix(m.Name, "o"))
			if err != nil || i < 0 || i >= n {
				continue
			}
			if m.Error != nil {
				return nil, errors.New(m.Error.Message)
			}
			img, err := jpeg.Decode(base64.NewDecoder(base64.StdEncoding, strings.NewReader(m.B64)))
			if err != nil {
				return nil, err
			}
			if img.Bounds().Dx() != w || img.Bounds().Dy() != h {
				return nil, fmt.Errorf("the engine returned %v instead of %dx%d", img.Bounds().Size(), w, h)
			}
			out[i] = rgb(img)
		}
	}
	for i := range out {
		if out[i] == nil {
			return nil, fmt.Errorf("the engine returned no frame %d", i)
		}
	}
	return out, nil
}

func rgb(img image.Image) []byte {
	b := img.Bounds()
	out := make([]byte, 0, b.Dx()*b.Dy()*3)
	y, fast := img.(*image.YCbCr)
	for j := b.Min.Y; j < b.Max.Y; j++ {
		for i := b.Min.X; i < b.Max.X; i++ {
			if fast {
				c := y.COffset(i, j)
				r, g, bl := color.YCbCrToRGB(y.Y[y.YOffset(i, j)], y.Cb[c], y.Cr[c])
				out = append(out, r, g, bl)
				continue
			}
			r, g, bl, _ := img.At(i, j).RGBA()
			out = append(out, uint8(r>>8), uint8(g>>8), uint8(bl>>8))
		}
	}
	return out
}

// savedVideo opens a video of the output folder by the gallery's name and gives its path for FFmpeg.
func (s *Server) savedVideo(name string) (string, bool) {
	f, err := s.Saver.Open(name)
	if err != nil || !output.IsVideo(name) {
		return "", false
	}
	defer f.Close()
	return f.Name(), true
}
