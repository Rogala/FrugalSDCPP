package api

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/console"
	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/sdclient"
	"frugalsdcpp/internal/video"
)

// Videos made by a model (LTX-2.3), from the prompt alone or also from the first and the last frame.
//
//	POST /api/generate/video   VideoGenRequest; the job is then asked and stopped like a picture (/api/jobs/{id})
//
// It takes long, so the program itself waits for it and saves the MP4: the page may be closed meanwhile.
type VideoGenRequest struct {
	GenerateRequest        // InitImage is the first frame
	EndImage        string `json:"end_image"` // the last frame
	Frames          int    `json:"frames"`
	FPS             int    `json:"fps"`
	Mute            bool   `json:"mute"`       // without the sound the model makes
	Parameters      string `json:"parameters"` // kept in the file, as in a picture
	// HiresSigmas: made smaller, then enlarged by the model's own upscaler (HiresScale, 1.5 or 2) and finished with these steps.
	HiresSigmas []float64 `json:"hires_sigmas"`
	HiresScale  float64   `json:"hires_scale"`
	// HighSteps: a model in two files (Wan 2.2 14B): the steps of the half that begins; Steps are then those of the other one.
	HighSteps int `json:"high_steps"`
	// Tile: the VAE of this model works in tiles of this width and height, in pixels, all frames at once.
	Tile []int `json:"tile"`
}

// hires sets the size of the first pass and describes the second one; nil: one pass. Both sizes must be ones the engine
// keeps as they are: the x1.5 net works on pairs of latent points, so its first pass goes in steps of 64.
func (g *VideoGenRequest) hires(upscaler string) (*sdclient.Hires, error) {
	n := len(g.HiresSigmas)
	if n == 0 {
		return nil, nil
	}
	step := map[float64]int{1.5: 96, 2: 64}[g.HiresScale]
	if upscaler == "" || n < 2 || step == 0 || g.Width%step != 0 || g.Height%step != 0 {
		return nil, errors.New("no upscaler for this video, or a wrong size")
	}
	name := path.Base(upscaler)
	h := &sdclient.Hires{Enabled: true, Upscaler: strings.TrimSuffix(name, path.Ext(name)), Scale: g.HiresScale, Steps: n - 1, CustomSigmas: g.HiresSigmas}
	g.Width, g.Height = int(float64(g.Width)/g.HiresScale), int(float64(g.Height)/g.HiresScale)
	return h, nil
}

// Only against nonsense: the person decides what to try, the page warns (CLIP_MAX and CLIP_SIDE_MAX in app.js).
const (
	maxMadeSide   = 4096
	maxMadeFrames = 3000
)

type madeState struct {
	mu      sync.Mutex
	view    JobView // of the last one
	running bool
}

func (s *Server) madeRunning() bool {
	s.made.mu.Lock()
	defer s.made.mu.Unlock()
	return s.made.running
}

// madeJob is the view of a video job, nil when the id is another job's.
func (s *Server) madeJob(id string) *JobView {
	s.made.mu.Lock()
	defer s.made.mu.Unlock()
	if s.made.view.ID != id {
		return nil
	}
	v := s.made.view
	return &v
}

func (s *Server) generateVideo(w http.ResponseWriter, r *http.Request) {
	if !s.ready(w) || !s.notDuringVideo(w) {
		return
	}
	bad := func(msg string) { httpError(w, http.StatusBadRequest, errors.New(msg)) }
	var g VideoGenRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<20)).Decode(&g); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	if g.Width < 64 || g.Height < 64 || g.Width > maxMadeSide || g.Height > maxMadeSide || g.Steps < 1 || g.Steps > 200 {
		bad("size or steps out of range")
		return
	}
	if g.Frames < 1 || g.Frames > maxMadeFrames || g.FPS < 1 || g.FPS > 60 {
		bad("the length or the frame rate is out of range")
		return
	}
	if s.Saver == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("no output folder"))
		return
	}
	tools, ok := s.ffmpeg()
	if !ok {
		httpError(w, http.StatusConflict, errors.New("FFmpeg is needed for videos"))
		return
	}
	if s.quant.Busy() {
		httpError(w, http.StatusConflict, errors.New("a quantization job is running; generate when it is done"))
		return
	}
	if g.CFG <= 0 {
		g.CFG = 1
	}
	if err := s.loraPaths(g.LoRAs); err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	st := s.Engine.State()
	width, height := g.Width, g.Height // of the finished video
	hires, err := g.hires(st.Files.VideoUpscaler)
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	if (g.HighSteps > 0) != (st.Files.HighNoise != "") || g.HighSteps < 0 || g.HighSteps > 200 {
		bad("the steps do not fit the model: one in two files needs steps for both")
		return
	}
	req := &sdclient.VideoRequest{
		Prompt: g.Prompt, NegativePrompt: g.Negative, Width: g.Width, Height: g.Height, Seed: g.Seed,
		VideoFrames: g.Frames, FPS: g.FPS, Strength: 1, SampleParams: g.sampling(),
		VAETilingParams: videoTiling(g.tiling(st), st.Files, g.Tile),
		OutputFormat:    "avi", OutputCompression: 95, // every build of the engine writes it, with the sound
		LoRA: g.LoRAs, InitImage: stripDataURL(g.InitImage), EndImage: stripDataURL(g.EndImage), Hires: hires,
	}
	if g.HighSteps > 0 {
		req.HighNoise = &sdclient.HighNoise{SampleSteps: g.HighSteps}
	}
	if g.Preview && st.Preview != "vae" { // the VAE would decode the whole video at every step
		req.Preview, req.PreviewInterval = st.Preview, 1
	}
	s.made.mu.Lock()
	defer s.made.mu.Unlock()
	if s.made.running {
		httpError(w, http.StatusConflict, errors.New("a video is being made; stop it or wait until it is done"))
		return
	}
	crashes, _ := s.Engine.Crashes()
	console.Job("video %dx%d, %d frames, %d fps, %d steps, %s, seed %d, %s", width, height, g.Frames, g.FPS, g.HighSteps+g.Steps, g.Sampler, g.Seed, filepath.Base(st.Files.Diffusion))
	id, err := s.Client.SubmitVideo(req)
	if err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	s.jobMu.Lock()
	s.lastJob, s.halted, s.crashes, s.refs = id, "", crashes, g.InitImage != "" || g.EndImage != ""
	s.jobMu.Unlock()
	s.made.view, s.made.running = JobView{ID: id, Status: "queued", Parameters: g.Parameters}, true
	go s.watchVideo(id, &g, tools)
	writeJSON(w, map[string]string{"id": id})
}

// watchVideo follows the job in the engine to its end and saves the video.
func (s *Server) watchVideo(id string, g *VideoGenRequest, tools video.Tools) {
	set := func(v JobView, running bool) {
		v.Parameters = g.Parameters
		s.made.mu.Lock()
		s.made.view, s.made.running = v, running
		s.made.mu.Unlock()
	}
	for silent := 0; ; {
		time.Sleep(500 * time.Millisecond)
		var v *JobView
		var j *sdclient.Job
		err := errors.New("the engine was stopped")
		s.mu.RLock()
		if s.Engine != nil {
			v, j, err = s.look(id)
		}
		s.mu.RUnlock()
		if err != nil {
			if silent++; silent > 25 {
				set(JobView{ID: id, Status: "failed", Error: err.Error()}, false)
				return
			}
			continue
		}
		silent = 0
		if v.Status != "completed" {
			over := v.Status == "failed" || v.Status == "cancelled"
			set(*v, !over)
			if over {
				return
			}
			continue
		}
		wait := *v
		wait.Status, wait.Stage = "generating", "saving"
		set(wait, true)
		file := ""
		if j == nil || j.Result == nil || j.Result.B64 == "" {
			err = errors.New("the engine returned no video")
		} else {
			file, err = s.saveMade(j.Result.B64, g, tools)
		}
		if err != nil {
			fmt.Fprintln(os.Stderr, "video:", err)
			v.Status, v.Error = "failed", err.Error()
		} else if rel, e := filepath.Rel(s.Saver.Dir, file); e == nil {
			v.Path, v.Picture = file, filepath.ToSlash(rel)
			console.Line("  saved %s", file)
		}
		set(*v, false)
		return
	}
}

// saveMade turns the engine's AVI into an MP4 in the output folder.
func (s *Server) saveMade(b64 string, g *VideoGenRequest, tools video.Tools) (string, error) {
	avi, err := base64.StdEncoding.DecodeString(b64)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(s.videoTemp(), 0o755); err != nil {
		return "", err
	}
	dir, err := os.MkdirTemp(s.videoTemp(), "v")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)
	src, out := filepath.Join(dir, "made.avi"), filepath.Join(dir, "final.mp4")
	if err := os.WriteFile(src, avi, 0o644); err != nil {
		return "", err
	}
	if err := video.Pack(context.Background(), tools, src, !g.Mute, "\n"+g.Parameters, out); err != nil {
		return "", err
	}
	return s.Saver.SaveVideo(out, g.Parameters, "video", g.Seed, time.Now())
}

// videoTiling splits the decoding of a video in space and in time. The small decoders (TAEHV) are not split in time:
// the engine starts each part of them without the memory of the frames before it, so the colours jumped every
// 12 frames (home, RTX 5060, Wan 2.2 5B with taew2_2, 2026-12-28).
//
// tile: the VAE of Wan 2.1 decodes 81 frames of 832x480 in tiles of 448x320 in 35 s with 4.5 GB; whole it wants 12.8 GB and
// takes 129 s on a card of 8 GB, and the picture is the same (47 dB; home, RTX 5060, 2026-12-30).
func videoTiling(on bool, f engine.Files, tile []int) sdclient.Tiling {
	if on && len(tile) == 2 && tile[0] >= 64 && tile[1] >= 64 {
		return sdclient.Tiling{Enabled: true, TileW: tile[0], TileH: tile[1], Overlap: 0.25}
	}
	return sdclient.Tiling{Enabled: on, Temporal: on && !f.TAEDecode}
}
