// Package video reads and writes video files for Upscale with FFmpeg, which is a program of its own: it is found on this
// PC, or downloaded into the ffmpeg folder next to FrugalSDCPP when the person agrees (fetch.go).
package video

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// Tools are the two programs of FFmpeg.
type Tools struct{ FFmpeg, FFprobe string }

func exe(name string) string {
	if runtime.GOOS == "windows" {
		return name + ".exe"
	}
	return name
}

// Find looks for FFmpeg in dir (ours), then in PATH, then in the folders people usually put it into.
func Find(dir string) (Tools, bool) {
	dirs := []string{dir, filepath.Join(dir, "bin")}
	if p, err := exec.LookPath("ffmpeg"); err == nil {
		dirs = append(dirs, filepath.Dir(p))
	}
	if runtime.GOOS == "windows" {
		drive := os.Getenv("SystemDrive") + `\`
		dirs = append(dirs, drive+`ffmpeg\bin`, drive+`ffmpeg`, filepath.Join(os.Getenv("ProgramFiles"), "ffmpeg", "bin"),
			filepath.Join(os.Getenv("LOCALAPPDATA"), "Microsoft", "WinGet", "Links"), filepath.Join(os.Getenv("ProgramData"), "chocolatey", "bin"),
			filepath.Join(os.Getenv("USERPROFILE"), "scoop", "shims"))
	} else {
		dirs = append(dirs, "/usr/bin", "/usr/local/bin")
	}
	for _, d := range dirs {
		t := Tools{filepath.Join(d, exe("ffmpeg")), filepath.Join(d, exe("ffprobe"))}
		if filepath.IsAbs(d) && works(t) {
			return t, true
		}
	}
	return Tools{}, false
}

var (
	worksMu sync.Mutex
	worked  = map[string]bool{}
)

// works: both programs are there and this FFmpeg can write MP4 (some builds have no libx264). A yes is remembered.
func works(t Tools) bool {
	for _, p := range []string{t.FFmpeg, t.FFprobe} {
		if info, err := os.Stat(p); err != nil || info.IsDir() {
			return false
		}
	}
	worksMu.Lock()
	defer worksMu.Unlock()
	if !worked[t.FFmpeg] {
		out, err := exec.Command(t.FFmpeg, "-hide_banner", "-encoders").Output()
		worked[t.FFmpeg] = err == nil && bytes.Contains(out, []byte(" libx264 "))
	}
	return worked[t.FFmpeg]
}

// containers are the files that are read. Playlists are not among them: they could name other files of this PC.
const containers = "mov,mp4,matroska,webm,avi,mpegts,mpeg,mpegvideo,flv,asf,ogg,gif,mxf,dv,rm"

// Info is what the page and the job need to know about a video.
type Info struct {
	Width    int     `json:"width"` // as it is shown: turned, with square pixels
	Height   int     `json:"height"`
	FPSNum   int     `json:"-"`
	FPSDen   int     `json:"-"`
	FPS      float64 `json:"fps"`
	Duration float64 `json:"duration"` // seconds
	Audio    bool    `json:"audio"`
	Plays    bool    `json:"plays"` // every browser plays the file itself; others are converted while they play (Stream)
	HDR      bool    `json:"-"`
	Matrix   string  `json:"-"` // of the colours: bt709, bt601 or auto
	Comment  string  `json:"-"` // the settings our own videos carry
}

// Probe reads path with ffprobe.
func Probe(t Tools, path string) (Info, error) {
	out, err := run(exec.Command(t.FFprobe, "-v", "error", "-format_whitelist", containers, "-show_streams", "-show_format", "-of", "json", path))
	if err != nil {
		return Info{}, err
	}
	return parse(out)
}

func parse(out []byte) (Info, error) {
	var p struct {
		Streams []struct {
			Type        string `json:"codec_type"`
			Codec       string `json:"codec_name"`
			Pixels      string `json:"pix_fmt"`
			Width       int    `json:"width"`
			Height      int    `json:"height"`
			SAR         string `json:"sample_aspect_ratio"`
			Avg         string `json:"avg_frame_rate"`
			Real        string `json:"r_frame_rate"`
			Duration    string `json:"duration"`
			Space       string `json:"color_space"`
			Transfer    string `json:"color_transfer"`
			Disposition struct {
				Cover int `json:"attached_pic"`
			} `json:"disposition"`
			SideData []struct {
				Rotation float64 `json:"rotation"`
			} `json:"side_data_list"`
		} `json:"streams"`
		Format struct {
			Name     string            `json:"format_name"`
			Duration string            `json:"duration"`
			Tags     map[string]string `json:"tags"`
		} `json:"format"`
	}
	if err := json.Unmarshal(out, &p); err != nil {
		return Info{}, err
	}
	var v Info
	picture, sound := "", ""
	for _, s := range p.Streams {
		if s.Type == "audio" && !v.Audio {
			v.Audio, sound = true, s.Codec
		}
		if s.Type != "video" || v.Width > 0 || s.Disposition.Cover != 0 || s.Width < 1 || s.Height < 1 {
			continue
		}
		v.Width, v.Height, picture = s.Width, s.Height, s.Codec+" "+s.Pixels
		if a, b := ratio(s.SAR, ":"); a > 0 && b > 0 && a != b {
			v.Width = int(math.Round(float64(s.Width) * float64(a) / float64(b)))
		}
		for _, d := range s.SideData {
			if turn := int(math.Abs(d.Rotation)) % 180; turn == 90 {
				v.Width, v.Height = v.Height, v.Width
			}
		}
		for _, r := range []string{s.Avg, s.Real} {
			if a, b := ratio(r, "/"); a > 0 && b > 0 && float64(a)/float64(b) <= 120 {
				v.FPSNum, v.FPSDen, v.FPS = a, b, float64(a)/float64(b)
				break
			}
		}
		v.Duration, _ = strconv.ParseFloat(s.Duration, 64)
		v.HDR = s.Transfer == "smpte2084" || s.Transfer == "arib-std-b67"
		switch {
		case s.Space != "" && s.Space != "unknown":
			v.Matrix = "auto"
		case s.Height >= 720: // not said in the file: as players take it
			v.Matrix = "bt709"
		default:
			v.Matrix = "bt601"
		}
	}
	if d, err := strconv.ParseFloat(p.Format.Duration, 64); err == nil && v.Duration <= 0 {
		v.Duration = d
	}
	v.Comment = p.Format.Tags["comment"]
	v.Plays = plays(p.Format.Name, picture, sound)
	if v.Width < 1 || v.FPSNum < 1 || v.Duration <= 0 {
		return Info{}, errors.New("no video in this file")
	}
	return v, nil
}

// plays tells if browsers show the picture and play the sound as they are. A wrong yes would be a silent or black video.
func plays(container, picture, sound string) bool {
	in := func(s string, all ...string) bool { return slices.Contains(all, s) }
	switch {
	case strings.Contains(container, "mp4"):
		return in(picture, "h264 yuv420p", "h264 yuvj420p") && in(sound, "", "aac", "mp3")
	case strings.Contains(container, "webm"): // Matroska has the same name here
		return in(picture, "vp8 yuv420p", "vp9 yuv420p", "av1 yuv420p") && in(sound, "", "opus", "vorbis")
	}
	return false
}

func ratio(s, sep string) (int, int) {
	a, b, _ := strings.Cut(s, sep)
	x, _ := strconv.Atoi(a)
	y, _ := strconv.Atoi(b)
	return x, y
}

func seconds(s float64) string { return strconv.FormatFloat(s, 'f', 3, 64) }

// filters bring the frames to w x h in common colours, whatever the file has.
func (v Info) filters(w, h int) string {
	f := ""
	if v.HDR {
		f = "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,zscale=t=bt709:m=bt709:r=tv,format=yuv444p,"
	}
	return f + fmt.Sprintf("scale=%d:%d:flags=lanczos:in_color_matrix=%s,setsar=1", w, h, v.Matrix)
}

// toMP4 is the end of a filter chain that starts with RGB frames: the colours are written as BT.709 and the file says so.
const toMP4 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"

// run returns the output, and on a failure the last line FFmpeg wrote.
func run(cmd *exec.Cmd) ([]byte, error) {
	var out, msg bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &msg
	if err := cmd.Run(); err != nil {
		return nil, failure(err, msg.String())
	}
	return out.Bytes(), nil
}

func failure(err error, msg string) error {
	lines := strings.Split(strings.TrimSpace(msg), "\n")
	if last := strings.TrimSpace(lines[len(lines)-1]); last != "" {
		return errors.New("FFmpeg: " + last)
	}
	return fmt.Errorf("FFmpeg: %w", err)
}

// Rate is frames per second as FFmpeg writes it: 24000/1001.
type Rate struct{ Num, Den int }

func (r Rate) String() string { return fmt.Sprintf("%d/%d", r.Num, r.Den) }

// FPS is the rate as a number.
func (r Rate) FPS() float64 { return float64(r.Num) / float64(r.Den) }

// Timing is how the result plays. Play is the rate of the frames that are enlarged, in the time of the result; when Out is
// higher, FFmpeg draws the frames between them afterwards, so the model does not work on made-up ones.
type Timing struct {
	Speed     float64 // 0.5, 1 or 2
	Play, Out Rate
}

// Time plans the result: speed is 0.5, 1 or 2, fps 0 keeps the rate of the source.
func (v Info) Time(speed float64, fps int) (Timing, error) {
	src := Rate{v.FPSNum, v.FPSDen}
	t := Timing{Speed: speed, Play: src, Out: src}
	switch speed {
	case 0.5:
		t.Play.Den *= 2
	case 1:
	case 2:
		t.Play.Num *= 2
	default:
		return t, errors.New("the speed is 0.5, 1 or 2")
	}
	switch {
	case fps < 0 || fps > 120:
		return t, errors.New("at most 120 frames per second")
	case fps > 0:
		t.Out = Rate{fps, 1}
	}
	if r := t.Out.FPS() / t.Play.FPS(); r < 1.02 && r > 0.98 {
		t.Out = t.Play // 23.976 and 24: nobody sees the difference, but every frame would be drawn anew
	} else if r < 1 {
		t.Play = t.Out // fewer frames: the others are not even read
	}
	return t, nil
}

// Between tells whether frames are drawn between the enlarged ones.
func (t Timing) Between() bool { return t.Out.FPS() > t.Play.FPS() }

// Frames is how many frames of a part, in seconds of the source, are enlarged.
func (t Timing) Frames(part float64) int {
	return max(1, int(part/t.Speed*t.Play.FPS()+0.5))
}

// filter takes the frames of the source evenly at Play.
func (t Timing) filter() string {
	f := "fps=" + t.Play.String() + ","
	if t.Speed != 1 {
		f = fmt.Sprintf("setpts=PTS/%g,", t.Speed) + f
	}
	return f
}

// Frame is the picture at a time as JPEG, side pixels at most.
func Frame(ctx context.Context, t Tools, path string, v Info, at float64, side int) ([]byte, error) {
	w, h := v.Width, v.Height
	if long := max(w, h); long > side {
		w, h = max(1, w*side/long), max(1, h*side/long)
	}
	at = max(0, min(at, v.Duration-1.5/v.FPS))
	return run(exec.CommandContext(ctx, t.FFmpeg, "-v", "error", "-ss", seconds(at), "-format_whitelist", containers, "-i", path,
		"-map", "0:v:0", "-frames:v", "1", "-vf", v.filters(w, h), "-c:v", "mjpeg", "-pix_fmt", "yuvj444p", "-q:v", "3", "-f", "image2pipe", "pipe:1"))
}

// Reader gives the frames of a part of a video one after another.
type Reader struct {
	cmd  *exec.Cmd
	pipe io.ReadCloser
	msg  bytes.Buffer
	size int
}

// Read starts FFmpeg on n frames beginning at from; they come as RGB, w x h, evenly in time. At the end of the file there may be fewer.
func Read(ctx context.Context, t Tools, path string, v Info, tm Timing, from float64, n, w, h int) (*Reader, error) {
	r := &Reader{size: w * h * 3}
	r.cmd = exec.CommandContext(ctx, t.FFmpeg, "-v", "error", "-ss", seconds(from), "-format_whitelist", containers, "-i", path,
		"-map", "0:v:0", "-frames:v", strconv.Itoa(n), "-vf", tm.filter()+v.filters(w, h), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1")
	r.cmd.Stderr = &r.msg
	var err error
	if r.pipe, err = r.cmd.StdoutPipe(); err != nil {
		return nil, err
	}
	return r, r.cmd.Start()
}

// Next is the next frame, io.EOF after the last one.
func (r *Reader) Next() ([]byte, error) {
	b := make([]byte, r.size)
	_, err := io.ReadFull(r.pipe, b)
	if err == nil {
		return b, nil
	}
	if werr := r.cmd.Wait(); werr != nil {
		return nil, failure(werr, r.msg.String())
	}
	return nil, io.EOF
}

// Close stops FFmpeg if it still runs.
func (r *Reader) Close() {
	if r.cmd.ProcessState == nil {
		_ = r.cmd.Process.Kill()
		_ = r.cmd.Wait()
	}
}

// Writer takes frames and writes a video without sound.
type Writer struct {
	cmd  *exec.Cmd
	pipe io.WriteCloser
	msg  bytes.Buffer
}

// Write starts FFmpeg: frames of inW x inH become a video of w x h at path (.mkv: what is written stays readable
// also when the program is ended in the middle).
func Write(t Tools, path string, tm Timing, inW, inH, w, h int) (*Writer, error) {
	o := &Writer{}
	o.cmd = exec.Command(t.FFmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", fmt.Sprintf("%dx%d", inW, inH),
		"-framerate", tm.Play.String(), "-i", "pipe:0", "-vf", fmt.Sprintf("scale=%d:%d:flags=lanczos,%s", w, h, toMP4),
		"-c:v", "libx264", "-preset", "medium", "-crf", "16", path)
	o.cmd.Stderr = &o.msg
	var err error
	if o.pipe, err = o.cmd.StdinPipe(); err != nil {
		return nil, err
	}
	return o, o.cmd.Start()
}

// Add writes one frame.
func (o *Writer) Add(frame []byte) error {
	if _, err := o.pipe.Write(frame); err != nil {
		return failure(errors.Join(err, o.cmd.Wait()), o.msg.String())
	}
	return nil
}

// Close ends the file.
func (o *Writer) Close() error {
	o.pipe.Close()
	if o.cmd.ProcessState != nil {
		return nil // Add has told the error
	}
	if err := o.cmd.Wait(); err != nil {
		return failure(err, o.msg.String())
	}
	return nil
}

// soundOf is the input for the sound of a part, length in seconds of the source.
func soundOf(source string, from, length float64) []string {
	return []string{"-ss", seconds(from), "-t", seconds(length), "-format_whitelist", containers, "-i", source}
}

func (tm Timing) sound(codec ...string) []string {
	if tm.Speed != 1 {
		return append([]string{"-af", fmt.Sprintf("atempo=%g", tm.Speed)}, codec...) // the pitch stays
	}
	return codec
}

// SoundFormats are the files Sound writes: the type for the browser and what FFmpeg needs.
var SoundFormats = map[string]struct {
	Type string
	args []string
}{
	"mp3":  {"audio/mpeg", []string{"-c:a", "libmp3lame", "-b:a", "256k", "-f", "mp3"}},
	"m4a":  {"audio/mp4", []string{"-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "ipod"}},
	"wav":  {"audio/wav", []string{"-c:a", "pcm_s16le", "-f", "wav"}},
	"flac": {"audio/flac", []string{"-c:a", "flac", "-f", "flac"}},
}

// Finish makes the MP4 of the new pictures, with the frames between them and with the sound of the source if wanted; comment
// is kept in the file.
func Finish(ctx context.Context, t Tools, pictures, source string, v Info, tm Timing, from float64, frames int, sound bool, comment, out string) error {
	args := []string{"-v", "error", "-y", "-i", pictures}
	length := float64(frames) / tm.Play.FPS()
	if sound && v.Audio {
		args = append(args, soundOf(source, from, length*tm.Speed)...)
		args = append(args, "-map", "0:v:0", "-map", "1:a:0")
		args = append(args, tm.sound("-c:a", "aac", "-b:a", "192k")...)
	}
	if tm.Between() {
		// The filter needs frames on both sides of a gap, so the first and the last one are repeated and cut off again.
		lead := 3 / tm.Play.FPS()
		args = append(args, "-vf", fmt.Sprintf("tpad=start=3:stop=3:start_mode=clone:stop_mode=clone,minterpolate=fps=%s:mi_mode=mci,trim=start=%.6f,setpts=PTS-STARTPTS,%s", tm.Out, lead-0.0005, toMP4),
			"-fps_mode", "cfr", "-r", tm.Out.String(), // FFmpeg 7.1 leaves the last frame without a duration
			"-frames:v", strconv.Itoa(max(1, int(length*tm.Out.FPS()+0.5))), "-c:v", "libx264", "-preset", "medium", "-crf", "16")
	} else {
		args = append(args, "-c:v", "copy")
	}
	_, err := run(exec.CommandContext(ctx, t.FFmpeg, append(args, "-movflags", "+faststart", "-map_metadata", "-1", "-metadata", "comment="+comment, out)...))
	return err
}

// Pack makes the MP4 of a video the engine made: an AVI of JPEG pictures with plain sound.
func Pack(ctx context.Context, t Tools, avi string, sound bool, comment, out string) error {
	args := []string{"-v", "error", "-y", "-format_whitelist", "avi", "-i", avi, "-map", "0:v:0"}
	if sound {
		args = append(args, "-map", "0:a:0?", "-c:a", "aac", "-b:a", "192k")
	}
	args = append(args, "-vf", "scale=in_color_matrix=bt601:in_range=pc,format=rgb24,"+toMP4, "-c:v", "libx264", "-preset", "medium", "-crf", "16",
		"-movflags", "+faststart", "-map_metadata", "-1", "-metadata", "comment="+comment, out)
	_, err := run(exec.CommandContext(ctx, t.FFmpeg, args...))
	return err
}

// Sound writes the sound of a part, length in seconds of the source, into a file of its own; format is one of SoundFormats.
func Sound(ctx context.Context, t Tools, source string, tm Timing, from, length float64, format, out string) error {
	f, ok := SoundFormats[format]
	if !ok {
		return errors.New("the sound is saved as mp3, m4a, wav or flac")
	}
	args := append([]string{"-v", "error", "-y"}, soundOf(source, from, length)...)
	args = append(append(args, "-map", "0:a:0", "-map_metadata", "-1"), tm.sound(f.args...)...)
	_, err := run(exec.CommandContext(ctx, t.FFmpeg, append(args, out)...))
	return err
}

// Stream writes the video from a moment on, at most 720 lines high and with its sound, while it is being made: a browser that
// cannot play the source starts at once, and FFmpeg waits when the browser does not read.
func Stream(ctx context.Context, t Tools, source string, v Info, from float64, out io.Writer) error {
	w, h := v.Width, v.Height
	if h > 720 {
		w, h = w*720/h, 720
	}
	cmd := exec.CommandContext(ctx, t.FFmpeg, "-v", "error", "-ss", seconds(from), "-format_whitelist", containers, "-i", source,
		"-map", "0:v:0", "-map", "0:a:0?", "-vf", v.filters(max(2, w/2*2), max(2, h/2*2))+",format=rgb24,"+toMP4,
		"-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-g", "24", "-c:a", "aac", "-ac", "2",
		"-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1")
	var msg bytes.Buffer
	cmd.Stdout, cmd.Stderr = out, &msg
	if err := cmd.Run(); err != nil {
		return failure(err, msg.String())
	}
	return nil
}

// Before writes the same part of the source at the size and the speed of the result, to compare the two.
func Before(ctx context.Context, t Tools, source string, v Info, tm Timing, from float64, frames, w, h int, out string) error {
	_, err := run(exec.CommandContext(ctx, t.FFmpeg, "-v", "error", "-y", "-ss", seconds(from), "-format_whitelist", containers, "-i", source, "-map", "0:v:0",
		"-vf", fmt.Sprintf("%s%s,format=rgb24,%s", tm.filter(), v.filters(w, h), toMP4), "-frames:v", strconv.Itoa(frames),
		"-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-movflags", "+faststart", out))
	return err
}
