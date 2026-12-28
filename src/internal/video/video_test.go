package video

import (
	"archive/tar"
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/ulikunitz/xz"

	"frugalsdcpp/internal/sdcpp"
)

func TestParse(t *testing.T) {
	v, err := parse([]byte(`{"streams":[{"codec_type":"video","width":600,"height":600,"disposition":{"attached_pic":1}},
		{"codec_type":"audio"},
		{"codec_type":"video","width":1440,"height":1080,"sample_aspect_ratio":"4:3","avg_frame_rate":"30000/1001","color_transfer":"arib-std-b67",
		 "side_data_list":[{"rotation":-90}]}],"format":{"duration":"12.5","tags":{"comment":"x"}}}`))
	if err != nil || v.Width != 1080 || v.Height != 1920 || v.FPSNum != 30000 || v.Duration != 12.5 || !v.Audio || !v.HDR || v.Matrix != "bt709" || v.Comment != "x" {
		t.Fatal(v, err)
	}
	if _, err := parse([]byte(`{"streams":[{"codec_type":"audio"}],"format":{"duration":"3"}}`)); err == nil {
		t.Error("sound only was taken for a video")
	}
}

func TestUnpack(t *testing.T) {
	dir := t.TempDir()
	archive := filepath.Join(dir, "a.tar.xz")
	var b bytes.Buffer
	x, _ := xz.NewWriter(&b)
	w := tar.NewWriter(x)
	for name, text := range map[string]string{"ff-9/bin/" + exe("ffmpeg"): "one", "ff-9/bin/" + exe("ffprobe"): "two", "ff-9/LICENSE.txt": "gpl",
		"ff-9/doc/LICENSE.txt": "no", "../../bin/evil": "no", "ff-9/man/" + exe("ffmpeg"): "no"} {
		_ = w.WriteHeader(&tar.Header{Name: name, Mode: 0o755, Size: int64(len(text)), Typeflag: tar.TypeReg})
		_, _ = w.Write([]byte(text))
	}
	w.Close()
	x.Close()
	if err := os.WriteFile(archive, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "out")
	_ = os.Mkdir(out, 0o755)
	if err := Unpack(archive, out); err != nil {
		t.Fatal(err)
	}
	list, _ := os.ReadDir(out)
	one, _ := os.ReadFile(filepath.Join(out, exe("ffmpeg")))
	if len(list) != 3 || string(one) != "one" {
		t.Error(list, string(one))
	}
}

// The way of a video through the program without the engine: the frames, the colours and the sound stay.
func TestRoundTrip(t *testing.T) {
	tools, ok := Find(os.Getenv("FRUGALSDCPP_FFMPEG"))
	if !ok {
		t.Skip("no FFmpeg on this PC")
	}
	dir, ctx := t.TempDir(), context.Background()
	src, mkv, out := filepath.Join(dir, "a.mp4"), filepath.Join(dir, "b.mkv"), filepath.Join(dir, "c.mp4")
	if _, err := run(exec.Command(tools.FFmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=0xC83232:s=640x360:r=25:d=2", "-f", "lavfi", "-i", "sine=d=2",
		"-vf", "format=gbrp,scale=out_color_matrix=bt709,format=yuv420p", "-colorspace", "bt709", "-c:v", "libx264", "-c:a", "aac", src)); err != nil {
		t.Fatal(err)
	}
	v, err := Probe(tools, src)
	if err != nil || v.Width != 640 || v.FPS != 25 || !v.Audio {
		t.Fatal(v, err)
	}
	var live bytes.Buffer // as a browser gets a file it cannot play: from the middle on, with the sound
	if err := Stream(ctx, tools, src, v, 1, &live); err != nil {
		t.Fatal(err)
	}
	part := filepath.Join(dir, "live.mp4")
	_ = os.WriteFile(part, live.Bytes(), 0o644)
	if p, err := Probe(tools, part); err != nil || !p.Plays || !p.Audio || math.Abs(p.Duration-1) > 0.1 {
		t.Error("the stream:", p, err)
	}
	tm, _ := v.Time(1, 0)
	r, err := Read(ctx, tools, src, v, tm, 0.4, 25, 320, 180)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	w, err := Write(tools, mkv, tm, 320, 180, 640, 360)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for ; ; n++ {
		f, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if f[0] < 196 || f[0] > 204 || f[1] < 46 || f[1] > 54 {
			t.Fatal("colour changed:", f[:3])
		}
		if err := w.Add(f); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil || n != 25 {
		t.Fatal(n, err)
	}
	if err := Finish(ctx, tools, mkv, src, v, tm, 0.4, n, true, "Size: 640x360", out); err != nil {
		t.Fatal(err)
	}
	got, err := Probe(tools, out)
	if err != nil || got.Width != 640 || got.Height != 360 || !got.Audio || got.Comment != "Size: 640x360" || got.Duration < 0.95 || got.Duration > 1.1 {
		t.Error(got, err)
	}
	f, err := Read(ctx, tools, out, got, tm, 0, 1, 64, 36)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if p, err := f.Next(); err != nil || p[0] < 194 || p[0] > 206 {
		t.Error("colour of the result:", p[:3], err)
	}
	if err := Before(ctx, tools, src, v, tm, 0.4, n, 640, 360, filepath.Join(dir, "d.mp4")); err != nil {
		t.Error(err)
	}
	// The 25 frames again: slower, with more frames between them, without sound; the times must fit.
	for _, c := range []struct {
		speed         float64
		fps           int
		sound         bool
		length, frame float64
	}{{0.5, 0, true, 2, 25}, {1, 60, true, 1, 60}, {2, 0, true, 1, 25}, {1, 50, false, 1, 50}} {
		tm, err := v.Time(c.speed, c.fps)
		if err != nil {
			t.Fatal(err)
		}
		pics := filepath.Join(dir, "p.mkv")
		if w, err = Write(tools, pics, tm, 320, 180, 640, 360); err != nil {
			t.Fatal(err)
		}
		if r, err = Read(ctx, tools, src, v, tm, 0, 25, 320, 180); err != nil {
			t.Fatal(err)
		}
		k := 0
		for f, err := r.Next(); err == nil; f, err = r.Next() {
			if err := w.Add(f); err != nil {
				t.Fatal(err)
			}
			k++
		}
		if err := errors.Join(w.Close(), Finish(ctx, tools, pics, src, v, tm, 0, k, c.sound, "", out)); err != nil || k != 25 {
			t.Fatal(c, k, err)
		}
		got, err := Probe(tools, out)
		if err != nil || got.Audio != c.sound || math.Abs(got.FPS-c.frame) > 0.1 || math.Abs(got.Duration-c.length) > 0.09 {
			t.Error(c, got, err)
		}
	}
	tm.Speed = 2
	for format := range SoundFormats {
		sound := filepath.Join(dir, "s."+format)
		if err := Sound(ctx, tools, src, tm, 0.5, 1, format, sound); err != nil {
			t.Error(format, err)
		}
		if b, err := run(exec.Command(tools.FFprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "csv=p=0", sound)); err != nil || !strings.HasPrefix(string(b), "audio") || !regexp.MustCompile(`0\.(49|5)`).Match(b) {
			t.Errorf("%s: %q %v", format, b, err)
		}
	}
	if err := Sound(ctx, tools, src, tm, 0, 1, "exe", filepath.Join(dir, "s.exe")); err == nil {
		t.Error("an unknown format")
	}
	if jpg, err := Frame(ctx, tools, src, v, 99, 320); err != nil || len(jpg) < 500 {
		t.Error("the last frame:", len(jpg), err)
	}
	list := filepath.Join(dir, "list.m3u8")
	_ = os.WriteFile(list, []byte("#EXTM3U\n#EXTINF:2,\n"+src+"\n"), 0o644)
	if _, err := Probe(tools, list); err == nil {
		t.Error("a playlist was read")
	}
}

func TestTime(t *testing.T) {
	v := Info{FPSNum: 24000, FPSDen: 1001}
	for _, c := range []struct {
		speed   float64
		fps     int
		play    float64
		out     float64
		between bool
		frames  int // of 2 s
	}{
		{1, 0, 23.976, 23.976, false, 48},
		{1, 24, 23.976, 23.976, false, 48}, // the same to the eye
		{1, 48, 23.976, 48, true, 48},
		{0.5, 0, 11.988, 23.976, true, 48},
		{2, 0, 23.976, 23.976, false, 24}, // half of the frames are not needed
		{2, 48, 47.952, 47.952, false, 48},
		{2, 60, 47.952, 60, true, 48},
	} {
		tm, err := v.Time(c.speed, c.fps)
		if err != nil || math.Abs(tm.Play.FPS()-c.play) > 0.01 || math.Abs(tm.Out.FPS()-c.out) > 0.01 || tm.Between() != c.between || tm.Frames(2) != c.frames {
			t.Error(c, tm, tm.Frames(2), err)
		}
	}
	if _, err := v.Time(3, 0); err == nil {
		t.Error("speed 3")
	}
	if _, err := v.Time(1, 500); err == nil {
		t.Error("500 fps")
	}
}

// Downloads the real build of this system into the folder in FRUGALSDCPP_FETCH (etc: after a new version is pinned).
func TestFetch(t *testing.T) {
	dir := os.Getenv("FRUGALSDCPP_FETCH")
	if dir == "" {
		t.Skip("FRUGALSDCPP_FETCH is not set")
	}
	var d sdcpp.Downloader
	p := Offer()
	d.Begin(p.Asset.Size)
	if err := Fetch(context.Background(), &d, *p, dir); err != nil {
		t.Fatal(err)
	}
	if !works(Tools{filepath.Join(dir, exe("ffmpeg")), filepath.Join(dir, exe("ffprobe"))}) {
		t.Error("FFmpeg does not work or has no libx264")
	}
}

func TestPlays(t *testing.T) {
	for _, x := range []struct {
		container, picture, sound string
		want                      bool
	}{
		{"mov,mp4,m4a,3gp,3g2,mj2", "h264 yuv420p", "aac", true},
		{"mov,mp4,m4a,3gp,3g2,mj2", "h264 yuv420p", "", true},
		{"mov,mp4,m4a,3gp,3g2,mj2", "h264 yuv420p", "ac3", false}, // it would play without a sound
		{"mov,mp4,m4a,3gp,3g2,mj2", "hevc yuv420p10le", "aac", false},
		{"matroska,webm", "vp9 yuv420p", "opus", true},
		{"matroska,webm", "h264 yuv420p", "aac", false},
		{"avi", "mpeg4 yuv420p", "mp3", false},
	} {
		if got := plays(x.container, x.picture, x.sound); got != x.want {
			t.Errorf("%+v: %v", x, got)
		}
	}
}
