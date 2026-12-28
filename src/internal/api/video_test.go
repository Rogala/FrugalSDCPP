package api

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/jpeg"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"frugalsdcpp/internal/sdclient"
	"frugalsdcpp/internal/upscale"
	"frugalsdcpp/internal/video"
)

func TestVideoSize(t *testing.T) {
	for _, x := range [][5]float64{ // width, height, scale, and the result; 0: refused
		{1920, 804, 1, 1920, 804}, {960, 402, 2, 1920, 804}, {853, 480, 1, 852, 480}, {3840, 2160, 1, 1920, 1080}, {1080, 1920, 1, 1080, 1920}, {1280, 720, 2, 0, 0}, {1280, 704, 1.5, 1920, 1056}} {
		w, h, err := videoSize(video.Info{Width: int(x[0]), Height: int(x[1])}, x[2])
		if w != int(x[3]) || h != int(x[4]) || (err != nil) != (x[3] == 0) {
			t.Error(x, w, h, err)
		}
	}
}

func TestBigFrames(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 16, 8))
	for i := range 16 * 8 {
		img.Set(i%16, i/16, color.RGBA{200, 50, 60, 255})
	}
	var b bytes.Buffer
	_ = jpeg.Encode(&b, img, &jpeg.Options{Quality: 98})
	m := sdclient.Media{Name: "o1", B64: base64.StdEncoding.EncodeToString(b.Bytes())}
	first := m
	first.Name = "o0"
	got, err := bigFrames(&sdclient.Result{Media: []sdclient.Media{m, first}}, 2, 16, 8)
	if err != nil || len(got[1]) != 16*8*3 || got[1][0] < 196 || got[1][0] > 204 {
		t.Fatal(err, got)
	}
	if _, err := bigFrames(&sdclient.Result{Media: []sdclient.Media{m}}, 2, 16, 8); err == nil {
		t.Error("a missing frame was not noticed")
	}
	if _, err := bigFrames(&sdclient.Result{Media: []sdclient.Media{m, first}}, 2, 32, 8); err == nil {
		t.Error("a wrong size was not noticed")
	}
}

func TestVideoScript(t *testing.T) {
	s := upscale.Job{Model: `C:\a "b".safetensors`, VAE: "v"}.VideoScript(3)
	for _, want := range []string{"fn main(f0, f1, f2)", `load_dit("C:\\a \"b\".safetensors")`, "vector([0, 2]", "o2 = image::encode(pixels[:, :, :, 2]"} {
		if !strings.Contains(s, want) {
			t.Error("no", want, "in", s)
		}
	}
	if one := (upscale.Job{}).VideoScript(1); !strings.Contains(one, "vector([0]") || strings.Contains(one, "@") {
		t.Error(one)
	}
}

func TestVideoAPI(t *testing.T) {
	s := &Server{HomeDir: t.TempDir()}
	ask := func(method, path string) int {
		w := httptest.NewRecorder()
		s.ServeHTTP(w, httptest.NewRequest(method, path, nil))
		return w.Code
	}
	if c := ask("GET", "/api/video"); c != 200 {
		t.Error("status:", c)
	}
	if c := ask("GET", "/api/video/other/frame"); c < 400 {
		t.Error("a video that is not open:", c)
	}
	old, fresh := filepath.Join(s.videoTemp(), "v1"), filepath.Join(s.videoTemp(), "v2")
	_, _ = os.MkdirAll(old, 0o755), os.MkdirAll(fresh, 0o755)
	long := time.Now().Add(-72 * time.Hour)
	_ = os.Chtimes(old, long, long)
	s.ClearVideos()
	if _, err := os.Stat(old); err == nil {
		t.Error("an old video was left")
	}
	if _, err := os.Stat(fresh); err != nil {
		t.Error("a fresh video was deleted")
	}
	s.video.clip = &videoClip{ID: "v2", Job: &VideoJob{Status: "running"}}
	if c := ask("POST", "/api/engine/build"); c < 400 {
		t.Error(c)
	}
	if !s.generating() {
		t.Error("a running video does not count as work")
	}
}

func TestBlend(t *testing.T) {
	next := [][]byte{{200}, {200}, {200}, {200}}
	blend([][]byte{{100}, {100}, {100}}, next)
	if next[0][0] != 125 || next[1][0] != 150 || next[2][0] != 175 || next[3][0] != 200 {
		t.Error(next)
	}
	blend(nil, next)
	blend([][]byte{{1}, {2}, {3}}, next[:1]) // the last part may be shorter
}
