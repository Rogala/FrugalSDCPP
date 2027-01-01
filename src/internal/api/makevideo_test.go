package api

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/output"
	"frugalsdcpp/internal/sdclient"
	"frugalsdcpp/internal/video"
)

// serveVideo is the part of the test's sd-server that makes videos: the file named in FAKE_AVI, after two looks at the job.
func serveVideo() {
	asked, looks := "", 0
	http.HandleFunc("/sdcpp/v1/vid_gen", func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		asked = string(b)
		fmt.Fprint(w, `{"id":"v1"}`)
	})
	http.HandleFunc("/asked", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, asked) })
	http.HandleFunc("/sdcpp/v1/jobs/v1", func(w http.ResponseWriter, r *http.Request) {
		if looks++; looks < 3 {
			fmt.Fprint(w, `{"id":"v1","status":"generating","progress":{"stage":"sampling","unit":"steps","completed":1,"total":8}}`)
			return
		}
		b, _ := os.ReadFile(os.Getenv("FAKE_AVI"))
		fmt.Fprintf(w, `{"id":"v1","status":"completed","started":1000,"completed":3000,"result":{"output_format":"avi","b64_json":%q}}`, base64.StdEncoding.EncodeToString(b))
	})
}

// A video is saved by the program itself, with its sound and its settings; no page has to wait for it.
func TestGenerateVideo(t *testing.T) {
	tools, ok := video.Find(os.Getenv("FRUGALSDCPP_FFMPEG"))
	if !ok {
		t.Skip("no FFmpeg on this PC")
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	avi := filepath.Join(dir, "a.avi")
	if out, err := exec.Command(tools.FFmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=0xC83232:s=256x160:r=24:d=1", "-f", "lavfi", "-i", "sine=d=1",
		"-pix_fmt", "yuvj420p", "-c:v", "mjpeg", "-c:a", "pcm_s16le", avi).CombinedOutput(); err != nil {
		t.Fatal(err, string(out))
	}
	t.Setenv("FAKE_AVI", avi)
	e, err := engine.Start(engine.Config{Server: exe, LogFile: filepath.Join(dir, "sd-server.log")})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { e.Stop(); time.Sleep(300 * time.Millisecond) }()
	for i := 0; e.State().Status != "ready" && i < 200; i++ {
		time.Sleep(50 * time.Millisecond)
	}
	s := &Server{Engine: e, Client: sdclient.New(e.BaseURL()), HomeDir: dir, Saver: &output.Saver{Dir: filepath.Join(dir, "out")}}
	s.video.tools, s.video.found = tools, true
	post := func(body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		s.ServeHTTP(w, httptest.NewRequest("POST", "/api/generate/video", strings.NewReader(body)))
		return w
	}
	if w := post(`{"width":256,"height":160,"steps":8,"frames":0,"fps":24}`); w.Code != http.StatusBadRequest {
		t.Error("no frames:", w.Code, w.Body)
	}
	job := `{"mode":"video","prompt":"a cat","width":256,"height":160,"steps":8,"cfg":1,"frames":25,"fps":24,"seed":7,"init_image":"data:image/png;base64,AAAA","vae_tiling":true,"parameters":"a cat\nSteps: 8, Size: 256x160"}`
	if w := post(job); w.Code != http.StatusOK {
		t.Fatal(w.Code, w.Body)
	}
	if w := post(job); w.Code != http.StatusConflict {
		t.Error("a second one at the same time:", w.Code, w.Body)
	}
	var v JobView
	for i := 0; i < 200 && v.Status != "completed" && v.Status != "failed"; i++ {
		time.Sleep(100 * time.Millisecond)
		w := httptest.NewRecorder()
		s.ServeHTTP(w, httptest.NewRequest("GET", "/api/jobs/v1", nil))
		_ = json.Unmarshal(w.Body.Bytes(), &v)
	}
	if v.Status != "completed" || v.Seconds != 2 || !strings.HasSuffix(v.Picture, "-video-7.mp4") || s.madeRunning() {
		t.Fatalf("%+v", v)
	}
	info, err := video.Probe(tools, v.Path)
	if err != nil || info.Width != 256 || info.FPS != 24 || !info.Audio || !info.Plays || !strings.Contains(info.Comment, "Size: 256x160") {
		t.Errorf("%+v %v", info, err)
	}
	r, err := http.Get(e.BaseURL() + "/asked")
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	for _, want := range []string{`"video_frames":25`, `"fps":24`, `"strength":1`, `"init_image":"AAAA"`, `"temporal_tiling":true`, `"output_format":"avi"`} {
		if !strings.Contains(string(b), want) {
			t.Error("no", want, "in", string(b))
		}
	}
	if strings.Contains(string(b), "hires") {
		t.Error("a second pass nobody asked for:", string(b))
	}
	if w := post(`{"width":1280,"height":704,"steps":8,"frames":25,"fps":24,"hires_sigmas":[0.9,0.4,0],"hires_scale":2}`); w.Code != http.StatusBadRequest {
		t.Error("a second pass without an upscaler:", w.Code, w.Body)
	}
	if left, _ := filepath.Glob(filepath.Join(s.videoTemp(), "*")); len(left) > 0 {
		t.Error("left behind:", left)
	}
}

// A small decoder is split in space only: in time its colours jump at every part.
func TestVideoTiling(t *testing.T) {
	for _, x := range []struct{ on, tae, temporal bool }{{true, false, true}, {true, true, false}, {false, false, false}, {false, true, false}} {
		if v := videoTiling(x.on, engine.Files{TAEDecode: x.tae}, nil); v.Enabled != x.on || v.Temporal != x.temporal {
			t.Errorf("%+v: %+v", x, v)
		}
	}
}

// The first pass is smaller by the scale of the upscaler; sizes the engine would round are refused.
func TestHires(t *testing.T) {
	for _, x := range []struct {
		w, h  int
		scale float64
		w1    int
		h1    int
	}{{1280, 704, 2, 640, 352}, {1344, 768, 1.5, 896, 512}, {1280, 704, 1.5, 0, 0}, {1312, 704, 2, 0, 0}, {1280, 704, 3, 0, 0}, {1280, 704, 0, 0, 0}} {
		g := VideoGenRequest{HiresSigmas: []float64{0.9, 0.4, 0}, HiresScale: x.scale}
		g.Width, g.Height = x.w, x.h
		h, err := g.hires("ltx-2/x2-1.1.safetensors")
		if x.w1 == 0 {
			if err == nil {
				t.Errorf("%+v was taken", x)
			}
			continue
		}
		if err != nil || h.Upscaler != "x2-1.1" || h.Scale != x.scale || h.Steps != 2 || g.Width != x.w1 || g.Height != x.h1 {
			t.Errorf("%+v: %+v %v, %dx%d", x, h, err, g.Width, g.Height)
		}
	}
}
