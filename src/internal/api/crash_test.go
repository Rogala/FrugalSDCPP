package api

import (
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/sdclient"
)

// TestMain lets the test program play sd-server, as in the engine package; "/die" ends it the way ggml's CUDA code does.
func TestMain(m *testing.M) {
	if i := slices.Index(os.Args, "--listen-port"); i > 0 {
		http.HandleFunc("/sdcpp/v1/capabilities", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "{}") })
		http.HandleFunc("/refuse", func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintln(os.Stderr, "z_image.hpp:867: GGML_ASSERT(txt->ne[1] + img->ne[1] == pe->ne[3]) failed")
			os.Exit(134)
		})
		http.HandleFunc("/die", func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintln(os.Stderr, "[E] ggml: CUDA error: out of memory")
			fmt.Fprint(os.Stderr, strings.Repeat("/sdcpp/cuda12/sd-server(+0xc741fb) [0x5618a9b651fb]\n", 200))
			os.Exit(134)
		})
		serveVideo()
		fmt.Fprintln(os.Stderr, "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 1984 MiB):")
		fmt.Fprintln(os.Stderr, "  Device 0: NVIDIA GeForce GT 1030, compute capability 6.1, VMM: yes, VRAM: 1984 MiB")
		fmt.Fprintln(os.Stderr, http.ListenAndServe("127.0.0.1:"+os.Args[i+1], nil))
		os.Exit(1)
	}
	flag.Parse()
	os.Exit(m.Run())
}

// A job during which sd-server ends for lack of card memory is a failed job with that reason, not "connection refused",
// and such ends do not use up the engine's restarts.
func TestJobAfterCrash(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	e, err := engine.Start(engine.Config{Server: exe, LogFile: filepath.Join(t.TempDir(), "sd-server.log")})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		e.Stop()
		time.Sleep(300 * time.Millisecond) // the log must be closed before the folder is removed
	}()
	s := &Server{Engine: e, Client: sdclient.New(e.BaseURL())}
	for round := 1; round <= 10; round++ { // the last five: a model that ends the engine on a reference picture
		path, refused := "/die", round > 5
		if refused {
			path = "/refuse"
		}
		for i := 0; e.State().Status != "ready"; i++ {
			if i > 200 {
				t.Fatalf("round %d, not ready: %+v", round, e.State())
			}
			time.Sleep(50 * time.Millisecond)
		}
		s.lastJob = fmt.Sprint("job", round)
		s.crashes, _ = e.Crashes()
		s.refs = refused
		if r, err := http.Get(e.BaseURL() + path); err == nil {
			r.Body.Close()
		}
		w := httptest.NewRecorder()
		s.job(w, s.lastJob)
		var v JobView
		if json.Unmarshal(w.Body.Bytes(), &v); v.Status != "failed" || v.OutOfVRAM == refused || v.Refused != refused || !v.Restarted || !v.Crashed {
			t.Fatalf("round %d: %d %s", round, w.Code, w.Body)
		}
	}
	w := httptest.NewRecorder()
	if s.job(w, "another"); w.Code != http.StatusBadGateway {
		t.Errorf("an unknown job: %d %s", w.Code, w.Body)
	}
}

// A job stopped at once is a cancelled job, not a crash, and the engine is there again; the next job with the same name
// (a new sd-server counts from the start) is asked about as usual.
func TestStopAtOnce(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	e, err := engine.Start(engine.Config{Server: exe, LogFile: filepath.Join(t.TempDir(), "sd-server.log")})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		e.Stop()
		time.Sleep(300 * time.Millisecond)
	}()
	s := &Server{Engine: e, Client: sdclient.New(e.BaseURL())}
	ready := func() {
		for i := 0; e.State().Status != "ready"; i++ {
			if i > 200 {
				t.Fatalf("not ready: %+v", e.State())
			}
			time.Sleep(50 * time.Millisecond)
		}
	}
	ready()
	s.lastJob = "job1"
	w := httptest.NewRecorder()
	if s.cancel(w, "old", true); w.Code != http.StatusNotFound {
		t.Errorf("another job: %d %s", w.Code, w.Body)
	}
	w = httptest.NewRecorder()
	if s.cancel(w, "job1", true); w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"restarted":true`) {
		t.Fatalf("%d %s", w.Code, w.Body)
	}
	w = httptest.NewRecorder()
	s.job(w, "job1")
	var v JobView
	if json.Unmarshal(w.Body.Bytes(), &v); v.Status != "cancelled" || !v.Restarted {
		t.Errorf("%d %s", w.Code, w.Body)
	}
	ready()
	if n, _ := e.Crashes(); n != 0 {
		t.Errorf("%d crashes", n)
	}
	s.halted = ""
	w = httptest.NewRecorder()
	if s.job(w, "job1"); w.Code != http.StatusBadGateway {
		t.Errorf("the next job: %d %s", w.Code, w.Body)
	}
}
