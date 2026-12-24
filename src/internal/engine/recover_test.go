package engine

import (
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// TestMain lets the test program play sd-server: the engine starts it with sd-server's arguments.
func TestMain(m *testing.M) {
	if i := slices.Index(os.Args, "--listen-port"); i > 0 {
		http.HandleFunc("/sdcpp/v1/capabilities", func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "{}") })
		http.HandleFunc("/lose", func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintln(os.Stderr, "[E] vae graph execution failed on Vulkan0: vk::Device::waitForFences: ErrorDeviceLost")
		})
		http.HandleFunc("/oom", func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintln(os.Stderr, "[E] ggml: ggml_backend_cuda_alloc_buffer: allocating 180.00 MiB on device 0: cudaMalloc failed: out of memory")
		})
		fmt.Fprintln(os.Stderr, "ggml_vulkan: 0 = NVIDIA GeForce GT 1030 (NVIDIA) | uma: 0 | fp16: 0 | matrix cores: none")
		fmt.Fprintln(os.Stderr, http.ListenAndServe("127.0.0.1:"+os.Args[i+1], nil))
		os.Exit(1)
	}
	flag.Parse()
	os.Exit(m.Run())
}

// A failed job restarts sd-server only when its log says that the graphics device is lost, and only once for it.
func TestRecoverLost(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	e, err := Start(Config{Server: exe, LogFile: filepath.Join(t.TempDir(), "sd-server.log"), VAETiling: true})
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		e.Stop()
		<-e.done // the log must be closed before the folder is removed
	}()
	ready := func() {
		t.Helper()
		for i := 0; e.State().Status != "ready"; i++ {
			if i > 200 {
				t.Fatalf("not ready: %+v", e.State())
			}
			time.Sleep(50 * time.Millisecond)
		}
	}
	ready()
	if !e.State().TilingFixed() {
		t.Error("a small card on Vulkan must tile the VAE")
	}
	if again, err := e.RecoverLost(); again || err != nil {
		t.Fatalf("restarted without a lost device: %v %v", again, err)
	}
	first := e.cmd.Process.Pid
	r, err := http.Get(e.BaseURL() + "/lose")
	if err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if again, err := e.RecoverLost(); !again || err != nil {
		t.Fatalf("not restarted after a lost device: %v %v", again, err)
	}
	ready()
	if e.cmd.Process.Pid == first {
		t.Error("the same sd-server is running")
	}
	if again, _ := e.RecoverLost(); again {
		t.Error("restarted twice for one lost device")
	}
	if e.OutOfVRAM() {
		t.Error("a lost device taken for too little memory")
	}
	second := e.cmd.Process.Pid
	if r, err = http.Get(e.BaseURL() + "/oom"); err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if !e.OutOfVRAM() {
		t.Error("too little memory not seen")
	}
	if again, err := e.RecoverLost(); !again || err != nil {
		t.Fatalf("not restarted after the memory ran out: %v %v", again, err)
	}
	ready()
	if e.cmd.Process.Pid == second || e.OutOfVRAM() {
		t.Error("the memory error is still there after the restart")
	}
}

func TestTilingFixed(t *testing.T) {
	for _, c := range []struct {
		s    State
		want bool
	}{
		{State{Tiling: true, Device: Device{Backend: "Vulkan"}}, true},
		{State{Tiling: true, Device: Device{Backend: "CUDA"}}, false}, // works there and is twice as fast (home)
		{State{Device: Device{Backend: "Vulkan"}}, false},
		{State{Tiling: true, Device: Device{Backend: "CPU"}}, false},
	} {
		if got := c.s.TilingFixed(); got != c.want {
			t.Errorf("%+v: %v", c.s, got)
		}
	}
}

func TestOutOfVRAM(t *testing.T) {
	log := filepath.Join(t.TempDir(), "sd-server.log")
	old := "[E] ggml: ggml_backend_cuda_alloc_buffer: allocating 180.00 MiB on device 0: cudaMalloc failed: out of memory\n"
	os.WriteFile(log, []byte(old), 0o644)
	if !outOfVRAM(log, 0, 4<<10) {
		t.Error("CUDA out of memory not seen")
	}
	if outOfVRAM(log, int64(len(old)), 4<<10) {
		t.Error("a line of the previous sd-server counted")
	}
}
