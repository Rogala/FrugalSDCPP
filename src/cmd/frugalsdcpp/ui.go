package main

import (
	"errors"
	"flag"
	"fmt"
	"io/fs"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"syscall"
	"time"

	"frugalsdcpp/internal/api"
	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/hardware"
	"frugalsdcpp/internal/output"
	"frugalsdcpp/internal/quant"
	"frugalsdcpp/internal/sdclient"
	"frugalsdcpp/internal/sdcpp"
	"frugalsdcpp/internal/update"
	"frugalsdcpp/internal/version"
	"frugalsdcpp/web"
)

// DefaultUIPort differs from Fooocus (7865), ComfyUI (8188) and Gradio/A1111 (7860),
// so the tools can run side by side.
const DefaultUIPort = 7650

func runUI(args []string) {
	fls := flag.NewFlagSet("ui", flag.ExitOnError)
	addr := fls.String("addr", "127.0.0.1:"+strconv.Itoa(DefaultUIPort), "listen address; use 0.0.0.0:PORT to allow other machines")
	dir := fls.String("dir", "", "serve the UI from this folder instead of the embedded copy (for UI development)")
	config := fls.String("config", "", "settings file (default: config.json in the current folder, else next to FrugalSDCPP);\n"+
		"without its \"engine\" part the UI only simulates")
	open := fls.Bool("open", true, "open the UI in the default browser")
	fls.Usage = func() { usage(); fls.PrintDefaults() }
	_ = fls.Parse(args)
	exe, err := os.Executable() // asked now: after an update Linux would name the file that was replaced
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	if err := update.Recover(filepath.Dir(exe)); err != nil {
		fmt.Fprintln(os.Stderr, "an update was cut short and the old version is not whole:", err)
	}
	if *config == "" {
		*config = defaultConfig()
		// The archives have no config.json, so that unpacking a new version over the old one keeps the person's settings.
		if err := engine.WriteDefaultConfig(*config); err != nil {
			fmt.Fprintln(os.Stderr, "no settings file:", err)
		}
	}

	var files fs.FS = web.Files
	if *dir != "" {
		files = os.DirFS(*dir)
	}

	again := os.Getenv(update.AddrEnv) // started by the update: the page that is open waits at this address
	var ln net.Listener
	for end := time.Now().Add(15 * time.Second); again != ""; time.Sleep(200 * time.Millisecond) {
		if ln, err = net.Listen("tcp", again); err == nil || time.Now().After(end) {
			break
		}
	}
	if ln == nil {
		ln, err = listenFree(*addr, 20)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	apiSrv := startEngine(*config)
	mux := http.NewServeMux()
	mux.Handle("/api/", apiSrv)
	mux.Handle("GET /preprocessors/{file}", isolated(http.HandlerFunc(apiSrv.Preprocessor)))
	mux.Handle("/", isolated(noCache(http.FileServer(http.FS(files)), *dir != "")))
	srv := &http.Server{
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}
	if apiSrv.HomeDir != "" {
		check := engine.ChecksUpdates(*config)
		apiSrv.Updater = update.New(exe, apiSrv.HomeDir, apiSrv.SdcppDir, check)
		listen := ln.Addr().String()
		apiSrv.Restart = func(fail string) {
			_ = srv.Close() // frees the port
			if err := update.StartAgain(exe, listen, fail); err != nil {
				fmt.Fprintln(os.Stderr, "error:", err)
				os.Exit(1) // the page cannot be reached any more: the window must not look alive
			}
		}
		go apiSrv.Updater.Watch()
	}
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	go func() {
		<-stop
		if e := apiSrv.CurrentEngine(); e != nil {
			e.Stop()
		}
		os.Exit(0)
	}()
	url := fmt.Sprintf("http://%s/", displayAddr(ln.Addr()))
	fmt.Printf("FrugalSDCPP %s UI: %s (close this window or press Ctrl+C to stop)\n", version.Version, url)
	fmt.Printf("Problems: %s\n", version.Issues)
	if *open && again == "" {
		openBrowser(url)
	}
	if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	select {} // closed by Restart, which ends this process or becomes the new one
}

// isolated lets the page use threads in WebAssembly (the nets that make depth and pose maps): browsers allow that only
// to a page that shuts itself off from other sites.
func isolated(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cross-Origin-Opener-Policy", "same-origin")
		w.Header().Set("Cross-Origin-Embedder-Policy", "require-corp")
		h.ServeHTTP(w, r)
	})
}

// defaultConfig returns config.json in the current folder if it is there, else the one next to the executable,
// so a double click on FrugalSDCPP.exe finds its settings.
func defaultConfig() string {
	if _, err := os.Stat("config.json"); err == nil {
		return "config.json"
	}
	if exe, err := os.Executable(); err == nil {
		return filepath.Join(filepath.Dir(exe), "config.json")
	}
	return "config.json"
}

// openBrowser shows url in the default browser; a failure only means the user opens it by hand.
func openBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "windows":
		cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		cmd = exec.Command("xdg-open", url)
	}
	if err := cmd.Start(); err == nil {
		go cmd.Wait()
	}
}

// listenFree listens on addr; if its port is taken it tries the next ports.
func listenFree(addr string, tries int) (net.Listener, error) {
	host, portStr, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, err
	}
	port, err := strconv.Atoi(portStr)
	if err != nil {
		return nil, fmt.Errorf("invalid port %q", portStr)
	}
	for i := 0; ; i++ {
		ln, err := net.Listen("tcp", net.JoinHostPort(host, strconv.Itoa(port+i)))
		if err == nil {
			if i > 0 {
				fmt.Printf("port %d is busy, using %d\n", port, port+i)
			}
			return ln, nil
		}
		if port == 0 || i+1 >= tries || !errors.Is(err, syscall.EADDRINUSE) && !isAddrInUse(err) {
			return nil, err
		}
	}
}

func isAddrInUse(err error) bool {
	var se *os.SyscallError
	if errors.As(err, &se) {
		// WSAEADDRINUSE on Windows.
		if errno, ok := se.Err.(syscall.Errno); ok && errno == 10048 {
			return true
		}
	}
	return false
}

func displayAddr(a net.Addr) string {
	host, port, _ := net.SplitHostPort(a.String())
	if host == "0.0.0.0" || host == "::" {
		host = "localhost"
	}
	return net.JoinHostPort(host, port)
}

func noCache(h http.Handler, on bool) http.Handler {
	if !on {
		return h
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		h.ServeHTTP(w, r)
	})
}

// home is the folder of config.json.
func home(config string) string {
	p, err := filepath.Abs(config)
	if err != nil {
		return ""
	}
	return filepath.Dir(p)
}

// startEngine reads the config and starts sd-server. Without a config (or with a broken one) the UI still runs
// and simulates generation; the reason is shown in the UI. With "sd_server": "auto" it picks the build for this
// PC's graphics card and, if that build is not there yet, waits until the user agrees to download it.
func startEngine(path string) *api.Server {
	cfg, err := engine.LoadConfig(path)
	var missing *engine.MissingFiles
	if errors.As(err, &missing) {
		err = nil
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "engine off:", err)
		return &api.Server{Reason: err.Error()}
	}
	if cfg == nil {
		fmt.Printf("engine off: no \"engine\" settings in %s; the UI simulates generation\n", path)
		return &api.Server{Reason: "no engine settings in " + path}
	}
	srv := &api.Server{Saver: &output.Saver{Dir: cfg.OutputDir}, ModelDirs: engine.ModelDirs(*cfg), ConfigPath: path,
		Choice: cfg.Build, HomeDir: home(path)}
	srv.ClearVideos()
	fmt.Printf("pictures are saved to %s\n", cfg.OutputDir)
	quant.CacheFile = filepath.Join(filepath.Dir(cfg.LogFile), "model-files.json")
	if cfg.Build != "" {
		hw := hardware.Detect()
		srv.Hardware = &hw
		for _, n := range sdcpp.Builds { // a newer build downloaded before FrugalSDCPP was closed
			if _, err := sdcpp.Settle(cfg.SdcppDir, n, 0); err != nil {
				fmt.Fprintln(os.Stderr, "the new engine is not in place yet, the old one stays:", err)
			}
		}
		b := sdcpp.Choose(hw, cfg.SdcppDir)
		if cfg.Build != "auto" {
			b = sdcpp.Builds[cfg.Build]
		}
		if b.Name != "cpu" {
			srv.GPU = hw.BestGPU()
			offload, tiling := sdcpp.Tuning(srv.GPU)
			cfg.Offload = cfg.Offload || offload
			cfg.VAETiling = cfg.VAETiling || tiling
			cfg.TextOnCPU = srv.GPU != nil && srv.GPU.Small()
		}
		cfg.Server = sdcpp.Server(cfg.SdcppDir, b)
		if b.Name != "cpu" {
			cfg.RAMGB = hw.RAMGB
		}
		cfg.Attentions = sdcpp.Attentions(cfg.SdcppDir, b, hw)
		srv.Build, srv.SdcppDir = &b, cfg.SdcppDir
		fmt.Printf("engine build: %s (%s)\n", b.Name, cfg.Server)
		if !sdcpp.Installed(cfg.SdcppDir, b) {
			srv.Pending = cfg
			srv.Reason = "the engine for this PC is not downloaded yet"
			if missing != nil {
				srv.Reason = missing.Error()
			}
			fmt.Println("engine off:", srv.Reason)
			return srv
		}
	}
	if missing != nil {
		fmt.Fprintln(os.Stderr, "engine off:", missing)
		srv.Reason = missing.Error()
		srv.Pending = cfg // the UI starts it with the files it finds and picks
		return srv
	}
	e, err := engine.Start(*cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, "engine off:", err)
		srv.Reason = err.Error()
		srv.Pending = cfg // Settings → Backend can still start another build
		return srv
	}
	fmt.Printf("engine: sd-server starting at %s (log %s)\n", e.BaseURL(), cfg.LogFile)
	srv.Engine, srv.Client = e, sdclient.New(e.BaseURL())
	return srv
}
