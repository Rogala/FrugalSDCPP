// Package engine starts stable-diffusion.cpp's sd-server as a child process, waits until it answers,
// restarts it if it exits, and stops it together with FrugalSDCPP.
package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Config is the "engine" part of config.json. Relative paths are resolved against the config file's folder.
type Config struct {
	Server         string   `json:"sd_server"`       // sd-server executable, or "auto" / a build name (cpu, cuda12, vulkan)
	DiffusionModel string   `json:"diffusion_model"` // --diffusion-model
	LLM            string   `json:"llm"`             // --llm (text encoder)
	T5XXL          string   `json:"t5xxl"`           // --t5xxl instead of --llm (FLUX.1)
	ClipL          string   `json:"clip_l"`          // --clip_l, FLUX.1's second text encoder
	VAE            string   `json:"vae"`             // --vae
	TAE            string   `json:"tae"`             // --tae, used for the live preview only
	LoraDir        string   `json:"lora_dir"`        // --lora-model-dir
	ControlNet     string   `json:"control_net"`     // --control-net; sd-server loads it only for jobs with a control image
	TAEDecode      bool     `json:"tae_decode"`      // decode the final picture with the TAE too (faster, lower quality)
	PreviewVAE     bool     `json:"preview_vae"`     // live preview decoded by the full VAE (a model with no TAE and a cheap VAE)
	Threads        int      `json:"threads"`         // -t; 0 lets sd.cpp choose
	VAETiling      bool     `json:"vae_tiling"`      // only for GPUs with 2 GB or less: on a CPU it doubles the decode time
	ExtraArgs      []string `json:"extra_args"`      // more sd-server flags, e.g. ["--offload-to-cpu"]
	LogFile        string   `json:"log_file"`        // sd-server output; default logs/sd-server.log next to config.json
	OutputDir      string   `json:"output_dir"`      // finished pictures; default outputs/ next to config.json
	SdcppDir       string   `json:"sdcpp_dir"`       // where downloaded builds go; default sdcpp/ next to config.json

	Build   string `json:"-"` // "auto" or a build name when sd_server is not a path; the caller sets Server
	Offload bool   `json:"-"` // --offload-to-cpu, set for cards with little memory
}

// IsBuildName tells whether sd_server names a build instead of a file.
func IsBuildName(s string) bool {
	switch s {
	case "auto", "cpu", "cuda12", "vulkan":
		return true
	}
	return false
}

// MissingFiles is LoadConfig's error when the settings are fine but model files are not in place yet;
// the config it returns with it is usable once they are.
type MissingFiles struct{ Files []string }

func (m *MissingFiles) Error() string {
	return fmt.Sprintf("files not found: %s. Put the model files into the models folder (see models/README.md), "+
		"or pick the files in the Model panel", strings.Join(m.Files, ", "))
}

// LoadConfig reads config.json. A missing file is not an error: it returns nil and the UI stays a mockup.
func LoadConfig(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var file struct {
		Engine *Config `json:"engine"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	c := file.Engine
	if c == nil {
		return nil, nil
	}
	// Absolute, because sd-server runs in its own folder.
	dir, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return nil, err
	}
	if IsBuildName(c.Server) {
		c.Build, c.Server = c.Server, ""
	}
	abs := func(p *string) {
		if *p != "" && !filepath.IsAbs(*p) {
			*p = filepath.Join(dir, *p)
		}
	}
	for _, p := range []*string{&c.Server, &c.DiffusionModel, &c.LLM, &c.T5XXL, &c.ClipL, &c.VAE, &c.TAE, &c.LoraDir, &c.ControlNet, &c.LogFile, &c.OutputDir, &c.SdcppDir} {
		abs(p)
	}
	if c.LogFile == "" {
		c.LogFile = filepath.Join(dir, "logs", "sd-server.log")
	}
	if c.OutputDir == "" {
		c.OutputDir = filepath.Join(dir, "outputs")
	}
	if c.SdcppDir == "" {
		c.SdcppDir = filepath.Join(dir, "sdcpp")
	}
	// The folders people put files into, so they see where each kind goes; the log folder for sd-server.
	for _, d := range []string{filepath.Dir(c.LogFile), filepath.Dir(c.DiffusionModel), filepath.Dir(c.LLM), filepath.Dir(c.VAE),
		c.LoraDir, filepath.Dir(c.ControlNet)} {
		if d != "" && d != "." {
			if err := os.MkdirAll(d, 0o755); err != nil {
				return nil, err
			}
		}
	}
	// In a fixed order, so the message names the first missing file, not a random one.
	var missing []string
	for _, f := range []struct{ name, path string }{{"sd_server", c.Server}, {"diffusion_model", c.DiffusionModel}, {"llm", c.LLM}, {"vae", c.VAE}} {
		if f.name == "sd_server" && c.Build != "" {
			continue // the caller picks and, if needed, downloads it
		}
		if f.path == "" {
			return nil, fmt.Errorf("%s: engine.%s is not set", path, f.name)
		}
		if _, err := os.Stat(f.path); err != nil {
			rel, rerr := filepath.Rel(dir, f.path)
			if rerr != nil {
				rel = f.path
			}
			missing = append(missing, filepath.ToSlash(rel))
		}
	}
	if len(missing) > 0 {
		return c, &MissingFiles{missing}
	}
	return c, nil
}

// State is what the UI shows about the engine.
type State struct {
	Status   string `json:"status"` // off, starting, ready, restarting, failed
	Error    string `json:"error,omitempty"`
	Restarts int    `json:"restarts"`
	Preview  string `json:"preview"` // preview mode the jobs ask for: "tae", "vae" or "proj"
	Tiling   bool   `json:"vae_tiling"`
	Control  bool   `json:"controlnet"` // a ControlNet file is configured
	Files    Files  `json:"files"`      // the files sd-server runs with now
	Device   Device `json:"device"`     // what sd-server computes on; known once it is ready
}

// Files are the model files by name inside their folders (the folders of the paths in config.json).
type Files struct {
	Diffusion  string `json:"diffusion_model"`
	LLM        string `json:"llm"`
	T5XXL      string `json:"t5xxl,omitempty"`  // FLUX.1: T5-XXL in place of llm
	ClipL      string `json:"clip_l,omitempty"` // FLUX.1: CLIP-L next to T5-XXL
	VAE        string `json:"vae"`              // the TAE file here means: decode the final picture with TAE
	ControlNet string `json:"control_net"`      // "" = none
	// TAE for the live preview: a file in the VAE folder, "none" for a model whose latents it cannot read
	// (taef1 is for FLUX.1 latents; FLUX.2 has others), "vae" for a preview decoded by the full VAE (Mage-Flow:
	// no TAE exists, its VAE decodes 512x512 in 1.6 s on a CPU), "" = the one in config.json.
	TAE string `json:"tae"`
}

// Engine owns one sd-server process.
type Engine struct {
	cfg  Config
	base string // http://127.0.0.1:PORT

	port     int
	dirs     folders
	baseTAE  string     // config.json's TAE, used when a Switch does not name one
	switchMu sync.Mutex // one Switch at a time

	mu       sync.Mutex
	state    State
	cmd      *exec.Cmd
	logAt    int64         // where this sd-server's output starts in the log file
	done     chan struct{} // closed when cmd has exited
	stopping bool
}

// folders holds where each kind of model file is looked up.
type folders struct{ diffusion, llm, vae, controlnet, loras string }

func foldersOf(cfg Config) folders {
	f := folders{diffusion: filepath.Dir(cfg.DiffusionModel), llm: filepath.Dir(cfg.LLM), vae: filepath.Dir(cfg.VAE),
		controlnet: filepath.Join(filepath.Dir(filepath.Dir(cfg.DiffusionModel)), "controlnet"), loras: cfg.LoraDir}
	if cfg.ControlNet != "" {
		f.controlnet = filepath.Dir(cfg.ControlNet)
	}
	return f
}

// ModelDirs maps each folder kind (diffusion_models, text_encoders, vae, controlnet, loras) to its folder.
func ModelDirs(cfg Config) map[string]string { return foldersOf(cfg).byKind() }

func (f folders) byKind() map[string]string {
	return map[string]string{"diffusion_models": f.diffusion, "text_encoders": f.llm, "vae": f.vae,
		"controlnet": f.controlnet, "loras": f.loras}
}

const maxRestarts = 3

// Start launches sd-server in the background and returns at once; State tells when it is ready.
func Start(cfg Config) (*Engine, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	e := &Engine{cfg: cfg, base: "http://127.0.0.1:" + strconv.Itoa(port), port: port, dirs: foldersOf(cfg), baseTAE: cfg.TAE}
	e.state = State{Status: "starting", Tiling: cfg.VAETiling}
	e.setFiles()
	if err := e.launch(port); err != nil {
		return nil, err
	}
	return e, nil
}

// BaseURL is the sd-server address.
func (e *Engine) BaseURL() string { return e.base }

// State returns a copy of the current state.
func (e *Engine) State() State {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.state
}

// setFiles mirrors cfg into the state; call with e.mu held (or before the engine is shared).
func (e *Engine) setFiles() {
	c := e.cfg
	f := Files{Diffusion: filepath.Base(c.DiffusionModel), LLM: filepath.Base(c.LLM), VAE: filepath.Base(c.VAE)}
	if c.TAEDecode {
		f.VAE = filepath.Base(c.TAE)
	}
	if c.T5XXL != "" {
		f.LLM, f.T5XXL = "", filepath.Base(c.T5XXL)
	}
	if c.ClipL != "" {
		f.ClipL = filepath.Base(c.ClipL)
	}
	if c.ControlNet != "" {
		f.ControlNet = filepath.Base(c.ControlNet)
	}
	f.TAE, e.state.Preview = "none", "proj"
	if c.PreviewVAE {
		f.TAE, e.state.Preview = "vae", "vae"
	}
	if c.TAE != "" {
		f.TAE, e.state.Preview = filepath.Base(c.TAE), "tae"
	}
	e.state.Files, e.state.Control = f, c.ControlNet != ""
}

// Models lists the .safetensors files in each model folder, by folder kind.
func (e *Engine) Models() map[string][]string { return ListModels(e.dirs.byKind()) }

// ListModels lists the .safetensors files of each folder kind; it works before the engine runs.
func ListModels(dirs map[string]string) map[string][]string {
	out := map[string][]string{}
	for kind, dir := range dirs {
		out[kind] = []string{}
		if dir == "" {
			continue
		}
		list, _ := os.ReadDir(dir)
		for _, f := range list {
			if !f.IsDir() && strings.EqualFold(filepath.Ext(f.Name()), ".safetensors") {
				out[kind] = append(out[kind], f.Name())
			}
		}
	}
	return out
}

// WithFiles returns c with the model files f (names inside c's model folders) in place of its own. baseTAE is the
// preview TAE to use when f names none. The engine uses it to switch files and to start with the files the UI
// picked when config.json names files that are not there (home, 2026-12-19: only int4 in the folder).
func (c Config) WithFiles(f Files, baseTAE string) (Config, error) {
	dirs := foldersOf(c)
	pick := func(dir, name, what string) (string, error) {
		if name == "" || name != filepath.Base(name) || name == "." || name == ".." {
			return "", fmt.Errorf("bad %s file name %q", what, name)
		}
		p := filepath.Join(dir, name)
		if _, err := os.Stat(p); err != nil {
			return "", fmt.Errorf("%s file %s is not in %s", what, name, dir)
		}
		return p, nil
	}
	var err error
	if c.DiffusionModel, err = pick(dirs.diffusion, f.Diffusion, "model"); err != nil {
		return c, err
	}
	// FLUX.1 (Kontext) takes T5-XXL and CLIP-L instead of one LLM encoder.
	c.LLM, c.T5XXL, c.ClipL = "", "", ""
	if f.T5XXL != "" {
		if c.T5XXL, err = pick(dirs.llm, f.T5XXL, "T5-XXL"); err != nil {
			return c, err
		}
		if f.ClipL != "" {
			if c.ClipL, err = pick(dirs.llm, f.ClipL, "CLIP-L"); err != nil {
				return c, err
			}
		}
	} else if c.LLM, err = pick(dirs.llm, f.LLM, "text encoder"); err != nil {
		return c, err
	}
	c.PreviewVAE = false
	switch f.TAE {
	case "":
		c.TAE = baseTAE
	case "none":
		c.TAE = ""
	case "vae":
		c.TAE, c.PreviewVAE = "", true
	default:
		if c.TAE, err = pick(dirs.vae, f.TAE, "TAE"); err != nil {
			return c, err
		}
	}
	// The TAE as "VAE": keep the full VAE (sd-server needs it) and decode the final picture with TAE.
	c.TAEDecode = c.TAE != "" && f.VAE == filepath.Base(c.TAE)
	if !c.TAEDecode {
		if c.VAE, err = pick(dirs.vae, f.VAE, "VAE"); err != nil {
			return c, err
		}
	}
	c.ControlNet = ""
	if f.ControlNet != "" {
		if c.ControlNet, err = pick(dirs.controlnet, f.ControlNet, "ControlNet"); err != nil {
			return c, err
		}
	}
	return c, nil
}

// Switch restarts sd-server with other model files; it returns false when they are the ones in use.
// sd-server loads the weights only for the first job, so a restart itself takes a few seconds.
func (e *Engine) Switch(f Files) (bool, error) {
	e.switchMu.Lock()
	defer e.switchMu.Unlock()
	e.mu.Lock()
	c := e.cfg
	e.mu.Unlock()
	c, err := c.WithFiles(f, e.baseTAE)
	if err != nil {
		return false, err
	}
	e.mu.Lock()
	if e.stopping {
		e.mu.Unlock()
		return false, errors.New("the engine is stopping")
	}
	old := e.cfg
	if c.DiffusionModel == old.DiffusionModel && c.LLM == old.LLM && c.T5XXL == old.T5XXL && c.ClipL == old.ClipL && c.VAE == old.VAE && c.TAE == old.TAE && c.TAEDecode == old.TAEDecode &&
		c.ControlNet == old.ControlNet {
		// The preview mode is asked per job: no restart for it.
		e.cfg.PreviewVAE = c.PreviewVAE
		e.setFiles()
		e.mu.Unlock()
		return false, nil
	}
	cmd, done := e.cmd, e.done
	e.cmd = nil // watch() then ignores the exit
	e.cfg = c
	e.state.Status, e.state.Error, e.state.Restarts = "starting", "", 0
	e.setFiles()
	e.mu.Unlock()
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
		select { // wait until the port is free
		case <-done:
		case <-time.After(10 * time.Second):
		}
	}
	if err := e.launch(e.port); err != nil {
		e.mu.Lock()
		e.state.Status, e.state.Error = "failed", err.Error()
		e.mu.Unlock()
		return true, err
	}
	return true, nil
}

// Config returns a copy of the settings sd-server runs with (its files included).
func (e *Engine) Config() Config {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.cfg
}

// Stop kills sd-server; it is not restarted.
func (e *Engine) Stop() {
	e.mu.Lock()
	e.stopping = true
	cmd := e.cmd
	e.mu.Unlock()
	if cmd != nil && cmd.Process != nil {
		_ = cmd.Process.Kill()
	}
}

func (e *Engine) args(port int) []string {
	c := e.cfg
	a := []string{"--listen-ip", "127.0.0.1", "--listen-port", strconv.Itoa(port),
		"--diffusion-model", c.DiffusionModel, "--vae", c.VAE}
	if c.T5XXL != "" {
		a = append(a, "--t5xxl", c.T5XXL)
	} else {
		a = append(a, "--llm", c.LLM)
	}
	if c.ClipL != "" {
		a = append(a, "--clip_l", c.ClipL)
	}
	if c.TAE != "" {
		// Without --taesd-preview-only sd-server decodes every final picture with TAE (home, T8).
		a = append(a, "--tae", c.TAE)
		if !c.TAEDecode {
			a = append(a, "--taesd-preview-only")
		}
	}
	if c.LoraDir != "" {
		// "auto" merges a LoRA into int8 weights: Anima Aesthetic + turbo LoRA kept 5.9 GB in sd-server (sd-cli peak
		// 4.49 GB) against 2.41 GB in forward mode at almost the same speed (6.32 vs 6.16 s/step; office, 2026-12-12).
		a = append(a, "--lora-model-dir", c.LoraDir, "--lora-apply-mode", "forward")
	}
	if c.ControlNet != "" {
		a = append(a, "--control-net", c.ControlNet)
	}
	if c.Threads > 0 {
		a = append(a, "-t", strconv.Itoa(c.Threads))
	}
	if c.Offload && !slices.Contains(c.ExtraArgs, "--offload-to-cpu") {
		a = append(a, "--offload-to-cpu")
	}
	return append(a, c.ExtraArgs...)
}

func (e *Engine) launch(port int) error {
	log, err := os.OpenFile(e.cfg.LogFile, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	var logAt int64
	if fi, err := log.Stat(); err == nil {
		logAt = fi.Size()
	}
	fmt.Fprintf(log, "\n==== %s FrugalSDCPP starts sd-server on port %d\n", time.Now().Format(time.RFC3339), port)
	cmd := exec.Command(e.cfg.Server, e.args(port)...)
	cmd.Dir = filepath.Dir(e.cfg.Server)
	cmd.Stdout, cmd.Stderr = log, log
	prepareChild(cmd)
	if err := cmd.Start(); err != nil {
		log.Close()
		return fmt.Errorf("cannot start %s: %w", e.cfg.Server, err)
	}
	bindChild(cmd)
	done := make(chan struct{})
	e.mu.Lock()
	e.cmd, e.done, e.logAt = cmd, done, logAt
	e.mu.Unlock()
	go e.waitReady(cmd)
	go e.watch(cmd, log, port, done)
	return nil
}

func (e *Engine) waitReady(cmd *exec.Cmd) {
	client := http.Client{Timeout: 2 * time.Second}
	for i := 0; i < 600; i++ {
		e.mu.Lock()
		gone := e.cmd != cmd || e.stopping
		e.mu.Unlock()
		if gone {
			return
		}
		if r, err := client.Get(e.base + "/sdcpp/v1/capabilities"); err == nil {
			io.Copy(io.Discard, r.Body)
			r.Body.Close()
			if r.StatusCode == http.StatusOK {
				e.mu.Lock()
				if e.cmd == cmd {
					// The GPU lines are printed when sd-server starts, before it answers.
					e.state.Status, e.state.Error = "ready", ""
					e.state.Device = parseDevice(readLogFrom(e.cfg.LogFile, e.logAt))
				}
				e.mu.Unlock()
				return
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	e.mu.Lock()
	if e.cmd == cmd {
		e.state.Status, e.state.Error = "failed", "sd-server did not answer within 5 minutes; see "+e.cfg.LogFile
	}
	e.mu.Unlock()
}

// watch restarts sd-server when it exits on its own (a crash), up to maxRestarts times.
func (e *Engine) watch(cmd *exec.Cmd, log *os.File, port int, done chan struct{}) {
	err := cmd.Wait()
	log.Close()
	close(done)
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.stopping || e.cmd != cmd {
		return
	}
	msg := "sd-server exited"
	if err != nil {
		msg += ": " + err.Error()
	}
	if e.state.Restarts >= maxRestarts {
		e.state.Status, e.state.Error = "failed", msg+"; see "+e.cfg.LogFile
		return
	}
	e.state.Restarts++
	e.state.Status, e.state.Error = "restarting", msg
	go func() {
		time.Sleep(2 * time.Second)
		if err := e.launch(port); err != nil {
			e.mu.Lock()
			e.state.Status, e.state.Error = "failed", err.Error()
			e.mu.Unlock()
		}
	}()
}

func freePort() (int, error) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port, nil
}
