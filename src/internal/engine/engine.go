// Package engine starts stable-diffusion.cpp's sd-server as a child process, waits until it answers,
// restarts it if it exits, and stops it together with FrugalSDCPP.
package engine

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/console"
	"frugalsdcpp/internal/hardware"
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
	ModelsDir      string   `json:"models_dir"`      // the folder with diffusion_models, text_encoders, vae...; default models/ next to config.json
	LoraDir        string   `json:"lora_dir"`        // --lora-model-dir; default loras/ in models_dir
	ControlNet     string   `json:"control_net"`     // --control-net; sd-server loads it only for jobs with a control image
	TAEDecode      bool     `json:"tae_decode"`      // decode the final picture with the TAE too (faster, lower quality)
	PreviewVAE     bool     `json:"preview_vae"`     // live preview decoded by the full VAE (a model with no TAE and a cheap VAE)
	Threads        int      `json:"threads"`         // -t; 0: all logical processors
	VAETiling      bool     `json:"vae_tiling"`      // only for GPUs with 2 GB or less: on a CPU it doubles the decode time
	TextEncoderOn  string   `json:"text_encoder_on"` // "cpu", "gpu" or "auto": the text encoder on the processor of a PC with a graphics card
	VAEOn          string   `json:"vae_on"`          // the same for the VAE
	Attention      string   `json:"attention"`       // how the model computes attention: "auto", "flash" or one of Attentions
	ExtraArgs      []string `json:"extra_args"`      // more sd-server flags, e.g. ["--offload-to-cpu"]
	LogFile        string   `json:"log_file"`        // sd-server output; default logs/sd-server.log next to config.json
	OutputDir      string   `json:"output_dir"`      // finished pictures; default outputs/ next to config.json
	SdcppDir       string   `json:"sdcpp_dir"`       // where downloaded builds go; default sdcpp/ next to config.json

	// ExtraDirs are more models folders to search, e.g. ["D:/ComfyUI/models"].
	ExtraDirs []string `json:"extra_model_dirs"`

	Dirs          Dirs   `json:"-"` // where files are looked up; fixed at the start, as the paths above change with each switch
	Build         string `json:"-"` // "auto" or a build name when sd_server is not a path; the caller sets Server
	Bare          bool   `json:"-"` // Files.Bare and ModelArgs, set with a switch of the files
	ModelArgs     string `json:"-"`
	AutoAttention string `json:"-"` // Files.AutoAttention
	Extra         Extra  `json:"-"` // full paths of Files.Extra
	Offload       bool   `json:"-"` // --offload-to-cpu, set for cards with little memory
	TextOnCPU     bool   `json:"-"` // --backend te=cpu, set for hardware.GPU.Small: its driver crashes on the int8 text encoder
	// Attentions are the faster kernels that this card and build may have (sdcpp.Attentions).
	Attentions []string `json:"-"`
	// RAMGB is the memory of the PC when a graphics card computes, 0 on the processor: see maxRAM.
	RAMGB float64 `json:"-"`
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
	if len(m.Files) == 0 { // config.json names none, as ours: the person picks them
		return "files not found: pick the model, its text encoder and its VAE in the Model panel"
	}
	return fmt.Sprintf("files not found: %s. Put the model files into the models folder (see models/README.md), "+
		"or pick the files in the Model panel", strings.Join(m.Files, ", "))
}

// SaveServerChoice writes "sd_server" in config.json ("auto" or a build name) and leaves the rest of the file as
// the person wrote it.
func SaveServerChoice(path, build string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	re := regexp.MustCompile(`("sd_server"\s*:\s*)"[^"]*"`)
	if !re.Match(data) {
		return fmt.Errorf("%s has no \"sd_server\" line to change", path)
	}
	out := re.ReplaceAll(data, []byte(`${1}"`+build+`"`))
	return os.WriteFile(path, out, 0o644)
}

//go:embed default.json
var defaultConfig []byte

// WriteDefaultConfig makes config.json at path when there is none.
func WriteDefaultConfig(path string) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if errors.Is(err, os.ErrExist) {
		return nil
	}
	if err != nil {
		return err
	}
	_, err = f.Write(defaultConfig)
	return errors.Join(err, f.Close())
}

// ChecksUpdates tells whether the program looks for a newer version at the start; "check_updates": false switches it off.
func ChecksUpdates(path string) bool {
	data, err := os.ReadFile(path)
	if err != nil {
		return true
	}
	var file struct {
		Engine struct {
			Check *bool `json:"check_updates"`
		} `json:"engine"`
	}
	err = json.Unmarshal(bytes.TrimPrefix(data, []byte("\xef\xbb\xbf")), &file)
	return err != nil || file.Engine.Check == nil || *file.Engine.Check
}

// SaveCheckUpdates writes "check_updates" in config.json and leaves the rest of the file as the person wrote it.
func SaveCheckUpdates(path string, on bool) error {
	return saveValue(path, "check_updates", `true|false`, strconv.FormatBool(on))
}

// SaveThreads writes "threads" in config.json (0: all logical processors) and leaves the rest of the file as the
// person wrote it.
func SaveThreads(path string, n int) error {
	return saveValue(path, "threads", `-?\d+`, strconv.Itoa(n))
}

// saveValue replaces the value of name in the "engine" part, or adds it there; old is the pattern of a value.
func saveValue(path, name, old, value string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	if re := regexp.MustCompile(`("` + name + `"\s*:\s*)(?:` + old + `)`); re.Match(data) {
		data = re.ReplaceAll(data, []byte("${1}"+value))
	} else if re := regexp.MustCompile(`("engine"\s*:\s*\{)`); re.Match(data) {
		data = re.ReplaceAll(data, []byte("${1}\n    \""+name+"\": "+value+","))
	} else {
		return fmt.Errorf("%s has no \"engine\" settings to change", path)
	}
	return os.WriteFile(path, data, 0o644)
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
	// Notepad's "UTF-8 with BOM" and PowerShell 5.1 -Encoding utf8 start the file with a BOM, which
	// encoding/json refuses (home, 2026-12-20: "invalid character" left the engine off).
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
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
	for i := range c.ExtraDirs {
		abs(&c.ExtraDirs[i])
	}
	for _, p := range []*string{&c.Server, &c.DiffusionModel, &c.LLM, &c.T5XXL, &c.ClipL, &c.VAE, &c.TAE, &c.ModelsDir, &c.LoraDir, &c.ControlNet, &c.LogFile, &c.OutputDir, &c.SdcppDir} {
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
	if c.ModelsDir == "" {
		c.ModelsDir = filepath.Join(dir, "models")
	}
	if c.LoraDir == "" {
		c.LoraDir = filepath.Join(c.ModelsDir, "loras")
	}
	// The folders people put files into, so they see where each kind goes; the log folder for sd-server.
	c.Dirs = ModelDirs(*c)
	folders := []string{filepath.Dir(c.LogFile)}
	for _, list := range c.Dirs {
		folders = append(folders, list[0])
	}
	for _, d := range folders {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return nil, err
		}
	}
	// In a fixed order, so the message names the first missing file, not a random one.
	var missing []string
	unset := false
	for _, f := range []struct{ name, path string }{{"sd_server", c.Server}, {"diffusion_model", c.DiffusionModel}, {"llm", c.LLM}, {"vae", c.VAE}} {
		if f.name == "sd_server" && c.Build != "" {
			continue // the caller picks and, if needed, downloads it
		}
		if f.path == "" {
			if f.name == "sd_server" {
				return nil, fmt.Errorf("%s: engine.%s is not set", path, f.name)
			}
			unset = true
			continue
		}
		if _, err := os.Stat(f.path); err != nil {
			rel, rerr := filepath.Rel(dir, f.path)
			if rerr != nil {
				rel = f.path
			}
			missing = append(missing, filepath.ToSlash(rel))
		}
	}
	if len(missing) > 0 || unset {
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
	VAEOnCPU bool   `json:"vae_on_cpu,omitempty"` // chosen in Settings
	Control  bool   `json:"controlnet"`           // a ControlNet file is configured
	Files    Files  `json:"files"`                // the files sd-server runs with now
	Device   Device `json:"device"`               // what sd-server computes on; known once it is ready
}

// Extra are the files only a few models need besides the usual ones.
type Extra struct {
	Tokenizer  string `json:"tokenizer,omitempty"`  // --tokenizer: tokenizer.json of the text encoder (Lens, MOSS, Ming, LLaDA)
	Connectors string `json:"connectors,omitempty"` // --embeddings-connectors (LLaDA)
	Uncond     string `json:"uncond,omitempty"`     // --uncond-diffusion-model: the second model that CFG uses (Ideogram 4)
	AudioVAE   string `json:"audio_vae,omitempty"`  // --audio-vae: the sound of a video (LTX-2.3)
	HighNoise  string `json:"high_noise,omitempty"` // --high-noise-diffusion-model: the half that begins a video (Wan 2.2 14B)
	// VideoUpscaler doubles a video before its last steps (LTX-2.3): --hires-upscalers-dir is its folder, a job names the file.
	VideoUpscaler string `json:"video_upscaler,omitempty"`
}

// Files are the model files by name inside their folders (the folders of the paths in config.json); a file in a
// sub-folder is "sub/name".
type Files struct {
	Diffusion  string `json:"diffusion_model"`
	LLM        string `json:"llm"`
	T5XXL      string `json:"t5xxl,omitempty"`  // FLUX.1: T5-XXL in place of llm
	ClipL      string `json:"clip_l,omitempty"` // FLUX.1: CLIP-L next to T5-XXL
	VAE        string `json:"vae"`
	TAEDecode  bool   `json:"tae_decode"`  // decode the final picture with TAE too
	ControlNet string `json:"control_net"` // "" = none
	// Bare: the model has no text encoder or no VAE of its own (it draws pixels), so an empty name is no mistake.
	Bare bool `json:"bare,omitempty"`
	// ModelArgs is --model-args, for the few models that need it to load right.
	ModelArgs string `json:"model_args,omitempty"`
	// AutoAttention is what "auto" means for this model where SageAttention 2++ does nothing (Ideogram 4.6).
	AutoAttention string `json:"auto_attention,omitempty"`
	Extra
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
	baseTAE  string     // config.json's TAE, used when a Switch does not name one
	switchMu sync.Mutex // one Switch at a time

	mu       sync.Mutex
	state    State
	cmd      *exec.Cmd
	logAt    int64         // where this sd-server's output starts in the log file
	done     chan struct{} // closed when cmd has exited
	stopping bool
	crashes  int  // how many times sd-server exited on its own
	crashOOM bool // the last time it was because the card's memory ran out
	crashRef bool // the last time it was on a failed check of the input (refused)
}

const maxRestarts = 3

// Start launches sd-server in the background and returns at once; State tells when it is ready.
func Start(cfg Config) (*Engine, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	e := &Engine{cfg: cfg, base: "http://127.0.0.1:" + strconv.Itoa(port), port: port, baseTAE: cfg.TAE}
	e.state = State{Status: "starting", Tiling: cfg.VAETiling, VAEOnCPU: cfg.VAEOn == "cpu"}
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
	te := func(p string) string { return c.Dirs.Name("text_encoders", p) }
	f := Files{Diffusion: c.Dirs.Name("diffusion_models", c.DiffusionModel), LLM: te(c.LLM), VAE: c.Dirs.Name("vae", c.VAE), TAEDecode: c.TAEDecode, Bare: c.Bare, ModelArgs: c.ModelArgs, AutoAttention: c.AutoAttention}
	if c.DiffusionModel == "" {
		f.Diffusion = ""
	}
	if c.LLM == "" {
		f.LLM = ""
	}
	if c.VAE == "" {
		f.VAE = ""
	}
	if c.T5XXL != "" {
		f.LLM, f.T5XXL = "", te(c.T5XXL)
	}
	if c.ClipL != "" {
		f.ClipL = te(c.ClipL)
	}
	if c.ControlNet != "" {
		f.ControlNet = c.Dirs.Name("controlnet", c.ControlNet)
	}
	if c.Extra.Tokenizer != "" {
		f.Tokenizer = te(c.Extra.Tokenizer)
	}
	if c.Extra.Connectors != "" {
		f.Connectors = te(c.Extra.Connectors)
	}
	if c.Extra.Uncond != "" {
		f.Uncond = c.Dirs.Name("diffusion_models", c.Extra.Uncond)
	}
	if c.Extra.HighNoise != "" {
		f.HighNoise = c.Dirs.Name("diffusion_models", c.Extra.HighNoise)
	}
	if c.Extra.AudioVAE != "" {
		f.AudioVAE = c.Dirs.Name("vae", c.Extra.AudioVAE)
	}
	if c.Extra.VideoUpscaler != "" {
		f.VideoUpscaler = c.Dirs.Name("latent_upscale_models", c.Extra.VideoUpscaler)
	}
	f.TAE, e.state.Preview = "none", "proj"
	if c.PreviewVAE {
		f.TAE, e.state.Preview = "vae", "vae"
	}
	if c.TAE != "" {
		f.TAE, e.state.Preview = c.Dirs.Name("vae", c.TAE), "tae"
	}
	e.state.Files, e.state.Control = f, c.ControlNet != ""
}

// Models lists the .safetensors files in the model folders, by folder kind.
func (e *Engine) Models() map[string][]File { return e.Config().Dirs.Files() }

// WithFiles returns c with the model files f (names inside c's model folders) in place of its own. baseTAE is the
// preview TAE to use when f names none. The engine uses it to switch files and to start with the files the UI
// picked when config.json names files that are not there (home, 2026-12-19: only int4 in the folder).
func (c Config) WithFiles(f Files, baseTAE string) (Config, error) {
	pick := func(kind, name, what string) (string, error) {
		p, err := c.Dirs.Find(kind, name)
		if err != nil {
			return "", fmt.Errorf("%s file: %w", what, err)
		}
		return p, nil
	}
	var err error
	if f.Diffusion == "" && f.Bare { // no image model: the engine only enlarges pictures (Upscale)
		c.DiffusionModel, c.LLM, c.T5XXL, c.ClipL, c.VAE, c.TAE, c.ControlNet, c.ModelArgs, c.AutoAttention = "", "", "", "", "", "", "", "", ""
		c.Bare, c.TAEDecode, c.PreviewVAE, c.Extra = true, false, false, Extra{}
		return c, nil
	}
	if c.DiffusionModel, err = pick("diffusion_models", f.Diffusion, "model"); err != nil {
		return c, err
	}
	// FLUX.1 (Kontext) takes T5-XXL and CLIP-L instead of one LLM encoder.
	c.LLM, c.T5XXL, c.ClipL = "", "", ""
	if f.T5XXL != "" {
		if c.T5XXL, err = pick("text_encoders", f.T5XXL, "T5-XXL"); err != nil {
			return c, err
		}
		if f.ClipL != "" {
			if c.ClipL, err = pick("text_encoders", f.ClipL, "CLIP-L"); err != nil {
				return c, err
			}
		}
	} else if f.LLM == "" && f.Bare {
		// nothing to load
	} else if c.LLM, err = pick("text_encoders", f.LLM, "text encoder"); err != nil {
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
		if c.TAE, err = pick("vae", f.TAE, "TAE"); err != nil {
			return c, err
		}
	}
	// sd-server needs the full VAE even when TAE decodes the final picture.
	c.TAEDecode = c.TAE != "" && f.TAEDecode
	c.VAE = ""
	if f.VAE != "" || !f.Bare {
		if c.VAE, err = pick("vae", f.VAE, "VAE"); err != nil {
			return c, err
		}
	}
	c.Bare, c.ModelArgs, c.AutoAttention, c.Extra = f.Bare, f.ModelArgs, f.AutoAttention, Extra{}
	if f.Tokenizer != "" {
		if c.Extra.Tokenizer, err = pick("text_encoders", f.Tokenizer, "tokenizer"); err != nil {
			return c, err
		}
	}
	if f.Connectors != "" {
		if c.Extra.Connectors, err = pick("text_encoders", f.Connectors, "connectors"); err != nil {
			return c, err
		}
	}
	if f.Uncond != "" {
		if c.Extra.Uncond, err = pick("diffusion_models", f.Uncond, "unconditional model"); err != nil {
			return c, err
		}
	}
	if f.HighNoise != "" {
		if c.Extra.HighNoise, err = pick("diffusion_models", f.HighNoise, "high noise model"); err != nil {
			return c, err
		}
	}
	if f.AudioVAE != "" {
		if c.Extra.AudioVAE, err = pick("vae", f.AudioVAE, "audio VAE"); err != nil {
			return c, err
		}
	}
	if f.VideoUpscaler != "" {
		if c.Extra.VideoUpscaler, err = pick("latent_upscale_models", f.VideoUpscaler, "video upscaler"); err != nil {
			return c, err
		}
	}
	c.ControlNet = ""
	if f.ControlNet != "" {
		if c.ControlNet, err = pick("controlnet", f.ControlNet, "ControlNet"); err != nil {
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
		c.ControlNet == old.ControlNet && c.ModelArgs == old.ModelArgs && c.AutoAttention == old.AutoAttention && c.Extra == old.Extra {
		// The preview mode is asked per job: no restart for it.
		e.cfg.PreviewVAE = c.PreviewVAE
		e.setFiles()
		e.mu.Unlock()
		return false, nil
	}
	return true, e.relaunch(c)
}

// SetThreads restarts sd-server with another number of processor threads (0: all of them); it returns false when
// that number is already in use.
func (e *Engine) SetThreads(n int) (bool, error) {
	e.switchMu.Lock()
	defer e.switchMu.Unlock()
	e.mu.Lock()
	if e.stopping {
		e.mu.Unlock()
		return false, errors.New("the engine is stopping")
	}
	c := e.cfg
	if c.Threads == n {
		e.mu.Unlock()
		return false, nil
	}
	c.Threads = n
	return true, e.relaunch(c)
}

// maxRAM is how many GB of weights sd-server may keep in RAM, 0: no limit. Without one it keeps every part of the last jobs:
// Wan 2.2 14B took 61.5 GB. With 28 it took 29.8 GB, the same pixels, 214 to 278 s a video, steps 10-20% longer (home, RTX 5060,
// 2027-01-01). A part larger than the limit could not be loaded, so then there is none, as before.
func (c Config) maxRAM() int {
	limit := int(c.RAMGB * 0.75) // the rest is for the system, the page and the engine's own buffers
	for _, f := range []string{c.DiffusionModel, c.Extra.HighNoise, c.Extra.Uncond, c.LLM, c.T5XXL} {
		if st, err := os.Stat(f); f != "" && err == nil && float64(st.Size())/(1<<30)+1 > float64(limit) {
			return 0
		}
	}
	return limit
}

// onCPU is the value of --backend for the parts that leave the graphics card, "" for none.
func (c Config) onCPU() string {
	var on []string
	if c.TextEncoderOn == "cpu" || c.TextOnCPU && c.TextEncoderOn != "gpu" {
		on = append(on, "te=cpu")
	}
	if c.VAEOn == "cpu" {
		on = append(on, "vae=cpu")
	}
	return strings.Join(on, ",")
}

// attention is the value of --attn-type, "" to leave the choice to sd-server, which takes flash attention. By itself only
// SageAttention 2++ is used: a Wan 2.2 14B int8 step takes 16.6 s against 31.7, with nearly the same frames, and pictures are
// 9-18 % faster (home, RTX 5060, 2026-12-30). The others are there for people to try. A kernel that a card cannot run stops
// the loading of the model, so with cards picked by hand nothing is chosen by itself.
func (c Config) attention() string {
	for _, own := range []string{"--backend", "--attn-type", "--flash-attn", "--sage-attn", "--fa", "--diffusion-fa"} {
		if slices.Contains(c.ExtraArgs, own) {
			return ""
		}
	}
	on := c.AttentionOn()
	switch {
	case on == "flash":
		return ""
	case on != "auto":
		return "diffusion=" + on
	case slices.Contains(c.Attentions, "sage2++") && os.Getenv("CUDA_VISIBLE_DEVICES") == "":
		if slices.Contains(c.Attentions, c.AutoAttention) {
			return "diffusion=" + c.AutoAttention
		}
		return "diffusion=sage2++"
	}
	return ""
}

// AttentionOn is the choice in force: auto too when config.json names a kernel that this card or build does not have.
func (c Config) AttentionOn() string {
	if c.Attention == "flash" || slices.Contains(c.Attentions, c.Attention) {
		return c.Attention
	}
	return "auto"
}

// Places are the settings of config.json that tell where and how a part of the model is computed, and their values.
var Places = map[string][]string{"text_encoder_on": {"auto", "gpu", "cpu"}, "vae_on": {"auto", "gpu", "cpu"},
	"attention": {"auto", "flash", "sage2++", "sage1", "sage", "int8", "spark"}}

// SavePlace writes one of Places in config.json and leaves the rest of the file as the person wrote it.
func SavePlace(path, name, on string) error {
	return saveValue(path, name, `"[^"]*"`, strconv.Quote(on))
}

// SetPlace puts one of Places into the settings.
func (c *Config) SetPlace(name, on string) {
	switch name {
	case "vae_on":
		c.VAEOn = on
	case "attention":
		c.Attention = on
	default:
		c.TextEncoderOn = on
	}
}

// SetPlace restarts sd-server with one of Places changed; false: it works that way already.
func (e *Engine) SetPlace(name, on string) (bool, error) {
	e.switchMu.Lock()
	defer e.switchMu.Unlock()
	e.mu.Lock()
	if e.stopping {
		e.mu.Unlock()
		return false, errors.New("the engine is stopping")
	}
	c := e.cfg
	c.SetPlace(name, on)
	if c.onCPU() == e.cfg.onCPU() && c.attention() == e.cfg.attention() {
		e.cfg = c
		e.mu.Unlock()
		return false, nil
	}
	e.state.VAEOnCPU = c.VAEOn == "cpu"
	return true, e.relaunch(c)
}

// SetExtraDirs searches other extra models folders from now on. It restarts sd-server only when folders it
// looks into itself change: those of the LoRAs and of Upscale. The model files in use stay.
func (e *Engine) SetExtraDirs(extra []string, dirs Dirs) (bool, error) {
	e.switchMu.Lock()
	defer e.switchMu.Unlock()
	e.mu.Lock()
	if e.stopping {
		e.mu.Unlock()
		return false, errors.New("the engine is stopping")
	}
	c := e.cfg
	same := true
	for _, kind := range append([]string{"loras"}, readDirs...) {
		same = same && slices.Equal(c.Dirs[kind], dirs[kind])
	}
	c.ExtraDirs, c.Dirs = extra, dirs
	if same {
		e.cfg = c
		e.mu.Unlock()
		return false, nil
	}
	return true, e.relaunch(c)
}

// TilingFixed reports whether the VAE must decode in parts: a small card on Vulkan. The whole VAE there takes longer than
// Windows lets a graphics driver work without an answer, and the driver is reset (GT 1030: 2 of 3 decodes at 512x512;
// home, 2026-12-22).
// On the processor nothing waits for the driver.
func (s State) TilingFixed() bool { return s.Tiling && s.Device.Backend == "Vulkan" && !s.VAEOnCPU }

// RecoverLost is called after a failed job. When the graphics driver was reset, sd-server keeps answering but every
// later job fails at once (home, 2026-12-22), so it is restarted; the result tells whether it was. The same when the
// card's memory ran out: with CUDA sd-server keeps about 570 MB of it after its first picture, and only a new
// process has it all (home, GT 1030 on Linux, 2026-12-23).
func (e *Engine) RecoverLost() (bool, error) {
	e.switchMu.Lock()
	defer e.switchMu.Unlock()
	e.mu.Lock()
	oom := e.state.Device.Backend != "CPU" && outOfVRAM(e.cfg.LogFile, e.logAt, 4<<10)
	if e.stopping || e.cmd == nil || !(oom || deviceLost(e.cfg.LogFile, e.logAt)) {
		e.mu.Unlock()
		return false, nil
	}
	return true, e.relaunch(e.cfg)
}

// Restart ends sd-server in the middle of its work and starts it again: a step of a video that does not fit into the card's
// memory can take minutes, and sd-server itself stops only between steps (home, LTX 2.5, 2027-01-01).
func (e *Engine) Restart() error {
	e.switchMu.Lock()
	defer e.switchMu.Unlock()
	e.mu.Lock()
	if e.stopping || e.cmd == nil {
		e.mu.Unlock()
		return nil
	}
	return e.relaunch(e.cfg)
}

// OutOfVRAM is asked after a failed job: did it fail because the graphics card's memory was too small?
func (e *Engine) OutOfVRAM() bool {
	e.mu.Lock()
	path, at, gpu := e.cfg.LogFile, e.logAt, e.state.Device.Backend != "CPU"
	e.mu.Unlock()
	return gpu && outOfVRAM(path, at, 4<<10) && !deviceLost(path, at)
}

// UnusedLoRAs is asked after a finished job: the LoRA files that changed nothing in it, being made for another model.
func (e *Engine) UnusedLoRAs() []string {
	e.mu.Lock()
	path, at := e.cfg.LogFile, e.logAt
	e.mu.Unlock()
	fi, err := os.Stat(path)
	if err != nil {
		return nil
	}
	return unusedLoRAs(readLogFrom(path, max(at, fi.Size()-256<<10)))
}

// Crashes tells how many times sd-server has exited on its own, and whether the last time the card's memory ran out:
// ggml's CUDA code then ends the whole process (home, GT 1030 on Linux, 2026-12-23).
func (e *Engine) Crashes() (n int, outOfVRAM bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.crashes, e.crashOOM
}

// Refused tells whether the last crash was a failed check of the job's input: the same job would crash again.
func (e *Engine) Refused() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.crashRef
}

// relaunch replaces the running sd-server by one with the settings c. The caller holds e.mu; relaunch releases it.
func (e *Engine) relaunch(c Config) error {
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
		return err
	}
	return nil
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

// mainCard is asked of the driver once: cards do not change while the program runs.
var mainCard = sync.OnceValue(hardware.MainNVIDIA)

// readDirs are the kinds of folders the scripts of Upscale read from.
var readDirs = []string{"upscale_models", "diffusion_models", "vae"}

func (e *Engine) args(port int) []string {
	c := e.cfg
	// A model with no text encoder and no VAE beside it (HiDream-O1, SenseNova U1.5) has everything in its one file:
	// sd-server takes it as a whole model, with --diffusion-model it says "a checkpoint or text encoder path is required".
	slot := "--diffusion-model"
	if c.LLM == "" && c.T5XXL == "" && c.ClipL == "" && c.VAE == "" {
		slot = "--model"
	}
	a := []string{"--listen-ip", "127.0.0.1", "--listen-port", strconv.Itoa(port)}
	if c.DiffusionModel != "" {
		a = append(a, slot, c.DiffusionModel)
	}
	if c.VAE != "" {
		a = append(a, "--vae", c.VAE)
	}
	if c.ModelArgs != "" {
		a = append(a, "--model-args", c.ModelArgs)
	}
	for _, x := range [][2]string{{"--tokenizer", c.Extra.Tokenizer}, {"--embeddings-connectors", c.Extra.Connectors}, {"--uncond-diffusion-model", c.Extra.Uncond}, {"--high-noise-diffusion-model", c.Extra.HighNoise}, {"--audio-vae", c.Extra.AudioVAE}} {
		if x[1] != "" {
			a = append(a, x[0], x[1])
		}
	}
	if c.Extra.VideoUpscaler != "" {
		a = append(a, "--hires-upscalers-dir", filepath.Dir(c.Extra.VideoUpscaler))
	}
	if c.T5XXL != "" {
		a = append(a, "--t5xxl", c.T5XXL)
	} else if c.LLM != "" {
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
		if l := c.Dirs["loras"]; len(l) > 1 {
			for _, d := range l { // our own first: its LoRAs keep their plain names (sdclient.LoRAPath)
				a = append(a, "--model-dir", filepath.Dir(d))
			}
		} else {
			a = append(a, "--lora-model-dir", c.LoraDir)
		}
		// The turbo LoRAs of Wan 2.2 14B have 1.2 GB for each half: counted at every step they do not fit 8 GB next to the model,
		// 57 s a step against 30 with the LoRA merged into int8 (home, RTX 5060, 2026-12-30).
		mode := "forward"
		if c.Extra.HighNoise != "" {
			mode = "auto"
		}
		a = append(a, "--lora-apply-mode", mode)
	}
	// The scripts of Upscale may read files only in these folders.
	for _, kind := range readDirs {
		for _, d := range c.Dirs[kind] {
			a = append(a, "--model-dir", d)
		}
	}
	if c.ControlNet != "" {
		a = append(a, "--control-net", c.ControlNet)
	}
	// Without -t sd.cpp takes the physical cores only: on an i3-12100 that is 18 s/step against 12.6 with all 8
	// threads (Z-Image int8; office, 2026-12-22, and home's notes: 38.7 against 27.9).
	threads := c.Threads
	if threads <= 0 {
		threads = runtime.NumCPU()
	}
	a = append(a, "-t", strconv.Itoa(threads))
	if c.Offload && !slices.Contains(c.ExtraArgs, "--offload-to-cpu") {
		a = append(a, "--offload-to-cpu")
	}
	if gb := c.maxRAM(); gb > 0 && !slices.Contains(c.ExtraArgs, "--max-ram") {
		a = append(a, "--max-ram", strconv.Itoa(gb))
	}
	if on := c.onCPU(); on != "" && !slices.Contains(c.ExtraArgs, "--backend") {
		a = append(a, "--backend", on)
	}
	if at := c.attention(); at != "" {
		a = append(a, "--attn-type", at)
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
	// Of several NVIDIA cards sd-server sees only the best one. It would take that one by itself, but also move a small part
	// of a large model to the others: into the 2 GB of the card that only shows the desktop (RTX 5060 with a GT 1030, 2026-12-27).
	if id := mainCard(); id != "" && os.Getenv("CUDA_VISIBLE_DEVICES") == "" {
		cmd.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES="+id)
		fmt.Fprintf(log, "CUDA_VISIBLE_DEVICES=%s\n", id)
	}
	prepareChild(cmd)
	if err := cmd.Start(); err != nil {
		log.Close()
		return fmt.Errorf("cannot start %s: %w", e.cfg.Server, err)
	}
	bindChild(cmd)
	done := make(chan struct{})
	e.mu.Lock()
	e.cmd, e.done, e.logAt = cmd, done, logAt
	if e.stopping { // Stop came while it was starting and found no process to end
		_ = cmd.Process.Kill()
	}
	e.mu.Unlock()
	go e.waitReady(cmd)
	go console.Follow(log.Name(), logAt, done)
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
				path, at := e.cfg.LogFile, e.logAt
				e.mu.Unlock()
				device := parseDevice(readLogFrom(path, at), cardMemory) // may ask the driver: not under the lock
				e.mu.Lock()
				if e.cmd == cmd {
					// The GPU lines are printed when sd-server starts, before it answers.
					e.state.Status, e.state.Error = "ready", ""
					e.state.Device = device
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
	e.crashes++
	e.crashOOM = e.state.Device.Backend != "CPU" && outOfVRAM(e.cfg.LogFile, e.logAt, 64<<10)
	e.crashRef = !e.crashOOM && refused(e.cfg.LogFile, e.logAt)
	msg := "sd-server exited"
	if err != nil {
		msg += ": " + err.Error()
	}
	// A picture too large for the card, or an input the model cannot take, is not a broken engine: it does not count,
	// or the fourth one would end it.
	counts := !((e.crashOOM || e.crashRef) && e.state.Status == "ready")
	if counts && e.state.Restarts >= maxRestarts {
		e.state.Status, e.state.Error = "failed", msg+"; see "+e.cfg.LogFile
		return
	}
	if counts {
		e.state.Restarts++
	}
	e.state.Status, e.state.Error = "restarting", msg
	go func() {
		time.Sleep(2 * time.Second)
		e.mu.Lock()
		gone := e.stopping || e.cmd != cmd // stopped or switched to other files meanwhile
		e.mu.Unlock()
		if gone {
			return
		}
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
