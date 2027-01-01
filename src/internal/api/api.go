// Package api is FrugalSDCPP's REST API for the browser UI:
//
//	GET  /api/status            engine state (off, starting, ready, restarting, failed)
//	POST /api/generate          one picture; returns {"id": ...}
//	GET  /api/jobs/{id}         status, progress, latest preview and, when done, the picture
//	POST /api/jobs/{id}/cancel  stop at the end of the current step; ?now=1: at once, the engine starts again
//	POST /api/upscale           one enlarged picture; returns {"id": ...}
//	/api/video                  videos of the Upscale tab, see video.go
//	POST /api/save              a finished picture into outputs/<date>/ with its parameters
//
// It covers Create (txt2img), IMG2IMG, Inpaint, Outpaint (an inpaint job on a canvas the UI builds) and
// ControlNet (a Create job with a control picture), with LoRAs.
package api

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/console"
	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/hardware"
	"frugalsdcpp/internal/output"
	"frugalsdcpp/internal/quant"
	"frugalsdcpp/internal/sdclient"
	"frugalsdcpp/internal/sdcpp"
	"frugalsdcpp/internal/update"
	"frugalsdcpp/internal/version"
	"frugalsdcpp/internal/video"
)

// Server serves /api/. Engine is nil when config.json has no engine: the UI then simulates.
type Server struct {
	Engine *engine.Engine
	Client *sdclient.Client
	Reason string        // why the engine is off (e.g. a config error), shown in the UI
	Saver  *output.Saver // where finished pictures go; nil: they stay in the browser only

	// Waiting for an sd-server build: Pending is the engine config to start once Build is in SdcppDir.
	Pending  *engine.Config
	Build    *sdcpp.Build
	SdcppDir string
	GPU      *hardware.GPU // the card the build is for; nil: the processor
	Hardware *hardware.Info
	// ConfigPath is config.json, where the Backend choice of Settings is kept; Choice is its "sd_server"
	// ("auto" or a build name).
	ConfigPath string
	Choice     string

	// ModelDirs are the model folders by kind, known from config.json even while the engine is off, so files can be
	// quantized before the engine has the files it needs.
	ModelDirs engine.Dirs
	quant     quant.Runner

	// HomeDir is the program's folder (of config.json): ffmpeg/ and video-temp/ are in it.
	HomeDir string
	video   videoState
	made    madeState

	Updater *update.Updater
	Restart func(fail string) // starts the program again; fail is why an update did not work

	jobMu   sync.Mutex
	lastJob string // the latest picture job, to tell whether one is running
	crashes int    // the engine's crashes when that job was sent
	halted  string // the job that was stopped by a restart of the engine, see halt
	refs    bool   // that job had reference pictures

	mu     sync.RWMutex // guards Engine, Client and Reason, which change when a downloaded build starts
	down   sdcpp.Downloader
	hwOnce sync.Once
	hw     hardware.Info

	infoMu    sync.Mutex
	info      *sdcpp.Info
	infoBuild string
	infoTried time.Time // a failed ask is not repeated on every status poll
}

// buildInfo asks the sd-server in use once which sd.cpp it is (again when another one is used): the build the
// app picked, else the sd_server path of config.json.
func (s *Server) buildInfo() *sdcpp.Info {
	server, name := "", ""
	if s.Build != nil && sdcpp.Installed(s.SdcppDir, *s.Build) {
		server, name = sdcpp.Server(s.SdcppDir, *s.Build), s.Build.Name
	} else if s.Engine != nil {
		server = s.Engine.Config().Server
	}
	if server == "" {
		return nil
	}
	s.infoMu.Lock()
	defer s.infoMu.Unlock()
	if s.info != nil && s.infoBuild == server {
		return s.info
	}
	if s.infoBuild == server && time.Since(s.infoTried) < 30*time.Second {
		return nil
	}
	s.info, s.infoBuild, s.infoTried = nil, server, time.Now()
	in := sdcpp.Describe(server, name, 5*time.Second)
	if in.Version == "" {
		return nil
	}
	s.info = &in
	return s.info
}

// EngineInfo is what the UI needs to offer the sd-server download.
type EngineInfo struct {
	Build     string `json:"build"`
	Title     string `json:"title"`
	Page      string `json:"page"`
	Size      int64  `json:"size"`
	Installed bool   `json:"installed"`
	Published bool   `json:"published"`
	// UpdateReady: a newer build is downloaded, and no picture is being made, so the page can switch to it.
	UpdateReady bool           `json:"update_ready"`
	GPU         *hardware.GPU  `json:"gpu,omitempty"`
	Download    sdcpp.Progress `json:"download"`
	// Choice is "sd_server" of config.json ("auto" or a build name); Available are the builds in the sdcpp folder,
	// which Settings → Backend offers.
	Choice    string   `json:"choice"`
	Available []string `json:"available"`
	// Offer is a faster build this PC can download while the engine runs on the one it has.
	Offer *EngineOffer `json:"offer,omitempty"`
}

// EngineOffer is a build that is worth downloading but not needed (CUDA on Linux, where Vulkan comes with the program).
type EngineOffer struct {
	Title    string         `json:"title"`
	Page     string         `json:"page"`
	Size     int64          `json:"size"`
	Update   bool           `json:"update"` // it replaces an older build of the same kind
	Download sdcpp.Progress `json:"download"`
}

// offer is the build to offer, nil when there is none or the person picked another one in Settings.
func (s *Server) offer(hw hardware.Info) *sdcpp.Build {
	if s.Build != nil {
		if b := sdcpp.Builds[s.Build.Name]; b.Published() && sdcpp.Outdated(s.SdcppDir, b) {
			return &b // the engine in use is an older one, also when it was picked in Settings
		}
	}
	if s.Build == nil || (s.Choice != "" && s.Choice != "auto") || !sdcpp.Installed(s.SdcppDir, *s.Build) {
		return nil
	}
	return sdcpp.Better(hw, s.SdcppDir)
}

// startOffer downloads the offered build. The page then switches to it when no picture is being made (toBuild "auto");
// an engine that waits for its files gets it here, and the next start of FrugalSDCPP picks it in any case.
func (s *Server) startOffer(w http.ResponseWriter, b sdcpp.Build) {
	if !s.down.Begin(b.Size()) {
		httpError(w, http.StatusConflict, errors.New("a download is running"))
		return
	}
	go func() {
		if err := s.down.Fetch(context.Background(), s.SdcppDir, b); err != nil {
			fmt.Fprintln(os.Stderr, "download failed:", err)
			return
		}
		fmt.Printf("installed %s into %s\n", b.Name, s.SdcppDir)
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.Engine == nil {
			s.settle(b) // nothing runs from there; else toBuild does it
			if s.Pending != nil {
				s.Build = &b
				s.useBuild(s.Pending, b)
			}
		}
	}()
	writeJSON(w, map[string]string{"state": "downloading"})
}

// useBuild gives the config of an engine that waits the build b that was just unpacked. Its attention kernels are known
// only now: without them "auto" stayed slow until the next start of FrugalSDCPP (Debian, 2027-01-01).
func (s *Server) useBuild(cfg *engine.Config, b sdcpp.Build) {
	cfg.Server = sdcpp.Server(s.SdcppDir, b)
	cfg.Attentions = sdcpp.Attentions(s.SdcppDir, b, s.pc())
}

// settle puts a downloaded newer build in place; the engine must be stopped.
func (s *Server) settle(b sdcpp.Build) {
	done, err := sdcpp.Settle(s.SdcppDir, b, 10*time.Second)
	if err != nil {
		fmt.Fprintln(os.Stderr, "the new engine is not in place yet, the old one stays:", err)
	}
	if done {
		s.infoMu.Lock()
		s.info, s.infoBuild = nil, "" // the version is asked again
		s.infoMu.Unlock()
	}
}

// startDownload fetches the pending build and then starts the engine.
func (s *Server) startDownload(w http.ResponseWriter) {
	s.mu.RLock()
	b, pending, offer := s.Build, s.Pending, s.offer(s.pc())
	s.mu.RUnlock()
	if offer != nil {
		s.startOffer(w, *offer)
		return
	}
	if b == nil || pending == nil {
		httpError(w, http.StatusConflict, errors.New("nothing to download"))
		return
	}
	if sdcpp.Installed(s.SdcppDir, *b) {
		httpError(w, http.StatusConflict, errors.New("already installed"))
		return
	}
	if !s.down.Begin(b.Size()) {
		httpError(w, http.StatusConflict, errors.New("a download is running"))
		return
	}
	go func() {
		if err := s.down.Fetch(context.Background(), s.SdcppDir, *b); err != nil {
			fmt.Fprintln(os.Stderr, "download failed:", err)
			return
		}
		fmt.Printf("installed %s into %s\n", b.Name, s.SdcppDir)
		s.mu.Lock()
		s.useBuild(pending, *b)
		reason := s.Reason
		s.mu.Unlock()
		if strings.HasPrefix(reason, "files not found") {
			return // the models are still missing: the engine starts on the next start of FrugalSDCPP
		}
		e, err := engine.Start(*pending)
		s.mu.Lock()
		defer s.mu.Unlock()
		if err != nil {
			s.Reason = err.Error()
			return
		}
		s.Engine, s.Client, s.Reason, s.Pending = e, sdclient.New(e.BaseURL()), "", nil
	}()
	writeJSON(w, map[string]string{"state": "downloading"})
}

// CurrentEngine is the running engine or nil.
func (s *Server) CurrentEngine() *engine.Engine {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.Engine
}

// GenerateRequest is what the UI sends for one picture.
type GenerateRequest struct {
	Mode      string  `json:"mode"`
	Prompt    string  `json:"prompt"`
	Negative  string  `json:"negative"`
	Width     int     `json:"width"`
	Height    int     `json:"height"`
	Seed      int64   `json:"seed"`
	Steps     int     `json:"steps"`
	CFG       float64 `json:"cfg"`
	Guidance  float64 `json:"guidance"` // distilled guidance (FLUX.1 Kontext 2.5); 0 = sd-server's default
	Sampler   string  `json:"sampler"`
	Scheduler string  `json:"scheduler"`
	Preview   bool    `json:"preview"`
	// VAETiling decodes the picture in parts; nil: as config.json and the graphics card say.
	VAETiling *bool `json:"vae_tiling"`
	// LoRAs by file name inside lora_dir; sd-server applies them (it does not read <lora:...> in the prompt).
	LoRAs []sdclient.LoRA `json:"loras"`
	// IMG2IMG and Inpaint: the input picture as a data: URL (already at width x height) and the strength (0..1].
	InitImage string  `json:"init_image"`
	Strength  float64 `json:"strength"`
	// Inpaint: the mask at the same size, white where the picture is redrawn.
	MaskImage string `json:"mask_image"`
	// Edit: reference pictures (data: URLs at width x height); the model draws from them and the prompt.
	RefImages []string `json:"ref_images"`
	// ControlNet: the hint picture (canny edges or a ready map) at width x height and its strength.
	ControlImage    string  `json:"control_image"`
	ControlStrength float64 `json:"control_strength"`
	// ControlBuiltIn: the model itself reads the control picture (FLUX.1 Canny / Depth), no ControlNet file is loaded.
	ControlBuiltIn bool `json:"control_built_in"`
	// Sampling values of the model that are not the engine's defaults.
	FlowShift    float64   `json:"flow_shift"`
	CustomSigmas []float64 `json:"custom_sigmas"`
	SampleArgs   string    `json:"extra_sample_args"`
}

// JobView is the UI's view of a job.
type JobView struct {
	ID       string   `json:"id"`
	Status   string   `json:"status"`
	Queue    int      `json:"queue_position"`
	Stage    string   `json:"stage,omitempty"`
	Detail   string   `json:"detail,omitempty"`
	Step     int      `json:"step,omitempty"`
	Steps    int      `json:"steps,omitempty"`
	Pass     int      `json:"pass,omitempty"` // of a job that samples more than once
	Part     int      `json:"part,omitempty"` // of a picture made in parts (Upscale, VAE tiling)
	Parts    int      `json:"parts,omitempty"`
	Preview  string   `json:"preview,omitempty"` // data: URL of the latest preview frame
	Images   []string `json:"images,omitempty"`  // data: URLs of the finished pictures
	Seconds  float64  `json:"seconds,omitempty"` // generation time without the queue
	Error    string   `json:"error,omitempty"`
	ElapsedS float64  `json:"elapsed,omitempty"`
	// Restarted: the graphics driver was reset during this job, or the card's memory ran out (OutOfVRAM), and the
	// engine is starting again.
	Restarted bool `json:"restarted,omitempty"`
	// OutOfVRAM: the graphics card's memory was too small for this job.
	OutOfVRAM bool `json:"out_of_vram,omitempty"`
	// Crashed: sd-server exited during this job; it is starting again.
	Crashed bool `json:"crashed,omitempty"`
	// Refused: it exited on a failed check of a job with reference pictures: the model cannot take them, on any device.
	Refused bool `json:"refused,omitempty"`
	// UnusedLoRAs: files made for another model, which changed nothing in this job.
	UnusedLoRAs []string `json:"unused_loras,omitempty"`
	// Of a video (generateVideo): the finished MP4, its name for the gallery and the settings in it.
	Path       string `json:"path,omitempty"`
	Picture    string `json:"picture,omitempty"`
	Parameters string `json:"parameters,omitempty"`
}

// Preprocessor serves a net that makes control maps in the page (depth, pose): preprocessors/ in the models folder or in
// one of the extra folders.
func (s *Server) Preprocessor(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("file")
	s.mu.RLock()
	dirs := s.ModelDirs
	s.mu.RUnlock()
	if p := dirs.Preprocessor(name); p != "" {
		http.ServeFile(w, r, p)
		return
	}
	if r.Method == http.MethodHead { // the page only asks whether the file is there
		w.WriteHeader(http.StatusNoContent)
		return
	}
	http.NotFound(w, r)
}

// crossOrigin refuses what a page of another site sends (any page open in the browser can reach this PC's own address).
// Our page passes at whatever address it was opened, and so do programs, which name no page.
var crossOrigin = http.NewCrossOriginProtection()

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if err := crossOrigin.Check(r); err != nil {
		httpError(w, http.StatusForbidden, errors.New("refused: the request comes from a page of another site"))
		return
	}
	path := strings.TrimPrefix(r.URL.Path, "/api/")
	if path == "sdcpp/download" && r.Method == http.MethodPost {
		s.startDownload(w)
		return
	}
	if path == "update" || strings.HasPrefix(path, "update/") {
		s.updateAPI(w, r, strings.TrimPrefix(strings.TrimPrefix(path, "update"), "/"))
		return
	}
	if strings.HasPrefix(path, "quant/") {
		s.quantAPI(w, r, strings.TrimPrefix(path, "quant/"))
		return
	}
	if (path == "pictures" || strings.HasPrefix(path, "pictures/")) && r.Method == http.MethodGet {
		s.pictures(w, r, strings.TrimPrefix(strings.TrimPrefix(path, "pictures"), "/"))
		return
	}
	if path == "video" || strings.HasPrefix(path, "video/") {
		s.videoAPI(w, r, strings.TrimPrefix(strings.TrimPrefix(path, "video"), "/")) // a large file must not hold the lock below
		return
	}
	if path == "engine/cpu" && r.Method == http.MethodPost {
		s.toBuild(w, "cpu", false)
		return
	}
	if path == "engine/build" && r.Method == http.MethodPost {
		var req struct {
			Build string `json:"build"` // "auto" or a build name
			Quiet bool   `json:"quiet"` // the page does it by itself: not while another page makes a picture
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		if req.Quiet {
			s.mu.RLock()
			busy := s.generating()
			s.mu.RUnlock()
			if busy {
				httpError(w, http.StatusConflict, errors.New("a picture is being made"))
				return
			}
		}
		s.toBuild(w, req.Build, true)
		return
	}
	if path == "engine/threads" && r.Method == http.MethodPost {
		var req struct {
			Threads int `json:"threads"` // 0: all logical processors
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		s.setThreads(w, req.Threads)
		return
	}
	if path == "engine/place" && r.Method == http.MethodPost {
		var req struct{ Part, On string } // one of engine.Places and its value
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		s.setPlace(w, req.Part, req.On)
		return
	}
	if path == "engine/folders" && r.Method == http.MethodPost {
		var req struct {
			Dirs []string `json:"dirs"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		s.setExtraDirs(w, req.Dirs)
		return
	}
	if path == "engine" && r.Method == http.MethodPost && s.CurrentEngine() == nil {
		s.startWithFiles(w, r)
		return
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	switch {
	case path == "status" && r.Method == http.MethodGet:
		s.status(w)
	case path == "generate" && r.Method == http.MethodPost:
		s.generate(w, r)
	case path == "generate/video" && r.Method == http.MethodPost:
		s.generateVideo(w, r)
	case path == "upscale" && r.Method == http.MethodPost:
		s.upscale(w, r)
	case path == "models" && r.Method == http.MethodGet:
		s.models(w)
	case path == "save" && r.Method == http.MethodPost:
		s.save(w, r)
	case path == "engine" && r.Method == http.MethodPost:
		s.switchFiles(w, r)
	case strings.HasPrefix(path, "jobs/"):
		rest := strings.TrimPrefix(path, "jobs/")
		if id, ok := strings.CutSuffix(rest, "/cancel"); ok && r.Method == http.MethodPost {
			s.cancel(w, id, r.URL.Query().Get("now") != "")
		} else if r.Method == http.MethodGet && !strings.Contains(rest, "/") {
			s.job(w, rest)
		} else {
			httpError(w, http.StatusNotFound, errors.New("not found"))
		}
	default:
		httpError(w, http.StatusNotFound, errors.New("not found"))
	}
}

// statusView is the engine state plus the PC it runs on and where pictures are saved.
type statusView struct {
	engine.State
	Hardware   hardware.Info `json:"hardware"`
	Live       hardware.Live `json:"live"`
	Busy       bool          `json:"busy"` // a picture or a file is being made: not the time to restart the program
	OutputDir  string        `json:"output_dir,omitempty"`
	Sdcpp      *EngineInfo   `json:"sdcpp,omitempty"`
	VideoJob   string        `json:"video_job,omitempty"`   // the video that is being made: a page opened again goes on with it
	SdcppBuild *sdcpp.Info   `json:"sdcpp_build,omitempty"` // which sd.cpp runs: shown in the top bar and the report
	Version    string        `json:"version"`
	Threads    int           `json:"threads"` // of config.json; 0: all logical processors
	ExtraDirs  []string      `json:"extra_model_dirs"`
	TextOn     string        `json:"text_encoder_on"` // of config.json: auto, gpu, cpu
	VAEOn      string        `json:"vae_on"`
	Attention  string        `json:"attention"`  // of config.json
	Attentions []string      `json:"attentions"` // what this card and build can be asked for besides auto and flash
	// TilingFixed: VAE tiling cannot be switched off on this device.
	TilingFixed bool `json:"vae_tiling_fixed"`
}

// pc is this PC's hardware, read once.
func (s *Server) pc() hardware.Info {
	s.hwOnce.Do(func() {
		if s.Hardware != nil {
			s.hw = *s.Hardware
		} else {
			s.hw = hardware.Detect()
		}
	})
	return s.hw
}

func (s *Server) status(w http.ResponseWriter) {
	modelDisk := ""
	if d := s.ModelDirs["diffusion_models"]; len(d) > 0 {
		modelDisk = d[0]
	}
	v := statusView{Hardware: s.pc(), Live: hardware.Now(modelDisk), Version: version.Version, Busy: s.generating() || s.quant.Busy()}
	if s.Engine == nil {
		v.State = engine.State{Status: "off", Error: s.Reason}
	} else {
		v.State = s.Engine.State()
		v.TilingFixed = v.State.TilingFixed()
	}
	if s.Saver != nil {
		v.OutputDir = s.Saver.Dir
	}
	if s.Build != nil {
		v.Sdcpp = &EngineInfo{Build: s.Build.Name, Title: s.Build.Title, Page: s.Build.Page, Size: s.Build.Size(),
			Installed: sdcpp.Installed(s.SdcppDir, *s.Build), Published: s.Build.Published(), GPU: s.GPU,
			Download: s.down.Progress(), Choice: s.Choice}
		if v.Sdcpp.Choice == "" {
			v.Sdcpp.Choice = "auto"
		}
		if b := s.offer(s.pc()); b != nil {
			v.Sdcpp.Offer = &EngineOffer{Title: b.Title, Page: b.Page, Size: b.Size(), Update: sdcpp.Outdated(s.SdcppDir, *b), Download: v.Sdcpp.Download}
		}
		if v.Sdcpp.Installed {
			v.Sdcpp.Download = sdcpp.Progress{} // it is not for the engine in use
			v.Sdcpp.UpdateReady = s.Engine != nil && sdcpp.Fresh(s.SdcppDir, *s.Build) && !s.generating()
		}
		for _, n := range []string{"cpu", "vulkan", "cuda12"} {
			if sdcpp.Installed(s.SdcppDir, sdcpp.Builds[n]) {
				v.Sdcpp.Available = append(v.Sdcpp.Available, n)
			}
		}
	}
	if s.Engine != nil {
		c := s.Engine.Config()
		v.Threads, v.ExtraDirs, v.TextOn, v.VAEOn = c.Threads, c.ExtraDirs, c.TextEncoderOn, c.VAEOn
	} else if s.Pending != nil {
		v.Threads, v.ExtraDirs, v.TextOn, v.VAEOn = s.Pending.Threads, s.Pending.ExtraDirs, s.Pending.TextEncoderOn, s.Pending.VAEOn
	}
	if s.Engine != nil {
		c := s.Engine.Config()
		v.Attention, v.Attentions = c.AttentionOn(), c.Attentions
	} else if s.Pending != nil {
		v.Attention, v.Attentions = s.Pending.AttentionOn(), s.Pending.Attentions
	}
	s.made.mu.Lock()
	if s.made.running {
		v.VideoJob = s.made.view.ID
	}
	s.made.mu.Unlock()
	v.SdcppBuild = s.buildInfo()
	writeJSON(w, v)
}

// SaveRequest is a finished picture from the UI: the UI saves what it shows, because for Inpaint and Outpaint
// it puts the original pixels back after sd-server's job.
type SaveRequest struct {
	Image      string `json:"image"`      // data: URL of a PNG
	Parameters string `json:"parameters"` // the text stored in the PNG
	Mode       string `json:"mode"`
	Seed       int64  `json:"seed"`
}

func (s *Server) save(w http.ResponseWriter, r *http.Request) {
	if s.Saver == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("no output folder"))
		return
	}
	var req SaveRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 128<<20)).Decode(&req); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	png, err := base64.StdEncoding.DecodeString(stripDataURL(req.Image))
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	path, err := s.Saver.Save(png, req.Parameters, req.Mode, req.Seed, time.Now())
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	console.Line("  saved %s", path)
	writeJSON(w, map[string]string{"path": path})
}

// pictures serves the gallery, the pictures in the output folder (read only):
//
//	GET /api/pictures?offset=0&limit=60   the list, the newest first; &day=2026-12-24: of one day
//	GET /api/pictures/days                the day folders with the number of pictures
//	GET /api/pictures/file?name=...       one picture
//	GET /api/pictures/thumb?name=...      a small JPEG of it
//	GET /api/pictures/info?name=...       size and settings of a video
func (s *Server) pictures(w http.ResponseWriter, r *http.Request, what string) {
	if s.Saver == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("no output folder"))
		return
	}
	q := r.URL.Query()
	if what == "" {
		offset, _ := strconv.Atoi(q.Get("offset"))
		limit, _ := strconv.Atoi(q.Get("limit"))
		if limit < 1 || limit > 200 {
			limit = 60
		}
		list, total := s.Saver.List(q.Get("day"), offset, limit)
		if list == nil {
			list = []output.Picture{}
		}
		writeJSON(w, map[string]any{"pictures": list, "total": total})
		return
	}
	if what == "days" {
		writeJSON(w, s.Saver.Days())
		return
	}
	name := q.Get("name")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "private, max-age=86400") // the page adds the file's time to the address
	switch what {
	case "file":
		f, err := s.Saver.Open(name)
		if err != nil {
			break
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil {
			break
		}
		w.Header().Set("Content-Type", "image/png")
		if output.IsVideo(name) {
			w.Header().Set("Content-Type", "video/mp4")
		}
		http.ServeContent(w, r, "", info.ModTime(), f)
		return
	case "info": // of a video: a picture has its settings in the list
		tools, ok := s.ffmpeg()
		path, there := s.savedVideo(name)
		if !ok || !there {
			break
		}
		v, err := video.Probe(tools, path)
		if err != nil {
			break
		}
		writeJSON(w, map[string]any{"width": v.Width, "height": v.Height, "duration": v.Duration, "parameters": v.Comment})
		return
	case "thumb":
		if output.IsVideo(name) {
			tools, ok := s.ffmpeg()
			path, there := s.savedVideo(name)
			if !ok || !there {
				break
			}
			v, err := video.Probe(tools, path)
			if err != nil {
				break
			}
			small, err := video.Frame(r.Context(), tools, path, v, 0, 320)
			if err != nil {
				break
			}
			w.Header().Set("Content-Type", "image/jpeg")
			_, _ = w.Write(small)
			return
		}
		var small bytes.Buffer
		if err := s.Saver.Thumb(&small, name, 320); err != nil {
			break
		}
		w.Header().Set("Content-Type", "image/jpeg")
		_, _ = w.Write(small.Bytes())
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	httpError(w, http.StatusNotFound, errors.New("no such picture"))
}

// models lists the model files found in each folder, so the UI knows what is installed.
func (s *Server) models(w http.ResponseWriter) {
	if s.Engine == nil {
		if s.ModelDirs == nil {
			httpError(w, http.StatusServiceUnavailable, errors.New("no engine"))
			return
		}
		writeJSON(w, s.ModelDirs.Files()) // the UI shows what is there before the engine runs
		return
	}
	writeJSON(w, s.Engine.Models())
}

// toBuild restarts the engine on another sd-server build with the same files: the processor build after a
// graphics card build failed, or the build picked in Settings → Backend ("auto" = the one for this PC's card).
// save keeps the choice in config.json, so the next start uses it too.
func (s *Server) toBuild(w http.ResponseWriter, name string, save bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if (s.Engine == nil && s.Pending == nil) || s.Build == nil {
		httpError(w, http.StatusConflict, errors.New("no engine build to replace"))
		return
	}
	hw := s.pc()
	b, ok := sdcpp.Builds[name]
	if name == "auto" {
		b, ok = sdcpp.Choose(hw, s.SdcppDir), true
	}
	if !ok {
		httpError(w, http.StatusBadRequest, fmt.Errorf("unknown build %q", name))
		return
	}
	if !sdcpp.Installed(s.SdcppDir, b) {
		httpError(w, http.StatusConflict, fmt.Errorf("the %s build is not in %s", b.Name, s.SdcppDir))
		return
	}
	if save && s.ConfigPath != "" {
		if err := engine.SaveServerChoice(s.ConfigPath, name); err != nil {
			httpError(w, http.StatusInternalServerError, err)
			return
		}
		s.Choice = name
	}
	same := b.Name == s.Build.Name
	if s.Engine != nil && same && !sdcpp.Fresh(s.SdcppDir, b) {
		writeJSON(w, map[string]any{"restarted": false, "state": s.Engine.State()})
		return
	}
	var cfg engine.Config
	if s.Engine != nil {
		cfg = s.Engine.Config()
	} else {
		cfg = *s.Pending // it did not start, or waits for its files
	}
	before, gpu := cfg, s.GPU
	if !same { // an update keeps the settings of the engine it replaces
		gpu, cfg.Offload, cfg.VAETiling, cfg.TextOnCPU = nil, false, false, false
		if b.Name != "cpu" {
			gpu = hw.BestGPU()
			cfg.Offload, cfg.VAETiling = sdcpp.Tuning(gpu)
			cfg.TextOnCPU = gpu != nil && gpu.Small()
		}
	}
	cfg.Server = sdcpp.Server(s.SdcppDir, b)
	if s.Engine != nil {
		s.Engine.Stop()
	}
	s.settle(b)
	if cfg.RAMGB = 0; b.Name != "cpu" {
		cfg.RAMGB = hw.RAMGB
	}
	cfg.Attentions = sdcpp.Attentions(s.SdcppDir, b, hw) // after settle: an update may bring it
	if s.Engine == nil && strings.HasPrefix(s.Reason, "files not found") {
		s.Pending, s.Build, s.GPU = &cfg, &b, gpu
		writeJSON(w, map[string]any{"restarted": false, "state": engine.State{Status: "off", Error: s.Reason}})
		return
	}
	e, err := engine.Start(cfg)
	if err != nil {
		if old, oldErr := engine.Start(before); s.Engine != nil && oldErr == nil {
			s.Engine, s.Client = old, sdclient.New(old.BaseURL())
		} else {
			if oldErr == nil {
				old.Stop()
			}
			s.Engine, s.Client, s.Pending, s.Reason = nil, nil, &before, err.Error() // another build can still be picked
		}
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	fmt.Printf("engine: sd-server restarted on the %s build at %s\n", b.Name, e.BaseURL())
	s.Engine, s.Client, s.Build, s.GPU = e, sdclient.New(e.BaseURL()), &b, gpu
	writeJSON(w, map[string]any{"restarted": true, "state": e.State()})
}

// setThreads keeps the processor threads of Settings in config.json and restarts the engine with them. An engine that
// waits for its files or its build gets them when it starts.
func (s *Server) setThreads(w http.ResponseWriter, n int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.Engine == nil && s.Pending == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off: "+s.Reason))
		return
	}
	if n < 0 || n > runtime.NumCPU() {
		httpError(w, http.StatusBadRequest, fmt.Errorf("threads: 0 to %d on this PC", runtime.NumCPU()))
		return
	}
	if err := engine.SaveThreads(s.ConfigPath, n); err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	if s.Engine == nil {
		s.Pending.Threads = n
		writeJSON(w, map[string]any{"restarted": false, "state": engine.State{Status: "off", Error: s.Reason}})
		return
	}
	restarted, err := s.Engine.SetThreads(n)
	if err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, map[string]any{"restarted": restarted, "state": s.Engine.State()})
}

// setPlace keeps in config.json where the text encoder or the VAE is computed and restarts the engine with it.
func (s *Server) setPlace(w http.ResponseWriter, part, on string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.Engine == nil && s.Pending == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off: "+s.Reason))
		return
	}
	if !slices.Contains(engine.Places[part], on) {
		httpError(w, http.StatusBadRequest, fmt.Errorf("unknown place %q of %q", on, part))
		return
	}
	if err := engine.SavePlace(s.ConfigPath, part, on); err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	if s.Engine == nil {
		s.Pending.SetPlace(part, on)
		writeJSON(w, map[string]any{"restarted": false, "state": engine.State{Status: "off", Error: s.Reason}})
		return
	}
	restarted, err := s.Engine.SetPlace(part, on)
	if err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, map[string]any{"restarted": restarted, "state": s.Engine.State()})
}

// setExtraDirs keeps the extra models folders of Settings in config.json and searches them from now on.
func (s *Server) setExtraDirs(w http.ResponseWriter, dirs []string) {
	dirs, err := engine.CheckExtraDirs(dirs)
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ConfigPath == "" {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off: "+s.Reason))
		return
	}
	if err := engine.SaveExtraDirs(s.ConfigPath, dirs); err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	// The folders of config.json itself, not of the files in use: those may be in an extra folder.
	cfg, err := engine.LoadConfig(s.ConfigPath)
	var missing *engine.MissingFiles
	if err != nil && !errors.As(err, &missing) {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	s.ModelDirs = cfg.Dirs
	if s.Engine == nil {
		if s.Pending != nil {
			s.Pending.ExtraDirs, s.Pending.Dirs = cfg.ExtraDirs, cfg.Dirs
		}
		writeJSON(w, map[string]any{"restarted": false, "dirs": dirs, "state": engine.State{Status: "off", Error: s.Reason}})
		return
	}
	restarted, err := s.Engine.SetExtraDirs(cfg.ExtraDirs, cfg.Dirs)
	if err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, map[string]any{"restarted": restarted, "dirs": dirs, "state": s.Engine.State()})
}

// startWithFiles starts the engine that is off because config.json names files that are not in the folders,
// with the files the UI picked instead (home, 2026-12-19: one int4 file left the engine off for good).
func (s *Server) startWithFiles(w http.ResponseWriter, r *http.Request) {
	var f engine.Files
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&f); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	s.mu.Lock()
	if e := s.Engine; e != nil { // started meanwhile
		s.mu.Unlock()
		restarted, err := e.Switch(f)
		if err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, map[string]any{"restarted": restarted, "state": e.State()})
		return
	}
	defer s.mu.Unlock()
	if s.Pending == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off: "+s.Reason))
		return
	}
	if s.Build != nil && !sdcpp.Installed(s.SdcppDir, *s.Build) {
		httpError(w, http.StatusConflict, errors.New("the engine for this PC is not downloaded yet"))
		return
	}
	cfg, err := s.Pending.WithFiles(f, s.Pending.TAE)
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	e, err := engine.Start(cfg)
	if err != nil {
		httpError(w, http.StatusInternalServerError, err)
		return
	}
	fmt.Printf("engine: sd-server starting at %s with the files picked in the UI\n", e.BaseURL())
	s.Engine, s.Client, s.Reason, s.Pending = e, sdclient.New(e.BaseURL()), "", nil
	writeJSON(w, map[string]any{"restarted": true, "state": e.State()})
}

// switchFiles restarts sd-server with the files the UI picked; the UI then waits for status "ready".
func (s *Server) switchFiles(w http.ResponseWriter, r *http.Request) {
	if s.Engine == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("no engine"))
		return
	}
	if !s.notDuringVideo(w) {
		return
	}
	var f engine.Files
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(&f); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	restarted, err := s.Engine.Switch(f)
	if err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, map[string]any{"restarted": restarted, "state": s.Engine.State()})
}

func (s *Server) ready(w http.ResponseWriter) bool {
	if s.Engine == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off: "+s.Reason))
		return false
	}
	if st := s.Engine.State(); st.Status != "ready" {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is "+st.Status+" "+st.Error))
		return false
	}
	return true
}

func (s *Server) generate(w http.ResponseWriter, r *http.Request) {
	if !s.ready(w) || !s.notDuringVideo(w) {
		return
	}
	var g GenerateRequest
	// Pictures come as data: URLs, so allow a few large ones.
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<20)).Decode(&g); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	if g.Mode != "controlnet" {
		g.ControlImage, g.ControlStrength = "", 0
	}
	if g.Mode != "edit" && g.Mode != "img2img" {
		g.RefImages = nil
	}
	switch g.Mode {
	case "", "create":
		g.InitImage, g.Strength, g.MaskImage = "", 0, ""
	case "img2img", "inpaint", "outpaint":
		if g.InitImage == "" || g.Strength <= 0 || g.Strength > 1 {
			httpError(w, http.StatusBadRequest, errors.New("this mode needs an input picture and a strength between 0 and 1"))
			return
		}
		if g.Mode != "img2img" && g.MaskImage == "" {
			httpError(w, http.StatusBadRequest, errors.New("Inpaint and Outpaint need a mask"))
			return
		}
		if g.Mode == "img2img" {
			g.MaskImage = ""
			if len(g.RefImages) > 4 { // samples next to the picture that is redrawn, for models that can edit
				httpError(w, http.StatusBadRequest, errors.New("IMG2IMG takes at most four pictures"))
				return
			}
		}
	case "edit":
		// A Create job with reference pictures (FLUX.2 klein reads them as extra tokens).
		g.InitImage, g.Strength, g.MaskImage = "", 0, ""
		if len(g.RefImages) < 1 || len(g.RefImages) > 4 {
			httpError(w, http.StatusBadRequest, errors.New("Edit needs one to four reference pictures"))
			return
		}
	case "controlnet":
		// A Create job with a control image; the hint is made by the UI.
		g.InitImage, g.Strength, g.MaskImage = "", 0, ""
		if !g.ControlBuiltIn && !s.Engine.State().Control {
			httpError(w, http.StatusBadRequest, errors.New("no ControlNet file in config.json (engine.control_net)"))
			return
		}
		if g.ControlImage == "" || g.ControlStrength <= 0 || g.ControlStrength > 2 {
			httpError(w, http.StatusBadRequest, errors.New("ControlNet needs a control picture and a strength between 0 and 2"))
			return
		}
	default:
		httpError(w, http.StatusBadRequest, errors.New("the "+g.Mode+" mode does not work through the engine yet"))
		return
	}
	if g.Width < 64 || g.Height < 64 || g.Width > 4096 || g.Height > 4096 || g.Steps < 1 || g.Steps > 200 {
		httpError(w, http.StatusBadRequest, errors.New("size or steps out of range"))
		return
	}
	if g.CFG <= 0 {
		g.CFG = 1
	}
	st := s.Engine.State()
	if err := s.loraPaths(g.LoRAs); err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	req := &sdclient.ImageRequest{
		Prompt: g.Prompt, NegativePrompt: g.Negative, Width: g.Width, Height: g.Height, Seed: g.Seed, BatchCount: 1,
		SampleParams:    g.sampling(),
		VAETilingParams: sdclient.Tiling{Enabled: g.tiling(st)},
		OutputFormat:    "png",
		LoRA:            g.LoRAs,
		InitImage:       stripDataURL(g.InitImage),
		Strength:        keepInput(g.Strength, g.Steps),
		MaskImage:       stripDataURL(g.MaskImage),
		ControlImage:    stripDataURL(g.ControlImage),
		ControlStrength: g.ControlStrength,
	}
	for _, ref := range g.RefImages {
		req.RefImages = append(req.RefImages, stripDataURL(ref))
	}
	if g.Preview {
		req.Preview, req.PreviewInterval = st.Preview, 1
	}
	if s.quant.Busy() {
		httpError(w, http.StatusConflict, errors.New("a quantization job is running; generate when it is done"))
		return
	}
	crashes, _ := s.Engine.Crashes()
	console.Job("%s", g.title(st.Files.Diffusion))
	id, err := s.Client.SubmitImage(req)
	if err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	s.jobMu.Lock()
	s.lastJob, s.halted, s.crashes, s.refs = id, "", crashes, len(req.RefImages) > 0
	s.jobMu.Unlock()
	writeJSON(w, map[string]string{"id": id})
}

// title is what the program's window says about the job.
func (g *GenerateRequest) title(model string) string {
	kind := "picture"
	switch {
	case g.MaskImage != "":
		kind = "inpaint"
	case g.InitImage != "":
		kind = "img2img"
	case len(g.RefImages) > 0:
		kind = "edit"
	case g.ControlImage != "":
		kind = "controlnet"
	}
	return fmt.Sprintf("%s %dx%d, %d steps, %s, seed %d, %s", kind, g.Width, g.Height, g.Steps, g.Sampler, g.Seed, filepath.Base(model))
}

func (g *GenerateRequest) sampling() sdclient.SampleParams {
	return sdclient.SampleParams{Scheduler: g.Scheduler, SampleMethod: g.Sampler, SampleSteps: g.Steps,
		Guidance:  sdclient.Guidance{TxtCfg: g.CFG, DistilledGuidance: g.Guidance},
		FlowShift: g.FlowShift, CustomSigmas: g.CustomSigmas, ExtraArgs: g.SampleArgs}
}

func (g *GenerateRequest) tiling(st engine.State) bool {
	if g.VAETiling != nil && !st.TilingFixed() {
		return *g.VAETiling
	}
	return st.Tiling && !st.VAEOnCPU // on a processor tiles only take twice the time
}

// loraPaths puts the names sd-server uses in place of the file names.
func (s *Server) loraPaths(list []sdclient.LoRA) error {
	if len(s.Engine.Config().Dirs["loras"]) < 2 {
		return nil
	}
	for i := range list {
		p, err := s.Client.LoRAPath(list[i].Path)
		if err != nil {
			return err
		}
		list[i].Path = p
	}
	return nil
}

// generating reports whether the latest picture job is still queued or running.
func (s *Server) generating() bool {
	if s.videoRunning() || s.madeRunning() {
		return true
	}
	s.jobMu.Lock()
	id := s.lastJob
	s.jobMu.Unlock()
	if id == "" || s.Client == nil {
		return false
	}
	j, err := s.Client.Job(id)
	return err == nil && !j.Done()
}

// crashed is asked when sd-server does not answer about a job: the view of the job if sd-server exited during it, else
// nil. Its end may be noticed a moment after the first request fails.
func (s *Server) crashed(id string) *JobView {
	s.jobMu.Lock()
	last, before, refs := s.lastJob, s.crashes, s.refs
	s.jobMu.Unlock()
	if id != last {
		return nil
	}
	for i := 0; i < 15; i++ {
		if n, oom := s.Engine.Crashes(); n > before {
			return &JobView{ID: id, Status: "failed", Error: "sd-server exited", Restarted: true, OutOfVRAM: oom, Crashed: true, Refused: refs && s.Engine.Refused()}
		}
		time.Sleep(100 * time.Millisecond)
	}
	return nil
}

func (s *Server) job(w http.ResponseWriter, id string) {
	if s.Engine == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off"))
		return
	}
	if v := s.madeJob(id); v != nil { // a video: its own watcher asks the engine
		writeJSON(w, v)
		return
	}
	v, _, err := s.look(id)
	if err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	writeJSON(w, v)
}

// look asks the engine about a job; call with s.mu held and an engine there.
func (s *Server) look(id string) (*JobView, *sdclient.Job, error) {
	if s.wasHalted(id) {
		return &JobView{ID: id, Status: "cancelled", Restarted: true}, nil, nil
	}
	j, err := s.Client.Job(id)
	if err != nil {
		if s.wasHalted(id) {
			return &JobView{ID: id, Status: "cancelled", Restarted: true}, nil, nil
		}
		if v := s.crashed(id); v != nil {
			return v, nil, nil
		}
		return nil, nil, err
	}
	v := JobView{ID: j.ID, Status: j.Status, Queue: j.QueuePosition}
	if p := j.Progress; p != nil {
		v.Stage, v.Detail, v.ElapsedS, v.Pass = p.Stage, p.Detail, float64(p.ElapsedMs)/1000, p.Pass
		if p.Unit == "steps" && p.Completed != nil && p.Total != nil {
			v.Step, v.Steps = *p.Completed, *p.Total
		}
		if p.Unit == "tiles" && p.Completed != nil && p.Total != nil {
			v.Part, v.Parts = *p.Completed, *p.Total
		}
	}
	if j.Preview != nil && j.Preview.B64 != "" && !j.Done() {
		v.Preview = "data:image/png;base64," + j.Preview.B64
	}
	if j.Result != nil {
		mime := "image/" + strings.ReplaceAll(j.Result.OutputFormat, "jpg", "jpeg")
		if j.Result.OutputFormat == "" {
			mime = "image/png"
		}
		for _, im := range j.Result.Images {
			v.Images = append(v.Images, "data:"+mime+";base64,"+im.B64)
		}
		for _, m := range j.Result.Media {
			if m.Error != nil {
				v.Error = m.Error.Message
			} else {
				v.Images = append(v.Images, "data:"+m.MIME+";base64,"+m.B64)
			}
		}
	}
	if j.Started != nil && j.Completed != nil {
		v.Seconds = float64(*j.Completed-*j.Started) / 1000
	}
	if len(j.Error) > 0 && string(j.Error) != "null" {
		var e struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(j.Error, &e) == nil && e.Message != "" {
			v.Error = e.Message
		} else {
			v.Error = string(j.Error)
		}
	}
	if j.Status == "completed" {
		v.UnusedLoRAs = s.Engine.UnusedLoRAs()
	}
	if j.Status == "failed" {
		console.Failed(id, v.Error)
		v.OutOfVRAM = s.Engine.OutOfVRAM()
		if v.Restarted, err = s.Engine.RecoverLost(); err != nil {
			v.Error += "; the engine did not start again: " + err.Error()
		}
	}
	return &v, j, nil
}

// halt stops the latest job at once by a restart of the engine; false: it is over already.
func (s *Server) halt() (bool, error) {
	s.jobMu.Lock()
	id := s.lastJob
	s.jobMu.Unlock()
	if s.Engine == nil || id == "" {
		return false, nil
	}
	if j, err := s.Client.Job(id); err == nil && j.Done() {
		return false, nil
	}
	s.jobMu.Lock()
	s.halted = id
	s.jobMu.Unlock()
	console.Stopped()
	return true, s.Engine.Restart()
}

// wasHalted tells whether halt ended this job: the new sd-server knows nothing of it.
func (s *Server) wasHalted(id string) bool {
	s.jobMu.Lock()
	defer s.jobMu.Unlock()
	return id != "" && s.halted == id
}

func (s *Server) cancel(w http.ResponseWriter, id string, now bool) {
	if s.Engine == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("the engine is off"))
		return
	}
	if now {
		s.jobMu.Lock()
		last := s.lastJob
		s.jobMu.Unlock()
		if id != last {
			httpError(w, http.StatusNotFound, errors.New("this job is not running"))
			return
		}
		restarted, err := s.halt()
		if err != nil {
			httpError(w, http.StatusInternalServerError, err)
			return
		}
		writeJSON(w, map[string]bool{"ok": true, "restarted": restarted})
		return
	}
	if err := s.Client.Cancel(id); err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	console.Stopped()
	writeJSON(w, map[string]bool{"ok": true})
}

// keepInput returns the strength to send so that a starting picture always counts. sd.cpp runs
// min(floor(steps x strength) + 1, steps) of the steps (src/api/templates/image_helpers.dgl); when that is all of
// them the first sigma is pure noise and the picture is lost: FLUX.2 klein at 4 steps and 0.75 drew a new scene
// (home, K5), so did Z-Image at 8 steps and 0.9 (home, T1). Below 1 we keep at most steps - 1 of them.
func keepInput(strength float64, steps int) float64 {
	if strength >= 1 || steps < 2 || int(float64(steps)*strength+1e-9)+1 < steps {
		return strength
	}
	return (float64(steps) - 1.5) / float64(steps) // floor(steps x this) + 1 = steps - 1
}

// stripDataURL turns "data:image/png;base64,AAAA" into "AAAA", which is what sd-server takes.
func stripDataURL(s string) string {
	if i := strings.Index(s, ";base64,"); i >= 0 && strings.HasPrefix(s, "data:") {
		return s[i+len(";base64,"):]
	}
	return s
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	_ = json.NewEncoder(w).Encode(v)
}

func httpError(w http.ResponseWriter, code int, err error) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
}

// quantAPI serves the Quantization tab:
//
//	GET  /api/quant/files    the model files the converter can read
//	GET  /api/quant/browse   ?dir=: the folders and model files of any folder of this PC; no dir: the drives
//	GET  /api/quant/file     ?path=: one file outside the model folders
//	POST /api/quant/convert  {source: {kind, name} or {kind, path}, output, mode, group, exclude, compare_after}
//	POST /api/quant/compare  {a: {kind, name}, b: {kind, name}}
//	GET  /api/quant/job      the current job
//	POST /api/quant/cancel   stop it after the current layer
//
// A job and a generation do not run at the same time: both need every processor core.
func (s *Server) quantAPI(w http.ResponseWriter, r *http.Request, path string) {
	s.mu.RLock()
	dirs := s.ModelDirs
	s.mu.RUnlock()
	if dirs == nil {
		httpError(w, http.StatusServiceUnavailable, errors.New("no model folders: config.json has no engine settings"))
		return
	}
	type fileRef struct{ Kind, Name, Path string } // Path: a file outside the model folders
	resolve := func(f fileRef) (string, error) {
		if f.Path == "" {
			return dirs.Find(f.Kind, f.Name)
		}
		out, err := quant.Outside(f.Path)
		return out.Path, err
	}
	busy := func() bool { return s.CurrentEngine() != nil && s.generating() }
	switch {
	case path == "files" && r.Method == http.MethodGet:
		writeJSON(w, quant.List(dirs))
	case path == "browse" && r.Method == http.MethodGet:
		l, err := quant.Browse(r.URL.Query().Get("dir"))
		if err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, l)
	case path == "file" && r.Method == http.MethodGet:
		f, err := quant.Outside(r.URL.Query().Get("path"))
		if err != nil {
			httpError(w, http.StatusNotFound, err)
			return
		}
		writeJSON(w, f)
	case path == "job" && r.Method == http.MethodGet:
		writeJSON(w, s.quant.Current())
	case path == "cancel" && r.Method == http.MethodPost:
		s.quant.Cancel()
		writeJSON(w, map[string]string{"state": "canceling"})
	case path == "convert" && r.Method == http.MethodPost:
		var req struct {
			Source fileRef `json:"source"`
			quant.ConvertRequest
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		src, err := resolve(req.Source)
		if err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		if busy() {
			httpError(w, http.StatusConflict, errors.New("a picture is being made; convert when it is done"))
			return
		}
		req.ConvertRequest.Source = src
		if req.Dir, req.Sub, err = quant.OutputDir(dirs, req.Source.Kind, src); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		if err := s.quant.Convert(req.ConvertRequest); err != nil {
			httpError(w, http.StatusConflict, err)
			return
		}
		writeJSON(w, map[string]string{"state": "running"})
	case path == "compare" && r.Method == http.MethodPost:
		var req struct{ A, B fileRef }
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		a, err := resolve(req.A)
		if err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		b, err := resolve(req.B)
		if err != nil {
			httpError(w, http.StatusBadRequest, err)
			return
		}
		if busy() {
			httpError(w, http.StatusConflict, errors.New("a picture is being made; compare when it is done"))
			return
		}
		if err := s.quant.Compare(a, b); err != nil {
			httpError(w, http.StatusConflict, err)
			return
		}
		writeJSON(w, map[string]string{"state": "running"})
	default:
		httpError(w, http.StatusNotFound, errors.New("not found"))
	}
}
