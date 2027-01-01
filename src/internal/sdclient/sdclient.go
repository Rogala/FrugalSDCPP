// Package sdclient talks to sd-server's native async API (/sdcpp/v1): submit a job, poll it, cancel it.
// Field names follow examples/server/api.md of stable-diffusion.cpp.
package sdclient

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// Guidance holds the CFG scale.
type Guidance struct {
	TxtCfg            float64 `json:"txt_cfg"`
	DistilledGuidance float64 `json:"distilled_guidance,omitempty"` // FLUX.1 guidance input; 0 = sd-server's 3.5
}

// SampleParams are the sampling settings of a job.
type SampleParams struct {
	Scheduler    string   `json:"scheduler"`
	SampleMethod string   `json:"sample_method"`
	SampleSteps  int      `json:"sample_steps"`
	Guidance     Guidance `json:"guidance"`
	// What some models need instead of the engine's defaults (the page's model rules).
	FlowShift    float64   `json:"flow_shift,omitempty"`
	CustomSigmas []float64 `json:"custom_sigmas,omitempty"`
	ExtraArgs    string    `json:"extra_sample_args,omitempty"`
}

// Tiling switches VAE tiling for one job.
type Tiling struct {
	Enabled  bool `json:"enabled"`
	Temporal bool `json:"temporal_tiling,omitempty"` // of a video: a few frames at a time
	// The size of a tile in pixels and how much of it the next one covers; 0: the engine's own.
	TileW   int     `json:"tile_size_w,omitempty"`
	TileH   int     `json:"tile_size_h,omitempty"`
	Overlap float64 `json:"target_overlap,omitempty"`
}

// HighNoise is the first half of a model in two files (Wan 2.2 14B): its steps come before those of SampleParams, which are
// the steps of the second half only. The rest of the settings is shared.
type HighNoise struct {
	SampleSteps int `json:"sample_steps"`
}

// LoRA is one entry of the job's LoRA list; Path is relative to --lora-model-dir.
type LoRA struct {
	Path       string  `json:"path"`
	Multiplier float64 `json:"multiplier"`
	HighNoise  bool    `json:"is_high_noise,omitempty"` // for the half of the model that begins a video (Wan 2.2 14B)
}

// ImageRequest is the body of POST /sdcpp/v1/img_gen.
type ImageRequest struct {
	Prompt          string       `json:"prompt"`
	NegativePrompt  string       `json:"negative_prompt"`
	Width           int          `json:"width"`
	Height          int          `json:"height"`
	Seed            int64        `json:"seed"`
	BatchCount      int          `json:"batch_count"`
	SampleParams    SampleParams `json:"sample_params"`
	VAETilingParams Tiling       `json:"vae_tiling_params"`
	OutputFormat    string       `json:"output_format"`
	Preview         string       `json:"preview,omitempty"`
	PreviewInterval int          `json:"preview_interval,omitempty"`
	LoRA            []LoRA       `json:"lora,omitempty"`
	InitImage       string       `json:"init_image,omitempty"`       // base64 PNG/JPEG without a data: prefix
	Strength        float64      `json:"strength,omitempty"`         // with init_image: how much to change it
	MaskImage       string       `json:"mask_image,omitempty"`       // inpaint: white = redraw, black = keep
	RefImages       []string     `json:"ref_images,omitempty"`       // edit: reference pictures (FLUX.2 klein)
	ControlImage    string       `json:"control_image,omitempty"`    // ControlNet hint, 3 channels (e.g. canny edges)
	ControlStrength float64      `json:"control_strength,omitempty"` // needs --control-net
}

// VideoRequest is the body of POST /sdcpp/v1/vid_gen.
type VideoRequest struct {
	Prompt            string       `json:"prompt"`
	NegativePrompt    string       `json:"negative_prompt"`
	Width             int          `json:"width"`
	Height            int          `json:"height"`
	Seed              int64        `json:"seed"`
	VideoFrames       int          `json:"video_frames"`
	FPS               int          `json:"fps"`
	Strength          float64      `json:"strength"` // of the given frames: 1 keeps them as they are
	SampleParams      SampleParams `json:"sample_params"`
	HighNoise         *HighNoise   `json:"high_noise_sample_params,omitempty"`
	VAETilingParams   Tiling       `json:"vae_tiling_params"`
	OutputFormat      string       `json:"output_format"`
	OutputCompression int          `json:"output_compression"` // quality of the pictures, 1 to 100
	Preview           string       `json:"preview,omitempty"`
	PreviewInterval   int          `json:"preview_interval,omitempty"`
	LoRA              []LoRA       `json:"lora,omitempty"`
	InitImage         string       `json:"init_image,omitempty"` // the first frame, base64
	EndImage          string       `json:"end_image,omitempty"`  // the last frame
	Hires             *Hires       `json:"hires,omitempty"`
}

// Hires is a second pass: the unfinished video of the first one is made larger and gets a few more steps.
type Hires struct {
	Enabled      bool      `json:"enabled"`
	Upscaler     string    `json:"upscaler"` // the file's name without .safetensors, in --hires-upscalers-dir
	Scale        float64   `json:"scale"`
	Steps        int       `json:"steps"`
	CustomSigmas []float64 `json:"custom_sigmas"`
}

// Progress is the job's progress snapshot.
type Progress struct {
	Stage     string `json:"stage"`
	Detail    string `json:"detail"`
	Pass      int    `json:"pass"`
	Completed *int   `json:"completed"`
	Total     *int   `json:"total"`
	Unit      string `json:"unit"`
	ElapsedMs int64  `json:"elapsed_ms"`
}

// Preview is the latest preview frame.
type Preview struct {
	Pass       int    `json:"pass"`
	Step       int    `json:"step"`
	TotalSteps int    `json:"total_steps"`
	B64        string `json:"b64_json"`
}

// Image is one result picture.
type Image struct {
	Index int    `json:"index"`
	B64   string `json:"b64_json"`
}

// Result holds the finished pictures.
type Result struct {
	OutputFormat string  `json:"output_format"`
	Images       []Image `json:"images"`
	Media        []Media `json:"media"`    // of a script job (SubmitScript)
	B64          string  `json:"b64_json"` // of a video job: the whole file
}

// Media is one file a script returned.
type Media struct {
	Name  string `json:"name"`
	MIME  string `json:"mime_type"`
	B64   string `json:"b64_json"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// Job is GET /sdcpp/v1/jobs/{id}.
type Job struct {
	ID            string          `json:"id"`
	Status        string          `json:"status"` // queued, generating, completed, failed, cancelled
	Created       int64           `json:"created"`
	Started       *int64          `json:"started"`
	Completed     *int64          `json:"completed"`
	QueuePosition int             `json:"queue_position"`
	Progress      *Progress       `json:"progress"`
	Preview       *Preview        `json:"preview"`
	Result        *Result         `json:"result"`
	Error         json.RawMessage `json:"error"`
}

// Done reports whether the job has finished one way or another.
func (j *Job) Done() bool {
	return j.Status == "completed" || j.Status == "failed" || j.Status == "cancelled"
}

// Client calls one sd-server.
type Client struct {
	Base string
	HTTP *http.Client
}

// New returns a client for the server at base, e.g. http://127.0.0.1:7651.
func New(base string) *Client {
	return &Client{Base: base, HTTP: &http.Client{Timeout: 60 * time.Second}}
}

func (c *Client) call(method, path string, in, out any) error {
	var body io.Reader
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, c.Base+path, body)
	if err != nil {
		return err
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	r, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer r.Body.Close()
	data, err := io.ReadAll(r.Body)
	if err != nil {
		return err
	}
	if r.StatusCode >= 300 {
		var e struct {
			Error any `json:"error"`
		}
		if json.Unmarshal(data, &e) == nil && e.Error != nil {
			return fmt.Errorf("sd-server %s %s: %d: %v", method, path, r.StatusCode, e.Error)
		}
		return fmt.Errorf("sd-server %s %s: %d", method, path, r.StatusCode)
	}
	if out != nil {
		return json.Unmarshal(data, out)
	}
	return nil
}

// LoRAPath is how sd-server names the LoRA file: by its plain name in the first LoRA folder, with a folder id in
// front ("@id/name") in the others.
func (c *Client) LoRAPath(file string) (string, error) {
	var r struct {
		LoRAs []struct {
			Path string `json:"path"`
		} `json:"loras"`
	}
	if err := c.call(http.MethodGet, "/sdcpp/v1/capabilities", nil, &r); err != nil {
		return "", err
	}
	found := ""
	for _, l := range r.LoRAs {
		if l.Path == file {
			return file, nil
		}
		if id, name, ok := strings.Cut(l.Path, "/"); ok && name == file && strings.HasPrefix(id, "@") && found == "" {
			found = l.Path
		}
	}
	if found == "" {
		return "", fmt.Errorf("the engine does not see the LoRA %s", file)
	}
	return found, nil
}

// SubmitImage queues an image job and returns its id.
func (c *Client) SubmitImage(req *ImageRequest) (string, error) {
	return c.submit("/sdcpp/v1/img_gen", req)
}

// SubmitVideo queues a video job and returns its id.
func (c *Client) SubmitVideo(req *VideoRequest) (string, error) {
	return c.submit("/sdcpp/v1/vid_gen", req)
}

func (c *Client) submit(path string, req any) (string, error) {
	var r struct {
		ID string `json:"id"`
	}
	if err := c.call(http.MethodPost, path, req, &r); err != nil {
		return "", err
	}
	if r.ID == "" {
		return "", fmt.Errorf("sd-server returned no job id")
	}
	return r.ID, nil
}

// SubmitScript queues a DGL script with the picture (base64) as its input "img" and returns the job's id.
func (c *Client) SubmitScript(source, img string) (string, error) {
	return c.SubmitInputs(source, map[string]string{"img": img})
}

// SubmitInputs queues a DGL script with files (base64) as its inputs.
func (c *Client) SubmitInputs(source string, files map[string]string) (string, error) {
	inputs := map[string]any{}
	for name, b64 := range files {
		inputs[name] = map[string]string{"type": "bytes", "value": b64}
	}
	return c.submit("/sdcpp/v1/dgl/jobs", map[string]any{"source": source, "inputs": inputs})
}

// Job returns the job's current state.
func (c *Client) Job(id string) (*Job, error) {
	var j Job
	if err := c.call(http.MethodGet, "/sdcpp/v1/jobs/"+url.PathEscape(id), nil, &j); err != nil {
		return nil, err
	}
	return &j, nil
}

// Cancel asks the server to stop the job; sampling stops at the end of the current step.
func (c *Client) Cancel(id string) error {
	return c.call(http.MethodPost, "/sdcpp/v1/jobs/"+url.PathEscape(id)+"/cancel", nil, nil)
}
