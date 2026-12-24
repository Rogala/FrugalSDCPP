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
}

// Tiling switches VAE tiling for one job.
type Tiling struct {
	Enabled bool `json:"enabled"`
}

// LoRA is one entry of the job's LoRA list; Path is relative to --lora-model-dir.
type LoRA struct {
	Path       string  `json:"path"`
	Multiplier float64 `json:"multiplier"`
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
	var r struct {
		ID string `json:"id"`
	}
	if err := c.call(http.MethodPost, "/sdcpp/v1/img_gen", req, &r); err != nil {
		return "", err
	}
	if r.ID == "" {
		return "", fmt.Errorf("sd-server returned no job id")
	}
	return r.ID, nil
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
