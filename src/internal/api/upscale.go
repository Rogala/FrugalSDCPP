package api

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/png" // the page sends PNG
	"net/http"
	"path/filepath"

	"frugalsdcpp/internal/console"
	"frugalsdcpp/internal/upscale"
)

// UpscaleRequest is one picture to enlarge. Kind and File name the net: "upscale_models" (ESRGAN, MoSR) or
// "diffusion_models" (SeedVR2 and RelayVSR, with their VAE).
type UpscaleRequest struct {
	Image string `json:"image"` // data: URL of a PNG
	Kind  string `json:"kind"`
	File  string `json:"file"`
	VAE   string `json:"vae"`
	Scale int    `json:"scale"` // 2 or 4
	Seed  int64  `json:"seed"`
}

// maxUpscaled is the longest side of the result: the engine returns at most 64 MiB of PNG.
const maxUpscaled = 4096

func (s *Server) upscale(w http.ResponseWriter, r *http.Request) {
	if !s.ready(w) || !s.notDuringVideo(w) {
		return
	}
	var q UpscaleRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<20)).Decode(&q); err != nil {
		httpError(w, http.StatusBadRequest, err)
		return
	}
	bad := func(err error) { httpError(w, http.StatusBadRequest, err) }
	img := stripDataURL(q.Image)
	size, _, err := image.DecodeConfig(base64.NewDecoder(base64.StdEncoding, bytes.NewReader([]byte(img))))
	if err != nil {
		bad(errors.New("Upscale needs a PNG picture"))
		return
	}
	job := upscale.Job{From: size.Width, Width: size.Width * q.Scale, Height: size.Height * q.Scale, Seed: q.Seed}
	if q.Scale != 2 && q.Scale != 4 || max(job.Width, job.Height) > maxUpscaled {
		bad(errors.New("the scale is 2 or 4, and the result at most 4096 pixels long"))
		return
	}
	if q.Kind != "upscale_models" && q.Kind != "diffusion_models" {
		bad(errors.New("unknown kind of file"))
		return
	}
	dirs := s.Engine.Config().Dirs
	if job.Model, err = dirs.Find(q.Kind, q.File); err != nil {
		bad(err)
		return
	}
	job.Kind, job.Factor = upscale.Read(job.Model)
	switch {
	case q.Kind == "upscale_models" && (job.Kind == upscale.ESRGAN || job.Kind == upscale.MoSR):
	case q.Kind == "diffusion_models" && upscale.VAEOf(job.Kind) != "":
		if job.VAE, err = dirs.Find("vae", q.VAE); err != nil {
			bad(err)
			return
		}
		if upscale.Kind(job.VAE) != upscale.VAEOf(job.Kind) {
			bad(errors.New(q.VAE + ": this VAE belongs to another model"))
			return
		}
		if job.Factor != 0 && job.Factor != q.Scale {
			bad(fmt.Errorf("%s enlarges by %d only", q.File, job.Factor))
			return
		}
		// Always in parts: the whole VAE at 1024x1024 took 15.6 GB of RAM (i5-12400, 2026-12-25).
		job.Tile = 640               // 1024 in 2 x 2 parts
		if s.Engine.State().Tiling { // a small graphics card
			job.Tile = 256
		}
	default:
		bad(errors.New(q.File + ": the engine cannot enlarge pictures with this file"))
		return
	}
	if s.quant.Busy() {
		httpError(w, http.StatusConflict, errors.New("a quantization job is running; generate when it is done"))
		return
	}
	crashes, _ := s.Engine.Crashes()
	console.Job("upscale %dx%d to %dx%d, %s", size.Width, size.Height, job.Width, job.Height, filepath.Base(job.Model))
	id, err := s.Client.SubmitScript(job.Script(), img)
	if err != nil {
		httpError(w, http.StatusBadGateway, err)
		return
	}
	s.jobMu.Lock()
	s.lastJob, s.halted, s.crashes, s.refs = id, "", crashes, false
	s.jobMu.Unlock()
	writeJSON(w, map[string]string{"id": id})
}
