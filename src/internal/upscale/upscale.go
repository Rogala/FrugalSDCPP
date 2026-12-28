// Package upscale recognises the files the engine can enlarge pictures with, whatever their names, and writes the engine's
// scripts for them. A .pth file is a Python pickle, which can hold any code: nothing here (nor in the engine) runs it, only
// the names of the layers are looked for in its bytes.
package upscale

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	st "frugalsdcpp/internal/safetensors"
)

// What a file is.
const (
	ESRGAN     = "esrgan"
	MoSR       = "mosr"
	SeedVR2    = "seedvr2"     // the model that redraws the details, in diffusion_models
	SeedVR2VAE = "seedvr2_vae" // its VAE, in vae
	// RelayVSR redraws the details too. Each factor has a model and a VAE of its own, so it is part of the name.
	RelayX2    = "relayvsr_x2"
	RelayX4    = "relayvsr_x4"
	RelayX2VAE = "relayvsr_x2_vae"
	RelayX4VAE = "relayvsr_x4_vae"
	// RelayRaw is the authors' own file: the engine reads it only after the converter (its two norms have another shape).
	RelayRaw = "relayvsr_raw"
)

// VAEOf returns the kind of the VAE a model of diffusion_models needs; "" when kind is not such a model.
func VAEOf(kind string) string {
	switch kind {
	case SeedVR2, RelayX2, RelayX4:
		return kind + "_vae"
	}
	return ""
}

// Kind tells what the file at path is; "" when the engine cannot enlarge with it.
func Kind(path string) string { k, _ := Read(path); return k }

// Read is Kind with the factor the net enlarges by (0 for SeedVR2, which takes any).
func Read(path string) (kind string, factor int) {
	if strings.EqualFold(filepath.Ext(path), ".pth") {
		b, err := pickle(path)
		if err != nil {
			return "", 0
		}
		return kindOfPickle(b)
	}
	f, err := st.Open(path)
	if err != nil {
		return "", 0
	}
	defer f.Close()
	return kindOfTensors(f)
}

func kindOfTensors(f *st.File) (string, int) {
	for _, p := range []string{"", "model.diffusion_model.", "diffusion_model."} {
		if f.ByName[p+"vid_in.proj.weight"] != nil && f.ByName[p+"positive_conditioning"] != nil {
			return SeedVR2, 0
		}
		// Under ComfyUI's names or the authors' own. The first convolution takes blocks of 4 x factor pixels in 3 colours.
		for _, x := range [][2]string{{"lq_proj_in.conv1.weight", "positive_conditioning"}, {"lq_proj.conv1.weight", "prompt_embeds"}} {
			if t := f.ByName[p+x[0]]; t != nil && f.ByName[p+x[1]] != nil && len(t.Shape) == 4 {
				if n := f.ByName[p+"lq_proj.norm1.weight"]; n != nil && len(n.Shape) > 1 {
					return RelayRaw, 0
				}
				switch t.Shape[1] {
				case 3 * 8 * 8:
					return RelayX2, 2
				case 3 * 16 * 16:
					return RelayX4, 4
				}
			}
		}
	}
	if f.ByName["condition_encoder.projection.weight"] != nil && f.ByName["residual_projection.weight"] != nil {
		var c struct {
			Factor int `json:"upscale_factor"`
		}
		_ = json.Unmarshal([]byte(f.Metadata["config"]), &c) // the engine reads the factor there too, and nowhere else
		switch c.Factor {
		case 2:
			return RelayX2VAE, 2
		case 4:
			return RelayX4VAE, 4
		}
		return "", 0
	}
	for _, p := range []string{"", "first_stage_model.", "vae."} {
		if f.ByName[p+"encoder.conv_out.bias"] != nil && f.ByName[p+"decoder.up_blocks.0.upsamplers.0.upscale_conv.weight"] != nil {
			return SeedVR2VAE, 0
		}
	}
	return kindOf(func(name string) int {
		if f.ByName[name] != nil {
			return 1
		}
		return 0
	}, func(name string) (out, in int) {
		if t := f.ByName[name]; len(t.Shape) == 4 {
			return int(t.Shape[0]), int(t.Shape[1])
		}
		return 0, 0
	})
}

// kindOf: count tells how many times a layer is in the file, conv the output and input channels of a convolution. The first
// one must take a picture of 3 channels (RealESRGAN x2plus takes 12, which the engine does not make).
func kindOf(count func(string) int, conv func(string) (out, in int)) (string, int) {
	rgb := func(n string) bool { _, in := conv(n); return in == 3 }
	has := func(n string) bool { return count(n) > 0 }
	// "gps" and "dys" upsamplers of MoSR have other layers and are not read.
	if first := "gblocks.0.weight"; has(first) && has("gblocks.1.fc1.weight") && has("gblocks.1.conv.weight") && has("upsampler.0.weight") {
		out, _ := conv("upsampler.0.weight") // 3 colours x factor x factor
		for _, k := range []int{2, 3, 4} {
			if count(first) == 1 && rgb(first) && out == 3*k*k {
				return MoSR, k
			}
		}
		return "", 0
	}
	for _, x := range []struct{ first, body, up, up2 string }{
		{"conv_first.weight", "body.0.rdb1.conv1.weight", "conv_up1.weight", "conv_up2.weight"},
		{"model.0.weight", "model.1.sub.0.RDB1.conv1.0.weight", "model.3.weight", "model.6.weight"},
	} {
		// Twice: the file holds two copies of the net (params and params_ema), the engine refuses it. Without the
		// upsampling layer it cleans a picture but does not enlarge it.
		if count(x.first) == 1 && has(x.body) && has(x.up) && rgb(x.first) {
			if has(x.up2) {
				return ESRGAN, 4
			}
			return ESRGAN, 2
		}
	}
	return "", 0
}

// maxPickle is enough for the list of layers, which comes before the weights.
const maxPickle = 4 << 20

// pickle returns the bytes with the list of layers: data.pkl of the zip PyTorch writes since 1.6, or the start of an older file.
func pickle(path string) ([]byte, error) {
	if z, err := zip.OpenReader(path); err == nil {
		defer z.Close()
		for _, f := range z.File {
			if strings.HasSuffix(f.Name, "/data.pkl") || f.Name == "data.pkl" {
				r, err := f.Open()
				if err != nil {
					return nil, err
				}
				defer r.Close()
				return io.ReadAll(io.LimitReader(r, maxPickle))
			}
		}
		return nil, os.ErrNotExist
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return io.ReadAll(io.LimitReader(f, maxPickle))
}

// The shape of a convolution in a pickle: "(", four one-byte numbers, "t".
var convShape = regexp.MustCompile(`(?s)\(K(.)K(.)K.K.t`)

func kindOfPickle(b []byte) (string, int) {
	at := func(name string) []byte { // BINUNICODE: "X", the length, the text
		return append(binary.LittleEndian.AppendUint32([]byte("X"), uint32(len(name))), name...)
	}
	return kindOf(func(name string) int { return bytes.Count(b, at(name)) }, func(name string) (out, in int) {
		i := bytes.Index(b, at(name))
		if i < 0 {
			return 0, 0
		}
		m := convShape.FindSubmatch(b[i:min(len(b), i+600)])
		if m == nil {
			return 0, 0
		}
		return int(m[1][0]), int(m[2][0])
	})
}
