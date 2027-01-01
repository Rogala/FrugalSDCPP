package convert

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"frugalsdcpp/internal/convrot"
	st "frugalsdcpp/internal/safetensors"
)

// Format names a module's storage format.
func moduleFormat(f *st.File, module string) (string, error) {
	cq, ok := f.ByName[module+".comfy_quant"]
	if !ok {
		return "float", nil
	}
	raw, err := f.Read(cq)
	if err != nil {
		return "", err
	}
	cfg := string(raw)
	switch {
	case strings.Contains(cfg, `"int8_tensorwise"`):
		return "int8", nil
	case strings.Contains(cfg, `"convrot_w4a4"`):
		return "w4a4", nil
	case strings.Contains(cfg, `"nvfp4"`):
		return "nvfp4", nil
	case strings.Contains(cfg, "float8"):
		return "float", nil
	}
	return "", fmt.Errorf("%s: unsupported format %s", module, cfg)
}

func convrotGroup(f *st.File, module string) int {
	cq, ok := f.ByName[module+".comfy_quant"]
	if !ok {
		return 0
	}
	raw, _ := f.Read(cq)
	cfg := string(raw)
	if !strings.Contains(cfg, `"convrot": true`) && !strings.Contains(cfg, "convrot_w4a4") {
		return 0
	}
	g := 256
	if i := strings.Index(cfg, `"convrot_groupsize":`); i >= 0 {
		fmt.Sscanf(strings.TrimSpace(cfg[i+len(`"convrot_groupsize":`):]), "%d", &g)
	}
	return g
}

// DequantWeight returns the logical (unrotated) float32 weight [out, in] of a linear
// module in any format the converter reads or writes.
func DequantWeight(f *st.File, module string) ([]float32, int64, int64, error) {
	w, ok := f.ByName[module+".weight"]
	if !ok || len(w.Shape) != 2 {
		return nil, 0, 0, fmt.Errorf("%s: no 2D weight", module)
	}
	format, err := moduleFormat(f, module)
	if err != nil {
		return nil, 0, 0, err
	}
	out := w.Shape[0]
	switch format {
	case "float":
		v, err := sourceWeight(f, step{src: w})
		return v, out, w.Shape[1], err
	case "nvfp4":
		return dequantNVFP4(f, w)
	}
	raw, err := f.Read(w)
	if err != nil {
		return nil, 0, 0, err
	}
	s, ok := f.ByName[module+".weight_scale"]
	if !ok {
		return nil, 0, 0, fmt.Errorf("%s: missing weight_scale", module)
	}
	sraw, err := f.Read(s)
	if err != nil {
		return nil, 0, 0, err
	}
	scale, err := st.ToFloat32(s.DType, sraw)
	if err != nil {
		return nil, 0, 0, err
	}
	in := w.Shape[1]
	if format == "w4a4" {
		in *= 2
	}
	if int64(len(scale)) != out && len(scale) != 1 {
		return nil, 0, 0, fmt.Errorf("%s: %d scales for %d rows", module, len(scale), out)
	}
	res := make([]float32, out*in)
	group := convrotGroup(f, module)
	for r := int64(0); r < out; r++ {
		sc := scale[0]
		if len(scale) > 1 {
			sc = scale[r]
		}
		row := res[r*in : (r+1)*in]
		if format == "w4a4" {
			packed := raw[r*in/2 : (r+1)*in/2]
			for i := range row {
				row[i] = float32(convrot.DecodeW4(packed, i)) * sc
			}
		} else {
			for i := range row {
				row[i] = float32(int8(raw[r*in+int64(i)])) * sc
			}
		}
		if group > 1 {
			convrot.Rotate(row, group)
		}
	}
	return res, out, in, nil
}

// LinearModules lists the modules with a 2D weight, in file order.
func LinearModules(f *st.File) []string {
	var mods []string
	for _, t := range f.Tensors {
		if strings.HasSuffix(t.Name, ".weight") && len(t.Shape) == 2 {
			mods = append(mods, moduleOf(t.Name))
		}
	}
	return mods
}

// Summary tells what a model file holds, for listing it.
type Summary struct {
	Format string // bf16, fp16, fp32, fp8, nvfp4, int8, int4, mixed (int8 + int4), or a mix like "fp8+bf16"
	Layers int    // linear layers (2D weights)
	// Arch is the same for every file of one architecture, whatever its format or name: a hash of the linear
	// layers' names (without the "model.diffusion_model." prefix). The UI finds renamed files of a model by it.
	Arch string
	// Sign tells apart what Arch cannot: "<Arch>-<width>" for transformers, where width is the most common length of
	// the 1-D weights (norms), which no quantization changes (Qwen3 4B and 8B have the same layers); "v<hash>" of all
	// names and shapes for VAEs, which are mostly convolutions. doc/model-rules/signs.py computes the same.
	Sign string
	// Some models share a sign. Shapes of the input or output layer tell FLUX.1 Fill and Canny / Depth from dev and
	// Wan 2.2 14B for pictures from the one for text, keyframes_abs_pos_embedding is only in LTX 2.5, not in 2.3, and Mark,
	// the first numbers of a VAE's last bias, tells FLUX.1's VAE from SD 3.5's and Qwen-Image's from Wan's: the same layers,
	// other weights.
	Shapes map[string][]int64
	Mark   []float64
}

// extrasOf fills Shapes and Mark.
func extrasOf(f *st.File, s *Summary) {
	for _, name := range []string{"img_in.weight", "final_layer.adaln_proj.linear.weight", "patch_embedding.weight", "keyframes_abs_pos_embedding"} {
		for _, p := range layerPrefixes {
			if t := f.ByName[p+name]; t != nil {
				if s.Shapes == nil {
					s.Shapes = map[string][]int64{}
				}
				s.Shapes[name] = t.Shape
			}
		}
	}
	if !strings.HasPrefix(s.Sign, "v") {
		return
	}
	for _, name := range []string{"decoder.conv_out.bias", "decoder.head.2.bias"} {
		t := f.ByName[name]
		if t == nil {
			continue
		}
		data, err := f.Read(t)
		if err != nil {
			return
		}
		v, err := st.ToFloat32(t.DType, data)
		if err != nil || len(v) < 3 {
			return
		}
		for _, x := range v[:3] {
			s.Mark = append(s.Mark, float64(x))
		}
		return
	}
}

// layerPrefixes stand before the layers' names in some files of a model and not in others.
var layerPrefixes = []string{"", "model.diffusion_model.", "diffusion_model.", "net."}

// SignOf returns the sign of f (see Summary.Sign).
func SignOf(f *st.File) string {
	var all []string
	linear, conv, widths := 0, 0, map[int64]int{}
	for _, t := range f.Tensors {
		dims := make([]string, len(t.Shape))
		for i, d := range t.Shape {
			dims[i] = strconv.FormatInt(d, 10)
		}
		all = append(all, t.Name+" "+strings.Join(dims, ","))
		weight := strings.HasSuffix(t.Name, ".weight")
		switch {
		case weight && len(t.Shape) == 1:
			widths[t.Shape[0]]++
		case weight && len(t.Shape) == 2:
			linear++
		case len(t.Shape) == 4 || len(t.Shape) == 5:
			conv++
		}
	}
	if conv > linear {
		sort.Strings(all)
		h := sha256.Sum256([]byte(strings.Join(all, "\n")))
		return "v" + hex.EncodeToString(h[:5])
	}
	var width int64
	for w, n := range widths {
		if n > widths[width] || (n == widths[width] && w > width) {
			width = w
		}
	}
	return archOf(LinearModules(f)) + "-" + strconv.FormatInt(width, 10)
}

// archOf hashes the sorted layer names of mods.
func archOf(mods []string) string {
	names := make([]string, 0, len(mods))
	for _, m := range mods {
		for _, p := range layerPrefixes {
			m = strings.TrimPrefix(m, p)
		}
		names = append(names, m)
	}
	sort.Strings(names)
	h := sha256.Sum256([]byte(strings.Join(names, "\n")))
	return hex.EncodeToString(h[:5])
}

// Describe reads the header of the file at path and names its storage format.
func Describe(path string) (Summary, error) {
	f, err := st.Open(path)
	if err != nil {
		return Summary{}, err
	}
	defer f.Close()
	mods := LinearModules(f)
	bytes := map[string]int64{}
	for _, m := range mods {
		format, err := moduleFormat(f, m)
		if err != nil {
			format = "other"
		}
		w := f.ByName[m+".weight"]
		if format == "float" {
			format = map[string]string{"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8", "F8_E5M2": "fp8"}[w.DType]
			if format == "" {
				format = strings.ToLower(w.DType)
			}
		}
		bytes[format] += w.Size
	}
	s := Summary{Layers: len(mods), Arch: archOf(mods), Sign: SignOf(f)}
	extrasOf(f, &s)
	switch {
	// int4 keeps a few layers in int8 (int8Only): 91 % of the weights are int4 in Anima, 97 % in FLUX 3; mixed has 48-67 %.
	case bytes["w4a4"] > 0 && 2*bytes["w4a4"]*5 > (2*bytes["w4a4"]+bytes["int8"])*4:
		s.Format = "int4"
	case bytes["int8"] > 0 && bytes["w4a4"] > 0:
		s.Format = "mixed"
	case bytes["int8"] > 0:
		s.Format = "int8"
	case bytes["w4a4"] > 0:
		s.Format = "int4"
	default:
		var top, second string
		for k, n := range bytes {
			if top == "" || n > bytes[top] {
				top, second = k, top
			} else if second == "" || n > bytes[second] {
				second = k
			}
		}
		s.Format = top
		if second != "" && bytes[second]*5 > bytes[top] { // a real second format, not a few leftover layers
			s.Format = top + "+" + second
		}
	}
	// NVFP4 layers are named even when they are few by size: stable-diffusion.cpp cannot load them, so the file has
	// to be converted first (Comfy-Org's qwen_3_4b_fp8_mixed: 201 of 390 layers, beta test 2026-12-19).
	if bytes["nvfp4"] > 0 && !strings.Contains(s.Format, "nvfp4") {
		s.Format += "+nvfp4"
	}
	return s, nil
}
