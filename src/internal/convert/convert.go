// Package convert converts a safetensors model into ComfyUI-compatible convrot
// quantized weights (int8_tensorwise + convrot, or convrot_w4a4), streaming one
// tensor at a time.
package convert

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"frugalsdcpp/internal/convrot"
	st "frugalsdcpp/internal/safetensors"
)

// Mode selects the target precision.
type Mode string

const (
	ModeInt8  Mode = "int8"  // every eligible linear layer in int8
	ModeInt4  Mode = "int4"  // every eligible linear layer in convrot_w4a4
	ModeMixed Mode = "mixed" // feed-forward / MLP layers in int4, the rest in int8
)

// DefaultExclude matches layers kept in floating point: embeddings, the input/output
// projections and normalization layers. It mirrors the layers Comfy-Org keeps in
// float in its own int8 convrot releases. It also keeps Anima's small LLM adapter in float:
// its author warns that it holds much of the prompt knowledge. FLUX.3's emb_in.* and ref_time_in are its
// img_in and time_in under other names. T5's shared.weight is its token embedding (the same as embed_tokens);
// the layer itself is called just "shared".
// lq_proj reads the small picture in RelayVSR. head and time_projection are Wan's output and time layers.
// The engine builds LTX-2.3's output layers (model.diffusion_model.(audio_)proj_out) and its eight adaln_single.linear in float
// and stops when they are int8.
const DefaultExclude = `(?i)(embed|final_layer|lm_head|norm|^proj_out|^model\.diffusion_model\.(audio_)?proj_out|adaln_single\.linear|^img_in|^emb_in|^txt_in|^time_in|^ref_time_in|^vector_in|^guidance_in|^x_embedder|^context_embedder|modulation_out|llm_adapter|^shared(\.|$)|^lq_proj|^head\.|^time_projection)`

// int8Only matches layers that stay in int8 in the mixed and int4 modes because int4 breaks the picture.
// Anima's per-block adaLN modulation in int4 washes out colors and changes the style (measured 2026-12-12,
// work/bench/office/out/anima-grid-noadaln.png). The pattern is specific to that naming so the files of the
// other models (Z-Image adaLN_modulation.N, FLUX.2 *_mod) do not change. FLUX.3's shared stream modulations
// (early_/single_stream_modulations.*) are the same kind of layer and stay int8 too.
// Qwen-Image's img_mod / txt_mod in int4 turn faces and cloth into a mosaic; in int8 the picture is as clean as int8
// (RTX 5060, 2026-12-29, Qwen-Image-Edit 2511: 13.7 GB instead of 10.3).
var int8Only = regexp.MustCompile(`(?i)(adaln_modulation_(self_attn|cross_attn|mlp)\.|_stream_modulations\.|^transformer_blocks\.\d+\.(img|txt)_mod\.\d+$)`)

// qwenImageAttention matches the attention layers of the picture in Qwen-Image's blocks. In int4 they leave a mosaic, like
// strokes of paint, at 40 steps; in int8, with the text's attention still in int4, the picture is as clean as int8
// (RTX 5060, 2026-12-30, Qwen-Image-Edit 2511: 14.8 GB instead of 13.7).
var qwenImageAttention = regexp.MustCompile(`^(transformer_blocks\.\d+)\.attn\.(to_q|to_k|to_v|to_out\.0)$`)

// staysInt8 tells whether layer m of f keeps int8 in the mixed and int4 modes. Qwen-Image 2.1 has attention layers of the
// same names but no img_mod in its blocks; its int4 is clean and does not change.
func staysInt8(f *st.File, m string) bool {
	if int8Only.MatchString(m) {
		return true
	}
	if x := qwenImageAttention.FindStringSubmatch(m); x != nil {
		_, ok := f.ByName[x[1]+".img_mod.1.weight"]
		return ok
	}
	return false
}

// mlpPattern selects feed-forward layers for ModeMixed.
// FLUX.3 names them mlp_in / mlp_out, T5 DenseReluDense (without it a mixed T5 was the same as int8).
var mlpPattern = regexp.MustCompile(`(?i)(feed_forward|\.mlp\.|\.mlp_(in|out)(\.|$)|\.ffn\.|\.ff\.|_mlp\.|\.DenseReluDense\.)`)

// layerGroup returns the convrot group of a layer: the wanted one, or for a wide layer it does not divide the largest that
// does (Boogu's 3360 takes 16, as in ComfyUI's own int8 file). 0: the layer stays in float. Narrow layers and those of
// the vision encoders are small and stay as they were.
func layerGroup(module string, in int64, want int) int {
	if in%int64(want) == 0 {
		return want
	}
	if in < 2048 || strings.Contains(module, "visual.") {
		return 0
	}
	for g := want / 4; g >= 16; g /= 4 {
		if in%int64(g) == 0 {
			return g
		}
	}
	return 0
}

// Options configures a conversion.
type Options struct {
	Mode    Mode
	Group   int            // convrot group size, 256 by default
	Exclude *regexp.Regexp // layers matching it stay in float
	Log     func(format string, args ...any)
	// Progress, if set, is called after each tensor with the source bytes done and in all.
	Progress func(done, total int64)
	// Canceled, if set, is asked after each tensor; true stops the conversion with ErrCanceled.
	Canceled func() bool
}

// ErrCanceled is returned when Options.Canceled or the progress function of Compare asked to stop.
var ErrCanceled = errors.New("canceled")

// quantizedSuffixes are tensors of an already-quantized source module that are replaced.
// The older ComfyUI "scaled_fp8" files (FLUX.1 Kontext from Comfy-Org) name them scale_weight and scale_input.
var sourceQuantSuffixes = []string{".weight_scale", ".comfy_quant", ".input_scale", ".weight_scale_2", ".scale_weight", ".scale_input"}

// fp8Scale finds the scale of an fp8 weight: weight_scale, or scale_weight in the older scaled_fp8 files.
func fp8Scale(f *st.File, module string) (*st.Tensor, bool) {
	if sc, ok := f.ByName[module+".weight_scale"]; ok {
		return sc, true
	}
	sc, ok := f.ByName[module+".scale_weight"]
	return sc, ok
}

type moduleKind int

const (
	keep moduleKind = iota
	toInt8
	toInt4
	toBF16 // NVFP4 layers that stay in float are expanded to BF16
	toOnes // a tensor the source lacks, written as ones (missingNorm)
)

type step struct {
	module string // module name for quantized layers, "" for copied tensors
	kind   moduleKind
	src    *st.Tensor // the weight (quantized) or the tensor to copy
	out    int64
	in     int64
	nvfp4  bool         // the source weight is ComfyUI NVFP4 (sd.cpp cannot load it as is)
	group  int          // convrot group of a quantized layer
	parts  []*st.Tensor // a layer joined from several weights (fuse.go); src is the first of them
}

// Stats summarizes a conversion.
type Stats struct {
	Int8Layers, Int4Layers, KeptTensors int
	InBytes, OutBytes                   int64
	Elapsed                             time.Duration
}

// inBytes is the size of what a step reads.
func (s step) inBytes() int64 {
	if s.parts == nil {
		return s.src.Size
	}
	var n int64
	for _, t := range s.parts {
		n += t.Size
	}
	return n
}

func moduleOf(name string) string { return strings.TrimSuffix(name, ".weight") }

// sourceWeight returns the float32 weight of a module, dequantizing ComfyUI fp8 scaled
// weights (F8_E4M3 + scalar or per-row weight_scale) and NVFP4 weights.
func sourceWeight(f *st.File, s step) ([]float32, error) {
	if s.parts != nil {
		return fusedWeight(f, s.parts)
	}
	if s.nvfp4 {
		w, _, _, err := dequantNVFP4(f, s.src)
		return w, err
	}
	t := s.src
	raw, err := f.Read(t)
	if err != nil {
		return nil, err
	}
	w, err := st.ToFloat32(t.DType, raw)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", t.Name, err)
	}
	if t.DType != "F8_E4M3" {
		return w, nil
	}
	sc, ok := fp8Scale(f, moduleOf(t.Name))
	if !ok {
		return w, nil
	}
	sraw, err := f.Read(sc)
	if err != nil {
		return nil, err
	}
	scale, err := st.ToFloat32(sc.DType, sraw)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", sc.Name, err)
	}
	out := t.Shape[0]
	in := int64(len(w)) / out
	switch int64(len(scale)) {
	case 1:
		for i := range w {
			w[i] *= scale[0]
		}
	case out:
		for r := int64(0); r < out; r++ {
			for i := r * in; i < (r+1)*in; i++ {
				w[i] *= scale[r]
			}
		}
	default:
		return nil, fmt.Errorf("%s: unsupported fp8 weight_scale shape %v", sc.Name, sc.Shape)
	}
	return w, nil
}

// missingNorm returns the final norm that ComfyUI's Mistral Small file for FLUX.2 leaves out together with the last ten
// layers, or nil. FLUX.2 takes the states of the layers before it, so its values are never used, but stable-diffusion.cpp
// does not load the file without it. Checked with a picture (2026-12-25): the prompt is followed.
func missingNorm(f *st.File) *step {
	embed, last := f.ByName["model.embed_tokens.weight"], f.ByName["model.layers.29.input_layernorm.weight"]
	if embed == nil || last == nil || len(embed.Shape) != 2 || embed.Shape[1] != 5120 ||
		f.ByName["model.norm.weight"] != nil || f.ByName["model.layers.30.input_layernorm.weight"] != nil {
		return nil
	}
	return &step{module: "model.norm", kind: toOnes, src: &st.Tensor{}, out: embed.Shape[1]}
}

// plan decides what happens to every tensor of the source file.
func plan(f *st.File, opt Options) ([]step, error) {
	var steps []step
	skip := map[string]bool{}
	for _, t := range f.Tensors {
		if !strings.HasSuffix(t.Name, ".weight") {
			continue
		}
		m := moduleOf(t.Name)
		nvfp4 := false
		if cq, ok := f.ByName[m+".comfy_quant"]; ok {
			raw, err := f.Read(cq)
			if err != nil {
				return nil, err
			}
			switch cfg := string(raw); {
			case strings.Contains(cfg, "float8"):
			case strings.Contains(cfg, `"nvfp4"`):
				nvfp4 = true
			default:
				return nil, fmt.Errorf("%s: source is already quantized (%s); convert from a bf16/fp16/fp8/nvfp4 file instead", m, cfg)
			}
		}
		if len(t.Shape) != 2 {
			continue
		}
		out, in := t.Shape[0], t.Shape[1]
		if nvfp4 {
			in *= 2
		}
		markReplaced := func() {
			skip[t.Name] = true
			for _, s := range sourceQuantSuffixes {
				skip[m+s] = true
			}
		}
		group := layerGroup(m, in, opt.Group)
		eligible := !opt.Exclude.MatchString(m) && group > 0 && out >= 16
		switch t.DType {
		case "BF16", "F16", "F32", "F8_E4M3":
		case "U8":
			eligible = eligible && nvfp4
		default:
			eligible = false
		}
		// A layer of an older scaled_fp8 file that stays in float is expanded to BF16: sd.cpp does not read
		// scale_weight, so an fp8 weight left as it is would lose its scale.
		_, legacy := f.ByName[m+".scale_weight"]
		legacy = legacy && t.DType == "F8_E4M3"
		if !eligible {
			if nvfp4 || legacy {
				markReplaced()
				steps = append(steps, step{module: m, kind: toBF16, src: t, out: out, in: in, nvfp4: nvfp4})
			}
			continue
		}
		kind := toInt8
		if (opt.Mode == ModeInt4 || (opt.Mode == ModeMixed && mlpPattern.MatchString(m))) && !staysInt8(f, m) {
			kind = toInt4
		}
		markReplaced()
		steps = append(steps, step{module: m, kind: kind, src: t, out: out, in: in, nvfp4: nvfp4, group: group})
	}
	// The scaled_fp8 marker (an empty tensor) means nothing once the weights are converted.
	if t, ok := f.ByName["scaled_fp8"]; ok && t.Size == 0 {
		skip[t.Name] = true
	}
	for _, t := range f.Tensors {
		if !skip[t.Name] {
			steps = append(steps, step{kind: keep, src: t})
		}
	}
	if n := missingNorm(f); n != nil {
		steps = append(steps, *n)
	}
	return fuseAttention(f, steps), nil
}

func comfyQuantJSON(kind moduleKind, group int) []byte {
	// Same key order and separators as Comfy-Org's own files.
	if kind == toInt4 {
		return []byte(fmt.Sprintf(`{"format": "convrot_w4a4", "convrot_groupsize": %d}`, group))
	}
	return []byte(fmt.Sprintf(`{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": %d}`, group))
}

// relayNorm: the authors' RelayVSR file writes these two as [N, 1, 1], stable-diffusion.cpp takes [N] (as in ComfyUI's file).
var relayNorm = regexp.MustCompile(`(^|\.)lq_proj\.norm[12]\.weight$`)

func outTensors(s step) []st.OutTensor {
	if s.kind == keep {
		shape := s.src.Shape
		if len(shape) == 3 && shape[1] == 1 && shape[2] == 1 && relayNorm.MatchString(s.src.Name) {
			shape = shape[:1]
		}
		return []st.OutTensor{{Name: s.src.Name, DType: s.src.DType, Shape: shape, Size: s.src.Size}}
	}
	if s.kind == toBF16 {
		return []st.OutTensor{{Name: s.module + ".weight", DType: "BF16", Shape: []int64{s.out, s.in}, Size: s.out * s.in * 2}}
	}
	if s.kind == toOnes {
		return []st.OutTensor{{Name: s.module + ".weight", DType: "F32", Shape: []int64{s.out}, Size: s.out * 4}}
	}
	wIn, wSize := s.in, s.out*s.in
	if s.kind == toInt4 {
		wIn, wSize = s.in/2, s.out*s.in/2
	}
	cq := comfyQuantJSON(s.kind, s.group)
	// ComfyUI's canonical scale shapes: int8_tensorwise [N, 1], convrot_w4a4 [N].
	scaleShape := []int64{s.out, 1}
	if s.kind == toInt4 {
		scaleShape = []int64{s.out}
	}
	return []st.OutTensor{
		{Name: s.module + ".weight", DType: "I8", Shape: []int64{s.out, wIn}, Size: wSize},
		{Name: s.module + ".weight_scale", DType: "F32", Shape: scaleShape, Size: s.out * 4},
		{Name: s.module + ".comfy_quant", DType: "U8", Shape: []int64{int64(len(cq))}, Size: int64(len(cq))},
	}
}

// Convert converts the model at src into dst.
func Convert(src, dst string, opt Options) (*Stats, error) {
	if opt.Group == 0 {
		opt.Group = 256
	}
	if !convrot.ValidGroup(opt.Group) {
		return nil, fmt.Errorf("invalid group size %d", opt.Group)
	}
	if opt.Exclude == nil {
		opt.Exclude = regexp.MustCompile(DefaultExclude)
	}
	if opt.Log == nil {
		opt.Log = func(string, ...any) {}
	}
	switch opt.Mode {
	case ModeInt8, ModeInt4, ModeMixed:
	default:
		return nil, fmt.Errorf("unknown mode %q (int8, int4, mixed)", opt.Mode)
	}
	start := time.Now()
	f, err := st.Open(src)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	steps, err := plan(f, opt)
	if err != nil {
		return nil, err
	}
	var outPlan []st.OutTensor
	stats := &Stats{}
	for _, s := range steps {
		outPlan = append(outPlan, outTensors(s)...)
		stats.InBytes += s.inBytes()
	}
	meta := map[string]string{}
	for k, v := range f.Metadata {
		meta[k] = v
	}
	meta["convrot_converter"] = fmt.Sprintf("FrugalSDCPP mode=%s group=%d", opt.Mode, opt.Group)
	w, err := st.Create(dst, outPlan, meta)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*Stats, error) {
		w.Close()
		return nil, err
	}
	var done int64
	for i, s := range steps {
		if opt.Canceled != nil && opt.Canceled() {
			return fail(ErrCanceled)
		}
		if opt.Progress != nil {
			opt.Progress(done, stats.InBytes)
		}
		done += s.inBytes()
		if s.kind == keep {
			raw, err := f.Read(s.src)
			if err != nil {
				return fail(err)
			}
			if err := w.Write(s.src.Name, raw); err != nil {
				return fail(err)
			}
			stats.KeptTensors++
			stats.OutBytes += int64(len(raw))
			continue
		}
		if s.kind == toOnes {
			ones := make([]float32, s.out)
			for j := range ones {
				ones[j] = 1
			}
			data := st.Float32ToBytes(ones)
			if err := w.Write(s.module+".weight", data); err != nil {
				return fail(err)
			}
			stats.OutBytes += int64(len(data))
			opt.Log("added %s.weight: the source leaves it out, the engine needs it", s.module)
			continue
		}
		wf, err := sourceWeight(f, s)
		if err != nil {
			return fail(err)
		}
		if s.kind == toBF16 {
			data := st.Float32ToBF16Bytes(wf)
			if err := w.Write(s.module+".weight", data); err != nil {
				return fail(err)
			}
			stats.KeptTensors++
			stats.OutBytes += int64(len(data))
			continue
		}
		var data []byte
		var scale []float32
		if s.kind == toInt4 {
			r, err := convrot.QuantizeW4A4(wf, int(s.out), int(s.in), s.group)
			if err != nil {
				return fail(fmt.Errorf("%s: %w", s.module, err))
			}
			data, scale = r.Packed, r.Scale
			stats.Int4Layers++
		} else {
			r, err := convrot.QuantizeInt8(wf, int(s.out), int(s.in), s.group)
			if err != nil {
				return fail(fmt.Errorf("%s: %w", s.module, err))
			}
			data = make([]byte, len(r.Q))
			for j, q := range r.Q {
				data[j] = byte(q)
			}
			scale = r.Scale
			stats.Int8Layers++
		}
		cq := comfyQuantJSON(s.kind, s.group)
		for _, part := range []struct {
			name string
			data []byte
		}{
			{s.module + ".weight", data},
			{s.module + ".weight_scale", st.Float32ToBytes(scale)},
			{s.module + ".comfy_quant", cq},
		} {
			if err := w.Write(part.name, part.data); err != nil {
				return fail(err)
			}
			stats.OutBytes += int64(len(part.data))
		}
		if (stats.Int8Layers+stats.Int4Layers)%25 == 0 {
			opt.Log("%d/%d tensors, %s", i+1, len(steps), time.Since(start).Round(time.Second))
		}
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	stats.Elapsed = time.Since(start)
	return stats, nil
}

// OutputSizes returns the exact size of the converted file for each mode with the default options, or an error
// when the file cannot be a source (it is already int8 or int4).
func OutputSizes(path string) (map[Mode]int64, error) {
	f, err := st.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := map[Mode]int64{}
	for _, mode := range []Mode{ModeInt8, ModeMixed, ModeInt4} {
		steps, err := plan(f, Options{Mode: mode, Group: 256, Exclude: regexp.MustCompile(DefaultExclude)})
		if err != nil {
			return nil, err
		}
		for _, s := range steps {
			for _, t := range outTensors(s) {
				out[mode] += t.Size
			}
		}
	}
	return out, nil
}
