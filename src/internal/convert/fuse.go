package convert

import (
	"strings"

	st "frugalsdcpp/internal/safetensors"
)

// Z-Image L2P keeps the attention input as three layers, to_q / to_k / to_v, in the authors' file. The engine has one qkv
// layer there and joins only plain weights by itself: quantized ones end it with an assert (home PC, 2026-12-25). So they
// are joined here, before they are quantized; the rotation runs along the input and every row has its own scale, so the
// numbers are those of the three layers.
const (
	fuseTo  = ".attention.qkv"
	fuseOut = ".attention.to_out.0"
)

var fuseParts = []string{".attention.to_q", ".attention.to_k", ".attention.to_v"}

// isZImageSplit tells a Z-Image file with split attention from other models that have layers of the same names.
func isZImageSplit(f *st.File) bool {
	return f.ByName["cap_pad_token"] != nil && f.ByName["context_refiner.0.attention.to_q.weight"] != nil
}

// fuseSource returns the three weights that make up module m (a ".attention.qkv"), or nil.
func fuseSource(f *st.File, m string) []*st.Tensor {
	block, ok := strings.CutSuffix(m, fuseTo)
	if !ok {
		return nil
	}
	var parts []*st.Tensor
	for _, p := range fuseParts {
		t := f.ByName[block+p+".weight"]
		if t == nil || len(t.Shape) != 2 || (len(parts) > 0 && (t.DType != parts[0].DType || t.Shape[1] != parts[0].Shape[1])) {
			return nil
		}
		parts = append(parts, t)
	}
	return parts
}

// fuseAttention joins the split attention in the steps of a Z-Image file and gives its output layer the engine's name.
func fuseAttention(f *st.File, steps []step) []step {
	if !isZImageSplit(f) {
		return steps
	}
	var out []step
	for _, s := range steps {
		block, isQ := strings.CutSuffix(s.module, fuseParts[0])
		if parts := fuseSource(f, block+fuseTo); isQ && parts != nil {
			s.module, s.parts, s.out = block+fuseTo, parts, 0
			for _, p := range parts {
				s.out += p.Shape[0]
			}
		} else if strings.HasSuffix(s.module, fuseParts[1]) || strings.HasSuffix(s.module, fuseParts[2]) {
			if i := strings.LastIndex(s.module, ".attention."); fuseSource(f, s.module[:i]+fuseTo) != nil {
				continue
			}
		} else if b, ok := strings.CutSuffix(s.module, fuseOut); ok {
			s.module = b + ".attention.out"
		}
		out = append(out, s)
	}
	return out
}

// fusedWeight reads the parts of a joined layer one after another.
func fusedWeight(f *st.File, parts []*st.Tensor) ([]float32, error) {
	var all []float32
	for _, t := range parts {
		w, err := sourceWeight(f, step{src: t})
		if err != nil {
			return nil, err
		}
		all = append(all, w...)
	}
	return all, nil
}

// referenceWeight is DequantWeight of module m that also finds a layer the converter joined or renamed.
func referenceWeight(f *st.File, m string) (w []float32, out, in int64, ok bool, err error) {
	if parts := fuseSource(f, m); f.ByName[m+".weight"] == nil && parts != nil {
		w, err = fusedWeight(f, parts)
		in = parts[0].Shape[1]
		return w, int64(len(w)) / in, in, true, err
	}
	if m = sourceName(f, m); f.ByName[m+".weight"] == nil {
		return nil, 0, 0, false, nil
	}
	w, out, in, err = DequantWeight(f, m)
	return w, out, in, true, err
}

// sourceName is the name that module m has in f: the authors' one for the attention output of Z-Image L2P.
func sourceName(f *st.File, m string) string {
	if b, ok := strings.CutSuffix(m, ".attention.out"); ok && f.ByName[m+".weight"] == nil && f.ByName[b+fuseOut+".weight"] != nil {
		return b + fuseOut
	}
	return m
}
