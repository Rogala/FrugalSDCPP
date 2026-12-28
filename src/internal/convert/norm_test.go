package convert

import (
	"path/filepath"
	"testing"

	st "frugalsdcpp/internal/safetensors"
)

// ComfyUI's Mistral file for FLUX.2 gets the final norm it lacks; a file with its own norm, all its layers or another
// width stays as it is, and the sign of the file does not change.
func TestMissingNorm(t *testing.T) {
	for name, x := range map[string]struct {
		width int64
		extra string
		want  bool
	}{
		"flux2":     {5120, "", true},
		"has norm":  {5120, "model.norm.weight", false},
		"40 layers": {5120, "model.layers.30.input_layernorm.weight", false},
		"ministral": {3072, "", false},
	} {
		dir := t.TempDir()
		src, dst := filepath.Join(dir, "a.safetensors"), filepath.Join(dir, "b.safetensors")
		tensors, shapes := map[string][]float32{}, map[string][]int64{}
		var order []string
		add := func(n string, shape ...int64) {
			size := int64(1)
			for _, d := range shape {
				size *= d
			}
			v := make([]float32, size)
			for i := range v {
				v[i] = float32(i%7) / 10
			}
			tensors[n], shapes[n] = v, shape
			order = append(order, n)
		}
		add("model.embed_tokens.weight", 2, x.width)
		add("model.layers.29.input_layernorm.weight", x.width)
		add("model.layers.29.mlp.up_proj.weight", 16, 256)
		if x.extra != "" {
			add(x.extra, x.width)
		}
		writeModel(t, src, tensors, shapes, order)
		if _, err := Convert(src, dst, Options{Mode: ModeInt8}); err != nil {
			t.Fatal(name, err)
		}
		a, err := st.Open(src)
		if err != nil {
			t.Fatal(err)
		}
		b, err := st.Open(dst)
		if err != nil {
			t.Fatal(err)
		}
		norm := b.ByName["model.norm.weight"]
		if added := norm != nil && a.ByName["model.norm.weight"] == nil; added != x.want {
			t.Errorf("%s: norm added: %v, want %v", name, added, x.want)
		}
		if x.want && norm != nil {
			raw, _ := b.Read(norm)
			if v, err := st.ToFloat32(norm.DType, raw); err != nil || len(v) != 5120 || v[0] != 1 || v[5119] != 1 {
				t.Errorf("%s: the norm is not 5120 ones", name)
			}
		}
		if SignOf(a) != SignOf(b) {
			t.Errorf("%s: sign %s became %s", name, SignOf(a), SignOf(b))
		}
		a.Close()
		b.Close()
	}
}
