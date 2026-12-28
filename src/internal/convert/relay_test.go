package convert

import (
	"path/filepath"
	"testing"

	st "frugalsdcpp/internal/safetensors"
	"frugalsdcpp/internal/upscale"
)

// The authors' RelayVSR file becomes one the engine reads: its two norms get the shape it takes, lq_proj stays in float.
func TestRelayVSR(t *testing.T) {
	dir := t.TempDir()
	src, dst := filepath.Join(dir, "a.safetensors"), filepath.Join(dir, "b.safetensors")
	shapes := map[string][]int64{"lq_proj.conv1.weight": {2, 192, 1, 1}, "lq_proj.norm1.weight": {768, 1, 1}, "lq_proj.out_proj.weight": {16, 256},
		"prompt_embeds": {1, 2, 4}, "blocks.0.attn1.to_q.weight": {16, 256}}
	tensors, order := map[string][]float32{}, []string{}
	for n, s := range shapes {
		size := int64(1)
		for _, d := range s {
			size *= d
		}
		tensors[n], order = make([]float32, size), append(order, n)
	}
	tensors["blocks.0.attn1.to_q.weight"][3] = 1
	writeModel(t, src, tensors, shapes, order)
	if k := upscale.Kind(src); k != upscale.RelayRaw {
		t.Error(k)
	}
	stats, err := Convert(src, dst, Options{Mode: ModeInt8})
	if err != nil || stats.Int8Layers != 1 {
		t.Fatal(stats, err)
	}
	f, err := st.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if s := f.ByName["lq_proj.norm1.weight"].Shape; len(s) != 1 || s[0] != 768 {
		t.Error(s)
	}
	if k := upscale.Kind(dst); k != upscale.RelayX2 {
		t.Error(k)
	}
}
