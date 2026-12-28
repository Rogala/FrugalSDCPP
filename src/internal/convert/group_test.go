package convert

import (
	"math"
	"path/filepath"
	"testing"

	st "frugalsdcpp/internal/safetensors"
)

// A wide layer that 256 does not divide gets a smaller group (Boogu's 3360: 16) and keeps its values; narrow layers and
// the vision encoder's stay in float.
func TestLayerGroup(t *testing.T) {
	for _, x := range []struct {
		module string
		in     int64
		want   int
	}{{"a", 3840, 256}, {"a", 3360, 16}, {"a", 2432, 64}, {"a", 1152, 0}, {"model.visual.blocks.0.mlp.linear_fc2", 4304, 0}, {"a", 3001, 0}} {
		if got := layerGroup(x.module, x.in, 256); got != x.want {
			t.Errorf("%s %d: %d, want %d", x.module, x.in, got, x.want)
		}
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "a.safetensors")
	v := make([]float32, 16*3360)
	for i := range v {
		v[i] = float32(math.Sin(float64(i)*1.7)) / 10
	}
	const m = "double_layers.0.attn.to_q"
	writeModel(t, src, map[string][]float32{m + ".weight": v}, map[string][]int64{m + ".weight": {16, 3360}}, []string{m + ".weight"})
	for mode, most := range map[Mode]float64{ModeInt8: 0.01, ModeInt4: 0.15} {
		dst := filepath.Join(dir, string(mode)+".safetensors")
		if _, err := Convert(src, dst, Options{Mode: mode}); err != nil {
			t.Fatal(err)
		}
		f, err := st.Open(dst)
		if err != nil {
			t.Fatal(err)
		}
		got, _, in, err := DequantWeight(f, m)
		group := convrotGroup(f, m)
		f.Close()
		if err != nil || in != 3360 || group != 16 {
			t.Fatal(mode, in, group, err)
		}
		var diff, all float64
		for i := range v {
			d := float64(got[i] - v[i])
			diff, all = diff+d*d, all+float64(v[i])*float64(v[i])
		}
		if e := math.Sqrt(diff / all); e > most {
			t.Errorf("%s: relative error %.3f", mode, e)
		}
	}
}
