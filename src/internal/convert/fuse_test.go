package convert

import (
	"fmt"
	"math/rand"
	"path/filepath"
	"testing"

	st "frugalsdcpp/internal/safetensors"
)

// The layers of the authors' Z-Image L2P file, 16 rows each instead of 3840.
func TestFuseAttention(t *testing.T) {
	r, dir := rand.New(rand.NewSource(5)), t.TempDir()
	split, joined := map[string][]float32{}, map[string][]float32{}
	shapes, order, joinedOrder := map[string][]int64{}, []string{}, []string{}
	add := func(name string, shape ...int64) []float32 {
		n := int64(1)
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.Intn(255)-127) / 128 // exact in bf16
		}
		split[name], shapes[name], order = v, shape, append(order, name)
		return v
	}
	join := func(name string, v []float32, rows int64) {
		joined[name], joinedOrder = v, append(joinedOrder, name)
		shapes[name] = []int64{rows, 256}
	}
	for prefix, n := range map[string]int{"layers": 30, "noise_refiner": 2, "context_refiner": 2} {
		for i := 0; i < n; i++ {
			b := fmt.Sprintf("%s.%d.", prefix, i)
			var qkv []float32
			for _, p := range []string{"q", "k", "v"} {
				qkv = append(qkv, add(b+"attention.to_"+p+".weight", 16, 256)...)
			}
			join(b+"attention.qkv.weight", qkv, 48)
			join(b+"attention.out.weight", add(b+"attention.to_out.0.weight", 16, 256), 16)
			for _, w := range []string{"w1", "w2", "w3"} {
				add(b+"feed_forward."+w+".weight", 16, 256)
			}
			add(b+"attention_norm1.weight", 3840)
			if prefix != "context_refiner" {
				add(b+"adaLN_modulation.0.weight", 16, 256)
			}
		}
	}
	for _, n := range []string{"cap_embedder.1.weight", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight", "all_x_embedder.16-1.weight"} {
		add(n, 16, 256)
	}
	add("cap_pad_token", 1, 16)
	src, ref := filepath.Join(dir, "split.safetensors"), filepath.Join(dir, "joined.safetensors")
	writeModel(t, src, split, shapes, order)
	writeModel(t, ref, joined, shapes, joinedOrder)
	for _, mode := range []Mode{ModeInt8, ModeInt4} {
		a, b := filepath.Join(dir, string(mode)+"-a.safetensors"), filepath.Join(dir, string(mode)+"-b.safetensors")
		stats, err := Convert(src, a, Options{Mode: mode})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Convert(ref, b, Options{Mode: mode}); err != nil {
			t.Fatal(err)
		}
		fa, _ := st.Open(a)
		fb, _ := st.Open(b)
		for _, x := range fb.Tensors { // the same bytes as from a file that had one layer from the start
			y := fa.ByName[x.Name]
			if y == nil {
				t.Fatalf("%s: no %s", mode, x.Name)
			}
			ra, _ := fa.Read(y)
			rb, _ := fb.Read(x)
			if string(ra) != string(rb) || fmt.Sprint(x.Shape) != fmt.Sprint(y.Shape) {
				t.Errorf("%s: %s differs", mode, x.Name)
			}
		}
		if fa.ByName["layers.0.attention.to_q.weight"] != nil || fa.ByName["layers.0.attention.to_k.weight"] != nil {
			t.Error("the split layers are still there")
		}
		// The sign of the file that drew a picture on the home PC; doc/model-rules/parts/fixes.json has it.
		if s := SignOf(fa); s != "682c1dd719-3840" {
			t.Errorf("%s: sign %s", mode, s)
		}
		fa.Close()
		fb.Close()
		diffs, err := Compare(a, src, nil)
		if err != nil {
			t.Fatal(err)
		}
		if n := stats.Int8Layers + stats.Int4Layers; len(diffs) < n {
			t.Errorf("%s: %d layers compared, %d converted", mode, len(diffs), n)
		}
		for _, d := range diffs {
			if d.Cosine < 0.98 {
				t.Errorf("%s: %s cosine %.3f", mode, d.Module, d.Cosine)
			}
		}
	}
}
