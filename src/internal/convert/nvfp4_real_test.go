package convert

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	st "frugalsdcpp/internal/safetensors"
)

// TestNVFP4AgainstFP8 checks the NVFP4 decoder on real ComfyUI files: the same Qwen3-4B
// layer stored as NVFP4 in one release and as FP8 in another must decode to nearly the
// same weights. Set SDENGINE_MODELS to the folder that holds text_encoders/.
func TestNVFP4AgainstFP8(t *testing.T) {
	dir := os.Getenv("SDENGINE_MODELS")
	if dir == "" {
		t.Skip("SDENGINE_MODELS is not set")
	}
	fp4, err := st.Open(filepath.Join(dir, "text_encoders", "qwen_3_4b_fp4_mixed.safetensors"))
	if err != nil {
		t.Skip(err)
	}
	defer fp4.Close()
	fp8, err := st.Open(filepath.Join(dir, "text_encoders", "qwen_3_4b_fp8_mixed.safetensors"))
	if err != nil {
		t.Skip(err)
	}
	defer fp8.Close()

	for _, name := range []string{"model.layers.0.mlp.down_proj.weight", "model.layers.5.self_attn.q_proj.weight", "model.layers.20.self_attn.k_proj.weight"} {
		a := fp4.ByName[name]
		b := fp8.ByName[name]
		if a == nil || b == nil || a.DType != "U8" || b.DType != "F8_E4M3" {
			t.Logf("%s: not an NVFP4/FP8 pair, skipped", name)
			continue
		}
		wa, _, _, err := dequantNVFP4(fp4, a)
		if err != nil {
			t.Fatal(err)
		}
		wb, err := sourceWeight(fp8, step{src: b})
		if err != nil {
			t.Fatal(err)
		}
		if len(wa) != len(wb) {
			t.Fatalf("%s: %d vs %d values", name, len(wa), len(wb))
		}
		var num, den, dot, na, nb float64
		for i := range wa {
			d := float64(wa[i] - wb[i])
			num += d * d
			den += float64(wb[i]) * float64(wb[i])
			dot += float64(wa[i]) * float64(wb[i])
			na += float64(wa[i]) * float64(wa[i])
			nb += float64(wb[i]) * float64(wb[i])
		}
		rel := math.Sqrt(num / den)
		cos := dot / math.Sqrt(na*nb)
		t.Logf("%s: relative error %.4f, cosine %.5f", name, rel, cos)
		if cos < 0.98 {
			t.Errorf("%s: NVFP4 decode does not match FP8 (cosine %.4f)", name, cos)
		}
	}
}
