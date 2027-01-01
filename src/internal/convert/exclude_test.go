package convert

import (
	"regexp"
	"testing"

	st "frugalsdcpp/internal/safetensors"
)

// The patterns see the name of a layer, without ".weight": T5's token table is "shared", and in int4 the engine cannot
// read it (home, 2026-12-27).
func TestDefaultExclude(t *testing.T) {
	re := regexp.MustCompile(DefaultExclude)
	for name, float := range map[string]bool{
		"shared":               true,
		"encoder.embed_tokens": true,
		"encoder.block.0.layer.1.DenseReluDense.wi_0": false,
		"shared_blocks.0.attn.to_q":                   false,
	} {
		if re.MatchString(name) != float {
			t.Errorf("%s: kept in float = %v, want %v", name, !float, float)
		}
	}
}

// The engine stops when the output layers or the adaLN layers of LTX-2.3 are int8; the projections inside other models keep their format.
func TestDefaultExcludeLTX(t *testing.T) {
	re := regexp.MustCompile(DefaultExclude)
	for name, want := range map[string]bool{
		"model.diffusion_model.proj_out":                               true,
		"model.diffusion_model.audio_proj_out":                         true,
		"model.diffusion_model.adaln_single.linear":                    true,
		"model.diffusion_model.av_ca_a2v_gate_adaln_single.linear":     true,
		"model.diffusion_model.transformer_blocks.0.attn1.to_q":        false,
		"model.diffusion_model.transformer_blocks.0.ff.net.0.proj_out": false,
	} {
		if got := re.MatchString(name); got != want {
			t.Errorf("%s: excluded %v, want %v", name, got, want)
		}
	}
}

// Only Qwen-Image's own modulation names stay in int8; FLUX.1's img_mod.lin and FLUX.2's *_mod keep their format.
func TestInt8OnlyQwenImage(t *testing.T) {
	for name, want := range map[string]bool{
		"transformer_blocks.0.img_mod.1":     true,
		"transformer_blocks.59.txt_mod.1":    true,
		"transformer_blocks.0.img_mlp.net.2": false,
		"double_blocks.0.img_mod.lin":        false,
	} {
		if got := int8Only.MatchString(name); got != want {
			t.Errorf("%s: int8 only %v, want %v", name, got, want)
		}
	}
}

// The picture's attention stays in int8 only where the blocks have img_mod: Qwen-Image Edit 2511, not Qwen-Image 2.1.
func TestStaysInt8QwenImageAttention(t *testing.T) {
	old := &st.File{ByName: map[string]*st.Tensor{"transformer_blocks.3.img_mod.1.weight": {}}}
	v21 := &st.File{ByName: map[string]*st.Tensor{"transformer_blocks.3.img_mlp.out.weight": {}}}
	for _, c := range []struct {
		f    *st.File
		name string
		want bool
	}{
		{old, "transformer_blocks.3.attn.to_q", true},
		{old, "transformer_blocks.3.attn.to_out.0", true},
		{old, "transformer_blocks.3.attn.add_q_proj", false},
		{old, "transformer_blocks.3.img_mlp.net.2", false},
		{old, "transformer_blocks.3.img_mod.1", true},
		{v21, "transformer_blocks.3.attn.to_q", false},
		{v21, "transformer_blocks.3.attn1.to_q", false},
	} {
		if got := staysInt8(c.f, c.name); got != c.want {
			t.Errorf("%s: stays int8 %v, want %v", c.name, got, c.want)
		}
	}
}
