package convert

import "testing"

// Mixed makes the feed-forward layers int4. A family whose names the pattern does not know would silently come out as int8,
// as T5 did (found 2026-12-29: mixed T5-XXL had the size of int8).
func TestMixedFindsFeedForward(t *testing.T) {
	for _, m := range []string{
		"encoder.block.0.layer.1.DenseReluDense.wi_0", // T5-XXL
		"blocks.3.ffn.0",                     // Wan, UMT5
		"model.layers.5.mlp.up_proj",         // Qwen3, Gemma, Mistral
		"layers.7.feed_forward.w1",           // Z-Image
		"transformer_blocks.9.ff.net.0.proj", // LTX
	} {
		if !mlpPattern.MatchString(m) {
			t.Errorf("%s stays int8 in mixed", m)
		}
	}
	for _, m := range []string{"encoder.block.0.layer.0.SelfAttention.q", "model.layers.5.self_attn.q_proj"} {
		if mlpPattern.MatchString(m) {
			t.Errorf("%s is attention, it must stay int8", m)
		}
	}
}
