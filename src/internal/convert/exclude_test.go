package convert

import (
	"regexp"
	"testing"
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
