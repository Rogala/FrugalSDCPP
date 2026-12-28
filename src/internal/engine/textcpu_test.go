package engine

import (
	"strings"
	"testing"
)

// The text encoder leaves a small Radeon, but the person's own --backend wins.
func TestTextOnCPU(t *testing.T) {
	for _, c := range []struct {
		on   bool
		own  []string
		want int
	}{{true, nil, 1}, {false, nil, 0}, {true, []string{"--backend", "te=vulkan0"}, 0}} {
		e := &Engine{cfg: Config{DiffusionModel: "m", LLM: "l", VAE: "v", TextOnCPU: c.on, ExtraArgs: c.own}}
		if n := strings.Count(strings.Join(e.args(1), " "), "--backend te=cpu"); n != c.want {
			t.Errorf("%+v: %d times", c, n)
		}
	}
}
