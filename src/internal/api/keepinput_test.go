package api

import "testing"

// retained mirrors sd.cpp's slice_sigmas_by_strength: the number of steps run.
func retained(strength float64, steps int) int {
	n := int(float64(steps)*strength+1e-9) + 1
	if n > steps {
		n = steps
	}
	return n
}

func TestKeepInput(t *testing.T) {
	cases := []struct {
		strength float64
		steps    int
		want     int
	}{
		{0.75, 4, 3}, // klein: was 4 of 4, a new picture
		{0.8, 4, 3},
		{0.5, 4, 3},
		{0.3, 4, 2},
		{0.75, 8, 7}, // Z-Image: unchanged
		{0.6, 8, 5},
		{0.9, 8, 7}, // was 8 of 8
		{1, 8, 8},   // Outpaint repaints everything
		{0.75, 1, 1},
		{0.6, 2, 1},
	}
	for _, c := range cases {
		if got := retained(keepInput(c.strength, c.steps), c.steps); got != c.want {
			t.Errorf("strength %.2f, %d steps: %d steps run, want %d", c.strength, c.steps, got, c.want)
		}
	}
}
