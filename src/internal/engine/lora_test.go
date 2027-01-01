package engine

import (
	"slices"
	"testing"
)

func TestUnusedLoRAs(t *testing.T) {
	const start = "[I] sampling started: method=euler, steps=4 --- sampling.cpp:59\n"
	line := func(n, path string) string {
		return "[I] diffusion: (" + n + " / 526) LoRA tensors have been applied, lora_file_path = " + path + " --- lora.hpp:1154\n"
	}
	for _, c := range []struct {
		name, log string
		want      []string
	}{
		{"another model", start + line("0", "/m/Тест тека/loras/krea2.safetensors"), []string{"krea2.safetensors"}},
		{"used", start + line("526", "/m/a.safetensors"), nil},
		{"used in one part", start + line("0", "/m/a.safetensors") + line("12", "/m/a.safetensors"), nil},
		{"the picture before", start + line("0", "/m/a.safetensors") + start + line("526", "/m/b.safetensors"), nil},
		{"two files", start + line("0", "/m/a.safetensors") + line("9", "/m/b.safetensors"), []string{"a.safetensors"}},
		{"no LoRA", start, nil},
	} {
		if got := unusedLoRAs(c.log); !slices.Equal(got, c.want) {
			t.Errorf("%s: got %q, want %q", c.name, got, c.want)
		}
	}
}
