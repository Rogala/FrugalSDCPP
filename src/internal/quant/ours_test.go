package quant

import "testing"

func TestIsOurs(t *testing.T) {
	for name, want := range map[string]bool{
		"z_image_turbo_fsdcpp_int4.safetensors":   true,
		"z_image_turbo_sdengine_int8.safetensors": true, // made before the tag changed
		"z_image_turbo_bf16.safetensors":          false,
	} {
		if got := isOurs(name); got != want {
			t.Errorf("isOurs(%q) = %v, want %v", name, got, want)
		}
	}
}
