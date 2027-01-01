package output

import (
	"bytes"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSave(t *testing.T) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 4, 4))); err != nil {
		t.Fatal(err)
	}
	s := &Saver{Dir: t.TempDir()}
	day := time.Date(2026, 12, 11, 22, 0, 0, 0, time.Local)
	params := "нічна вулиця, неон\nSteps: 8, Sampler: euler, Seed: 42"
	p1, err := s.Save(buf.Bytes(), params, "create", 42, day)
	if err != nil {
		t.Fatal(err)
	}
	p2, err := s.Save(buf.Bytes(), params, "Inpaint!", 43, day)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(filepath.Dir(p1)) != "2026-12-11" || filepath.Base(p1) != "00001-create-42.png" ||
		filepath.Base(p2) != "00002-inpaint-43.png" {
		t.Fatalf("names: %s, %s", p1, p2)
	}
	data, _ := os.ReadFile(p1)
	if _, err := png.Decode(bytes.NewReader(data)); err != nil {
		t.Fatalf("saved file does not decode: %v", err)
	}
	if !bytes.Contains(data, []byte("iTXtparameters")) || !strings.Contains(string(data), params) {
		t.Fatal("parameters chunk missing")
	}
	if _, err := s.Save([]byte("not a png"), "", "create", 1, day); err == nil {
		t.Fatal("accepted a non-PNG")
	}
}

// The name tells what made the file; words of the prompt do not get into it.
func TestName(t *testing.T) {
	line := "Steps: 8, Sampler: euler_a, CFG scale: 1, Seed: 4, Size: 1280x704, Model: ltx-2.5-22b-distilled_fsdcpp_int8, Mode: video, Frames: 121, FPS: 24, Upscaler: ltx-x2, Version: FrugalSDCPP 0.4.0"
	for _, c := range []struct{ params, mode, want string }{
		{"a car, Model: wrong, Size: 1x1\nNegative prompt: Model: bad\n" + line, "video", "ltx-2.5-22b-distilled_int8-1280x704-5s-seed4"},
		{"x\nSteps: 8, Size: 640x640, Model: wan2.2_i2v_high_noise_14B_fsdcpp_int8, Mode: video, Frames: 49, FPS: 24", "video", "wan2.2_i2v_14B_int8-640x640-2s-seed4"},
		{"x\nSteps: 4, Size: 512x512, Model: ../..\\C:/Модель*?, Mode: inpaint", "Inpaint", "C-512x512-inpaint-seed4"},
		{"Size: 1024x1024, Mode: upscale, Upscaler: seedvr2_7b, Upscale by: 2", "upscale", "seedvr2_7b-1024x1024-upscale-seed4"},
		{"x\nSteps: 4, Size: 512x512", "create", "create-4"},
		{"", "", "image-4"},
	} {
		if got := name(c.params, c.mode, 4); got != c.want {
			t.Errorf("%q: %q, want %q", c.params, got, c.want)
		}
	}
}
