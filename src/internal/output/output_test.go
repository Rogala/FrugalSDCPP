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
