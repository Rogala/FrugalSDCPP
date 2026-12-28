package safetensors

import (
	"os"
	"path/filepath"
	"testing"
)

func writeOne(t *testing.T, p, name string, v byte) {
	t.Helper()
	w, err := Create(p, []OutTensor{{Name: name, DType: "U8", Shape: []int64{2}, Size: 2}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write(name, []byte{v, v}); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
}

// A model in parts opens as one, from any of its parts; with a part missing it does not open.
func TestParts(t *testing.T) {
	dir := t.TempDir()
	a, b := filepath.Join(dir, "m-00001-of-00002.safetensors"), filepath.Join(dir, "m-00002-of-00002.safetensors")
	writeOne(t, a, "x", 1)
	if _, err := Open(a); err == nil {
		t.Fatal("opened without its second part")
	}
	writeOne(t, b, "y", 2)
	for _, p := range []string{a, b} {
		f, err := Open(p)
		if err != nil {
			t.Fatal(err)
		}
		for name, v := range map[string]byte{"x": 1, "y": 2} {
			if raw, err := f.Read(f.ByName[name]); err != nil || raw[0] != v || raw[1] != v {
				t.Errorf("%s: %v %v, want %d", name, raw, err, v)
			}
		}
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	}
	if err := os.Remove(b); err != nil {
		t.Error("a part stayed open: ", err)
	}
	if n, of := Part("whole.safetensors"); n != 0 || of != 0 {
		t.Error("a whole file was taken for a part")
	}
}
