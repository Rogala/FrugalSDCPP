package safetensors

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// Tensors at one offset (all but one of them empty) come in the same order every time.
func TestOrderAtOneOffset(t *testing.T) {
	hdr := `{"empty_b":{"dtype":"F32","shape":[0],"data_offsets":[4,4]},"last":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},` +
		`"empty_a":{"dtype":"F32","shape":[0],"data_offsets":[4,4]},"first":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	b := binary.LittleEndian.AppendUint64(nil, uint64(len(hdr)))
	b = append(append(b, hdr...), make([]byte, 8)...)
	p := filepath.Join(t.TempDir(), "m.safetensors")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	want := []string{"first", "last", "empty_a", "empty_b"}
	for range 50 {
		f, err := Open(p)
		if err != nil {
			t.Fatal(err)
		}
		for i, x := range f.Tensors {
			if x.Name != want[i] {
				t.Errorf("place %d: %s, want %s", i, x.Name, want[i])
			}
		}
		f.Close()
		if t.Failed() {
			return
		}
	}
}
