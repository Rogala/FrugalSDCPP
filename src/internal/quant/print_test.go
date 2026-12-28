package quant

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"frugalsdcpp/internal/engine"
)

// A LoRA is found by its weights: another name or another header changes nothing, other weights do. Many LoRAs end with
// a layer of zeros: the middle tells them apart, and a file of zeros has no print at all.
func TestLoraPrint(t *testing.T) {
	dir := t.TempDir()
	file := func(header string, weights []byte) []byte {
		return append(append(binary.LittleEndian.AppendUint64(nil, uint64(len(header))), header...), weights...)
	}
	fill := func(s string) []byte { return bytes.Repeat([]byte(s), 3*printBytes/len(s)) }
	zeros := make([]byte, printBytes)
	weights := append(fill("weights!"), zeros...)
	last := append([]byte(nil), weights...)
	last[len(last)-1]++
	for name, b := range map[string][]byte{
		"official.safetensors":  file("{}", weights),
		"my name.safetensors":   file(`{"__metadata__":{"by":"me"}}`, weights),
		"last byte.safetensors": file("{}", last),
		"zero end.safetensors":  file("{}", append(fill("another!"), zeros...)),
		"zeros.safetensors":     file("{}", append(zeros, zeros...)),
		"tiny.safetensors":      []byte("x"),
	} {
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got := map[string]string{}
	for _, f := range List(engine.Dirs{"loras": {dir}}) {
		got[f.Name] = f.Print
	}
	p := got["official.safetensors"]
	if len(got) != 6 || len(p) != 16 || got["my name.safetensors"] != p {
		t.Fatalf("prints: %v", got)
	}
	if got["last byte.safetensors"] == p || got["zero end.safetensors"] == p || got["zero end.safetensors"] == "" {
		t.Fatalf("prints: %v", got)
	}
	if got["zeros.safetensors"] != "" || got["tiny.safetensors"] != "" {
		t.Fatalf("prints: %v", got)
	}
}
