package quant

import (
	"os"
	"path/filepath"
	"testing"
)

// What was read from the files survives a restart, and a changed file is read anew.
func TestCache(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "a.safetensors")
	if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	old := CacheFile
	CacheFile = filepath.Join(dir, "logs", "model-files.json")
	defer func() { CacheFile = old }()
	key := headerKey{p, info.Size(), info.ModTime().UnixNano()}
	headers.Store(key, File{Sign: "test-sign", Mark: []float64{0.5}})
	saveCache()
	headers.Delete(key)
	loadCache()
	if f, ok := headers.Load(key); !ok || f.(File).Sign != "test-sign" || len(f.(File).Mark) != 1 {
		t.Fatalf("not restored: %v %v", f, ok)
	}
	// Another build of the program may find more in the same file.
	headers.Delete(key)
	same := program
	program = func() string { return "another build" }
	loadCache()
	program = same
	if _, ok := headers.Load(key); ok {
		t.Fatal("the cache of another build was taken")
	}
	if err := os.WriteFile(p, []byte("changed"), 0o644); err != nil {
		t.Fatal(err)
	}
	if info, err = os.Stat(p); err != nil {
		t.Fatal(err)
	}
	if h := readHeader(p, info); h.Sign == "test-sign" {
		t.Fatal("a changed file was taken from the cache")
	}
	headers.Delete(key)
}
