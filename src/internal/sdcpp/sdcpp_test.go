package sdcpp

import (
	"archive/zip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"frugalsdcpp/internal/hardware"
)

func TestChoose(t *testing.T) {
	cases := []struct {
		gpus []hardware.GPU
		want string
	}{
		{nil, "cpu"},
		{[]hardware.GPU{{Vendor: "intel", VRAMMB: 2047}}, "cpu"},
		{[]hardware.GPU{{Vendor: "nvidia", VRAMMB: 2048}}, "cuda12"},
		{[]hardware.GPU{{Vendor: "amd", VRAMMB: 8192}}, "vulkan"},
	}
	for _, c := range cases {
		if got := Choose(hardware.Info{GPUs: c.gpus}).Name; got != c.want {
			t.Errorf("%+v: %s, want %s", c.gpus, got, c.want)
		}
	}
	if off, tile := Tuning(&hardware.GPU{VRAMMB: 2048}); !off || !tile {
		t.Error("2 GB card: want offload and tiling")
	}
	if off, tile := Tuning(&hardware.GPU{VRAMMB: 12288}); off || tile {
		t.Error("12 GB card: want neither")
	}
}

func TestFetch(t *testing.T) {
	zipPath := filepath.Join(t.TempDir(), "b.zip")
	f, _ := os.Create(zipPath)
	z := zip.NewWriter(f)
	w, _ := z.Create("sd-server.exe")
	w.Write([]byte("fake server"))
	w, _ = z.Create("ggml.dll")
	w.Write([]byte("fake dll"))
	z.Close()
	f.Close()
	data, _ := os.ReadFile(zipPath)
	sum := sha256.Sum256(data)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(data) }))
	defer srv.Close()

	dir := t.TempDir()
	b := Build{Name: "test", Assets: []Asset{{srv.URL + "/b.zip", hex.EncodeToString(sum[:]), int64(len(data))}}}
	var d Downloader
	d.Begin(b.Size())
	if err := d.Fetch(context.Background(), dir, b); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "test", "ggml.dll")); err != nil {
		t.Fatal(err)
	}
	if p := d.Progress(); p.State != "done" || p.Done != p.Total {
		t.Fatalf("progress %+v", p)
	}

	bad := Build{Name: "bad", Assets: []Asset{{srv.URL + "/b.zip", "00", int64(len(data))}}}
	d.Begin(bad.Size())
	if err := d.Fetch(context.Background(), dir, bad); err == nil {
		t.Fatal("a wrong checksum was accepted")
	}
	if _, err := os.Stat(filepath.Join(dir, "bad")); err == nil {
		t.Fatal("a build with a wrong checksum was installed")
	}
}
