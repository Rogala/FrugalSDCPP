package sdcpp

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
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
		{[]hardware.GPU{{Vendor: "nvidia", VRAMMB: 8192, Compute: 12}}, "cuda12"},
		{[]hardware.GPU{{Vendor: "nvidia", VRAMMB: 2048, Compute: 3.5}}, "vulkan"},                   // Kepler
		{[]hardware.GPU{{Vendor: "nvidia", VRAMMB: 8192, Compute: 8.6, Driver: "472.12"}}, "vulkan"}, // too old for CUDA 12
		{[]hardware.GPU{{Vendor: "amd", VRAMMB: 8192}}, "vulkan"},
	}
	with := t.TempDir() // a Linux folder with our CUDA build
	server := Server(with, Builds["cuda12"])
	os.MkdirAll(filepath.Dir(server), 0o755)
	os.WriteFile(server, nil, 0o755)
	for _, c := range cases {
		if got := choose(hardware.Info{GPUs: c.gpus}, "", "windows").Name; got != c.want {
			t.Errorf("%+v: %s, want %s", c.gpus, got, c.want)
		}
		want := map[string]string{"cuda12": "vulkan"}[c.want] // no CUDA build in the folder
		if want == "" {
			want = c.want
		}
		if got := choose(hardware.Info{GPUs: c.gpus}, t.TempDir(), "linux").Name; got != want {
			t.Errorf("linux %+v: %s, want %s", c.gpus, got, want)
		}
		if got := choose(hardware.Info{GPUs: c.gpus}, with, "linux").Name; got != c.want {
			t.Errorf("linux with CUDA %+v: %s, want %s", c.gpus, got, c.want)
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
	w, _ := z.Create(exe("sd-server"))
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

func tarGz(entries ...tar.Header) []byte {
	var b bytes.Buffer
	gz := gzip.NewWriter(&b)
	tw := tar.NewWriter(gz)
	for _, h := range entries {
		data := []byte("content of " + h.Name)
		if h.Typeflag == tar.TypeReg {
			h.Size = int64(len(data))
		}
		h.Mode = 0o755
		tw.WriteHeader(&h)
		if h.Typeflag == tar.TypeReg {
			tw.Write(data)
		}
	}
	tw.Close()
	gz.Close()
	return b.Bytes()
}

// The Linux archive: "./" in front of the names, links between the libraries.
func TestFetchTarGz(t *testing.T) {
	list := []tar.Header{{Typeflag: tar.TypeDir, Name: "./"}, {Typeflag: tar.TypeReg, Name: "./" + exe("sd-server")},
		{Typeflag: tar.TypeReg, Name: "./libggml.so.1.0.0"}}
	if runtime.GOOS != "windows" { // links need special rights there
		list = append(list, tar.Header{Typeflag: tar.TypeSymlink, Name: "./libggml.so", Linkname: "libggml.so.1.0.0"})
	}
	data := tarGz(list...)
	sum := sha256.Sum256(data)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write(data) }))
	defer srv.Close()
	dir := t.TempDir()
	b := Build{Name: "cuda12", Assets: []Asset{{srv.URL + "/b.tar.gz", hex.EncodeToString(sum[:]), int64(len(data))}}}
	var d Downloader
	d.Begin(b.Size())
	if err := d.Fetch(context.Background(), dir, b); err != nil {
		t.Fatal(err)
	}
	if !Installed(dir, b) {
		t.Fatal("not installed")
	}
	if runtime.GOOS != "windows" {
		if got, err := os.ReadFile(filepath.Join(dir, "cuda12", "libggml.so")); err != nil || string(got) != "content of ./libggml.so.1.0.0" {
			t.Errorf("the link: %q %v", got, err)
		}
		if fi, _ := os.Stat(Server(dir, b)); fi.Mode()&0o111 == 0 {
			t.Error("sd-server is not executable")
		}
	}
}

func TestUntarRefuses(t *testing.T) {
	for _, h := range []tar.Header{
		{Typeflag: tar.TypeReg, Name: "../evil"},
		{Typeflag: tar.TypeReg, Name: "/etc/evil"},
		{Typeflag: tar.TypeReg, Name: "sub/evil"},
		{Typeflag: tar.TypeSymlink, Name: "lib.so", Linkname: "/etc/passwd"},
		{Typeflag: tar.TypeSymlink, Name: "lib.so", Linkname: "../lib.so"},
		{Typeflag: tar.TypeLink, Name: "lib.so", Linkname: "x"},
	} {
		dir := t.TempDir()
		src := filepath.Join(dir, "a.tar.gz")
		os.WriteFile(src, tarGz(h), 0o644)
		dst := filepath.Join(dir, "dst")
		os.Mkdir(dst, 0o755)
		if err := untar(src, dst); err == nil {
			t.Errorf("accepted %s -> %s", h.Name, h.Linkname)
		}
	}
}

func TestBetter(t *testing.T) {
	dir := t.TempDir()
	nv := hardware.Info{GPUs: []hardware.GPU{{Vendor: "nvidia", VRAMMB: 2048, Compute: 6.1, Driver: "580.196.11"}}}
	got := Better(nv, dir)
	if want := runtime.GOOS == "linux" && runtime.GOARCH == "amd64"; (got != nil) != want {
		t.Fatalf("offer %v, want one: %v", got, want)
	}
	for _, g := range []hardware.GPU{{Vendor: "amd", VRAMMB: 8192}, {Vendor: "nvidia", Compute: 3.5}, {Vendor: "nvidia", Compute: 8.6, Driver: "470.1"}} {
		if b := Better(hardware.Info{GPUs: []hardware.GPU{g}}, dir); b != nil {
			t.Errorf("%+v: offered %s", g, b.Name)
		}
	}
	server := Server(dir, Builds["cuda12"])
	os.MkdirAll(filepath.Dir(server), 0o755)
	os.WriteFile(server, nil, 0o755)
	if b := Better(nv, dir); b != nil {
		t.Error("offered although it is installed")
	}
}
