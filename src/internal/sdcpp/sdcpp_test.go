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
	"os/exec"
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
		{[]hardware.GPU{{Name: "AMD Radeon(TM) Graphics", Vendor: "amd", VRAMMB: 512}}, "cpu"},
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
	pin := Builds["cuda12"]
	if pin.Stamp == "" {
		t.Skip("no build of ours for this system")
	}
	stamp := func(s string) {
		os.WriteFile(filepath.Join(filepath.Dir(server), "patches.stamp"), []byte(s+"\n"), 0o644)
	}
	if Better(nv, dir) == nil {
		t.Error("the official build without a stamp: no update offered")
	}
	stamp(pin.Stamp)
	if Better(nv, dir) != nil {
		t.Error("offered although it is installed")
	}
	stamp("0123456789ab")
	if Better(nv, dir) != nil {
		t.Error("an unknown (newer or own) build must be left alone")
	}
}

// The new build waits beside the old one and takes its place only in Settle.
func TestSettle(t *testing.T) {
	dir, b := t.TempDir(), Build{Name: "cuda12", Stamp: "new"}
	put := func(folder, text string) {
		os.MkdirAll(filepath.Join(dir, folder), 0o755)
		os.WriteFile(filepath.Join(dir, folder, exe("sd-server")), []byte(text), 0o755)
	}
	read := func() string { s, _ := os.ReadFile(Server(dir, b)); return string(s) }
	put("cuda12", "old")
	if done, err := Settle(dir, b, 0); done || err != nil || !Outdated(dir, b) {
		t.Fatal("nothing to settle yet, and the old build is outdated:", done, err)
	}
	put(".new-cuda12", "new")
	if Outdated(dir, b) || read() != "old" {
		t.Error("the update is downloaded: no second offer, the old one still runs")
	}
	if done, err := Settle(dir, b, 0); !done || err != nil || read() != "new" {
		t.Error("not settled:", done, err, read())
	}
	left, _ := os.ReadDir(dir)
	if len(left) != 1 {
		t.Error("folders left behind:", left)
	}
}

// Windows renames a folder although a program runs from it, but does not delete it: the swap works, the running engine
// goes on, and what is left of its folder goes the next time.
func TestSettleRunning(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows only")
	}
	dir, b := t.TempDir(), Build{Name: "cuda12", Stamp: "new"}
	ping, err := os.ReadFile(filepath.Join(os.Getenv("SystemRoot"), "System32", "ping.exe"))
	if err != nil {
		t.Skip(err)
	}
	os.MkdirAll(filepath.Join(dir, "cuda12"), 0o755)
	os.WriteFile(Server(dir, b), ping, 0o755)
	os.MkdirAll(filepath.Join(dir, ".new-cuda12"), 0o755)
	os.WriteFile(filepath.Join(dir, ".new-cuda12", exe("sd-server")), []byte("new"), 0o755)
	cmd := exec.Command(Server(dir, b), "-n", "60", "127.0.0.1")
	if err := cmd.Start(); err != nil {
		t.Skip(err)
	}
	done, err := Settle(dir, b, 0)
	if s, _ := os.ReadFile(Server(dir, b)); !done || err != nil || string(s) != "new" {
		t.Error("not swapped:", done, err)
	}
	cmd.Process.Kill()
	cmd.Wait()
	Settle(dir, b, 0)
	if left, _ := os.ReadDir(dir); len(left) != 1 {
		t.Error("folders left behind:", left)
	}
	// Off in the middle of a swap: the old build comes back.
	os.Rename(filepath.Join(dir, "cuda12"), filepath.Join(dir, ".old-cuda12"))
	if Settle(dir, b, 0); !Installed(dir, b) {
		t.Error("the old build did not come back")
	}
}
