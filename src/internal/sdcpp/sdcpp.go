// Package sdcpp knows the stable-diffusion.cpp (sd-server) builds FrugalSDCPP runs on, picks the one for this PC
// and downloads it from where it is published, checking every file against its SHA-256.
package sdcpp

import (
	"archive/zip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/hardware"
)

// Asset is one archive of a build.
type Asset struct {
	URL    string
	SHA256 string
	Size   int64
}

// Build is one sd-server build; it is unpacked into <sdcpp folder>/<Name>/.
type Build struct {
	Name   string  // cpu, cuda12, vulkan
	Title  string  // what the UI says
	Page   string  // where it is published, for people to check
	Assets []Asset // all are unpacked into the same folder
}

// Size is the download size of the whole build.
func (b Build) Size() int64 {
	var n int64
	for _, a := range b.Assets {
		n += a.Size
	}
	return n
}

// Published reports whether the build can be downloaded (every archive has a known address and checksum).
func (b Build) Published() bool {
	for _, a := range b.Assets {
		if a.URL == "" || a.SHA256 == "" {
			return false
		}
	}
	return len(b.Assets) > 0
}

// Builds are pinned: the same files on every PC. Our processor and Vulkan builds (with etc/patches) come inside the
// FrugalSDCPP folder (sdcpp/cpu, sdcpp/vulkan), so a PC without a card or with an AMD card needs no download. Both
// carry every ggml processor variant (from SSE4.2 to AVX-512, Zen 4) and pick the one for this processor at start.
// The official CUDA build is downloaded: with the CUDA runtime it is about 1 GB.
var Builds = map[string]Build{
	"cuda12": {Name: "cuda12", Title: "stable-diffusion.cpp for NVIDIA cards (CUDA 12)",
		Page: "https://github.com/leejet/stable-diffusion.cpp/releases/tag/" + Tag,
		Assets: []Asset{
			{officialURL + "sd-master-da36a8e-bin-win-cuda12-x64.zip", "d8798dad2d6badc28f52ee4b8179df44e8cd70cd5bdb2610cb2f0dc7dca46d44", 444001533},
			{officialURL + "cudart-sd-bin-win-cu12-x64.zip", "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d", 563452046},
		}},
	"vulkan": {Name: "vulkan", Title: "stable-diffusion.cpp for AMD and other cards (Vulkan, with the FrugalSDCPP patches), included"},
	"cpu":    {Name: "cpu", Title: "stable-diffusion.cpp for processors (with the FrugalSDCPP patches), included"},
}

// Tag is the stable-diffusion.cpp release every build is made from (also $SdTag in etc/setup.ps1).
const Tag = "master-1266-da36a8e"

const officialURL = "https://github.com/leejet/stable-diffusion.cpp/releases/download/" + Tag + "/"

// Choose picks the build for this PC: CUDA for an NVIDIA card, Vulkan for an AMD card, else the processor.
func Choose(hw hardware.Info) Build {
	if g := hw.BestGPU(); g != nil {
		if g.Vendor == "nvidia" {
			return Builds["cuda12"]
		}
		return Builds["vulkan"]
	}
	return Builds["cpu"]
}

// Server is the sd-server path of build b inside dir.
func Server(dir string, b Build) string { return filepath.Join(dir, b.Name, exe("sd-server")) }

// Installed reports whether build b is unpacked in dir.
func Installed(dir string, b Build) bool {
	_, err := os.Stat(Server(dir, b))
	return err == nil
}

// Tuning is what a card with little memory needs. Measured on a GT 1030 2 GB (doc/notes-home.md): the Z-Image
// weights do not fit, so they stay in RAM (--offload-to-cpu), and the VAE decodes in tiles.
func Tuning(g *hardware.GPU) (offload, tiling bool) {
	if g == nil || g.VRAMMB == 0 {
		return false, false
	}
	return g.VRAMMB < 6*1024, g.VRAMMB <= 4*1024
}

// Progress is a download's state for the UI.
type Progress struct {
	State string `json:"state"` // idle, downloading, failed, done
	Done  int64  `json:"done"`
	Total int64  `json:"total"`
	Error string `json:"error,omitempty"`
}

// Downloader fetches one build at a time.
type Downloader struct {
	mu sync.Mutex
	p  Progress
}

// Progress returns a copy of the current state.
func (d *Downloader) Progress() Progress {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.p
}

func (d *Downloader) set(f func(p *Progress)) {
	d.mu.Lock()
	f(&d.p)
	d.mu.Unlock()
}

// Begin marks a download as started; it returns false if one is running already.
func (d *Downloader) Begin(total int64) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.p.State == "downloading" {
		return false
	}
	d.p = Progress{State: "downloading", Total: total}
	return true
}

// Fetch downloads build b into dir/<name>/; call it after Begin. Partial files are kept in dir/.download/ and
// the folder appears only when everything is checked and unpacked.
func (d *Downloader) Fetch(ctx context.Context, dir string, b Build) error {
	err := d.fetch(ctx, dir, b)
	d.set(func(p *Progress) {
		if err != nil {
			p.State, p.Error = "failed", err.Error()
		} else {
			p.State, p.Done = "done", p.Total
		}
	})
	return err
}

func (d *Downloader) fetch(ctx context.Context, dir string, b Build) error {
	if !b.Published() {
		return fmt.Errorf("the %s build is not published yet", b.Name)
	}
	tmp := filepath.Join(dir, ".download")
	unpack := filepath.Join(tmp, b.Name)
	if err := os.RemoveAll(unpack); err != nil {
		return err
	}
	if err := os.MkdirAll(unpack, 0o755); err != nil {
		return err
	}
	var before int64
	for _, a := range b.Assets {
		zipPath := filepath.Join(tmp, filepath.Base(a.URL))
		if err := d.download(ctx, a, zipPath, before); err != nil {
			return err
		}
		if err := unzip(zipPath, unpack); err != nil {
			return fmt.Errorf("%s: %w", filepath.Base(a.URL), err)
		}
		os.Remove(zipPath)
		before += a.Size
	}
	if _, err := os.Stat(filepath.Join(unpack, exe("sd-server"))); err != nil {
		return errors.New("the archive has no sd-server")
	}
	final := filepath.Join(dir, b.Name)
	if err := os.RemoveAll(final); err != nil {
		return err
	}
	if err := os.Rename(unpack, final); err != nil {
		return err
	}
	os.Remove(tmp) // only if empty: a half-done download of another build stays
	return nil
}

// download writes a to path, checking its size and SHA-256; a file already there and correct is kept.
func (d *Downloader) download(ctx context.Context, a Asset, path string, before int64) error {
	if ok, _ := checkFile(path, a); ok {
		d.set(func(p *Progress) { p.Done = before + a.Size })
		return nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, a.URL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "FrugalSDCPP")
	client := &http.Client{Timeout: 0, Transport: &http.Transport{Proxy: http.ProxyFromEnvironment,
		ResponseHeaderTimeout: 60 * time.Second}}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s: %s", a.URL, resp.Status)
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	h := sha256.New()
	var got int64
	buf := make([]byte, 1<<20)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, err := f.Write(buf[:n]); err != nil {
				f.Close()
				return err
			}
			h.Write(buf[:n])
			got += int64(n)
			if got > a.Size {
				f.Close()
				os.Remove(path)
				return fmt.Errorf("%s is larger than expected", filepath.Base(path))
			}
			d.set(func(p *Progress) { p.Done = before + got })
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			f.Close()
			return rerr
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	if sum := hex.EncodeToString(h.Sum(nil)); got != a.Size || !strings.EqualFold(sum, a.SHA256) {
		os.Remove(path)
		return fmt.Errorf("%s does not match its checksum (got %d bytes, SHA-256 %s); nothing was installed",
			filepath.Base(path), got, sum)
	}
	return nil
}

func checkFile(path string, a Asset) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return false, err
	}
	return n == a.Size && strings.EqualFold(hex.EncodeToString(h.Sum(nil)), a.SHA256), nil
}

// unzip unpacks src into dst; entries that would land outside dst are refused.
func unzip(src, dst string) error {
	r, err := zip.OpenReader(src)
	if err != nil {
		return err
	}
	defer r.Close()
	root, err := filepath.Abs(dst)
	if err != nil {
		return err
	}
	for _, f := range r.File {
		p := filepath.Join(root, filepath.FromSlash(f.Name))
		if p != root && !strings.HasPrefix(p, root+string(filepath.Separator)) {
			return fmt.Errorf("unsafe path in archive: %s", f.Name)
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return err
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		out, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o755)
		if err != nil {
			in.Close()
			return err
		}
		_, err = io.Copy(out, in)
		in.Close()
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
	}
	return nil
}
