package video

import (
	"archive/tar"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/bodgit/sevenzip"
	"github.com/ulikunitz/xz"

	"frugalsdcpp/internal/sdcpp"
)

// Package is an FFmpeg build people can download. FFmpeg is not ours and not in our archive: it comes from where it is
// published, always the same checked file. Both are GPL builds: only those have libx264, which writes the MP4.
type Package struct {
	Title string
	Page  string
	Asset sdcpp.Asset
}

var packages = map[string]Package{
	"windows/amd64": {"FFmpeg 9.1 essentials (gyan.dev)", "https://www.gyan.dev/ffmpeg/builds/", sdcpp.Asset{
		URL:    "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.7z",
		SHA256: "835b9a733445ba7a56a37a26cf7bde84e2f3ce7da2a8ec984276bb2abb1b922c", Size: 36671021}},
	// The last build of a month: BtbN keeps those for two years, the others for two weeks.
	"linux/amd64": {"FFmpeg 9.1 GPL (BtbN)", "https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2026-11-30-12-45", sdcpp.Asset{
		URL:    "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n9.1-7-gb19b76de55-linux64-gpl-9.1.tar.xz",
		SHA256: "1baa4ab43583a6c9882e7c7e61ed3bf16f8f09254c9a4265d616c30fe1fdf173", Size: 64532092}},
}

// Offer is the build for this PC, nil when there is none.
func Offer() *Package {
	if p, ok := packages[runtime.GOOS+"/"+runtime.GOARCH]; ok {
		return &p
	}
	return nil
}

// Fetch downloads p, takes the two programs and the licence into dir and deletes the archive; call it after d.Begin.
func Fetch(ctx context.Context, d *sdcpp.Downloader, p Package, dir string) error {
	return d.Do(func() error {
		tmp := filepath.Join(dir, ".download")
		if err := os.MkdirAll(tmp, 0o755); err != nil {
			return err
		}
		archive := filepath.Join(tmp, path.Base(p.Asset.URL))
		if err := d.Get(ctx, p.Asset, archive); err != nil {
			return err
		}
		if err := Unpack(archive, dir); err != nil {
			return fmt.Errorf("%s: %w", path.Base(p.Asset.URL), err)
		}
		return os.RemoveAll(tmp)
	})
}

// wanted is the name a file of the archive gets in our folder, "" when it is not needed.
func wanted(name string) string {
	dir, base := path.Split(strings.ReplaceAll(name, `\`, "/"))
	switch base {
	case exe("ffmpeg"), exe("ffprobe"):
		if path.Base(dir) == "bin" {
			return base
		}
	case "LICENSE", "LICENSE.txt":
		if strings.Count(dir, "/") == 1 {
			return base
		}
	}
	return ""
}

// Unpack takes what is wanted from a .7z or .tar.xz. A program appears in dir only when it is whole.
func Unpack(archive, dir string) error {
	got := map[string]bool{}
	take := func(name string, r io.Reader) error {
		part := filepath.Join(dir, name+".part")
		f, err := os.OpenFile(part, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o755)
		if err != nil {
			return err
		}
		_, err = io.Copy(f, r)
		if err = errors.Join(err, f.Close()); err != nil {
			os.Remove(part)
			return err
		}
		got[name] = true
		return os.Rename(part, filepath.Join(dir, name))
	}
	var err error
	if strings.HasSuffix(archive, ".7z") {
		err = from7z(archive, take)
	} else {
		err = fromTarXz(archive, take)
	}
	if err == nil && !(got[exe("ffmpeg")] && got[exe("ffprobe")]) {
		err = errors.New("the archive has no FFmpeg")
	}
	return err
}

func from7z(archive string, take func(string, io.Reader) error) error {
	z, err := sevenzip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer z.Close()
	for _, f := range z.File {
		name := wanted(f.Name)
		if name == "" || !f.Mode().IsRegular() {
			continue
		}
		r, err := f.Open()
		if err != nil {
			return err
		}
		err = take(name, r)
		r.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func fromTarXz(archive string, take func(string, io.Reader) error) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	x, err := xz.ReaderConfig{DictCap: 512 << 20}.NewReader(f) // BtbN packs with a dictionary of 256 MiB
	if err != nil {
		return err
	}
	for tr := tar.NewReader(x); ; {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if name := wanted(h.Name); name != "" && h.Typeflag == tar.TypeReg {
			if err := take(name, tr); err != nil {
				return err
			}
		}
	}
}
