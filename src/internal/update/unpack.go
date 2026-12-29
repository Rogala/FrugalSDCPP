package update

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// place is where an archive entry goes in dst: the archive has everything in one folder, FrugalSDCPP/, which is left
// out. An empty path: the entry is that folder. What would land outside is refused.
func place(dst, name string) (string, error) {
	name = strings.ReplaceAll(name, `\`, "/") // Compress-Archive of Windows PowerShell 5.1 writes backslashes
	rel, ok := strings.CutPrefix(name, "FrugalSDCPP/")
	rel = strings.TrimSuffix(rel, "/")
	if ok && rel == "" {
		return "", nil
	}
	if !ok || !filepath.IsLocal(filepath.FromSlash(rel)) || path.Clean(rel) != rel {
		return "", fmt.Errorf("unsafe path in archive: %s", name)
	}
	return filepath.Join(dst, filepath.FromSlash(rel)), nil
}

func write(p string, r io.Reader, mode fs.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	f, err := os.OpenFile(p, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode) // never through a link that is already there
	if err != nil {
		return err
	}
	_, err = io.Copy(f, r)
	return errors.Join(err, f.Sync(), f.Close()) // on the disk before the old version goes away
}

func unpack(archive, dst string) error {
	if err := os.MkdirAll(dst, 0o755); err != nil {
		return err
	}
	if strings.HasSuffix(archive, ".zip") {
		return unzip(archive, dst)
	}
	return untar(archive, dst)
}

func unzip(archive, dst string) error {
	r, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer r.Close()
	for _, f := range r.File {
		p, err := place(dst, f.Name)
		if err != nil {
			return err
		}
		if p == "" {
			continue
		}
		if strings.HasSuffix(f.Name, "/") || strings.HasSuffix(f.Name, `\`) {
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
			continue
		}
		in, err := f.Open()
		if err != nil {
			return err
		}
		err = write(p, in, 0o755)
		in.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func untar(archive, dst string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	for tr := tar.NewReader(gz); ; {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		p, err := place(dst, h.Name)
		if err != nil {
			return err
		}
		if p == "" {
			continue
		}
		switch h.Typeflag {
		case tar.TypeDir:
			err = os.MkdirAll(p, 0o755)
		case tar.TypeReg:
			err = write(p, tr, fs.FileMode(h.Mode)&0o755|0o600)
		case tar.TypeSymlink: // between the lib*.so names of one folder
			if h.Linkname == "" || h.Linkname == ".." || strings.ContainsAny(h.Linkname, `/\`) {
				return fmt.Errorf("unsafe link in archive: %s -> %s", h.Name, h.Linkname)
			}
			err = os.Symlink(h.Linkname, p)
		default:
			err = fmt.Errorf("unexpected entry in archive: %s", h.Name)
		}
		if err != nil {
			return err
		}
	}
}
