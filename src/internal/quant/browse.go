package quant

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"

	"frugalsdcpp/internal/engine"
	st "frugalsdcpp/internal/safetensors"
)

// Folder is a folder in the file browser.
type Folder struct {
	Name string `json:"name"`
	Path string `json:"path"`
}

// Listing is one folder of this PC: the source of a conversion can lie anywhere, so that people do not have to copy
// a large original into the models folder.
type Listing struct {
	Dir     string   `json:"dir"`    // "": the list of drives
	Parent  string   `json:"parent"` // "" at the top of a drive: back to the drives
	Folders []Folder `json:"folders"`
	Files   []File   `json:"files"` // the .safetensors files, with Path
}

// Browse lists dir, or the drives when it is empty. Hidden and system entries that cannot be read are left out.
func Browse(dir string) (Listing, error) {
	l := Listing{Folders: []Folder{}, Files: []File{}}
	if dir == "" {
		l.Folders = append(l.Folders, drives()...)
		return l, nil
	}
	if !filepath.IsAbs(dir) {
		return l, errors.New("the folder needs its full path")
	}
	dir = filepath.Clean(dir)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return l, err
	}
	l.Dir = dir
	if p := filepath.Dir(dir); p != dir {
		l.Parent = p
	}
	for _, e := range entries {
		name, p := e.Name(), filepath.Join(dir, e.Name())
		if strings.HasPrefix(name, ".") || strings.HasPrefix(name, "$") {
			continue
		}
		folder := e.IsDir()
		if !folder && !e.Type().IsRegular() { // a link or a junction
			info, err := os.Stat(p)
			folder = err == nil && info.IsDir()
		}
		if folder {
			l.Folders = append(l.Folders, Folder{Name: name, Path: p})
		} else if n, _ := st.Part(name); n > 1 { // a model in parts is one row
			continue
		} else if f, err := Outside(p); err == nil {
			l.Files = append(l.Files, f)
		}
	}
	return l, nil
}

// Outside describes a .safetensors file by its full path; Name is the path with "/", Kind a guess from its layers.
func Outside(p string) (File, error) {
	if !filepath.IsAbs(p) || !strings.EqualFold(filepath.Ext(p), ".safetensors") {
		return File{}, errors.New("not a full path of a .safetensors file")
	}
	info, err := os.Stat(p)
	if err != nil {
		return File{}, err
	}
	if !info.Mode().IsRegular() {
		return File{}, errors.New("not a file")
	}
	p = filepath.Clean(p)
	f := readHeader(p, info)
	f.Path, f.Name = p, filepath.ToSlash(p)
	f.SizeGB = math.Round(float64(engine.SizeOf(p))/1e7) / 100
	_, f.Parts = st.Part(p)
	f.Ours = isOurs(filepath.Base(p))
	return f, nil
}

// kindOf tells from the layer names which models folder a file belongs to. The person can change it.
func kindOf(p string) string {
	f, err := st.Open(p)
	if err != nil {
		return "diffusion_models"
	}
	defer f.Close()
	for name := range f.ByName {
		for _, x := range []string{"control_layers.", "lllite_", "zero_convs.", "controlnet_"} {
			if strings.HasPrefix(name, x) {
				return "controlnet"
			}
		}
	}
	for name := range f.ByName {
		if strings.HasPrefix(name, "model.diffusion_model.") {
			return "diffusion_models"
		}
	}
	for name := range f.ByName {
		// Language models (Qwen, Gemma, Mistral), T5 and CLIP.
		for _, x := range []string{"model.layers.", "model.language_model.", "encoder.block.", "text_model."} {
			if strings.HasPrefix(name, x) {
				return "text_encoders"
			}
		}
	}
	return "diffusion_models"
}
