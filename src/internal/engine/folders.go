package engine

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// Dirs maps each folder kind (diffusion_models, text_encoders, vae, controlnet, loras) to the folders searched for
// it: the one of config.json first, then those of extra_model_dirs.
type Dirs map[string][]string

// The sub-folders of a ComfyUI or Fooocus models folder that hold each kind; the older ComfyUI names too.
// "checkpoints" is left out: its files have the text encoder and the VAE inside.
var kindFolders = map[string][]string{
	"diffusion_models": {"diffusion_models", "unet"},
	"text_encoders":    {"text_encoders", "clip"},
	"vae":              {"vae"},
	"controlnet":       {"controlnet", "model_patches"},
	"loras":            {"loras"},
}

// ModelDirs lists the model folders of cfg by kind.
func ModelDirs(cfg Config) Dirs {
	root := cfg.ModelsDir
	if root == "" {
		root = filepath.Dir(filepath.Dir(cfg.DiffusionModel))
	}
	// A file named in config.json says where its kind is; without one it is the sub-folder of models_dir.
	own := func(kind, p string) []string {
		if p == "" {
			return []string{filepath.Join(root, kind)}
		}
		return []string{filepath.Dir(p)}
	}
	d := Dirs{"diffusion_models": own("diffusion_models", cfg.DiffusionModel), "text_encoders": own("text_encoders", cfg.LLM),
		"vae": own("vae", cfg.VAE), "controlnet": own("controlnet", cfg.ControlNet)}
	if cfg.LoraDir != "" {
		d["loras"] = []string{cfg.LoraDir}
	}
	for _, x := range cfg.ExtraDirs {
		root := extraRoot(x)
		for kind, names := range kindFolders {
			if kind == "loras" && !lorasByRoot(cfg.LoraDir) {
				continue
			}
			for _, n := range names {
				p := filepath.Join(root, n)
				if isDir(p) && !slices.ContainsFunc(d[kind], func(o string) bool { return sameDir(o, p) }) {
					d[kind] = append(d[kind], p)
				}
			}
		}
	}
	return d
}

// extraRoot is the models folder of x: people give either ComfyUI/models or the ComfyUI folder itself.
func extraRoot(x string) string {
	if p := filepath.Join(x, "models"); isDir(p) {
		return p
	}
	return x
}

// lorasByRoot tells whether sd-server can search several LoRA folders: it takes them as "loras" inside --model-dir
// folders, so ours must have that name.
func lorasByRoot(loraDir string) bool { return filepath.Base(loraDir) == "loras" }

func isDir(p string) bool {
	fi, err := os.Stat(p)
	return err == nil && fi.IsDir()
}

func sameDir(a, b string) bool {
	x, err1 := os.Stat(a)
	y, err2 := os.Stat(b)
	return err1 == nil && err2 == nil && os.SameFile(x, y)
}

// Find returns the full path of a file by its name in the folders of kind: "a.safetensors", or "anime/a.safetensors"
// in a sub-folder. The name comes from the page, so it must stay inside the folder.
func (d Dirs) Find(kind, name string) (string, error) {
	if name == "" || name != path.Clean(name) || name == "." || strings.Contains(name, "\\") || !filepath.IsLocal(filepath.FromSlash(name)) {
		return "", fmt.Errorf("bad file name %q", name)
	}
	for _, dir := range d[kind] {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
			return p, nil
		}
	}
	return "", fmt.Errorf("%s is not in %s", name, strings.Join(d[kind], ", "))
}

// Name is the name Find takes for the file p: its path inside the folder of kind, with "/".
func (d Dirs) Name(kind, p string) string {
	for _, dir := range d[kind] {
		if rel, err := filepath.Rel(dir, p); err == nil && filepath.IsLocal(rel) {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.Base(p)
}

// maxDepth of sub-folders that are read: enough for any sorting by hand, and a link that points to a folder above
// itself cannot go round for ever.
const maxDepth = 5

// List lists the .safetensors files of each folder kind with those in sub-folders (people sort their models), by the
// names Find takes; it works before the engine runs. A name that is in several folders is listed once: Find takes
// the first.
func (d Dirs) List() map[string][]string {
	out := map[string][]string{}
	for kind := range kindFolders {
		out[kind] = []string{}
		seen := map[string]bool{}
		var walk func(dir, prefix string, depth int)
		walk = func(dir, prefix string, depth int) {
			list, _ := os.ReadDir(dir)
			for _, f := range list {
				name := prefix + f.Name()
				full := filepath.Join(dir, f.Name())
				folder := f.IsDir()
				if f.Type()&(os.ModeSymlink|os.ModeIrregular) != 0 {
					folder = isDir(full) // a link (or a Windows junction) to a folder on another disk
				}
				switch {
				case folder && depth < maxDepth && !strings.HasPrefix(f.Name(), "."):
					walk(full, name+"/", depth+1)
				case !folder && strings.EqualFold(filepath.Ext(name), ".safetensors") && !seen[name]:
					seen[name] = true
					out[kind] = append(out[kind], name)
				}
			}
		}
		for _, dir := range d[kind] {
			walk(dir, "", 0)
		}
	}
	return out
}

// File is a model file as the page lists it.
type File struct {
	Name   string  `json:"name"`
	SizeGB float64 `json:"size_gb"`
}

// Files is List with the sizes.
func (d Dirs) Files() map[string][]File {
	out := map[string][]File{}
	for kind, names := range d.List() {
		out[kind] = []File{}
		for _, n := range names {
			f := File{Name: n}
			if p, err := d.Find(kind, n); err == nil {
				if fi, err := os.Stat(p); err == nil {
					f.SizeGB = math.Round(float64(fi.Size())/1e6) / 1000
				}
			}
			out[kind] = append(out[kind], f)
		}
	}
	return out
}

// CheckExtraDirs cleans the folders typed in Settings and refuses one that is not there or has no model sub-folder.
func CheckExtraDirs(dirs []string) ([]string, error) {
	out := []string{}
	for _, x := range dirs {
		x = strings.Trim(strings.TrimSpace(x), `"`)
		if x == "" {
			continue
		}
		x = filepath.Clean(x)
		if !filepath.IsAbs(x) {
			return nil, fmt.Errorf("%s: write the full path of the folder", x)
		}
		if !isDir(x) {
			return nil, fmt.Errorf("%s: no such folder", x)
		}
		found := false
		for _, names := range kindFolders {
			for _, n := range names {
				found = found || isDir(filepath.Join(extraRoot(x), n))
			}
		}
		if !found {
			return nil, fmt.Errorf("%s has no diffusion_models, unet, text_encoders, clip, vae, loras or controlnet folder", x)
		}
		if !slices.Contains(out, x) {
			out = append(out, x)
		}
	}
	return out, nil
}

// SaveExtraDirs writes "extra_model_dirs" in config.json and leaves the rest of the file as the person wrote it.
func SaveExtraDirs(path string, dirs []string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	data = bytes.TrimPrefix(data, []byte("\xef\xbb\xbf"))
	list, err := json.Marshal(dirs)
	if err != nil {
		return err
	}
	line := append([]byte(`"extra_model_dirs": `), list...)
	// The strings of the list may hold a "]".
	old := regexp.MustCompile(`"extra_model_dirs"\s*:\s*\[(?:[^\]"]|"(?:[^"\\]|\\.)*")*\]`)
	head := regexp.MustCompile(`"engine"\s*:\s*\{`)
	if at := old.FindIndex(data); at != nil {
		data = slices.Concat(data[:at[0]], line, data[at[1]:])
	} else if at := head.FindIndex(data); at != nil {
		data = slices.Concat(data[:at[1]], []byte("\n    "), line, []byte(","), data[at[1]:])
	} else {
		return fmt.Errorf("%s has no \"engine\" settings to change", path)
	}
	if !json.Valid(data) {
		return errors.New(path + ": cannot change extra_model_dirs; edit the file by hand")
	}
	return os.WriteFile(path, data, 0o644)
}
