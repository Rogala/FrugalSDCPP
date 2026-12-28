package engine

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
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

	st "frugalsdcpp/internal/safetensors"
	"frugalsdcpp/internal/upscale"
)

// Dirs maps each folder kind (diffusion_models, text_encoders, vae, controlnet, loras, upscale_models) to the folders searched for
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
	"upscale_models":   {"upscale_models"},
	// ComfyUI keeps the upscalers of video models here: they work on the unfinished video, not on pictures.
	"latent_upscale_models": {"latent_upscale_models"},
}

// kindDir is the folder of kind that holds p. The file may lie in a sub-folder (diffusion_models/z_image_turbo/a.safetensors):
// the folder above is meant then, or the models next to it would not be listed. Without a folder of a known name it is
// the one p is in.
func kindDir(kind, p string) string {
	dir := filepath.Dir(p)
	for up, i := dir, 0; i <= maxDepth && up != filepath.Dir(up); up, i = filepath.Dir(up), i+1 {
		if slices.ContainsFunc(kindFolders[kind], func(n string) bool { return strings.EqualFold(n, filepath.Base(up)) }) {
			return up
		}
	}
	return dir
}

// ModelDirs lists the model folders of cfg by kind.
func ModelDirs(cfg Config) Dirs {
	root := cfg.ModelsDir
	if root == "" {
		root = filepath.Dir(kindDir("diffusion_models", cfg.DiffusionModel))
	}
	// A file named in config.json says where its kind is; without one it is the sub-folder of models_dir.
	own := func(kind, p string) []string {
		if p == "" {
			return []string{filepath.Join(root, kind)}
		}
		return []string{kindDir(kind, p)}
	}
	d := Dirs{"diffusion_models": own("diffusion_models", cfg.DiffusionModel), "text_encoders": own("text_encoders", cfg.LLM),
		"vae": own("vae", cfg.VAE), "controlnet": own("controlnet", cfg.ControlNet),
		"upscale_models": own("upscale_models", ""), "latent_upscale_models": own("latent_upscale_models", "")}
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

// Preprocessor returns the path of an .onnx net that makes control maps, in "preprocessors" next to the other model folders,
// or "".
func (d Dirs) Preprocessor(name string) string {
	if filepath.Base(name) != name || !strings.EqualFold(filepath.Ext(name), ".onnx") {
		return ""
	}
	for _, dirs := range d {
		for _, dir := range dirs {
			// config.json may name a file in a sub-folder: diffusion_models/z_image/a.safetensors.
			for up := filepath.Dir(dir); ; up = filepath.Dir(up) {
				p := filepath.Join(up, "preprocessors", name)
				if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
					return p
				}
				if up == filepath.Dir(up) || up == filepath.Dir(filepath.Dir(dir)) {
					break
				}
			}
		}
	}
	return ""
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
// the first. Of upscale_models it lists the .pth files too, as most ESRGAN nets are published, and only what the engine reads.
func (d Dirs) List() map[string][]string { return d.list(".safetensors") }

func (d Dirs) list(ext string) map[string][]string {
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
				fits := strings.EqualFold(filepath.Ext(name), ext)
				if kind == "upscale_models" && ext == ".safetensors" && !folder {
					fits = (fits || strings.EqualFold(filepath.Ext(name), ".pth")) && upscale.Kind(full) != ""
				}
				switch {
				case folder && depth < maxDepth && !strings.HasPrefix(f.Name(), "."):
					walk(full, name+"/", depth+1)
				case !folder && fits && !seen[name] && !laterPart(name):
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

// laterPart: a model in parts is listed once, by its first part.
func laterPart(name string) bool { n, _ := st.Part(name); return n > 1 }

// SizeOf is the size of a model file, of all its parts together.
func SizeOf(p string) int64 {
	var sum int64
	for _, x := range st.Parts(p) {
		if fi, err := os.Stat(x); err == nil {
			sum += fi.Size()
		}
	}
	return sum
}

// File is a model file as the page lists it.
type File struct {
	Name   string  `json:"name"`
	SizeGB float64 `json:"size_gb"`
	Print  string  `json:"print,omitempty"` // of a tokenizer: what it is recognised by, whatever its name
}

// Tokenizers lists the .json files among the text encoders, each with the first 16 hex digits of its SHA-256.
func (d Dirs) Tokenizers() []File {
	out := []File{}
	for _, n := range d.list(".json")["text_encoders"] {
		p, err := d.Find("text_encoders", n)
		if err != nil {
			continue
		}
		fi, err := os.Stat(p)
		if err != nil || fi.Size() < 1<<20 || fi.Size() > 64<<20 { // config files are smaller
			continue
		}
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		sum := sha256.Sum256(b)
		out = append(out, File{Name: n, SizeGB: math.Round(float64(fi.Size())/1e6) / 1000, Print: hex.EncodeToString(sum[:8])})
	}
	return out
}

// Files is List with the sizes.
func (d Dirs) Files() map[string][]File {
	out := map[string][]File{}
	for kind, names := range d.List() {
		out[kind] = []File{}
		for _, n := range names {
			f := File{Name: n}
			if p, err := d.Find(kind, n); err == nil {
				f.SizeGB = math.Round(float64(SizeOf(p))/1e6) / 1000
			}
			out[kind] = append(out[kind], f)
		}
	}
	out["tokenizers"] = d.Tokenizers()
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
			return nil, fmt.Errorf("%s has no diffusion_models, unet, text_encoders, clip, vae, loras, controlnet or upscale_models folder", x)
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
