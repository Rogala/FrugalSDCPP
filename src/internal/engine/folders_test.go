package engine

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func touch(t *testing.T, parts ...string) string {
	t.Helper()
	p := filepath.Join(parts...)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// Models of a ComfyUI folder are found, our own folder wins, and switching keeps knowing every folder after a file
// was taken from another one or the model had no LLM encoder (FLUX.1).
func TestExtraDirs(t *testing.T) {
	own, comfy := filepath.Clean(t.TempDir()), filepath.Join(t.TempDir(), "Comfy [1] $x")
	cfg := Config{DiffusionModel: touch(t, own, "diffusion_models", "a.safetensors"), LLM: touch(t, own, "text_encoders", "te.safetensors"),
		VAE: touch(t, own, "vae", "ae.safetensors"), LoraDir: filepath.Dir(touch(t, own, "loras", "l1.safetensors"))}
	b := touch(t, comfy, "models", "unet", "b.safetensors")
	touch(t, comfy, "models", "diffusion_models", "a.safetensors")
	t5 := touch(t, comfy, "models", "clip", "t5.safetensors")
	touch(t, comfy, "models", "loras", "l2.safetensors")

	dirs, err := CheckExtraDirs([]string{"", ` "` + comfy + `" `, comfy})
	if err != nil || !slices.Equal(dirs, []string{comfy}) {
		t.Fatal(dirs, err)
	}
	for _, bad := range []string{"models", filepath.Join(comfy, "none"), filepath.Join(comfy, "models", "vae2"), own + "/loras"} {
		if _, err := CheckExtraDirs([]string{bad}); err == nil {
			t.Errorf("%s was accepted", bad)
		}
	}
	cfg.ExtraDirs = dirs
	cfg.Dirs = ModelDirs(cfg)
	got := cfg.Dirs.List()
	if !slices.Equal(got["diffusion_models"], []string{"a.safetensors", "b.safetensors"}) || !slices.Equal(got["loras"], []string{"l1.safetensors", "l2.safetensors"}) {
		t.Error(got)
	}
	flux, err := cfg.WithFiles(Files{Diffusion: "b.safetensors", T5XXL: "t5.safetensors", VAE: "ae.safetensors"}, "")
	if err != nil || flux.DiffusionModel != b || flux.T5XXL != t5 {
		t.Fatal(flux, err)
	}
	back, err := flux.WithFiles(Files{Diffusion: "a.safetensors", LLM: "te.safetensors", VAE: "ae.safetensors"}, "")
	if err != nil || back.DiffusionModel != cfg.DiffusionModel || back.LLM != cfg.LLM {
		t.Fatal(back, err)
	}
	args := strings.Join((&Engine{cfg: cfg}).args(1), "|")
	if want := "--model-dir|" + own + "|--model-dir|" + filepath.Join(comfy, "models") + "|"; !strings.Contains(args, want) || strings.Contains(args, "--lora-model-dir") {
		t.Error(args)
	}

	path := filepath.Join(t.TempDir(), "config.json")
	for _, in := range []string{"{\"engine\": {\n    \"threads\": 0\n  }}", "{\"engine\": {\"extra_model_dirs\": [\"D:\\\\a]b\"], \"threads\": 0}}"} {
		os.WriteFile(path, []byte(in), 0o644)
		if err := SaveExtraDirs(path, dirs); err != nil {
			t.Fatal(err)
		}
		c, err := LoadConfig(path)
		if c == nil { // the files are not set: only the list matters here
			data, _ := os.ReadFile(path)
			if !strings.Contains(string(data), "Comfy [1] $x") || strings.Contains(string(data), "a]b") {
				t.Error(string(data), err)
			}
		}
	}
}

// Models sorted into sub-folders are listed by their path, found by it, and named the same while they run.
func TestSubFolders(t *testing.T) {
	own := t.TempDir()
	cfg := Config{DiffusionModel: touch(t, own, "diffusion_models", "a.safetensors"), LLM: touch(t, own, "text_encoders", "te.safetensors"),
		VAE: touch(t, own, "vae", "ae.safetensors")}
	b := touch(t, own, "diffusion_models", "anime", "my models", "b.safetensors")
	touch(t, own, "diffusion_models", ".cache", "c.safetensors")
	touch(t, own, "diffusion_models", "anime", "notes.txt")
	tae := touch(t, own, "vae", "small", "tae.safetensors")
	touch(t, own, "secret.safetensors")
	cfg.Dirs = ModelDirs(cfg)
	if got := cfg.Dirs.List()["diffusion_models"]; !slices.Equal(got, []string{"a.safetensors", "anime/my models/b.safetensors"}) {
		t.Fatal(got)
	}
	c, err := cfg.WithFiles(Files{Diffusion: "anime/my models/b.safetensors", LLM: "te.safetensors", VAE: "ae.safetensors", TAE: "small/tae.safetensors", TAEDecode: true}, "")
	if err != nil || c.DiffusionModel != b || c.TAE != tae || !c.TAEDecode {
		t.Fatal(c, err)
	}
	e := &Engine{cfg: c}
	e.setFiles()
	if f := e.state.Files; f.Diffusion != "anime/my models/b.safetensors" || f.TAE != "small/tae.safetensors" || f.VAE != "ae.safetensors" || !f.TAEDecode || f.LLM != "te.safetensors" {
		t.Error(f)
	}
	for _, bad := range []string{"", ".", "..", "../secret.safetensors", "anime/../../secret.safetensors", "/etc/passwd", `anime\b.safetensors`, "C:/x.safetensors", "anime", "anime//b.safetensors"} {
		if p, err := cfg.Dirs.Find("diffusion_models", bad); err == nil {
			t.Errorf("%q gave %s", bad, p)
		}
	}
}

// Our config.json names no model: every file is the person's choice.
func TestNoFilesInConfig(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	os.WriteFile(path, []byte(`{"engine": {"sd_server": "auto", "models_dir": "models"}}`), 0o644)
	c, err := LoadConfig(path)
	var missing *MissingFiles
	if c == nil || !errors.As(err, &missing) || !strings.HasPrefix(err.Error(), "files not found") {
		t.Fatal(c, err)
	}
	for _, kind := range []string{"diffusion_models", "text_encoders", "vae", "controlnet", "loras"} {
		if want := filepath.Join(dir, "models", kind); !isDir(want) || !slices.Equal(c.Dirs[kind], []string{want}) {
			t.Error(kind, c.Dirs[kind])
		}
	}
	m, te, vae := touch(t, dir, "models", "diffusion_models", "x", "any.safetensors"), touch(t, dir, "models", "text_encoders", "t.safetensors"), touch(t, dir, "models", "vae", "v.safetensors")
	got, err := c.WithFiles(Files{Diffusion: "x/any.safetensors", LLM: "t.safetensors", VAE: "v.safetensors", TAE: "none"}, c.TAE)
	if err != nil || got.DiffusionModel != m || got.LLM != te || got.VAE != vae {
		t.Fatal(got, err)
	}
}
