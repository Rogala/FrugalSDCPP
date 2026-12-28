package engine

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// config.json names a model in a sub-folder: the models in the folders next to it are listed too.
func TestModelDirsSubfolder(t *testing.T) {
	root := t.TempDir()
	var first string
	for _, n := range []string{"diffusion_models/z_image_turbo/a.safetensors", "diffusion_models/z_image/b.safetensors", "diffusion_models/c.safetensors"} {
		p := filepath.Join(root, filepath.FromSlash(n))
		if os.MkdirAll(filepath.Dir(p), 0o755) != nil || os.WriteFile(p, []byte("x"), 0o644) != nil {
			t.Fatal("cannot write")
		}
		if first == "" {
			first = p
		}
	}
	for _, models := range []string{root, ""} {
		d := ModelDirs(Config{ModelsDir: models, DiffusionModel: first})
		got := d.List()["diffusion_models"]
		slices.Sort(got)
		if !slices.Equal(got, []string{"c.safetensors", "z_image/b.safetensors", "z_image_turbo/a.safetensors"}) || d.Name("diffusion_models", first) != "z_image_turbo/a.safetensors" {
			t.Fatalf("models_dir %q: %v, %s", models, got, d.Name("diffusion_models", first))
		}
	}
	if got := kindDir("diffusion_models", filepath.Join(root, "elsewhere", "a.safetensors")); got != filepath.Join(root, "elsewhere") {
		t.Fatal(got)
	}
}
