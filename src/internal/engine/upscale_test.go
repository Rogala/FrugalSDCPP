package engine

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Upscale needs no image model, reads .pth files in its own folder only, and lists none the engine cannot read.
func TestUpscale(t *testing.T) {
	root := t.TempDir()
	net := touch(t, root, "upscale_models", "x4.pth")
	b := "\x80\x02"
	for _, n := range []string{"conv_first.weight", "body.0.rdb1.conv1.weight", "conv_up1.weight"} {
		b += "X" + string([]byte{byte(len(n)), 0, 0, 0}) + n + "(K@K\x03K\x03K\x03t"
	}
	if err := os.WriteFile(net, []byte(b), 0o644); err != nil {
		t.Fatal(err)
	}
	touch(t, root, "upscale_models", "other.pth")
	touch(t, root, "vae", "x.pth")
	c := Config{ModelsDir: root, LoraDir: filepath.Join(root, "loras")}
	c.Dirs = ModelDirs(c)
	if got := c.Dirs.List(); !slices.Equal(got["upscale_models"], []string{"x4.pth"}) || len(got["vae"]) > 0 {
		t.Error(got)
	}
	c.DiffusionModel, c.VAE = "a", "b"
	bare, err := c.WithFiles(Files{Bare: true}, "tae")
	if err != nil {
		t.Fatal(err)
	}
	e := &Engine{cfg: bare}
	e.setFiles()
	args := strings.Join(e.args(1), "|")
	if strings.Contains(args, "--model|") || strings.Contains(args, "--diffusion-model") || strings.Contains(args, "--vae") || e.state.Files.Diffusion != "" || !strings.Contains(args, "--model-dir|"+filepath.Join(root, "upscale_models")) {
		t.Error(args, e.state.Files)
	}
}
