package engine

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"testing"
)

func TestThreads(t *testing.T) {
	for in, want := range map[int]int{0: runtime.NumCPU(), 3: 3} {
		a := (&Engine{cfg: Config{Threads: in}}).args(1)
		if i := slices.Index(a, "-t"); i < 0 || a[i+1] != strconv.Itoa(want) {
			t.Errorf("threads %d: %v, want -t %d", in, a, want)
		}
	}
}

// A model that has everything in one file goes to sd-server as a whole model, any other as the diffusion part.
func TestModelSlot(t *testing.T) {
	for want, c := range map[string]Config{
		"--model":           {DiffusionModel: "m"},
		"--diffusion-model": {DiffusionModel: "m", LLM: "te"}, // draws pixels: an encoder, no VAE
	} {
		a := (&Engine{cfg: c}).args(1)
		if i := slices.Index(a, "m"); i < 1 || a[i-1] != want {
			t.Errorf("%v, want %s m", a, want)
		}
	}
}

// The files only a few models need are found in the folders, listed and handed to sd-server.
func TestExtraFiles(t *testing.T) {
	root := t.TempDir()
	put := func(name string, size int) {
		p := filepath.Join(root, filepath.FromSlash(name))
		_ = os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, make([]byte, size), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	put("diffusion_models/m.safetensors", 1)
	put("diffusion_models/u.safetensors", 1)
	put("diffusion_models/wan/high.safetensors", 1)
	put("vae/a.safetensors", 1)
	put("latent_upscale_models/ltx-2/x2-1.1.safetensors", 1)
	put("text_encoders/te.safetensors", 1)
	put("text_encoders/c.safetensors", 1)
	put("text_encoders/lens/any.json", 2<<20)
	put("text_encoders/config.json", 10)
	cfg := Config{ModelsDir: root}
	cfg.Dirs = ModelDirs(cfg)
	toks := cfg.Dirs.Files()["tokenizers"]
	if len(toks) != 1 || toks[0].Name != "lens/any.json" || len(toks[0].Print) != 16 {
		t.Fatalf("tokenizers: %+v", toks)
	}
	c, err := cfg.WithFiles(Files{Diffusion: "m.safetensors", LLM: "te.safetensors", TAE: "none", Bare: true,
		Extra: Extra{Tokenizer: "lens/any.json", Connectors: "c.safetensors", Uncond: "u.safetensors", HighNoise: "wan/high.safetensors", AudioVAE: "a.safetensors", VideoUpscaler: "ltx-2/x2-1.1.safetensors"}}, "")
	if err != nil {
		t.Fatal(err)
	}
	a := (&Engine{cfg: c}).args(1)
	for flag, file := range map[string]string{"--tokenizer": "any.json", "--embeddings-connectors": "c.safetensors", "--uncond-diffusion-model": "u.safetensors", "--high-noise-diffusion-model": "high.safetensors", "--audio-vae": "a.safetensors", "--hires-upscalers-dir": "ltx-2"} {
		if i := slices.Index(a, flag); i < 0 || filepath.Base(a[i+1]) != file {
			t.Errorf("%s %s is not in %v", flag, file, a)
		}
	}
	if _, err := cfg.WithFiles(Files{Diffusion: "m.safetensors", Bare: true, TAE: "none", Extra: Extra{Tokenizer: "../x.json"}}, ""); err == nil {
		t.Error("a tokenizer outside the folder was taken")
	}
}
