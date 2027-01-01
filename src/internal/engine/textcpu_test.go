package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The text encoder leaves a small Radeon, but the person's own --backend wins.
func TestTextOnCPU(t *testing.T) {
	for _, c := range []struct {
		on   bool
		own  []string
		want int
	}{{true, nil, 1}, {false, nil, 0}, {true, []string{"--backend", "te=vulkan0"}, 0}} {
		e := &Engine{cfg: Config{DiffusionModel: "m", LLM: "l", VAE: "v", TextOnCPU: c.on, ExtraArgs: c.own}}
		if n := strings.Count(strings.Join(e.args(1), " "), "--backend te=cpu"); n != c.want {
			t.Errorf("%+v: %d times", c, n)
		}
	}
}

// What the person chose in Settings goes before what the card would get by itself.
func TestPlaces(t *testing.T) {
	for _, c := range []struct {
		small     bool
		text, vae string
		want      string
	}{{false, "", "", ""}, {false, "cpu", "auto", "te=cpu"}, {false, "auto", "cpu", "vae=cpu"}, {true, "auto", "cpu", "te=cpu,vae=cpu"}, {true, "gpu", "gpu", ""}} {
		if got := (Config{TextOnCPU: c.small, TextEncoderOn: c.text, VAEOn: c.vae}).onCPU(); got != c.want {
			t.Errorf("%+v: %q", c, got)
		}
	}
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte("{\"engine\": {\"vae_on\": \"auto\", \"threads\": 0}}"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := SavePlace(path, "vae_on", "cpu"); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(path); string(got) != "{\"engine\": {\"vae_on\": \"cpu\", \"threads\": 0}}" {
		t.Errorf("%s", got)
	}
}

// The attention goes to the diffusion model only; it steps back for flags of the person's own and for a kernel the card lacks.
func TestAttention(t *testing.T) {
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	rtx50, rtx30 := []string{"sage2++", "sage1", "int8", "spark"}, []string{"sage1", "int8", "spark"}
	for _, c := range []struct {
		can  []string
		set  string
		own  []string
		want string
	}{{rtx50, "", nil, "diffusion=sage2++"}, {rtx50, "auto", nil, "diffusion=sage2++"}, {rtx50, "flash", nil, ""}, {rtx50, "sol", nil, "diffusion=sage2++"}, {rtx30, "sol", nil, ""}, {rtx50, "spark", nil, "diffusion=spark"},
		{rtx30, "auto", nil, ""}, {rtx30, "sage1", nil, "diffusion=sage1"}, {rtx30, "sage2++", nil, ""}, {nil, "int8", nil, ""},
		{rtx50, "auto", []string{"--attn-type", "flash"}, ""}, {rtx50, "auto", []string{"--backend", "cuda1"}, ""}} {
		if got := (Config{Attentions: c.can, Attention: c.set, ExtraArgs: c.own}).attention(); got != c.want {
			t.Errorf("%+v: %q", c, got)
		}
	}
	for _, c := range []struct {
		can             []string
		set, auto, want string
	}{{rtx50, "auto", "int8", "diffusion=int8"}, {rtx50, "flash", "int8", ""}, {rtx50, "spark", "int8", "diffusion=spark"}, {rtx30, "auto", "int8", ""}, {rtx50, "auto", "nonsense", "diffusion=sage2++"}} {
		if got := (Config{Attentions: c.can, Attention: c.set, AutoAttention: c.auto}).attention(); got != c.want {
			t.Errorf("%+v: %q", c, got)
		}
	}
	e := &Engine{cfg: Config{DiffusionModel: "m", Attentions: rtx50}}
	if a := strings.Join(e.args(1), " "); !strings.Contains(a, "--attn-type diffusion=sage2++") {
		t.Error(a)
	}
}
