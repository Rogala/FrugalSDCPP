package quant

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"frugalsdcpp/internal/engine"
)

func write(t *testing.T, tensor string, path ...string) string {
	t.Helper()
	p := filepath.Join(path...)
	os.MkdirAll(filepath.Dir(p), 0o755)
	h := `{"` + tensor + `":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}`
	b := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	if err := os.WriteFile(p, append(append(b, h...), make([]byte, 8)...), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestBrowse(t *testing.T) {
	dir := t.TempDir()
	te := write(t, "model.layers.0.mlp.weight", dir, "te.safetensors")
	write(t, "layers.0.mlp.weight", dir, "dit.safetensors")
	write(t, "control_layers.0.mlp.weight", dir, "cn.safetensors")
	os.WriteFile(filepath.Join(dir, "notes.txt"), nil, 0o644)
	os.MkdirAll(filepath.Join(dir, "sub"), 0o755)
	l, err := Browse(dir)
	if err != nil || len(l.Folders) != 1 || l.Folders[0].Path != filepath.Join(dir, "sub") || len(l.Files) != 3 || l.Parent != filepath.Dir(dir) {
		t.Fatalf("%+v %v", l, err)
	}
	for i, want := range []string{"controlnet", "diffusion_models", "text_encoders"} {
		if l.Files[i].Kind != want {
			t.Error(l.Files[i].Name, l.Files[i].Kind)
		}
	}
	if l.Files[2].Path != te {
		t.Error(l.Files[2].Path)
	}
	if top, err := Browse(""); err != nil || len(top.Folders) == 0 {
		t.Error(top, err)
	}
	for _, bad := range []string{"te.safetensors", filepath.Join(dir, "notes.txt"), filepath.Join(dir, "none.safetensors")} {
		if _, err := Outside(bad); err == nil {
			t.Error("accepted", bad)
		}
	}
}

// The result goes to the program's own folder; a source that lies in it keeps its sub-folder.
func TestOutputDir(t *testing.T) {
	own, comfy := filepath.Join(t.TempDir(), "models", "vae2"), t.TempDir()
	dirs := engine.Dirs{"diffusion_models": {own, comfy}}
	for src, want := range map[string]string{
		filepath.Join(own, "a.safetensors"):          own,
		filepath.Join(own, "z", "a.safetensors"):     filepath.Join(own, "z"),
		filepath.Join(comfy, "a.safetensors"):        own,
		filepath.Join(own+"-other", "a.safetensors"): own,
	} {
		if got, _, err := OutputDir(dirs, "diffusion_models", src); err != nil || got != want {
			t.Error(src, got, err)
		}
	}
	if _, _, err := OutputDir(dirs, "../x", "a"); err == nil {
		t.Error("unknown kind accepted")
	}
}
