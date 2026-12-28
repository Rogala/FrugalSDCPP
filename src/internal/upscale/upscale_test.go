package upscale

import (
	"archive/zip"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	st "frugalsdcpp/internal/safetensors"
)

// pkl imitates how PyTorch lists layers: the name, then the shape of the tensor.
func pkl(channels byte, names ...string) []byte {
	var b []byte
	for _, n := range names {
		out := byte(64)
		if n == "upsampler.0.weight" {
			out = 48
		}
		b = append(binary.LittleEndian.AppendUint32(append(b, 'X'), uint32(len(n))), n...)
		b = append(b, "ctorch._utils\n_rebuild_tensor_v2\n(K\x00(K"...)
		b = append(b, out, 'K', channels)
		b = append(b, "K\x03K\x03tq\x01"...)
	}
	return b
}

func TestKind(t *testing.T) {
	old := []string{"model.0.weight", "model.1.sub.0.RDB1.conv1.0.weight", "model.3.weight"}
	now := []string{"conv_first.weight", "body.0.rdb1.conv1.weight", "conv_up1.weight"}
	mosr := []string{"gblocks.0.weight", "gblocks.1.fc1.weight", "gblocks.1.conv.weight", "upsampler.0.weight"}
	for _, c := range []struct {
		what     string
		channels byte
		names    []string
		want     string
		factor   int
	}{
		{"old names", 3, old, ESRGAN, 2},
		{"new names", 3, append([]string{"conv_up2.weight"}, now...), ESRGAN, 4},
		{"MoSR", 3, mosr, MoSR, 4},
		{"two copies of the net", 3, append(append([]string{}, now...), now...), "", 0},
		{"12 channels, RealESRGAN x2plus", 12, now, "", 0},
		{"does not enlarge", 3, now[:2], "", 0},
		{"MoSR with another upsampler", 3, mosr[:3], "", 0},
		{"DAT", 3, []string{"conv_first.weight", "layers.0.blocks.0.attn.qkv.weight", "conv_up1.weight"}, "", 0},
	} {
		dir := t.TempDir()
		legacy, zipped := filepath.Join(dir, "a.pth"), filepath.Join(dir, "b.PTH")
		data := pkl(c.channels, c.names...)
		if err := os.WriteFile(legacy, append([]byte("\x80\x02\x8a\nl\xfc\x9cF\xf9 j\xa8P\x19."), data...), 0o644); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(zipped)
		if err != nil {
			t.Fatal(err)
		}
		z := zip.NewWriter(f)
		w, _ := z.Create("net/data.pkl")
		_, _ = w.Write(data)
		z.Close()
		f.Close()
		for _, p := range []string{legacy, zipped} {
			if got, k := Read(p); got != c.want || k != c.factor {
				t.Errorf("%s, %s: %q, want %q", c.what, filepath.Base(p), got, c.want)
			}
		}
	}
	for _, c := range []struct {
		names [2]string
		in    int64
		meta  string
		want  string
	}{
		{[2]string{"lq_proj.conv1.weight", "prompt_embeds"}, 192, "", RelayX2},
		{[2]string{"lq_proj_in.conv1.weight", "positive_conditioning"}, 768, "", RelayX4},
		{[2]string{"lq_proj.conv1.weight", "prompt_embeds"}, 48, "", ""},
		{[2]string{"condition_encoder.projection.weight", "residual_projection.weight"}, 48, `{"upscale_factor": 2}`, RelayX2VAE},
		{[2]string{"condition_encoder.projection.weight", "residual_projection.weight"}, 48, `{"upscale_factor": 4}`, RelayX4VAE},
		{[2]string{"condition_encoder.projection.weight", "residual_projection.weight"}, 48, "", ""},
	} {
		p := filepath.Join(t.TempDir(), "r.safetensors")
		w, err := st.Create(p, []st.OutTensor{{Name: c.names[0], DType: "I8", Shape: []int64{1, c.in, 1, 1}, Size: c.in}, {Name: c.names[1], DType: "I8", Shape: []int64{1}, Size: 1}},
			map[string]string{"config": c.meta})
		if err != nil {
			t.Fatal(err)
		}
		_ = w.Write(c.names[0], make([]byte, c.in))
		_ = w.Write(c.names[1], make([]byte, 1))
		w.Close()
		if got := Kind(p); got != c.want {
			t.Errorf("%v %d %s: %q, want %q", c.names, c.in, c.meta, got, c.want)
		}
	}
	p := filepath.Join(t.TempDir(), "s.safetensors")
	var plan []st.OutTensor
	for _, n := range []string{"vid_in.proj.weight", "positive_conditioning"} {
		plan = append(plan, st.OutTensor{Name: n, DType: "F32", Shape: []int64{1}, Size: 4})
	}
	w, err := st.Create(p, plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range plan {
		if err := w.Write(x.Name, make([]byte, 4)); err != nil {
			t.Fatal(err)
		}
	}
	w.Close()
	if got := Kind(p); got != SeedVR2 {
		t.Errorf("SeedVR2: %q", got)
	}
}

// The parts cover the side, overlap by about a quarter and never exceed the limit.
func TestPart(t *testing.T) {
	for _, x := range [][3]int{{512, 640, 512}, {800, 640, 464}, {1024, 640, 592}, {2048, 640, 640}, {1024, 256, 256}, {600, 640, 608}} {
		if got := part(x[0], x[1]); got != x[2] {
			t.Errorf("part(%d, %d) = %d, want %d", x[0], x[1], got, x[2])
		}
	}
}

func TestScript(t *testing.T) {
	s := Job{Kind: ESRGAN, Model: `D:\my "models"\a&b.pth`, Factor: 4, From: 512, Width: 1024, Height: 768}.Script()
	if !strings.Contains(s, `load_upscaler("D:\\my \"models\"\\a&b.pth")`) || !strings.Contains(s, "size = [1024, 768]") {
		t.Error(s)
	}
	for factor, want := range map[int][2]string{4: {"encode(big1,", "big2"}, 2: {"encode(big2,", "interpolate"}} {
		s = Job{Kind: ESRGAN, Factor: factor, From: 512, Width: 2048, Height: 2048}.Script()
		if !strings.Contains(s, want[0]) || strings.Contains(s, want[1]) {
			t.Errorf("factor %d, 512 to 2048: %s", factor, s)
		}
	}
	s = Job{Kind: SeedVR2, Model: "/m/dit", VAE: "/m/vae", Width: 1024, Height: 768, Seed: 7, Tile: 640}.Script()
	if strings.Contains(s, "@") || !strings.Contains(s, `load_vae("/m/vae")`) || !strings.Contains(s, "tile_size_w = 592, tile_size_h = 448") {
		t.Error(s)
	}
}
