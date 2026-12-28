package convert

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"frugalsdcpp/internal/convrot"
	st "frugalsdcpp/internal/safetensors"
)

func bf16Bytes(v []float32) []byte {
	out := make([]byte, len(v)*2)
	for i, x := range v {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(math.Float32bits(x)>>16))
	}
	return out
}

func writeModel(t *testing.T, path string, tensors map[string][]float32, shapes map[string][]int64, order []string) {
	t.Helper()
	var plan []st.OutTensor
	for _, n := range order {
		plan = append(plan, st.OutTensor{Name: n, DType: "BF16", Shape: shapes[n], Size: int64(len(tensors[n]) * 2)})
	}
	w, err := st.Create(path, plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range order {
		if err := w.Write(n, bf16Bytes(tensors[n])); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestConvertMixed(t *testing.T) {
	dir := t.TempDir()
	r := rand.New(rand.NewSource(3))
	rnd := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * 0.02)
		}
		return v
	}
	tensors := map[string][]float32{
		"x_embedder.weight":               rnd(32 * 64),
		"layers.0.attention.qkv.weight":   rnd(96 * 512),
		"layers.0.attention.qkv.bias":     rnd(96),
		"layers.0.feed_forward.w1.weight": rnd(128 * 512),
		"layers.0.attention_norm1.weight": rnd(512),
		"layers.0.attention.odd.weight":   rnd(32 * 100), // width not divisible by the group
		"final_layer.linear.weight":       rnd(16 * 512),
	}
	shapes := map[string][]int64{
		"x_embedder.weight":               {32, 64},
		"layers.0.attention.qkv.weight":   {96, 512},
		"layers.0.attention.qkv.bias":     {96},
		"layers.0.feed_forward.w1.weight": {128, 512},
		"layers.0.attention_norm1.weight": {512},
		"layers.0.attention.odd.weight":   {32, 100},
		"final_layer.linear.weight":       {16, 512},
	}
	order := []string{"x_embedder.weight", "layers.0.attention.qkv.weight", "layers.0.attention.qkv.bias",
		"layers.0.feed_forward.w1.weight", "layers.0.attention_norm1.weight", "layers.0.attention.odd.weight", "final_layer.linear.weight"}
	src, dst := filepath.Join(dir, "in.safetensors"), filepath.Join(dir, "out.safetensors")
	writeModel(t, src, tensors, shapes, order)

	stats, err := Convert(src, dst, Options{Mode: ModeMixed})
	if err != nil {
		t.Fatal(err)
	}
	if stats.Int8Layers != 1 || stats.Int4Layers != 1 {
		t.Fatalf("got %d int8 and %d int4 layers, want 1 and 1", stats.Int8Layers, stats.Int4Layers)
	}

	f, err := st.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	for _, n := range []string{"x_embedder.weight", "final_layer.linear.weight", "layers.0.attention_norm1.weight", "layers.0.attention.odd.weight", "layers.0.attention.qkv.bias"} {
		if f.ByName[n] == nil || f.ByName[n].DType != "BF16" {
			t.Errorf("%s should be kept in BF16", n)
		}
	}
	qkv := f.ByName["layers.0.attention.qkv.weight"]
	if qkv.DType != "I8" || qkv.Shape[0] != 96 || qkv.Shape[1] != 512 {
		t.Fatalf("qkv weight: %s %v", qkv.DType, qkv.Shape)
	}
	ff := f.ByName["layers.0.feed_forward.w1.weight"]
	if ff.DType != "I8" || ff.Shape[1] != 256 {
		t.Fatalf("ff weight should be packed int4 [128,256], got %s %v", ff.DType, ff.Shape)
	}
	cq, _ := f.Read(f.ByName["layers.0.feed_forward.w1.comfy_quant"])
	if !strings.Contains(string(cq), `"convrot_w4a4"`) {
		t.Fatalf("ff comfy_quant = %s", cq)
	}
	if s := f.ByName["layers.0.attention.qkv.weight_scale"]; s.DType != "F32" || len(s.Shape) != 2 || s.Shape[1] != 1 {
		t.Fatalf("weight_scale: %s %v", s.DType, s.Shape)
	}

	// Dequantize qkv the way stable-diffusion.cpp does and compare with the bf16 source.
	qraw, _ := f.Read(qkv)
	sraw, _ := f.Read(f.ByName["layers.0.attention.qkv.weight_scale"])
	scale, _ := st.ToFloat32("F32", sraw)
	srcW, _ := st.ToFloat32("BF16", bf16Bytes(tensors["layers.0.attention.qkv.weight"]))
	var num, den float64
	row := make([]float32, 512)
	for o := 0; o < 96; o++ {
		for i := range row {
			row[i] = float32(int8(qraw[o*512+i])) * scale[o]
		}
		convrot.Rotate(row, 256)
		for i, v := range row {
			d := float64(v - srcW[o*512+i])
			num += d * d
			den += float64(srcW[o*512+i]) * float64(srcW[o*512+i])
		}
	}
	if e := math.Sqrt(num / den); e > 0.01 {
		t.Errorf("qkv relative error %.4f", e)
	}
}

func TestConvertRejectsQuantizedSource(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "q.safetensors")
	cq := []byte(`{"format": "int8_tensorwise"}`)
	w, err := st.Create(src, []st.OutTensor{
		{Name: "a.weight", DType: "I8", Shape: []int64{16, 256}, Size: 16 * 256},
		{Name: "a.comfy_quant", DType: "U8", Shape: []int64{int64(len(cq))}, Size: int64(len(cq))},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	_ = w.Write("a.weight", make([]byte, 16*256))
	_ = w.Write("a.comfy_quant", cq)
	_ = w.Close()
	if _, err := Convert(src, filepath.Join(dir, "o.safetensors"), Options{Mode: ModeInt8}); err == nil {
		t.Fatal("expected an error for an already quantized source")
	}
}

// The older ComfyUI scaled_fp8 layout (FLUX.1 Kontext from Comfy-Org): F8_E4M3 weights with a scalar scale_weight
// and scale_input, and an empty scaled_fp8 marker. The scale must be applied, layers that stay in float become
// BF16 and the extra tensors are dropped.
func TestConvertLegacyScaledFP8(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "fp8.safetensors")
	rng := rand.New(rand.NewSource(3))
	const scale = 0.02
	mk := func(n int) ([]byte, []float32) {
		raw, want := make([]byte, n), make([]float32, n)
		for i := range raw {
			raw[i] = st.EncodeF8E4M3(float32(rng.NormFloat64()) * 4)
			want[i] = st.F8E4M3ToFloat32(raw[i]) * scale
		}
		return raw, want
	}
	blk, blkWant := mk(32 * 256)
	in, inWant := mk(32 * 64)
	f32 := func(v float32) []byte {
		b := make([]byte, 4)
		binary.LittleEndian.PutUint32(b, math.Float32bits(v))
		return b
	}
	tensors := []st.OutTensor{
		{Name: "double_blocks.0.lin.weight", DType: "F8_E4M3", Shape: []int64{32, 256}, Size: 32 * 256},
		{Name: "double_blocks.0.lin.scale_weight", DType: "F32", Shape: []int64{}, Size: 4},
		{Name: "double_blocks.0.lin.scale_input", DType: "F32", Shape: []int64{}, Size: 4},
		{Name: "img_in.weight", DType: "F8_E4M3", Shape: []int64{32, 64}, Size: 32 * 64},
		{Name: "img_in.scale_weight", DType: "F32", Shape: []int64{}, Size: 4},
		{Name: "img_in.scale_input", DType: "F32", Shape: []int64{}, Size: 4},
		{Name: "scaled_fp8", DType: "F8_E4M3", Shape: []int64{0}, Size: 0},
	}
	w, err := st.Create(src, tensors, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range []struct {
		n string
		b []byte
	}{{"double_blocks.0.lin.weight", blk}, {"double_blocks.0.lin.scale_weight", f32(scale)}, {"double_blocks.0.lin.scale_input", f32(1)},
		{"img_in.weight", in}, {"img_in.scale_weight", f32(scale)}, {"img_in.scale_input", f32(1)}, {"scaled_fp8", nil}} {
		if err := w.Write(x.n, x.b); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "int8.safetensors")
	if _, err := Convert(src, dst, Options{Mode: ModeInt8}); err != nil {
		t.Fatal(err)
	}
	out, err := st.Open(dst)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	for _, gone := range []string{"scaled_fp8", "img_in.scale_weight", "img_in.scale_input", "double_blocks.0.lin.scale_weight", "double_blocks.0.lin.scale_input"} {
		if _, ok := out.ByName[gone]; ok {
			t.Errorf("%s should be dropped", gone)
		}
	}
	// img_in stays in float: BF16 with the scale applied.
	it := out.ByName["img_in.weight"]
	if it == nil || it.DType != "BF16" {
		t.Fatalf("img_in.weight: %+v, want BF16", it)
	}
	raw, _ := out.Read(it)
	got, _ := st.ToFloat32("BF16", raw)
	for i := range got {
		if d := math.Abs(float64(got[i] - inWant[i])); d > math.Abs(float64(inWant[i]))/64+1e-6 {
			t.Fatalf("img_in[%d] = %v, want %v", i, got[i], inWant[i])
		}
	}
	// The block becomes int8 whose dequantized weight is close to the scaled fp8 one.
	if _, err := os.Stat(dst); err != nil {
		t.Fatal(err)
	}
	wt := out.ByName["double_blocks.0.lin.weight"]
	if wt == nil || wt.DType != "I8" {
		t.Fatalf("block weight: %+v, want I8", wt)
	}
	sc := out.ByName["double_blocks.0.lin.weight_scale"]
	sraw, _ := out.Read(sc)
	s, _ := st.ToFloat32("F32", sraw)
	var maxW float64
	for _, v := range blkWant {
		maxW = math.Max(maxW, math.Abs(float64(v)))
	}
	var maxS float64
	for _, v := range s {
		maxS = math.Max(maxS, float64(v))
	}
	// The int8 scale is about max|w|/127 of the rotated weight: the same order as the scaled fp8 weight, not 50x larger.
	if maxS*127 < maxW/8 || maxS*127 > maxW*8 {
		t.Fatalf("int8 scale %v does not match the scaled weights (max %v)", maxS, maxW)
	}
}

// The signs must be the ones doc/model-rules/signs.py prints: the model rules are filled with it.
func TestSign(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, order []string, shapes map[string][]int64) string {
		data := map[string][]float32{}
		for n, s := range shapes {
			c := int64(1)
			for _, d := range s {
				c *= d
			}
			data[n] = make([]float32, c)
		}
		p := filepath.Join(dir, name)
		writeModel(t, p, data, shapes, order)
		return p
	}
	te := write("te.safetensors", []string{"model.layers.0.mlp.weight", "model.layers.0.norm.weight", "model.norm.weight", "model.q.weight"},
		map[string][]int64{"model.layers.0.mlp.weight": {4, 2}, "model.layers.0.norm.weight": {8}, "model.norm.weight": {8}, "model.q.weight": {4}})
	vae := write("vae.safetensors", []string{"decoder.conv_in.weight", "decoder.conv_in.bias"},
		map[string][]int64{"decoder.conv_in.weight": {2, 2, 3, 3}, "decoder.conv_in.bias": {2}})
	for p, want := range map[string]string{te: "e1ec32831a-8", vae: "ve2145d92b9"} {
		s, err := Describe(p)
		if err != nil {
			t.Fatal(err)
		}
		if s.Sign != want {
			t.Errorf("%s: sign %s, want %s", filepath.Base(p), s.Sign, want)
		}
	}
}
