package convert

import (
	"fmt"

	st "frugalsdcpp/internal/safetensors"
)

// fp4E2M1 holds the magnitudes of the FP4 E2M1 codes 0..7 (bit 3 is the sign).
var fp4E2M1 = [8]float32{0, 0.5, 1, 1.5, 2, 3, 4, 6}

// blockedIndex maps element (row, col) of a [rows, cols] block-scale matrix to its
// position in NVIDIA's cuBLAS block-scaling layout ("128x4 tiles, 32x16 swizzle"),
// which ComfyUI uses to store NVFP4 block scales. ncb is ceil(cols/4).
func blockedIndex(row, col, ncb int) int {
	rb, rr := row/128, row%128
	cb, c := col/4, col%4
	return (rb*ncb+cb)*512 + (rr%32)*16 + (rr/32)*4 + c
}

// dequantNVFP4 decodes a ComfyUI NVFP4 linear weight:
//
//	weight         U8 [out, in/2], two E2M1 codes per byte, the first element in the high nibble
//	weight_scale   F8_E4M3 block scales, one per 16 inputs, in cuBLAS blocked layout
//	weight_scale_2 F32 per-tensor scale
//
// value = e2m1 * block_scale * weight_scale_2.
func dequantNVFP4(f *st.File, w *st.Tensor) ([]float32, int64, int64, error) {
	m := moduleOf(w.Name)
	bs, ok1 := f.ByName[m+".weight_scale"]
	ts, ok2 := f.ByName[m+".weight_scale_2"]
	if !ok1 || !ok2 || w.DType != "U8" || len(w.Shape) != 2 || bs.DType != "F8_E4M3" {
		return nil, 0, 0, fmt.Errorf("%s: incomplete NVFP4 module", m)
	}
	out, in := w.Shape[0], w.Shape[1]*2
	cols := int(in / 16)
	ncb := (cols + 3) / 4
	nrb := (int(out) + 127) / 128
	if bs.Elements() != int64(nrb*128*ncb*4) && bs.Elements() != out*int64(cols) {
		return nil, 0, 0, fmt.Errorf("%s: unexpected NVFP4 block-scale shape %v", m, bs.Shape)
	}
	packed, err := f.Read(w)
	if err != nil {
		return nil, 0, 0, err
	}
	sraw, err := f.Read(bs)
	if err != nil {
		return nil, 0, 0, err
	}
	traw, err := f.Read(ts)
	if err != nil {
		return nil, 0, 0, err
	}
	tscale, err := st.ToFloat32(ts.DType, traw)
	if err != nil || len(tscale) != 1 {
		return nil, 0, 0, fmt.Errorf("%s: bad weight_scale_2", m)
	}
	res := make([]float32, out*in)
	for r := 0; r < int(out); r++ {
		for b := 0; b < cols; b++ {
			scale := st.F8E4M3ToFloat32(sraw[blockedIndex(r, b, ncb)]) * tscale[0]
			for j := 0; j < 16; j++ {
				i := b*16 + j
				byteV := packed[int64(r)*in/2+int64(i/2)]
				code := byteV >> 4
				if i%2 == 1 {
					code = byteV & 0x0f
				}
				v := fp4E2M1[code&7] * scale
				if code&8 != 0 {
					v = -v
				}
				res[int64(r)*in+int64(i)] = v
			}
		}
	}
	return res, out, in, nil
}
