package safetensors

import (
	"encoding/binary"
	"fmt"
	"math"
)

// ToFloat32 decodes raw tensor bytes of a floating-point dtype into float32 values.
func ToFloat32(dtype string, data []byte) ([]float32, error) {
	switch dtype {
	case "F32":
		out := make([]float32, len(data)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
		}
		return out, nil
	case "BF16":
		out := make([]float32, len(data)/2)
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(data[i*2:])) << 16)
		}
		return out, nil
	case "F16":
		out := make([]float32, len(data)/2)
		for i := range out {
			out[i] = F16ToFloat32(binary.LittleEndian.Uint16(data[i*2:]))
		}
		return out, nil
	case "F8_E4M3":
		out := make([]float32, len(data))
		for i, b := range data {
			out[i] = f8e4m3Table[b]
		}
		return out, nil
	}
	return nil, fmt.Errorf("unsupported float dtype %q", dtype)
}

// F16ToFloat32 converts an IEEE half-precision value to float32.
func F16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0: // subnormal
		v := float32(mant) / 1024 * float32(math.Pow(2, -14))
		if sign != 0 {
			return -v
		}
		return v
	case exp == 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

var f8e4m3Table = func() (t [256]float32) {
	for i := range t {
		t[i] = decodeF8E4M3(uint8(i))
	}
	return
}()

// decodeF8E4M3 decodes an OCP FP8 E4M3 ("fn": no infinities, 0x7f/0xff are NaN).
func decodeF8E4M3(b uint8) float32 {
	sign := float32(1)
	if b&0x80 != 0 {
		sign = -1
	}
	exp := int(b>>3) & 0xf
	mant := float32(b & 7)
	if exp == 0xf && b&7 == 7 {
		return float32(math.NaN())
	}
	if exp == 0 {
		return sign * mant / 8 * float32(math.Pow(2, -6))
	}
	return sign * (1 + mant/8) * float32(math.Pow(2, float64(exp-7)))
}

// EncodeF8E4M3 rounds a float32 to the nearest FP8 E4M3 value (saturating at ±448).
func EncodeF8E4M3(v float32) uint8 {
	if v != v {
		return 0x7f
	}
	var sign uint8
	if v < 0 {
		sign = 0x80
		v = -v
	}
	best, bestErr := uint8(0), float32(math.MaxFloat32)
	// 127 non-negative finite codes: a linear search is fast enough for scale tensors.
	for c := uint8(0); c < 0x7f; c++ {
		d := f8e4m3Table[c] - v
		if d < 0 {
			d = -d
		}
		if d < bestErr {
			best, bestErr = c, d
		}
	}
	return sign | best
}

// F8E4M3ToFloat32 decodes one FP8 E4M3 byte.
func F8E4M3ToFloat32(b uint8) float32 { return f8e4m3Table[b] }

// Float32ToBytes encodes float32 values as little-endian F32 bytes.
func Float32ToBytes(v []float32) []byte {
	out := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(x))
	}
	return out
}

// Float32ToBF16Bytes encodes float32 values as BF16 with round-to-nearest-even.
func Float32ToBF16Bytes(v []float32) []byte {
	out := make([]byte, len(v)*2)
	for i, x := range v {
		b := math.Float32bits(x)
		if x != x {
			binary.LittleEndian.PutUint16(out[i*2:], 0x7fc0)
			continue
		}
		b += 0x7fff + (b>>16)&1
		binary.LittleEndian.PutUint16(out[i*2:], uint16(b>>16))
	}
	return out
}
