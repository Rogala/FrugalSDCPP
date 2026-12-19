package convrot

import (
	"math"
	"math/rand"
	"testing"
)

func randomWeights(n int, seed int64) []float32 {
	r := rand.New(rand.NewSource(seed))
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(r.NormFloat64() * 0.02)
	}
	// A few outliers, as in real transformer weights.
	for i := 0; i < n/500; i++ {
		w[r.Intn(n)] *= 40
	}
	return w
}

func TestValidGroup(t *testing.T) {
	for g, want := range map[int]bool{1: false, 4: true, 8: false, 16: true, 64: true, 256: true, 1024: false} {
		if got := ValidGroup(g); got != want {
			t.Errorf("ValidGroup(%d) = %v, want %v", g, got, want)
		}
	}
}

// The transform is symmetric and orthogonal: applying it twice is the identity,
// and it preserves the Euclidean norm.
func TestRotateIsInvolutionAndKeepsNorm(t *testing.T) {
	for _, g := range []int{4, 16, 64, 256} {
		x := randomWeights(1024, int64(g))
		orig := append([]float32(nil), x...)
		var n0, n1 float64
		for _, v := range x {
			n0 += float64(v) * float64(v)
		}
		Rotate(x, g)
		for _, v := range x {
			n1 += float64(v) * float64(v)
		}
		if math.Abs(n0-n1) > 1e-4*n0 {
			t.Errorf("group %d: norm changed %g -> %g", g, n0, n1)
		}
		Rotate(x, g)
		for i := range x {
			if math.Abs(float64(x[i]-orig[i])) > 1e-5 {
				t.Fatalf("group %d: Rotate twice differs at %d: %g vs %g", g, i, x[i], orig[i])
			}
		}
	}
}

// The H4 block must match the matrix documented by stable-diffusion.cpp.
func TestRotateH4Matrix(t *testing.T) {
	want := [4][4]float32{{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}}
	for col := 0; col < 4; col++ {
		e := make([]float32, 4)
		e[col] = 1
		Rotate(e, 4)
		for row := 0; row < 4; row++ {
			if e[row] != want[row][col]/2 {
				t.Fatalf("H4[%d][%d] = %g, want %g", row, col, e[row], want[row][col]/2)
			}
		}
	}
}

// dequantize back to the original (unrotated) space and return the relative RMS error.
func relError(w []float32, out, in, group int, value func(row, i int) float32) float64 {
	var num, den float64
	x := make([]float32, in)
	for row := 0; row < out; row++ {
		for i := range x {
			x[i] = value(row, i)
		}
		Rotate(x, group) // inverse == forward
		for i, v := range x {
			d := float64(v - w[row*in+i])
			num += d * d
			den += float64(w[row*in+i]) * float64(w[row*in+i])
		}
	}
	return math.Sqrt(num / den)
}

func TestQuantizeInt8RoundTrip(t *testing.T) {
	const out, in, g = 64, 512, 256
	w := randomWeights(out*in, 1)
	res, err := QuantizeInt8(w, out, in, g)
	if err != nil {
		t.Fatal(err)
	}
	e := relError(w, out, in, g, func(row, i int) float32 { return float32(res.Q[row*in+i]) * res.Scale[row] })
	if e > 0.01 {
		t.Errorf("int8 relative error %.4f, want < 0.01", e)
	}
	t.Logf("int8 relative RMS error: %.5f", e)
}

func TestQuantizeW4A4RoundTrip(t *testing.T) {
	const out, in, g = 64, 512, 256
	w := randomWeights(out*in, 2)
	res, err := QuantizeW4A4(w, out, in, g)
	if err != nil {
		t.Fatal(err)
	}
	e := relError(w, out, in, g, func(row, i int) float32 {
		return float32(DecodeW4(res.Packed[row*in/2:], i)) * res.Scale[row]
	})
	if e > 0.15 {
		t.Errorf("w4a4 relative error %.4f, want < 0.15", e)
	}
	t.Logf("w4a4 relative RMS error: %.5f", e)
}

// Packing must round-trip every 4-bit value through the decoder used by stable-diffusion.cpp.
func TestW4Packing(t *testing.T) {
	for lo := -7; lo <= 7; lo++ {
		for hi := -7; hi <= 7; hi++ {
			b := []byte{byte(int8(lo))&0x0f | byte(int8(hi))<<4}
			if got := DecodeW4(b, 0); got != lo {
				t.Fatalf("low nibble %d decoded as %d", lo, got)
			}
			if got := DecodeW4(b, 1); got != hi {
				t.Fatalf("high nibble %d decoded as %d", hi, got)
			}
		}
	}
}

func TestShapeErrors(t *testing.T) {
	if _, err := QuantizeInt8(make([]float32, 100), 1, 100, 256); err == nil {
		t.Error("expected an error for width not divisible by the group")
	}
	if _, err := QuantizeInt8(make([]float32, 10), 2, 256, 256); err == nil {
		t.Error("expected an error for a wrong value count")
	}
}
