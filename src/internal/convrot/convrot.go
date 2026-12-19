// Package convrot quantizes linear-layer weights into the ComfyUI "comfy_quant"
// convrot formats that stable-diffusion.cpp and ComfyUI load directly:
// int8_tensorwise with convrot, and convrot_w4a4 (packed signed 4-bit).
package convrot

import (
	"fmt"
	"math"
	"runtime"
	"sync"
)

// ValidGroup reports whether g is a supported convrot group size (a power of four, 4..256).
func ValidGroup(g int) bool {
	if g < 4 || g > 256 {
		return false
	}
	for g > 1 {
		if g%4 != 0 {
			return false
		}
		g /= 4
	}
	return true
}

// Rotate applies the normalized regular Hadamard transform independently to every
// contiguous group of `group` values. The transform matches stable-diffusion.cpp's
// sd_ggml_rotate_convrot (MIT): the Kronecker power of
//
//	H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 2.
//
// The matrix is symmetric and orthogonal, so applying Rotate twice restores the input.
func Rotate(values []float32, group int) {
	if group <= 1 {
		return
	}
	scale := float32(1 / math.Sqrt(float64(group)))
	for i := range values {
		values[i] *= scale
	}
	n := len(values)
	for stride := 1; stride < group; stride *= 4 {
		for base := 0; base < n; base += 4 * stride {
			for j := 0; j < stride; j++ {
				i := base + j
				a, b, c, d := values[i], values[i+stride], values[i+2*stride], values[i+3*stride]
				values[i] = a + b + c - d
				values[i+stride] = a + b - c + d
				values[i+2*stride] = a - b + c + d
				values[i+3*stride] = -a + b + c + d
			}
		}
	}
}

// Int8Result holds an int8_tensorwise weight: q is [out, in] row-major.
type Int8Result struct {
	Q     []int8
	Scale []float32 // one per output row
}

// W4Result holds a convrot_w4a4 weight: Packed is [out, in/2], low nibble first.
type W4Result struct {
	Packed []byte
	Scale  []float32 // one per output row
}

func checkShape(w []float32, out, in, group int) error {
	if out <= 0 || in <= 0 || len(w) != out*in {
		return fmt.Errorf("weight has %d values, expected %d x %d", len(w), out, in)
	}
	if !ValidGroup(group) {
		return fmt.Errorf("invalid convrot group size %d", group)
	}
	if in%group != 0 {
		return fmt.Errorf("input width %d is not divisible by group size %d", in, group)
	}
	return nil
}

// parallelRows runs fn for every row using all CPU cores. fn receives a scratch buffer of `in` floats.
func parallelRows(out, in int, fn func(row int, scratch []float32)) {
	workers := runtime.GOMAXPROCS(0)
	if workers > out {
		workers = out
	}
	var wg sync.WaitGroup
	next := make(chan int, workers*4)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			scratch := make([]float32, in)
			for row := range next {
				fn(row, scratch)
			}
		}()
	}
	for r := 0; r < out; r++ {
		next <- r
	}
	close(next)
	wg.Wait()
}

// int8ClipRatios are the candidate clipping ratios tried per int8 row: 80 evenly spaced
// values from 1.0 down to 0.55. Measured against Comfy-Org's z_image_turbo_int8_convrot,
// picking the ratio with the lowest squared error reproduces their per-row scales exactly.
var int8ClipRatios = func() []float64 {
	r := make([]float64, 80)
	for k := range r {
		r[k] = 1 - float64(k)*0.45/79
	}
	return r
}()

// int8ClipPatience stops the ratio search after this many candidates in a row without a
// lower error. The error curve is close to unimodal, so this only saves time.
const int8ClipPatience = 8

// QuantizeInt8 rotates every row of w ([out, in]) and quantizes it with one scale per row:
// scale = ratio * max|row| / 127, q = clamp(round(x / scale), -127, 127), where ratio is the
// clipping ratio from int8ClipRatios with the lowest squared error for that row.
func QuantizeInt8(w []float32, out, in, group int) (*Int8Result, error) {
	if err := checkShape(w, out, in, group); err != nil {
		return nil, err
	}
	res := &Int8Result{Q: make([]int8, out*in), Scale: make([]float32, out)}
	parallelRows(out, in, func(row int, x []float32) {
		copy(x, w[row*in:(row+1)*in])
		Rotate(x, group)
		var amax float32
		for _, v := range x {
			amax = max(amax, abs32(v))
		}
		q := res.Q[row*in : (row+1)*in]
		if amax == 0 {
			res.Scale[row] = 0
			return
		}
		scale := bestInt8Scale(x, amax)
		res.Scale[row] = scale
		inv := 1 / scale
		for i, v := range x {
			q[i] = int8(clampRound(v*inv, 127))
		}
	})
	return res, nil
}

// bestInt8Scale returns the per-row int8 scale whose clipping ratio gives the lowest squared error.
func bestInt8Scale(x []float32, amax float32) float32 {
	bestScale, bestErr, worse := amax/127, math.Inf(1), 0
	for _, r := range int8ClipRatios {
		scale := float32(r) * amax / 127
		inv := 1 / scale
		var e float64
		for _, v := range x {
			d := float64(v - clampRound(v*inv, 127)*scale)
			e += d * d
		}
		if e < bestErr {
			bestScale, bestErr, worse = scale, e, 0
		} else if worse++; worse >= int8ClipPatience {
			break
		}
	}
	return bestScale
}

// W4 clipping search: a coarse pass over ratios 1.0..0.5 (step 0.025), then a fine pass
// (step 0.005) around the best coarse ratio. It reaches the same error as a full 0.005 grid
// at about a third of the cost.
const (
	w4ClipMin        = 0.5
	w4ClipCoarseStep = 0.025
	w4ClipFineStep   = 0.005
)

// QuantizeW4A4 rotates every row of w ([out, in]) and quantizes it to signed 4-bit values in
// [-7, 7] with one scale per row, choosing the clipping ratio that minimizes the row's error.
// Values are packed two per byte, the lower input index in the low nibble.
func QuantizeW4A4(w []float32, out, in, group int) (*W4Result, error) {
	if err := checkShape(w, out, in, group); err != nil {
		return nil, err
	}
	if in%2 != 0 {
		return nil, fmt.Errorf("input width %d is odd", in)
	}
	res := &W4Result{Packed: make([]byte, out*in/2), Scale: make([]float32, out)}
	parallelRows(out, in, func(row int, x []float32) {
		copy(x, w[row*in:(row+1)*in])
		Rotate(x, group)
		var amax float32
		for _, v := range x {
			amax = max(amax, abs32(v))
		}
		packed := res.Packed[row*in/2 : (row+1)*in/2]
		if amax == 0 {
			res.Scale[row] = 0
			return
		}
		bestScale := bestW4Scale(x, amax)
		res.Scale[row] = bestScale
		inv := 1 / bestScale
		for i := 0; i < in; i += 2 {
			lo := int8(clampRound(x[i]*inv, 7))
			hi := int8(clampRound(x[i+1]*inv, 7))
			packed[i/2] = byte(lo)&0x0f | byte(hi)<<4
		}
	})
	return res, nil
}

// bestW4Scale returns the per-row W4 scale whose clipping ratio gives the lowest squared error.
func bestW4Scale(x []float32, amax float32) float32 {
	rowErr := func(r float64) float64 {
		scale := float32(r) * amax / 7
		inv := 1 / scale
		var e float64
		for _, v := range x {
			d := float64(v - clampRound(v*inv, 7)*scale)
			e += d * d
		}
		return e
	}
	bestR, bestErr := 1.0, math.Inf(1)
	for r := 1.0; r >= w4ClipMin-1e-9; r -= w4ClipCoarseStep {
		if e := rowErr(r); e < bestErr {
			bestR, bestErr = r, e
		}
	}
	center := bestR
	for k := -4; k <= 4; k++ {
		r := center + float64(k)*w4ClipFineStep
		if k == 0 || r > 1 || r < w4ClipMin-1e-9 {
			continue
		}
		if e := rowErr(r); e < bestErr {
			bestR, bestErr = r, e
		}
	}
	return float32(bestR) * amax / 7
}

// DecodeW4 returns the signed 4-bit value at index i of a packed row, using the same
// formula as stable-diffusion.cpp's CPU kernel: ((nibble ^ 8) - 8).
func DecodeW4(packed []byte, i int) int {
	nibble := int(packed[i/2]>>(4*(i%2))) & 15
	return (nibble ^ 8) - 8
}

func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// clampRound rounds half to even (like lrintf in sd.cpp and torch.round) and clamps to [-limit, limit].
func clampRound(v float32, limit float32) float32 {
	r := float32(math.RoundToEven(float64(v)))
	if r > limit {
		return limit
	}
	if r < -limit {
		return -limit
	}
	return r
}
