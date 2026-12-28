package convert

import (
	"math"
	"regexp"

	st "frugalsdcpp/internal/safetensors"
)

// ModuleDiff compares one linear module of two files.
type ModuleDiff struct {
	Module           string
	FormatA, FormatB string
	RelError         float64 // ||A - B|| / ||B||
	Cosine           float64
	SameCodes        float64 // share of identical stored int8 codes (both int8 with equal shapes), else -1
}

// Compare dequantizes every linear module present in both files and measures how close
// they are. B is the reference. Modules not matching `match` are skipped.
func Compare(pathA, pathB string, match *regexp.Regexp) ([]ModuleDiff, error) {
	return CompareProgress(pathA, pathB, match, nil)
}

// CompareProgress is Compare that calls progress(done, total modules) before each module; progress returning
// false stops it with ErrCanceled.
func CompareProgress(pathA, pathB string, match *regexp.Regexp, progress func(done, total int) bool) ([]ModuleDiff, error) {
	a, err := st.Open(pathA)
	if err != nil {
		return nil, err
	}
	defer a.Close()
	b, err := st.Open(pathB)
	if err != nil {
		return nil, err
	}
	defer b.Close()
	var out []ModuleDiff
	mods := LinearModules(a)
	for i, m := range mods {
		if progress != nil && !progress(i, len(mods)) {
			return nil, ErrCanceled
		}
		if match != nil && !match.MatchString(m) {
			continue
		}
		wb, ob, ib, ok, err := referenceWeight(b, m)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		wa, oa, ia, err := DequantWeight(a, m)
		if err != nil {
			return nil, err
		}
		if oa != ob || ia != ib {
			continue
		}
		fa, _ := moduleFormat(a, m)
		fb, _ := moduleFormat(b, sourceName(b, m))
		var num, den, dot, na float64
		for i := range wa {
			x, y := float64(wa[i]), float64(wb[i])
			num += (x - y) * (x - y)
			den += y * y
			dot += x * y
			na += x * x
		}
		d := ModuleDiff{Module: m, FormatA: fa, FormatB: fb, SameCodes: -1}
		if den > 0 {
			d.RelError = math.Sqrt(num / den)
		}
		if na > 0 && den > 0 {
			d.Cosine = dot / math.Sqrt(na*den)
		}
		if fa == "int8" && fb == "int8" {
			ra, _ := a.Read(a.ByName[m+".weight"])
			rb, _ := b.Read(b.ByName[m+".weight"])
			same := 0
			for i := range ra {
				if ra[i] == rb[i] {
					same++
				}
			}
			d.SameCodes = float64(same) / float64(len(ra))
		}
		out = append(out, d)
	}
	return out, nil
}
