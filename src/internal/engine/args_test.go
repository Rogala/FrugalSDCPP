package engine

import (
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
