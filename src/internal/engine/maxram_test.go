package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestMaxRAM(t *testing.T) {
	big := filepath.Join(t.TempDir(), "big.safetensors")
	f, err := os.Create(big)
	if err != nil {
		t.Fatal(err)
	}
	f.Truncate(3 << 30) // takes no time: nothing is written
	f.Close()
	for _, x := range []struct {
		ram   float64
		file  string
		extra []string
		want  string
	}{{31.9, big, nil, "--max-ram 23"}, {63.9, big, nil, "--max-ram 47"}, {0, big, nil, ""}, {5, big, nil, ""}, // 3 GB: 3 and 1 do not fit
		{31.9, "", nil, "--max-ram 23"}, {31.9, big, []string{"--max-ram", "9"}, "--max-ram 9"}} {
		e := &Engine{cfg: Config{RAMGB: x.ram, DiffusionModel: x.file, ExtraArgs: x.extra}}
		a := strings.Join(e.args(1), " ")
		if x.want == "" && strings.Contains(a, "--max-ram") || !strings.Contains(a, x.want) || strings.Count(a, "--max-ram") > 1 {
			t.Errorf("%v GB, %q, %v: %s", x.ram, x.file, x.extra, a)
		}
	}
}
