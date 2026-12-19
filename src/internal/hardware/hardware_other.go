//go:build !windows

package hardware

import (
	"bufio"
	"os"
	"strconv"
	"strings"
)

// cpuName reads "model name" from /proc/cpuinfo (Linux); elsewhere it stays empty.
func cpuName() string {
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if k, v, ok := strings.Cut(sc.Text(), ":"); ok && strings.TrimSpace(k) == "model name" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// ramBytes reads MemTotal from /proc/meminfo (Linux); elsewhere it is 0.
func ramBytes() uint64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 2 && f[0] == "MemTotal:" {
			kb, _ := strconv.ParseUint(f[1], 10, 64)
			return kb * 1024
		}
	}
	return 0
}

// gpus is not looked up outside Windows yet: FrugalSDCPP then uses the CPU build unless config.json names another.
func gpus() []GPU { return nil }
