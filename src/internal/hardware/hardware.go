// Package hardware tells what the PC has: the CPU, its threads, the RAM and the graphics cards. The graphics cards
// decide which sd-server build FrugalSDCPP needs; the device sd-server really uses is reported by engine.Device.
package hardware

import (
	"runtime"
	"strings"
)

// Info is the PC as the UI shows it.
type Info struct {
	CPU     string  `json:"cpu"`     // e.g. "12th Gen Intel(R) Core(TM) i3-12100"
	Threads int     `json:"threads"` // logical processors
	RAMGB   float64 `json:"ram_gb"`  // total physical memory
	GPUs    []GPU   `json:"gpus"`    // graphics cards with a driver; empty when none or unknown
}

// GPU is one graphics card.
type GPU struct {
	Name   string `json:"name"`    // e.g. "NVIDIA GeForce GT 1030"
	Vendor string `json:"vendor"`  // nvidia, amd, intel or other
	VRAMMB int    `json:"vram_mb"` // 0 when the driver does not say
}

// BestGPU is the card worth computing on: NVIDIA first, then AMD, the larger memory first; nil if there is none
// (an Intel graphics chip is slower than the processor's own cores for this work).
func (i Info) BestGPU() *GPU {
	var best *GPU
	rank := map[string]int{"nvidia": 2, "amd": 1}
	for k := range i.GPUs {
		g := &i.GPUs[k]
		if rank[g.Vendor] == 0 {
			continue
		}
		if best == nil || rank[g.Vendor] > rank[best.Vendor] || rank[g.Vendor] == rank[best.Vendor] && g.VRAMMB > best.VRAMMB {
			best = g
		}
	}
	return best
}

func vendorOf(name, provider string) string {
	s := strings.ToLower(name + " " + provider)
	switch {
	case strings.Contains(s, "nvidia"):
		return "nvidia"
	case strings.Contains(s, "amd") || strings.Contains(s, "radeon") || strings.Contains(s, "advanced micro devices"):
		return "amd"
	case strings.Contains(s, "intel"):
		return "intel"
	}
	return "other"
}

// Detect reads the CPU name and the RAM size; a field it cannot read stays empty.
func Detect() Info {
	cpu, ram := cpuName(), ramBytes()
	return Info{CPU: tidy(cpu), Threads: runtime.NumCPU(), RAMGB: float64(ram) / (1 << 30), GPUs: gpus()}
}

// tidy drops the marketing noise from a CPU name: "12th Gen Intel(R) Core(TM) i3-12100" -> "Intel Core i3-12100".
func tidy(s string) string {
	for _, junk := range []string{"(R)", "(TM)", "(tm)", "CPU @", "Processor"} {
		s = strings.ReplaceAll(s, junk, " ")
	}
	f := strings.Fields(s)
	if len(f) > 2 && strings.HasSuffix(f[0], "th") && f[1] == "Gen" {
		f = f[2:]
	}
	if i := len(f) - 1; i > 0 && strings.HasSuffix(f[i], "GHz") {
		f = f[:i]
	}
	return strings.Join(f, " ")
}
