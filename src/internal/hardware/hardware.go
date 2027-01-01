// Package hardware tells what the PC has: the CPU, its threads, the RAM and the graphics cards. The graphics cards
// decide which sd-server build FrugalSDCPP needs; the device sd-server really uses is reported by engine.Device.
package hardware

import (
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
)

// Info is the PC as the UI shows it.
type Info struct {
	OS      string  `json:"os"`      // windows or linux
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
	// Compute is NVIDIA's compute capability, the generation of the chip (3.x Kepler, 5.x Maxwell, 6.x Pascal,
	// 7.x Volta / Turing, 8.x Ampere / Ada, 12.x Blackwell); 0 when unknown.
	Compute float64 `json:"compute,omitempty"`
	Driver  string  `json:"driver,omitempty"` // NVIDIA driver version, e.g. "566.36"
}

// OldDriver: the NVIDIA driver is too old for the CUDA 12 build (it needs 528.33 on Windows, 525.60 on Linux).
func (g GPU) OldDriver() bool {
	major, _, _ := strings.Cut(g.Driver, ".")
	v, err := strconv.Atoi(major)
	need := 528
	if runtime.GOOS != "windows" {
		need = 525
	}
	return err == nil && v < need
}

// Live is what changes while the PC runs, read anew for each status.
type Live struct {
	FreeRAMGB  float64 `json:"free_ram_gb"`  // 0: unknown
	FreeDiskGB float64 `json:"free_disk_gb"` // where the models are; 0: unknown
	Battery    bool    `json:"battery"`      // a laptop running on its battery: the processor and the card are slowed down
}

// Now reads Live; dir is the folder of the models.
func Now(dir string) Live {
	gb := func(b uint64) float64 { return float64(b/(1<<20)) / 1024 }
	return Live{FreeRAMGB: gb(freeRAM()), FreeDiskGB: gb(freeDisk(dir)), Battery: onBattery()}
}

// smallRadeon is how Windows names the graphics inside older Ryzen processors: "AMD Radeon(TM) Graphics",
// "AMD Radeon(TM) Vega 8 Graphics". Cards and the newer, faster chips have a model: "Radeon RX 6600", "Radeon 780M Graphics".
var smallRadeon = regexp.MustCompile(`(?i)^(AMD )?Radeon(\(TM\))?( (RX )?Vega \d+)? Graphics$`)

// Small tells the graphics inside an older Ryzen processor: no faster than the processor's own cores (Ryzen 5 5600H: Z-Image
// 194-206 s against 186-189, Anima 87 against 82), and the driver of 2022 crashes on the int8 text encoder (2026-12-26).
// Linux gives no name, only the memory set aside for it, 512 MB as a rule.
func (g GPU) Small() bool {
	return g.Vendor == "amd" && (smallRadeon.MatchString(g.Name) || g.Name == "AMD Radeon" && g.VRAMMB > 0 && g.VRAMMB <= 1024)
}

// Attentions are the values of --attn-type beyond flash attention that a card here may run on this build of the engine; a
// value that the card lacks stops the loading of the model. sage2++ needs the FP8 tensor cores of Ada (8.9) and Blackwell
// (12.x); there is no kernel for Hopper (9.0). SageAttention 3 is left out: it degrades more than 2++ (user, 2026-12-30),
// and Sol: it changed the scene on four models of seven (user, 2027-01-01).
// Vulkan asks the driver for int8 cooperative matrices and picks the version itself, so there it can still fail.
func (i Info) Attentions(build string) []string {
	g := i.BestGPU()
	switch build {
	case "cuda12":
		switch {
		case g == nil || g.Vendor != "nvidia" || g.Compute < 7.5:
			return nil
		case g.Compute < 8:
			return []string{"int8"}
		case g.Compute == 8.9 || g.Compute >= 12:
			return []string{"sage2++", "sage1", "int8", "spark"}
		}
		return []string{"sage1", "int8", "spark"}
	case "vulkan":
		arc := slices.ContainsFunc(i.GPUs, func(c GPU) bool { return c.Vendor == "intel" && strings.Contains(c.Name, "Arc") })
		if g == nil && arc || g != nil && (g.Vendor == "amd" && !g.Small() || g.Compute >= 7.5) {
			return []string{"sage", "int8"}
		}
	}
	return nil
}

// BestGPU is the card worth computing on: NVIDIA first, then AMD, the larger memory first; nil if there is none
// (an Intel graphics chip is slower than the processor's own cores for this work).
func (i Info) BestGPU() *GPU {
	var best *GPU
	rank := func(g *GPU) int {
		switch {
		case g.Vendor == "nvidia":
			return 3
		case g.Vendor == "amd" && !g.Small():
			return 2
		case g.Vendor == "amd":
			return 1
		}
		return 0
	}
	for k := range i.GPUs {
		g := &i.GPUs[k]
		if rank(g) == 0 {
			continue
		}
		if best == nil || rank(g) > rank(best) || rank(g) == rank(best) && g.VRAMMB > best.VRAMMB {
			best = g
		}
	}
	return best
}

// addCompute fills Compute and Driver from the output of
// nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
// ("NVIDIA GeForce GT 1030, 6.1, 566.36" per card).
func addCompute(list []GPU, csv string) {
	for _, line := range strings.Split(csv, "\n") {
		name, rest, ok := strings.Cut(strings.TrimSpace(line), ",")
		cc, driver, _ := strings.Cut(rest, ",")
		v, err := strconv.ParseFloat(strings.TrimSpace(cc), 64)
		if !ok || err != nil {
			continue
		}
		for i := range list {
			if g := &list[i]; g.Vendor == "nvidia" && g.Name == strings.TrimSpace(name) {
				g.Compute, g.Driver = v, strings.TrimSpace(driver)
			}
		}
	}
}

// MainNVIDIA is the UUID of the NVIDIA card with the most memory when there are several, else "". A UUID and not a number:
// CUDA counts the cards from the fastest, nvidia-smi by their slots.
func MainNVIDIA() string { return mainCard(askSMI("uuid,memory.total")) }

// mainCard reads "GPU-3a1f..., 8188" per card.
func mainCard(csv string) string {
	best, most, cards := "", 0, 0
	for _, line := range strings.Split(csv, "\n") {
		id, mem, ok := strings.Cut(strings.TrimSpace(line), ",")
		mb, err := strconv.Atoi(strings.TrimSpace(mem))
		if !ok || err != nil || !strings.HasPrefix(id, "GPU-") {
			continue
		}
		if cards++; mb > most {
			best, most = id, mb
		}
	}
	if cards < 2 {
		return ""
	}
	return best
}

// parseSMI reads the cards from
// nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits
// ("NVIDIA GeForce GT 1030, 2048, 6.1, 550.163.01" per card).
func parseSMI(csv string) []GPU {
	var out []GPU
	for _, line := range strings.Split(csv, "\n") {
		f := strings.Split(line, ",")
		if len(f) != 4 {
			continue
		}
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		mb, _ := strconv.Atoi(f[1])
		cc, _ := strconv.ParseFloat(f[2], 64)
		out = append(out, GPU{Name: f[0], Vendor: "nvidia", VRAMMB: mb, Compute: cc, Driver: f[3]})
	}
	return out
}

// drmCards lists the AMD and Intel cards in dir (/sys/class/drm of Linux): device/vendor is the PCI vendor, and
// amdgpu tells the memory in device/mem_info_vram_total. The exact name comes later from sd-server's log.
func drmCards(dir string) []GPU {
	var out []GPU
	cards, _ := filepath.Glob(filepath.Join(dir, "card*", "device", "vendor"))
	for _, p := range cards {
		if strings.Contains(filepath.Base(filepath.Dir(filepath.Dir(p))), "-") { // card0-HDMI-A-1: a connector
			continue
		}
		read := func(name string) string {
			b, _ := os.ReadFile(filepath.Join(filepath.Dir(p), name))
			return strings.TrimSpace(string(b))
		}
		switch read("vendor") {
		case "0x1002":
			g := GPU{Name: read("product_name"), Vendor: "amd"}
			if g.Name == "" {
				g.Name = "AMD Radeon"
			}
			b, _ := strconv.ParseUint(read("mem_info_vram_total"), 10, 64)
			g.VRAMMB = int(b >> 20)
			out = append(out, g)
		case "0x8086":
			out = append(out, GPU{Name: "Intel graphics", Vendor: "intel"})
		}
	}
	return out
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
	return Info{OS: runtime.GOOS, CPU: tidy(cpu), Threads: runtime.NumCPU(), RAMGB: float64(ram) / (1 << 30), GPUs: gpus()}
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

// inContainer lowers the PC's total and free memory to what the limit of a container (docker run --memory) in dir
// (/sys/fs/cgroup, cgroup v2) leaves. Without a limit memory.max says "max" or is not there, and nothing changes.
func inContainer(dir string, total, free uint64) (uint64, uint64) {
	b, _ := os.ReadFile(filepath.Join(dir, "memory.max"))
	limit, err := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
	if err != nil || limit == 0 || limit >= total {
		return total, free
	}
	b, _ = os.ReadFile(filepath.Join(dir, "memory.current"))
	used, _ := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
	// Files the system keeps in memory are counted as used, but it drops them when memory is needed.
	b, _ = os.ReadFile(filepath.Join(dir, "memory.stat"))
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) == 2 && (f[0] == "inactive_file" || f[0] == "active_file") {
			n, _ := strconv.ParseUint(f[1], 10, 64)
			used -= min(n, used)
		}
	}
	return limit, min(free, limit-min(used, limit))
}
