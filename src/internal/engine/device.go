package engine

import (
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"frugalsdcpp/internal/hardware"
)

// Device is what sd-server computes on, as its own start-up log says.
type Device struct {
	Backend string `json:"backend"`           // CPU, CUDA or Vulkan
	Name    string `json:"name,omitempty"`    // GPU name, e.g. "NVIDIA GeForce GT 1030"
	VRAMMB  int    `json:"vram_mb,omitempty"` // GPU memory when the backend reports it (CUDA does)

	// What the chip can do: two devices with the same memory or threads but of different generations differ many
	// times in speed (user, 2026-12-22: an RTX 3050 and a 5050, both 8 GB). Empty: the log does not say.
	Compute float64 `json:"compute,omitempty"`  // CUDA compute capability: 6.1 Pascal, 7.5 Turing, 8.6 Ampere, 12.0 Blackwell
	FP16    bool    `json:"fp16,omitempty"`     // Vulkan
	BF16    bool    `json:"bf16,omitempty"`     // Vulkan
	Matrix  string  `json:"matrix,omitempty"`   // Vulkan matrix cores: "none", "KHR_coopmat", ...
	CPUKind string  `json:"cpu_kind,omitempty"` // the ggml-cpu variant loaded: haswell (AVX2), alderlake (AVX-VNNI), zen4...
}

var (
	// ggml CUDA: "  Device 0: NVIDIA GeForce GT 1030, compute capability 6.1, VMM: yes, VRAM: 2047 MiB"
	cudaDevice = regexp.MustCompile(`Device \d+: ([^,]+), compute capability ([\d.]+),.*?VRAM: (\d+) MiB`)
	// ggml Vulkan: "ggml_vulkan: 0 = NVIDIA GeForce GT 1030 (NVIDIA) | uma: 0 | fp16: 0 | ..."
	vulkanDevice = regexp.MustCompile(`ggml_vulkan: \d+ = (.+?) \([^\n]*`)
	vulkanField  = regexp.MustCompile(`\| (uma|fp16|bf16|matrix cores): ([^|\n]+)`)
	// "load_backend: loaded CPU backend from ...\ggml-cpu-alderlake.dll" (libggml-cpu-alderlake.so on Linux)
	cpuVariant = regexp.MustCompile(`loaded CPU backend from [^\n]*ggml-cpu-([\w.]+?)\.(?:dll|so)`)
)

// parseDevice reads the device from sd-server's log; without a GPU line it is the CPU. With several cards it is the
// one sd-server computes on: it takes a discrete card before a built-in chip, and of those the one with the most free
// memory (select_main_device in sd.cpp), judged here by the whole memory. The Vulkan log does not tell the memory, so
// memory(name) is asked, only when there is a choice.
func parseDevice(log string, memory func(name string) int) Device {
	best := func(list []Device) Device {
		k := 0
		for i := range list {
			if list[i].VRAMMB > list[k].VRAMMB {
				k = i
			}
		}
		return list[k]
	}
	var cards, chips []Device
	if strings.Contains(log, "ggml_cuda_init") {
		for _, m := range cudaDevice.FindAllStringSubmatch(log, -1) {
			mb, _ := strconv.Atoi(m[3])
			cc, _ := strconv.ParseFloat(m[2], 64)
			cards = append(cards, Device{Backend: "CUDA", Name: strings.TrimSpace(m[1]), VRAMMB: mb, Compute: cc})
		}
		if len(cards) > 0 {
			return best(cards)
		}
	}
	for _, m := range vulkanDevice.FindAllStringSubmatch(log, -1) {
		d, shared := Device{Backend: "Vulkan", Name: strings.TrimSpace(m[1])}, false
		for _, f := range vulkanField.FindAllStringSubmatch(m[0], -1) {
			v := strings.TrimSpace(f[2])
			switch f[1] {
			case "uma":
				shared = v != "0"
			case "fp16":
				d.FP16 = v != "0"
			case "bf16":
				d.BF16 = v != "0"
			case "matrix cores":
				d.Matrix = v
			}
		}
		if shared {
			chips = append(chips, d)
		} else {
			cards = append(cards, d)
		}
	}
	if len(cards) == 0 {
		cards = chips
	}
	if len(cards) > 1 && memory != nil {
		for i := range cards {
			cards[i].VRAMMB = memory(cards[i].Name)
		}
	}
	if len(cards) > 0 {
		return best(cards)
	}
	d := Device{Backend: "CPU"}
	if m := cpuVariant.FindStringSubmatch(log); m != nil {
		d.CPUKind = m[1]
	}
	return d
}

// cardMemory is the memory of the PC's graphics card with this name in MB, 0 when the driver does not say.
func cardMemory(name string) int {
	for _, g := range hardware.Detect().GPUs {
		if strings.EqualFold(g.Name, name) {
			return g.VRAMMB
		}
	}
	return 0
}

// deviceLost reports whether the end of sd-server's log, written since offset, says that the graphics device is gone.
func deviceLost(path string, offset int64) bool {
	fi, err := os.Stat(path)
	if err != nil {
		return false
	}
	tail := readLogFrom(path, max(offset, fi.Size()-64<<10))
	return strings.Contains(tail, "ErrorDeviceLost") || strings.Contains(tail, "ggml_vulkan: device lost")
}

// outOfVRAM reports whether the last lines of sd-server's log, written since offset, say that the card's memory ran out.
//
// last is how many bytes of its end count: little for a failed job, so that an older line does not; a crash prints a
// long stack after the reason.
func outOfVRAM(path string, offset, last int64) bool {
	fi, err := os.Stat(path)
	if err != nil {
		return false
	}
	tail := readLogFrom(path, max(offset, fi.Size()-last))
	for _, s := range []string{"cudaMalloc failed", "CUDA error: out of memory", "failed to allocate memory", "ErrorOutOfDeviceMemory"} {
		if strings.Contains(tail, s) {
			return true
		}
	}
	return false
}

// refused reports whether sd-server ended itself on a failed check (GGML_ASSERT), written to the log since offset: the
// model cannot take this input, so the same job would end it again, on the processor too (Debian, Z-Image with a
// reference picture, 2026-12-24).
func refused(path string, offset int64) bool {
	fi, err := os.Stat(path)
	if err != nil {
		return false
	}
	return strings.Contains(readLogFrom(path, max(offset, fi.Size()-64<<10)), "GGML_ASSERT(")
}

var loraApplied = regexp.MustCompile(`\((\d+) / \d+\) LoRA tensors have been applied, lora_file_path = (.+?)(?: --- \S+)?\r?\n`)

// unusedLoRAs names the LoRA files that changed nothing in the last picture of the log. sd-server refuses a LoRA without one
// layer of the model, but when a name is the same by chance (Krea 2 on Z-Image: 0 of 526) it draws as if there were none.
func unusedLoRAs(log string) []string {
	if i := strings.LastIndex(log, "sampling started: "); i >= 0 {
		log = log[i:]
	}
	used, out := map[string]bool{}, []string{}
	all := loraApplied.FindAllStringSubmatch(log, -1)
	for _, m := range all { // a LoRA may have parts for the model and for the text encoder
		used[m[2]] = used[m[2]] || m[1] != "0"
	}
	for _, m := range all {
		if !used[m[2]] {
			used[m[2]] = true // once
			out = append(out, filepath.Base(m[2]))
		}
	}
	return out
}

// readLogFrom returns the log written since offset (at most 1 MB: the device lines come first).
func readLogFrom(path string, offset int64) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	if _, err := f.Seek(offset, io.SeekStart); err != nil {
		return ""
	}
	b, _ := io.ReadAll(io.LimitReader(f, 1<<20))
	return string(b)
}
