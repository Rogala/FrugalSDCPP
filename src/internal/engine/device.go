package engine

import (
	"io"
	"os"
	"regexp"
	"strconv"
	"strings"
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
	cudaDevice = regexp.MustCompile(`Device 0: ([^,]+), compute capability ([\d.]+),.*?VRAM: (\d+) MiB`)
	// ggml Vulkan: "ggml_vulkan: 0 = NVIDIA GeForce GT 1030 (NVIDIA) | uma: 0 | fp16: 0 | ..."
	vulkanDevice = regexp.MustCompile(`ggml_vulkan: 0 = (.+?) \([^\n]*`)
	vulkanField  = regexp.MustCompile(`\| (fp16|bf16|matrix cores): ([^|\n]+)`)
	// "load_backend: loaded CPU backend from ...\ggml-cpu-alderlake.dll" (libggml-cpu-alderlake.so on Linux)
	cpuVariant = regexp.MustCompile(`loaded CPU backend from [^\n]*ggml-cpu-([\w.]+?)\.(?:dll|so)`)
)

// parseDevice reads the device from sd-server's log; without a GPU line it is the CPU.
func parseDevice(log string) Device {
	if m := cudaDevice.FindStringSubmatch(log); m != nil && strings.Contains(log, "ggml_cuda_init") {
		mb, _ := strconv.Atoi(m[3])
		cc, _ := strconv.ParseFloat(m[2], 64)
		return Device{Backend: "CUDA", Name: strings.TrimSpace(m[1]), VRAMMB: mb, Compute: cc}
	}
	if m := vulkanDevice.FindStringSubmatch(log); m != nil {
		d := Device{Backend: "Vulkan", Name: strings.TrimSpace(m[1])}
		for _, f := range vulkanField.FindAllStringSubmatch(m[0], -1) {
			v := strings.TrimSpace(f[2])
			switch f[1] {
			case "fp16":
				d.FP16 = v != "0"
			case "bf16":
				d.BF16 = v != "0"
			case "matrix cores":
				d.Matrix = v
			}
		}
		return d
	}
	d := Device{Backend: "CPU"}
	if m := cpuVariant.FindStringSubmatch(log); m != nil {
		d.CPUKind = m[1]
	}
	return d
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
