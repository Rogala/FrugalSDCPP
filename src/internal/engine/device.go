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
}

var (
	// ggml CUDA: "  Device 0: NVIDIA GeForce GT 1030, compute capability 6.1, VMM: yes, VRAM: 2047 MiB"
	cudaDevice = regexp.MustCompile(`Device 0: ([^,]+),.*?VRAM: (\d+) MiB`)
	// ggml Vulkan: "ggml_vulkan: 0 = NVIDIA GeForce GT 1030 (NVIDIA) | uma: 0 | fp16: 0 | ..."
	vulkanDevice = regexp.MustCompile(`ggml_vulkan: 0 = (.+?) \(`)
)

// parseDevice reads the device from sd-server's log; without a GPU line it is the CPU.
func parseDevice(log string) Device {
	if m := cudaDevice.FindStringSubmatch(log); m != nil && strings.Contains(log, "ggml_cuda_init") {
		mb, _ := strconv.Atoi(m[2])
		return Device{Backend: "CUDA", Name: strings.TrimSpace(m[1]), VRAMMB: mb}
	}
	if m := vulkanDevice.FindStringSubmatch(log); m != nil {
		return Device{Backend: "Vulkan", Name: strings.TrimSpace(m[1])}
	}
	return Device{Backend: "CPU"}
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
