package engine

import "testing"

func TestParseDevice(t *testing.T) {
	cases := []struct {
		log  string
		want Device
	}{
		// Home, GT 1030, official CUDA 12 build (work/bench/home/out/ui-stage1-sd-server.log).
		{"ggml_cuda_init: found 1 CUDA devices (Total VRAM: 2047 MiB):\n" +
			"  Device 0: NVIDIA GeForce GT 1030, compute capability 6.1, VMM: yes, VRAM: 2047 MiB\n" +
			"load_backend: loaded CUDA backend from G:\\sdcpp\\ggml-cuda.dll\n",
			Device{Backend: "CUDA", Name: "NVIDIA GeForce GT 1030", VRAMMB: 2047, Compute: 6.1}},
		{"ggml_vulkan: Found 1 Vulkan devices:\nggml_vulkan: 0 = NVIDIA GeForce GT 1030 (NVIDIA) | uma: 0 | fp16: 0 | warp size: 32\n",
			Device{Backend: "Vulkan", Name: "NVIDIA GeForce GT 1030"}},
		// Office, our CPU build: no device lines at start.
		{"[I] CPU int8/w4 kernel: avx-vnni --- int8.cpp:262\n", Device{Backend: "CPU"}},
		{"ggml_vulkan: 0 = Intel(R) UHD Graphics 730 (Intel Corporation) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp size: 32 | shared memory: 32768 | int dot: 1 | matrix cores: none\n",
			Device{Backend: "Vulkan", Name: "Intel(R) UHD Graphics 730", FP16: true, Matrix: "none"}},
		{"ggml_vulkan: 0 = Card (Maker) | uma: 0 | fp16: 1 | bf16: 1 | int dot: 1 | matrix cores: KHR_coopmat\n",
			Device{Backend: "Vulkan", Name: "Card", FP16: true, BF16: true, Matrix: "KHR_coopmat"}},
		{"load_backend: loaded CPU backend from D:\\x\\sdcpp\\cpu\\ggml-cpu-alderlake.dll\n", Device{Backend: "CPU", CPUKind: "alderlake"}},
		{"load_backend: loaded CPU backend from /t/sdcpp/cpu/libggml-cpu-haswell.so\n", Device{Backend: "CPU", CPUKind: "haswell"}},
		{"", Device{Backend: "CPU"}},
	}
	for _, c := range cases {
		if got := parseDevice(c.log); got != c.want {
			t.Errorf("parseDevice(%q) = %+v, want %+v", c.log, got, c.want)
		}
	}
}
