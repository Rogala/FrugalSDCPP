# stable-diffusion.cpp patches

The `sd-server` builds that come with FrugalSDCPP (`sdcpp/cpu/` and `sdcpp/vulkan/`) are
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) with these patches. They are MIT (see `LICENSE`),
not GPL-3.0, so they can go upstream.

| Patch | What it does |
|---|---|
| `cpu-int8-simd.patch` | faster int8 and int4 layers on x86-64 processors (AVX-VNNI and AVX-512 VNNI kernels, picked at run time) |
| `tae-preview-half.patch` | the live preview with a video TAE (Anima's `taew2_1`) decodes at half size: 0.8 s a frame instead of 6.7 s on a GT 1030 |
| `anima-lllite.patch` | ControlNet-LLLite for Anima (lineart, pose, depth, scribble) |

## Build

Base: stable-diffusion.cpp tag `master-1266-da36a8e` (2026-12-19).

```
git clone https://github.com/leejet/stable-diffusion.cpp
cd stable-diffusion.cpp
git checkout master-1266-da36a8e
git submodule update --init --recursive
git apply <path>/cpu-int8-simd.patch <path>/tae-preview-half.patch <path>/anima-lllite.patch
```

The processor build has one library per CPU generation, picked when it starts:

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON
cmake --build build
```

The Vulkan build adds `-DSD_VULKAN=ON` (it needs the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home)). We build both
with LLVM-MinGW on Windows.
