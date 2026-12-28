# stable-diffusion.cpp patches

The `sd-server` builds that come with FrugalSDCPP (`sdcpp/cpu/` and `sdcpp/vulkan/`) are
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) with these patches. They are MIT (see `LICENSE`),
not GPL-3.0, so they can go upstream.

| Patch | What it does |
|---|---|
| `cpu-int8-simd.patch` | faster int8 and int4 layers on x86-64 processors (AVX-VNNI and AVX-512 VNNI kernels, picked at run time) |
| `tae-preview-half.patch` | the live preview with a video TAE (Anima's `taew2_1`) decodes at half size: 0.8 s a frame instead of 6.7 s on a GT 1030 |
| `anima-lllite.patch` | ControlNet-LLLite for Anima (lineart, pose, depth, scribble) |
| `z-image-control-lite.patch` | the lite ControlNets of Z-Image Turbo act on layers 0, 10 and 20, as their authors made them, not on 0, 2 and 4 |
| `gemma3-safetensors.patch` | the Gemma 3 12B encoder of LTX-2.3 is read from safetensors (Hugging Face names and norms), not only from GGUF |
| `cuda-w4-bias.patch` | int4 layers with a bias take the fast CUTLASS kernel on CUDA: an LTX-2.3 step goes from 3.59 s to 0.88 s on an RTX 5060 (73 frames, 512x288), FLUX.1 Kontext from 2.72 s to 0.69 s, the pictures are identical |

## Build

Base: stable-diffusion.cpp tag `master-1282-96eeca1`.

```
git clone https://github.com/leejet/stable-diffusion.cpp
cd stable-diffusion.cpp
git checkout master-1282-96eeca1
git submodule update --init --recursive
git apply <path>/cpu-int8-simd.patch <path>/tae-preview-half.patch <path>/anima-lllite.patch <path>/z-image-control-lite.patch <path>/gemma3-safetensors.patch <path>/cuda-w4-bias.patch
```

The processor build has one library per CPU generation, picked when it starts:

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON
cmake --build build
```

The Vulkan build adds `-DSD_VULKAN=ON` (it needs the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home)). We build both
with LLVM-MinGW on Windows.
