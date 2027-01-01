# stable-diffusion.cpp patches

The `sd-server` builds that come with FrugalSDCPP (`sdcpp/cpu/` and `sdcpp/vulkan/`) are
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) with these patches. They are MIT (see `LICENSE`),
not GPL-3.0, so they can go upstream.

| Patch | What it does |
|---|---|
| `cpu-int8-simd.patch` | faster int8 and int4 layers on x86-64 processors (AVX-VNNI and AVX-512 VNNI kernels, picked at run time) |
| `tae-preview-half.patch` | the live preview with a video TAE (Anima's `taew2_1`) decodes at half size: 0.8 s a frame instead of 6.7 s on a GT 1030 |
| `anima-lllite.patch` | ControlNet-LLLite for Anima (lineart, pose, depth, scribble) |
| `gemma3-safetensors.patch` | the Gemma 3 12B encoder of LTX-2.3 is read from safetensors (Hugging Face names and norms), not only from GGUF |
| `cuda-w4-bias.patch` | int4 layers with a bias take the fast CUTLASS kernel on CUDA: an LTX-2.3 step goes from 3.59 s to 0.88 s on an RTX 5060 (73 frames, 512x288), FLUX.1 Kontext from 2.72 s to 0.69 s, the pictures are identical |
| `boogu-lora-processor.patch` | LoRAs for Boogu whose layer names have `processor` in them are applied |
| `ideogram-lora-fused-qkv.patch` | LoRAs for Ideogram 4 with separate q, k and v are applied to its joined layer |
| `mistral-rope-neox.patch` | the Mistral encoder of FLUX.2 dev uses the rotary positions of the original (NEOX order) |
| `flux2-left-pad.patch` | prompts for FLUX.2 dev are padded on the left, as in the original |
| `w4-odd-width.patch` | int4 layers of Boogu (width 3360) are computed on the graphics card; without it they went to the processor |
| `sage-overflow-pr2789.patch` | no white pictures with SageAttention 2++ when a value does not fit into FP16 (stable-diffusion.cpp pull request 2789) |
| `wan-vae-single-frame-pr2600.patch` | a single picture is decoded faster by the Wan VAE: Anima on a processor 6.6 s instead of 15.8 s (pull request 2600) |

## Build

Base: stable-diffusion.cpp tag `master-1352-400a530`.

```
git clone https://github.com/leejet/stable-diffusion.cpp
cd stable-diffusion.cpp
git checkout master-1352-400a530
git submodule update --init --recursive
git apply <path>/*.patch
```

The processor build has one library per CPU generation, picked when it starts:

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON
cmake --build build
```

The Vulkan build adds `-DSD_VULKAN=ON` (it needs the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home)). We build both
with LLVM-MinGW on Windows.
