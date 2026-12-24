# Third-party notices

FrugalSDCPP is licensed under the GNU General Public License v3.0 (`LICENSE`).
The packages `src/internal/convrot`, `src/internal/convert`, `src/internal/safetensors` and the
stable-diffusion.cpp patches are MIT (see the `LICENSE` file in each folder).
The components below keep their own licenses.

## stable-diffusion.cpp

`src/internal/convrot.Rotate` is a port of `sd_ggml_rotate_convrot` from
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), and the
convrot / comfy_quant formats follow its documentation (`docs/guides/int8_convrot.md`).

MIT License — Copyright (c) 2023 leejet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### The engine in `sdcpp/`

`sdcpp/*/sd-server.exe` and its `ggml*.dll` files are stable-diffusion.cpp and ggml
(https://github.com/ggml-org/ggml), both MIT (the license text above; ggml: Copyright (c) 2023-2024 The ggml
authors). `sdcpp/cpu/` and `sdcpp/vulkan/` are built by us from the stable-diffusion.cpp source with our MIT
patches (`etc/patches` in the FrugalSDCPP sources); `libc++.dll`, `libomp.dll` and `libunwind.dll` there are the LLVM
runtime libraries (https://llvm.org, Apache License 2.0 with LLVM Exceptions); `libwebp*.dll`, `libsharpyuv.dll` and
`libwebm.dll` are libwebp and libwebm (https://chromium.googlesource.com/webm/, BSD 3-Clause). The Vulkan build uses
the Vulkan loader (`vulkan-1.dll`) that comes with the graphics driver. `sdcpp/cuda12/` is the official
stable-diffusion.cpp build with the files its archives carry; FrugalSDCPP downloads it only for an NVIDIA card.
`sdcpp/cuda12/` includes the NVIDIA CUDA runtime libraries (`cudart`, `cublas`), redistributed by
stable-diffusion.cpp under the NVIDIA CUDA Toolkit license (https://docs.nvidia.com/cuda/eula/).
On Linux it is our own build of stable-diffusion.cpp with `libcudart`, `libcublas` and `libcublasLt` of the CUDA Toolkit
12.8, which Attachment A of that license allows to distribute with an application. They stay NVIDIA's property under that
license and are only for use with FrugalSDCPP on NVIDIA graphics cards.

## Alpine.js

`src/web/vendor/alpine-3.17.6.min.js` is `dist/cdn.min.js` from the npm package
`alpinejs` 3.17.6 (https://registry.npmjs.org/alpinejs/-/alpinejs-3.17.6.tgz,
tarball integrity `sha512-cUjW/G/rjIUy9o/XKnwHFOeQ3+k00p4gs+coaKMxA68Zhs3ZNpMsjTANA0ibsY3hP+9ZnvGVumQzsO1SUQeTRA==`;
file SHA-256 `ec12bbfe1107631b4947819a300ba3a10d648ce440902b66e791f97c044c23fe`).
Source: https://github.com/alpinejs/alpine

MIT License — Copyright (c) 2019-2021 Caleb Porzio and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Pixaroma 260+ styles

- Files: `web/styles/pixaroma.json` (prompt styles) and `web/styles/pixaroma/*.webp` (previews).
- Author of the styles: Pixaroma, released for A1111/Forge in https://www.youtube.com/watch?v=UyBnkojQdtU .
- The JSON is the Fooocus conversion by wisdombox44 (https://github.com/lllyasviel/Fooocus/discussions/2685),
  unchanged, SHA-256 `51b504203282aee5df0fe34de8626b3b2873978f7a1f9da2836147ebb0ef3a81`.
- Previews: from the "Boy+Girl (Pixaroma 260+)" pack shared by bsdesigner in the same discussion,
  resized to 96×96 WebP. bsdesigner shared them on 2024-04-05 with the words "If anyone needs it,
  you are welcome to use it!" (https://github.com/lllyasviel/Fooocus/discussions/2685#discussioncomment-9019732);
  no formal license is given. Credit: bsdesigner (https://github.com/bsdesigner).
- No license file is published for the styles. Pixaroma gave written permission on 2026-12-10:
  "Yes sure you can use them" (to bundle the styles in FrugalSDCPP) and "Yes is ok" (after being
  told that FrugalSDCPP is released under GPL-3.0 and the styles ship as a separate file).
- The styles are a separate data file used with the author's permission; the GPL-3.0 of
  FrugalSDCPP does not apply to them.
