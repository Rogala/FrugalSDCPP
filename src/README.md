# FrugalSDCPP source

This is the source code of `FrugalSDCPP.exe`. You do not need it to use FrugalSDCPP: the folder above already has
the built program. It is here so anyone can see what the program is made of and build it themselves.

## Build

You need only [Go](https://go.dev/dl/) 1.27 or newer; there are no other dependencies. In this folder run:

```
go build -o ../FrugalSDCPP.exe ./cmd/frugalsdcpp
```

The interface (`web/`) is built into the program. `go test ./...` runs the checks.

## Layout

| | |
|---|---|
| `cmd/frugalsdcpp/` | the program: `FrugalSDCPP` (or `FrugalSDCPP ui`) starts the interface, `convert` and `compare` are the quantization tools |
| `internal/engine/` | starts and watches `sd-server` (stable-diffusion.cpp) |
| `internal/api/` | the REST API the browser interface talks to |
| `internal/output/` | saves pictures with their parameters |
| `internal/hardware/` | finds the CPU and the RAM |
| `internal/convrot/`, `convert/`, `safetensors/` | the quantizer (MIT, see the `LICENSE` in each folder) |
| `web/` | the browser interface; `web/lang/` holds one file per language |

## Translations

See `web/lang/README.md`: fix a mistake in your language or add a new one and send a pull request.

## stable-diffusion.cpp

`sd-server.exe` is [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT). The builds in
`../sdcpp/cpu/` and `../sdcpp/vulkan/` carry our patches (faster int8 on processors, a faster Anima preview,
ControlNet-LLLite for Anima); the patches and how to build them are in the `sdcpp-patches/` folder of the
[FrugalSDCPP repository](https://github.com/Rogala/FrugalSDCPP). With an NVIDIA card FrugalSDCPP downloads our
CUDA build, with the same patches. The official stable-diffusion.cpp builds work as well, without those additions.
