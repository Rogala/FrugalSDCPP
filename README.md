<p align="center"><img src="FrugalSDCPP.png" width="160" alt="FrugalSDCPP logo"></p>

# FrugalSDCPP

**Image generation for weak PCs: a processor only, or a small graphics card (2–4 GB).**
A simple browser interface on top of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (sdcpp).
Everything runs on your PC; nothing is sent anywhere.

> **BETA (0.2.0-beta).** It works on the PCs we have, but not yet on every PC. If something goes wrong, press
> **Report a problem** at the top of the interface: it opens a GitHub issue with your PC and settings filled in.
>
> FrugalSDCPP is not an official part of stable-diffusion.cpp. Problems with FrugalSDCPP belong
> [here](https://github.com/Rogala/FrugalSDCPP/issues), not in the stable-diffusion.cpp repository.

## What it does

- **Five modes:** Create, IMG2IMG, Inpaint, Outpaint, ControlNet, plus Edit (change a picture by a sentence) for the
  editing models.
- **Any hardware:** a processor alone (from old ones to the newest Intel and AMD Zen 4/5), NVIDIA (CUDA), AMD, Intel and
  others (Vulkan). If the graphics card engine fails, FrugalSDCPP offers to make the picture on the processor.
- **Your own small weights:** the **Quantization** tab turns an official bf16 / fp16 / fp8 model into int8, mixed or
  int4: about half or a quarter of the size and of the memory, with almost the same picture.
- **Weights:** safetensors in FP8, FP16, BF16, INT8 and INT4 for models, LoRAs, text encoders, ControlNet and VAE.
- An honest time estimate for your PC before you press Generate; it learns from your own pictures.
- **Gallery:** all your pictures, by year, month and day; any of them gives its settings back.
- The interface in 9 languages; each picture keeps its prompt and settings inside the PNG (the Fooocus / A1111 form).

## Start

1. Download FrugalSDCPP from [Releases](https://github.com/Rogala/FrugalSDCPP/releases): `…-win-x64.7z` (smaller;
   unpack it with [7-Zip](https://www.7-zip.org/)) or `…-win-x64.zip`. Unpack it anywhere, into a folder with enough
   free space for the models.
2. Double-click `run_FrugalSDCPP.bat` (or `FrugalSDCPP.exe`: the bat only starts it, open it in Notepad to see).
   The interface opens in your browser at http://127.0.0.1:7650/.

   **The first start is a test of your PC** (up to 3 minutes, once the model files are in place): press *Check this PC*.
   Close all other programs first and leave the PC alone until it ends, otherwise the result will be wrong. It picks the
   model format, the picture size and the time estimates. You can repeat it in Settings.
3. **The engine.** A processor-only PC and AMD / Intel cards need no download: the engine comes in `sdcpp/cpu/` and
   `sdcpp/vulkan/`. With an NVIDIA card, FrugalSDCPP offers to download the official CUDA build of
   stable-diffusion.cpp once (about 1 GB); every file is checked against its SHA-256.
4. **The model.** Put a model, its text encoder and its VAE into the `models/…` folders, then pick the three files at
   the top right. The choice is always yours: nothing is picked for you, and it is remembered for each model. The lists
   show the folders as they are, so sort your files into sub-folders if you like. Any model stable-diffusion.cpp can
   read will do; `models/README.md` has the official pages of those we tested.
   Models you already have in ComfyUI need no copying: write its models folder (`D:\ComfyUI\models`) into
   **Settings → Folders → Also look in**.
5. **Make it small (recommended).** Open the **Quantization** tab and choose the official bf16 model: it can
   lie in any folder or on another disk, nothing is copied. Choose int8 (best quality) or int4 (smallest, fastest on weak PCs) and press
   **Convert**. The new file is saved in this program's `models/` folder and appears in the model list.
6. Write what you want to see and press **Generate**.

Close the black `FrugalSDCPP` window to stop it.

### Linux (x86-64)

Download `…-linux-x64.tar.gz`, then in a terminal:

```sh
tar -xzf FrugalSDCPP-*-linux-x64.tar.gz
cd FrugalSDCPP
./FrugalSDCPP
```

It opens the interface in your browser (or open http://127.0.0.1:7650/ yourself); press Ctrl+C in the terminal to
stop it. Everything else is as on Windows. Needs glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 and
later). NVIDIA and AMD cards run through Vulkan, included in the archive. For an NVIDIA card (GTX 9xx and newer) the
program also offers to download our CUDA build, which is faster (979 MB, 1.4 GB unpacked; a picture took 109 s instead
of 153 s on a GT 1030); it goes on working while it downloads. NVIDIA needs its own driver (`nvidia-smi`
must list the card; with nouveau the processor is used), AMD needs `mesa-vulkan-drivers`; both need `libvulkan1`.

### Docker (Linux)

In the unpacked folder:

```sh
docker build -t frugalsdcpp - < Dockerfile
docker run --rm -it --runtime nvidia --gpus all --user "$(id -u):$(id -g)" -p 127.0.0.1:7650:7650 -v "$PWD:/app" frugalsdcpp
```

Then open http://127.0.0.1:7650/. `--runtime nvidia --gpus all` is for NVIDIA cards: it needs the NVIDIA Container
Toolkit and, once, `sudo nvidia-ctk runtime configure --runtime=docker` with a restart of Docker. With `--gpus all` alone
Vulkan does not see the card. For an AMD card use `--device /dev/dri` instead, without a card leave both out. Models and pictures stay in the folder.

### "Windows protected your PC"

FrugalSDCPP is not signed with a paid certificate yet, so Windows may warn about an unknown publisher. Either:

- before unpacking, right-click the downloaded `.zip` → **Properties** → tick **Unblock** → **OK**; then nothing
  inside asks again; or
- in the warning, press **More info → Run anyway**.

Unpacking the `.7z` with 7-Zip usually avoids the warning. To check the files first: every release lists the SHA-256 of
each archive and a [VirusTotal](https://www.virustotal.com/) scan of it, and the whole source is here to read or build
yourself (`src/README.md`).

## Models

| Model | For | Licence of the model |
|---|---|---|
| Z-Image Turbo | pictures and photos | Apache-2.0 |
| Anima Turbo, Anima Aesthetic | anime and illustrations | **non-commercial** |
| FLUX.2 klein 4B | editing | Apache-2.0 |
| FLUX 3 klein | editing, newer and slower | see its page |
| Mage-Flow Edit Turbo | editing, fast | MIT |
| FLUX.1 Kontext dev | editing, best at big changes, slow | **non-commercial** (FLUX.1 [dev]) |

FrugalSDCPP never downloads models by itself: it links to the official pages. `models/README.md` lists every file
and its page. Read each model's licence there before you use its pictures.

Time per picture on our test PCs (512×512, int4, the Normal speed): Z-Image on an i3-12100 alone about 2 min; on a
GT 1030 2 GB Mage-Flow 23 s, Anima 55 s, FLUX.2 klein 68 s.

## What is in this folder

| | |
|---|---|
| `FrugalSDCPP.exe` | the program: double-click it |
| `run_FrugalSDCPP.bat` | starts `FrugalSDCPP.exe`, for those used to ComfyUI's `run_*.bat` (Windows only) |
| `config.json` | settings: the engine, the model folders, the output folder |
| `sdcpp/` | stable-diffusion.cpp, the engine that draws: `cpu/` and `vulkan/` come with FrugalSDCPP, `cuda12/` is downloaded |
| `models/` | your model files, one folder per kind (see `models/README.md`) |
| `outputs/` | your pictures, one folder per day: `outputs/2026-12-19/00001-create-42.png`; **Gallery** in the program shows them, to everyone who can open it |
| `logs/` | the engine's log, for when something goes wrong |
| `src/` | the source code (you do not need it to use the program); `src/README.md` tells how to build it |

## Known problems in the beta

- Windows 10 / 11 (x64) and Linux (x86-64; graphics cards through Vulkan, not tested yet). No macOS.
- AMD and Intel Arc cards (Vulkan) are not tested by us. Please try them and tell us how it went.
- Anima's full VAE crashes Vulkan on a GT 1030; with NVIDIA the CUDA build is used anyway, and the processor
  fallback still makes the picture.
- Time estimates are rough on hardware we have not measured, until your PC has made a few pictures.

## Help us

- **Problems:** the **Report a problem** link at the top of the interface, or
  [Issues](https://github.com/Rogala/FrugalSDCPP/issues). Attach the end of `logs/sd-server.log` if the engine failed.
- **Translations:** each language is one file in `src/web/lang/`; fixes are welcome as pull requests
  (`src/web/lang/README.md` explains how).

## Licence

FrugalSDCPP is GPL-3.0 (`LICENSE`). Our stable-diffusion.cpp patches and the converter packages
(`src/internal/convrot`, `convert`, `safetensors`) are MIT, so they can go upstream. Parts FrugalSDCPP uses and their
licences are listed in `THIRD_PARTY_NOTICES.md`.

Thanks to [leejet and the stable-diffusion.cpp contributors](https://github.com/leejet/stable-diffusion.cpp) and to
[ggml](https://github.com/ggml-org/ggml), which do the real work.
