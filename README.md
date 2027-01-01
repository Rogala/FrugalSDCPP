<p align="center"><img src="FrugalSDCPP.png" width="160" alt="FrugalSDCPP logo"></p>

# FrugalSDCPP

**Pictures for weak PCs: a processor only, or a small graphics card (2–4 GB). Videos with sound from 8 GB.**
A simple browser interface on top of [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (sdcpp).
Everything runs on your PC; your prompts and pictures are never sent anywhere.

> **BETA (0.4.0-beta).** It works on the PCs we have, but not yet on every PC. If something goes wrong, press
> **Report a problem** under the Start button: it opens a GitHub issue with your PC and settings filled in.
>
> FrugalSDCPP is not an official part of stable-diffusion.cpp. Problems with FrugalSDCPP belong
> [here](https://github.com/Rogala/FrugalSDCPP/issues), not in the stable-diffusion.cpp repository.

<p align="center"><img src="docs/window.jpg" width="880" alt="The FrugalSDCPP window: Z-Image Turbo int4 on a processor"></p>

**Made with it** (nine models, each picture has its name below; int8 or int4 files):

![Twelve pictures: a coffee shop, an anime girl in a yellow raincoat, a lighthouse poster, a man with a ginger cat, a white cat in a window, a car, a teapot, a girl with a red umbrella, an old fisherman, a train by a lake, a stone lion, a watercolour](docs/pictures.jpg)

**Styles with LoRAs:**

![Six styles: retro anime, watercolour, pixel art, a painted girl, a stone relief, a blueprint of a car](docs/styles.jpg)

**A picture changed by one sentence** (FLUX.2 klein, "The same street … but now it is a bright sunny summer day"):

<p><img src="docs/edit.jpg" width="640" alt="The same street at night and by day"></p>

**One picture of a fisherman, animated by four video models** (LTX-2.3, LTX 2.5, Wan 2.2 14B and Wan 2.2 5B on an RTX 5060 8 GB; the captions
show the format, the size and the time). This is a part of it, small and silent;
[the whole one](https://huggingface.co/spaces/FrugalSDCPP/README/resolve/main/video-four-models.mp4) is 17.5 seconds, with the sound that both LTX models made:

![A fisherman in a harbour speaks to the camera, four video models one after another](docs/four-video-models.webp)

**How to use it, with pictures, in 9 languages:** [the wiki](https://github.com/Rogala/FrugalSDCPP/wiki). The same help is in the program.

Ready int8 and int4 models, **all made straight from the original full bf16 weights**, and the times on all our PCs: [huggingface.co/FrugalSDCPP](https://huggingface.co/FrugalSDCPP).

## What it does

- **Six modes:** Create, IMG2IMG, Inpaint, Outpaint, ControlNet and Edit (change a picture by a sentence). You see only
  those that the picked model has.
- **Videos with sound** (LTX 2.5 and LTX-2.3): from words, from a first picture, or between a first and a last one. A person in the
  picture can speak your words. For a graphics card with 8 GB and a PC with 32 GB of memory or more. Without sound: Wan 2.2 14B
  (clean details, slow, tested with 64 GB) and the light Wan 2.2 5B.
- **Upscale:** a finished picture or your own photo 2 or 4 times larger, with ESRGAN, MoSR, SeedVR2 or RelayVSR, and a before / after view.
  Three small upscalers come with the program: `RealESRGAN_x4plus` (photos), `RealESRGAN_x4plus_anime_6B` (drawings) and `4xNomos2_hq_mosr` (clean photos).
  Videos too (RelayVSR, ×1.5 or ×2, up to 1920 pixels): choose a part, get an MP4 with its sound. FFmpeg is found on the PC or downloaded when you agree.
- **No guessing:** pick a model and FrugalSDCPP puts in its text encoder, VAE, steps, CFG, sampler and scheduler. It knows
  a file by what is inside it, not by its name.
- **ControlNet from any picture:** outlines, soft edges, line art, scribble, straight lines, depth and pose maps are made on your PC.
- **Any hardware:** a processor alone (from old ones to the newest Intel and AMD Zen 4/5), NVIDIA (CUDA), AMD, Intel and
  others (Vulkan). If the graphics card engine fails, FrugalSDCPP offers to make the picture on the processor.
- **Your own small weights:** **Quantization** turns an official bf16 / fp16 / fp8 model into int8, mixed or
  int4: about half or a quarter of the size and of the memory, with almost the same picture.
- **Weights:** safetensors in FP8, FP16, BF16, INT8 and INT4 for models, LoRAs, text encoders, ControlNet and VAE; `.pth` only for ESRGAN nets
  in `models/upscale_models`.
- **Faster steps on RTX 40 and 50:** SageAttention 2++ is on by itself. On an RTX 5060 a step of a Wan 2.2 14B video took 16.7 s instead
  of 31.7, a step of a picture is 8 to 27 % shorter. Other kinds of attention are in **Settings → Attention**.
- An honest time estimate for your PC before you press Start; it learns from your own pictures.
- **Gallery:** all your pictures, by year, month and day; any of them gives its settings back.
- **260+ styles by [Pixaroma](https://www.youtube.com/@pixaroma)** on the Styles tab, used with the author's permission. Thank you!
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
   `sdcpp/vulkan/`.

   **NVIDIA card (GTX 9xx and newer) on Windows: press *Download* first.** The card "FrugalSDCPP needs its engine for this PC"
   is at the top of the page at the first start. It downloads our CUDA build of stable-diffusion.cpp once (952 MB), checks
   it against its SHA-256 and starts it by itself; until then no pictures are made. If you do not want the download, choose
   **Settings → Backend → Vulkan**: that engine is already here, only slower.
4. **The model.** Put a model, its text encoder and its VAE into the `models/…` folders and pick the model at the top
   right. The encoder and the VAE it needs are found by themselves; if one is missing, the program names it and links to its
   official page. You can pick others, and your choice is remembered for each model. The model list shows the folder as it
   is, so sort your files into sub-folders if you like. Other models that stable-diffusion.cpp can read work too: pick
   their encoder and VAE yourself. `models/README.md` has the official pages of the models we tested.
   Models you already have in ComfyUI need no copying: write its models folder (`D:\ComfyUI\models`) into
   **Settings → Folders → Also look in**.
5. **Make it small (recommended).** Press **Quantization** at the top and choose the official bf16 model: it can
   lie in any folder or on another disk, nothing is copied. Choose int8 (best quality) or int4 (smallest, fastest on weak PCs) and press
   **Convert**. The new file is saved in this program's `models/` folder and appears in the model list.
6. Write what you want to see and press **Start**.

Close the black `FrugalSDCPP` window to stop it.

### Update to a new version

**From 0.3.1 on:** when a new version is out, a line at the top of the page says so. Press **Update**: FrugalSDCPP
downloads it, checks it against its SHA-256, replaces its own files and starts again. Your models, pictures, settings, the
CUDA engine and FFmpeg stay as they are.

**From 0.3.0, once by hand:**

1. Close the black `FrugalSDCPP` window.
2. Open the new archive and copy everything **from inside** its `FrugalSDCPP` folder into your old `FrugalSDCPP` folder. Agree to
   replace the files. The archive has no models of yours, no pictures and no settings, so nothing of yours is replaced.

On Linux: `tar -xzf FrugalSDCPP-*-linux-x64.tar.gz` in the folder where your `FrugalSDCPP` folder is. With Docker the same; then
start the container again.

**To go back** after an update by the button: the old version lies in `previous/`. Close the program and copy the files from there
over the new ones.

At the start the program asks GitHub whether there is a new version, once a day; nothing about you or your PC is sent. You can
switch it off in **Settings → Version**.

### Linux (x86-64)

**Our test PCs run Debian 13:** the processor alone, an NVIDIA GT 1030 (Vulkan and CUDA, each directly and in Docker) and an
RTX 5060 (Vulkan and CUDA; CUDA in Docker too). Other systems should work if they have glibc 2.35 or newer (Ubuntu 22.04 and 24.04, Debian 12, Fedora 36 and later),
because the engine is compiled against the older libraries of Ubuntu 22.04; of these we tried only Ubuntu 22.04, in a
container and on the processor. You do not need that container or a compiler: the archive is ready to run.

Download `…-linux-x64.tar.gz`, then in a terminal:

```sh
tar -xzf FrugalSDCPP-*-linux-x64.tar.gz
cd FrugalSDCPP
./FrugalSDCPP
```

It opens the interface in your browser (or open http://127.0.0.1:7650/ yourself); press Ctrl+C in the terminal to
stop it. Everything else is as on Windows. NVIDIA and AMD cards run through Vulkan, included in the archive. For an NVIDIA card (GTX 9xx and newer) the
program also offers to download our CUDA build, which is faster (995 MB, 1.4 GB unpacked; a picture took 109 s instead
of 153 s on a GT 1030); it goes on working while it downloads. NVIDIA needs its own driver (`nvidia-smi`
must list the card; with nouveau the processor is used), AMD needs `mesa-vulkan-drivers`; both need `libvulkan1`.

### From another PC or a phone

By default only the PC it runs on can open the interface. To let others in your home network use it, start it with
`./FrugalSDCPP ui -addr 0.0.0.0:7650` (Windows: `FrugalSDCPP.exe ui -addr 0.0.0.0:7650`) and open
`http://<address of that PC>:7650/` on the other device. **There is no password:** everyone who can reach that address can make
pictures, change the settings and see all pictures in the Gallery, so never open it to the internet.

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
each archive, you can upload an archive to [VirusTotal](https://www.virustotal.com/) yourself, and the whole source is here
to read or build (`src/README.md`).

## Models

Any model stable-diffusion.cpp can read may work. These we tested ourselves:

| Model | For | Licence of the model |
|---|---|---|
| Z-Image Turbo | pictures and photos | Apache-2.0 |
| Anima Turbo, Anima Aesthetic | anime and illustrations | **non-commercial** |
| FLUX.2 klein 4B | editing | Apache-2.0 |
| FLUX 3 klein | editing, newer and slower | see its page |
| FLUX.2 klein 9B, FLUX.2 dev | pictures and editing; dev is the heaviest | **non-commercial** |
| Qwen-Image-Edit 2511 | editing with several pictures | Apache-2.0 |
| Boogu Image Turbo, Edit Turbo | photos; editing, fast | Apache-2.0 |
| FLUX.1 Kontext dev | editing, best at big changes (at 1024), slow | **non-commercial** (FLUX.1 [dev]) |
| Ideogram 4.6 dev | posters and text in pictures | **non-commercial** (commercial use under US$1M revenue) |
| Krea 2 Turbo | photos and styles | Krea 2 Community License |
| Qwen-Image 2.1 Turbo | fast pictures and editing | **non-commercial** (Qwen Research License) |
| LTX 2.5 Distilled | videos with sound, the best we have | LTX-2.x Community License |
| LTX-2.3 Distilled | videos with sound | LTX-2 Community License |
| Wan 2.2 14B | videos without sound, slow, clean details | Apache-2.0 |
| Wan 2.2 5B | videos without sound, for PCs with less memory | Apache-2.0 |

FrugalSDCPP never downloads models by itself: it links to the official pages. `models/README.md` lists every file
and its page. Read each model's licence there before you use its pictures.

Time per picture on our test PCs (512×512, int4, the Normal speed): Z-Image on an i3-12100 alone about 2 min; on a
GT 1030 2 GB Anima 55 s, FLUX.2 klein 68 s; on an RTX 5060 8 GB Z-Image 3 s, Anima 1 s, and a
new 1024×1024 picture 4–18 s, depending on the model.

### Describing a video with sound

LTX 2.5 and LTX-2.3 make the sound from the same description as the picture, so say what is heard, not only what is seen. What helped in our tests:

- **Name the sounds one after another**: first a whistle, then the wheels. When everything sounds at once, you get a steady noise.
- **Say what comes closer and what goes away**: the sound grows and fades with the picture.
- **Put speech in quotation marks** and say who speaks: *says clearly: "Good morning, everyone."*

"A long freight train passes… the steel wheels clatter… the locomotive blows its horn" gave a rumble that covered the
wheels and the horn. With the same model and seed this one came out almost clean:

> A small steam train with two passenger cars slowly arrives at a quiet country station on a sunny morning. First one
> clear whistle in the distance, then slow separate puffs of steam and soft clicks of the wheels, getting closer. The
> train stops and it becomes quiet.

If you do not like the sound, try another seed too. Five seconds at 960×544 take about 75 s on an RTX 5060 8 GB (int4, the
model already loaded).

## What is in this folder

| | |
|---|---|
| `FrugalSDCPP.exe` | the program: double-click it |
| `run_FrugalSDCPP.bat` | starts `FrugalSDCPP.exe`, for those used to ComfyUI's `run_*.bat` (Windows only) |
| `config.json` | settings: the engine, the model folders, the output folder; the program makes it at the first start |
| `sdcpp/` | stable-diffusion.cpp, the engine that draws: `cpu/` and `vulkan/` come with FrugalSDCPP, `cuda12/` is downloaded |
| `models/` | your model files, one folder per kind (see `models/README.md`) |
| `outputs/` | your pictures, one folder per day: `outputs/2026-12-19/00001-z_image_turbo_int8-1024x1024-seed42.png`; **Gallery** in the program shows them, to everyone who can open it |
| `previous/` | the files of the version before the last update, only after an update by the button |
| `logs/` | the engine's log, for when something goes wrong |
| `src/` | the source code (you do not need it to use the program); `src/README.md` tells how to build it |

## Known problems in the beta

- Tested on Windows 10, Windows 11 (one laptop) and Debian 13, all 64-bit. No macOS.
- AMD and Intel Arc cards (Vulkan) are not tested by us on any system. Please try them and tell us how it went.
- Anima's full VAE crashes Vulkan on a GT 1030; with NVIDIA the CUDA build is used anyway, and the processor
  fallback still makes the picture.
- Time estimates are rough on hardware we have not measured, until your PC has made a few pictures.

## Help us

- **Problems:** the **Report a problem** link under the Start button, or
  [Issues](https://github.com/Rogala/FrugalSDCPP/issues). Attach the end of `logs/sd-server.log` if the engine failed.
- **Translations:** each language is one file in `src/web/lang/`; fixes are welcome as pull requests
  (`src/web/lang/README.md` explains how).

## Licence

FrugalSDCPP is GPL-3.0 (`LICENSE`). Our stable-diffusion.cpp patches and the converter packages
(`src/internal/convrot`, `convert`, `safetensors`) are MIT, so they can go upstream. Parts FrugalSDCPP uses and their
licences are listed in `THIRD_PARTY_NOTICES.md`.

Thanks to [leejet and the stable-diffusion.cpp contributors](https://github.com/leejet/stable-diffusion.cpp) and to
[ggml](https://github.com/ggml-org/ggml), which do the real work.
