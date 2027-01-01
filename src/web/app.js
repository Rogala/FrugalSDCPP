"use strict";

// ====================================================================== data
// Mock data: replaced by /api/* calls once the orchestrator exists.
// Every control type there is. "ready": we make the map from any picture; the others need a ready map.
const CN_TYPES = [
  { id: "canny", label: "Canny", ready: true }, { id: "hed", label: "Soft edge", ready: true },
  { id: "lineart", label: "Lineart", ready: true }, { id: "scribble", label: "Scribble", ready: true },
  { id: "mlsd", label: "MLSD", ready: true }, { id: "depth", label: "Depth", ready: false },
  { id: "pose", label: "Pose", ready: false }, { id: "gray", label: "Gray", ready: true },
  { id: "tile", label: "Tile (more detail)", ready: true }, // the picture itself is the map
];
// What to write differs by mode: a prompt with only the new jacket gave a flat jacket in Inpaint (home, Anima and Krea 2).
const PROMPT_HINT = {
  edit: "Say what to change: make it a sunny day, replace the cat with a dog…",
  inpaint: "Describe the whole picture, with what must appear under the mask…",
  outpaint: "Describe the whole picture, with what must appear beyond its edge…",
  video: "Describe the scene, who moves and how, the camera and the sounds…",
  silent: "Describe the scene, who moves and how, and the camera…", // a video model without sound
};
const promptHint = () => t(PROMPT_HINT[S().mode === "video" && !clipHasSound() ? "silent" : S().mode] || "Describe the image…");
const cnTypes = (ids) => CN_TYPES.filter((x) => ids.includes(x.id));
// ControlNet without a ControlNet file: a model that edits gets the map as its reference picture, with an instruction for
// the type before the prompt (Office, 2026-12-12). Which types a model follows is in the rules.
// "no drawn lines may remain": without it Ideogram 4.6 drew a comic over the map instead of a photo (2026-12-25).
const EDIT_CONTROL_TEXT = {
  canny: "The reference image is only a guide for shapes and composition: follow its outlines exactly, but no drawn lines may remain in the result. Make a finished picture of: ",
  hed: "The reference image is only a guide for shapes and composition: follow its outlines exactly, but no drawn lines may remain in the result. Make a finished picture of: ",
  pose: "The reference image is a pose skeleton: draw the person in exactly that pose. Draw: ",
  scribble: "The reference image is a sketch: keep its layout exactly and make it real. Draw: ",
  depth: "The reference image is a depth map, near is bright: keep the same shapes and depth. Draw: ",
  lineart: "The reference image is only a guide for shapes and composition: follow its outlines exactly, but no drawn lines may remain in the result. Make a finished picture of: ",
  gray: "The reference image is a black and white photo: give it natural colours and keep everything else exactly as it is. It shows: ",
};
const EDIT_CONTROL = (types) => ({
  file: "", label: "Built in: the model follows the map itself (no extra file)", have: true, builtin: true, gb: 0, types: cnTypes(types),
});
const MOCK = {
  // "key" picks the row of each model's speed table. Office PC; home would be "cuda-gt1030", gpu 2 GB.
  hardware: { key: "cpu", cpu: "Intel i3-12100", threads: 8, ramGB: 16, gpu: null, vramGB: 0, backend: "CPU (AVX-VNNI)" },
  // Links go only to the official page of each file (decided 2026-12-10); the user downloads from there.
  // Pages checked on 2026-12-10 (all exist, all Apache-2.0 except TAE: MIT). FLUX.1-schnell is gated:
  // the user has to accept the terms on Hugging Face. The taef1 page is the one the taesd README points to.
  // These are profiles of architectures, not a list of what can be used (user, 2026-12-24: nothing in the code is tied to
  // our models or file names). A file gets one by what is inside it ("arch"), and only the starting steps, CFG, sampler
  // and the time estimate come from it. Every file is picked by the person from the folders.
  // "role": what each model is for (user, 2026-12-12; doc/plan.md): shown next to its name in the model list.
  models: [
    {
      // Only Turbo: Z-Image (base) is not tested and was removed (user, 2026-12-11).
      id: "z-image-turbo", name: "Z-Image Turbo", role: "pictures and photos",
      arch: "1f0b215800", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      // sd.cpp 1282 ends itself when this model gets a reference picture (z_image.hpp:867; Debian, 2026-12-24).
      // Look again with the next sd.cpp version.
      noRefs: true,
      // Official page of the original weights; our int8/mixed/int4 are made from them on the QUANTIZATION tab.
      page: "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
      // Catalog values measured on Z-Image Turbo (checklist items 1, 7-10, home and office, 2026-12-10):
      // every run used scheduler "discrete" ("simple" was never checked).
      // RAM of the sampling phase (model + activations, 512x512, CPU). The text encoder runs first and is freed,
      // so the job's peak is the larger phase (see ramPeak). int8 6.2 measured alone; mixed 4.4 and int4 3.4
      // from runs with ControlNet (7.65 / 6.66 GB minus 3.3) and LoRA (mixed 4.63 minus 0.2). Office, 2026-12-11.
      // bf16 not measured on the office PC (16 GB): file size plus the int8 activations.
      cfg: 1, sampler: "euler", scheduler: "simple",
      // RAM on top of the model: LoRA in "forward" mode (merge would double the model's RAM: 12.0 vs 6.3 GB).
      loraMode: "forward", ramLoraGB: 0.2,
      // Seconds per step at 512x512 by hardware and weights; other sizes scale with area^areaExp.
      // Missing weights fall back to int8. CPU: through sd-server, without the preview (office, T8 and stage 1:
      // int8 11.9, int4 12.9; sd-cli gave 12.6 / 13.6, so mixed is its 13.6 scaled the same way).
      // GT 1030 (home, stage 1 through sd-server, --offload-to-cpu): int8 25.4 without the preview; int4 13.75 with
      // it, so 12.6 (the preview costs 1.2 s there). int4 is twice as fast on it: part of its weights stays in VRAM.
      secPerStep512: {
        // bf16 on the CPU not measured: x8 of int8, as klein (x8.9) and Anima (x7.3).
        "cpu": { int8: 11.9, int4: 12.9, mixed: 12.9, original: 95 },
        "cuda-gt1030": { int8: 25.4, int4: 12.6 },
        // Vulkan int4 (home, 2026-12-20, UI of the unpacked .7z, preview on): 16.4 s/step; sd-cli without the
        // preview 17.1, so the preview costs nothing there that can be measured.
        "vulkan-gt1030": { int8: 21.7, int4: 16.4 },
      },
      // How the step time grows with the pixel count. CPU int8: 768x768 31.2 s/step = x2.47, 1024x1024 66.1 = x5.24
      // (1.12 / 1.20, so 1.17). GT 1030 through sd-server (home, stage 1): 768x512 39.2 (x1.54), 768x768 59.3
      // (x2.33), so 1.05; Vulkan at 768x768 (home, T2) 49.6 (x2.29), so 1.0.
      areaExp: { "cpu": 1.17, "cuda-gt1030": 1.05, "vulkan-gt1030": 1.0 },
      // Step multipliers by hardware: CPU ControlNet int8 x1.55 (office, stage 1 step 5 through sd-server: 20.0 s/step
      // with the preview; T7 through sd-cli gave x1.77, but the pagefile was busy there), LoRA distill x1.22
      // (Booster 0.1: x1.06); GT 1030 ControlNet x1.62 (home, stage 1: 41.1 s/step), LoRA x1.1 (home, item 8).
      slowdown: { "cpu": { controlnet: 1.55, lora: 1.22 }, "cuda-gt1030": { controlnet: 1.62, lora: 1.1 } },
      // img2img strength: on Turbo up to 0.6 the picture stays almost the same, 0.75-0.8 keeps the layout with
      // new content, 0.9 makes a new scene (home, T1). Strength works in whole steps (0.75 = 0.8 at 8 steps).
      inpaintDenoise: 0.8, controlStrength: 0.7, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 4 }, { id: "normal", label: "Normal", steps: 8 }, { id: "quality", label: "Quality", steps: 12 }],
      defaultSpeed: "normal",
      // Width and height must be multiples of "align"; "maxSide" is the side of the largest square (the area),
      // "long" the longest side when the authors limit it too.
      size: { align: 32, maxSide: 2048, long: 2048 },
      // Picture size a weak PC starts with (defaultSide): on the GT 1030 1024x1024 takes 105 s/step with CUDA (934 s per picture)
      // and Vulkan fails with ErrorDeviceLost (home, 2026-12-10); 768x768 works on both (home, T2: CUDA 497 s,
      // Vulkan 433 s). CPU 768 too: 1024 takes ~10 min per picture.
      weakSide: 768,
    },
    {
      // FLUX.2 klein 4B, the distilled one (4 steps). Apache-2.0. Measured on the office CPU, 2026-12-11
      // (doc/notes-office.md): sd-cli, 512x512, 4 steps, seed 42, scheduler flux2, our int8 Qwen3 4B, flux2-vae.
      id: "flux2-klein-4b", name: "FLUX.2 klein 4B", role: "editing",
      arch: "67d1fbd270", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
      // Peak of the whole run (the text encoder phase is about the same): int8 4.04, mixed 3.72, int4 3.42 GB;
      // 768x768 int8 4.29.
      // bf16 peak 7.6 GB (office CPU, with the pagefile busy).
      cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU int8 10.1 s/step (bf16: 89.7 through sd-cli, 103 through sd-server in the UI: 439 s per 512x512 picture,
      // office 2026-12-12), mixed 10.3, int4 11.5.
      // GT 1030 (home, K5, CUDA, --offload-to-cpu): int8 19.1, mixed 18.1, int4 10.0. int8 is no faster there than a CPU: with the
      // offload it crosses PCIe every step, int4 partly stays in VRAM (the same as Z-Image).
      secPerStep512: { "cpu": { int8: 10.1, mixed: 10.3, int4: 11.5, original: 103 }, "cuda-gt1030": { int8: 19.1, mixed: 18.1, int4: 10.0 } },
      // 768x768 int8: 21.5 s/step = x2.13 for x2.25 pixels. GT 1030: int4 19.9 (x2.0), int8 36.2 (x1.89), so 0.85.
      areaExp: { "cpu": 0.93, "cuda-gt1030": 0.85 },
      // GT 1030 int4 at 1024x1024: 58.5 s/step, x5.85 of 512 (home, 2026-12-19: the estimate said 224 s, it took 333 s).
      // Up to 768 the card keeps up, past it the cost jumps, so one exponent cannot fit: measured points instead.
      areaPoints: { "cuda-gt1030": [[1, 1], [2.25, 1.99], [4, 5.85]] },
      // The prompt: klein's template is longer than Z-Image's, 6.3 s on the GT 1030 PC (Z-Image 2.4 s there).
      promptSec: { "cuda-gt1030": 6.3 },
      // No ControlNet for klein; LoRA not measured: the Z-Image factor. Edit: the reference picture's tokens join
      // the sequence, 19.7 s/step instead of 10.4 at 512x512 (CPU int8, 2026-12-12).
      // GT 1030: Edit x1.70 (32.6 s/step int8); LoRA there not measured: the Z-Image factor.
      // ControlNet goes through Edit (EDIT_CONTROL): the same cost as Edit.
      slowdown: { "cpu": { controlnet: 1.89, lora: 1.22, edit: 1.89 }, "cuda-gt1030": { controlnet: 1.70, lora: 1.1, edit: 1.70 } },
      // Edits a picture from an instruction: the input goes to sd-server as a reference image (ref_images).
      edit: true,
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 2 }, { id: "normal", label: "Normal", steps: 4 }, { id: "quality", label: "Quality", steps: 6 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 2048, long: 2048 },
      // GT 1030 int4 768x768: 119 s (home, K5).
      weakSide: 768,
    },
    {
      // FLUX 3 Image Klein (Black Forest Labs, 5.6B; distilled: 16 steps, CFG 1). Edits from up to 10 reference
      // pictures. FLUX Kommunity License (non-commercial; outputs commercial only under US$5M revenue) and a gated
      // repository: we only link to the official page. BFL asks for a 9B prompt upsampler that sd.cpp does not have;
      // without it short prompts give plainer pictures. Office CPU, 2026-12-12 (doc/notes-office.md): sd-cli,
      // 512x512, 16 steps, seed 42, euler, discrete (shift 6.93 built in), our int8 Qwen3-VL 4B, flux2-vae.
      id: "flux3-klein", name: "FLUX 3 klein", role: "editing, newer and slower",
      arch: "2b4d821b96", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/black-forest-labs/flux-3-image-klein",
      // Peak of the whole run: int8 4.87, mixed 3.44, int4 2.78 GB; bf16 9.4 GB and the pagefile.
      cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU int8 9.26 s/step, mixed 10.43, int4 10.86; bf16 84.5 (nine times slower).
      // GT 1030 (home, 2026-12-12, CUDA, offload + VAE tiling): int4 9.39 (170 s, 4.2 GB RAM, 1.05 GB VRAM), mixed 12.28,
      // int8 18.74 (321 s), bf16 16.79 (291 s, 9.5 GB); int4 at 768x768 21.95 (area^1.05). UI: Create int4 with the
      // preview ~195 s, Edit ~355 s.
      secPerStep512: { "cpu": { int8: 9.26, mixed: 10.43, int4: 10.86, original: 84.5 },
        "cuda-gt1030": { int8: 18.74, mixed: 12.28, int4: 9.39, original: 16.79 } },
      areaExp: { "cpu": 1.0, "cuda-gt1030": 1.05 },
      promptSec: { "cuda-gt1030": 6 },
      // Edit: 20.67 s/step with one reference at 512x512 (x2.23); without the prompt upsampler an instruction edits
      // little (the sky turned blue, the street stayed wet): BFL's model wants the whole scene described.
      // LoRA not measured: the Z-Image factor.
      slowdown: { "cpu": { controlnet: 2.23, lora: 1.22, edit: 2.23 }, "cuda-gt1030": { controlnet: 2.09, lora: 1.1, edit: 2.09 } },
      edit: true,
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 8 }, { id: "normal", label: "Normal", steps: 16 }, { id: "quality", label: "Quality", steps: 24 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 2048, long: 2048 },
      weakSide: 512,
    },
    {
      // Ideogram 4.6 and Krea 2 Turbo, our int4 (test pictures of 2026-12-24, work/bench/suite): 512x512, the i3-12100 of the office on
      // the processor, the GT 1030 of home with CUDA. Settings come from the rules.
      id: "ideogram-4.6", name: "Ideogram 4.6", role: "posters and text in pictures", page: "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy",
      cfg: 1, sampler: "euler", scheduler: "logit_normal", loraMode: "forward", ramLoraGB: 0.2,
      secPerStep512: { "cpu": { int4: 19.88 }, "cuda-gt1030": { int4: 17.61 } }, areaExp: { "cpu": 1.17, "cuda-gt1030": 1.1 },
      slowdown: { "cpu": { controlnet: 1.29, lora: 1.22, edit: 1.29 }, "cuda-gt1030": { controlnet: 1.28, lora: 1.1, edit: 1.28 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75, speeds: [], defaultSpeed: "normal", size: { align: 16, maxSide: 2048, long: 2048 }, weakSide: 512,
    },
    {
      id: "krea-2-turbo", name: "Krea 2 Turbo", role: "photos and styles", page: "https://huggingface.co/krea/Krea-2-Turbo",
      cfg: 1, sampler: "euler", scheduler: "simple", loraMode: "forward", ramLoraGB: 0.2,
      secPerStep512: { "cpu": { int4: 27.24 }, "cuda-gt1030": { int4: 24.03 } }, areaExp: { "cpu": 1.17, "cuda-gt1030": 1.1 },
      slowdown: { "cpu": { controlnet: 1, lora: 1.22, edit: 2 }, "cuda-gt1030": { controlnet: 1, lora: 1.1, edit: 2 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75, speeds: [], defaultSpeed: "normal", size: { align: 16, maxSide: 2048, long: 2048 }, weakSide: 512,
    },
    {
      // Mage-Flow Edit Turbo (Microsoft, MIT; 4B multimodal DiT, the Qwen3-VL 4B text encoder of FLUX 3 klein, its own
      // 128-channel VAE). Distilled for 4 steps, CFG 1. It also draws from a prompt alone. Office CPU, 2026-12-12
      // (doc/notes-office.md): sd-cli, 512x512, 4 steps, seed 42, euler, our int8 Qwen3-VL 4B (with the vision part).
      id: "mage-flow-edit-turbo", name: "Mage-Flow Edit Turbo", role: "editing, fast",
      arch: "c94ffbdd03", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://github.com/microsoft/Mage",
      // Peak of a Create run: int8 4.23, mixed 4.45, int4 2.36, bf16 7.94 GB (Edit bf16 8.27 and the pagefile). Edit: 4.97 for any
      // weights, the text encoder reads the picture with its vision part (the te ramGB below covers it).
      cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU Create: int8 3.67 s/step, mixed 3.89, int4 3.89; bf16 28.6 (eight times slower). 768x768 int8 8.99 (x2.45 for x2.25 pixels).
      secPerStep512: { "cpu": { int8: 3.67, mixed: 3.89, int4: 3.89, original: 28.6 },
        // GT 1030 (home, 2026-12-13, our CUDA, sd-cli): int4 3.69, mixed 5.07, int8 7.14 s/step; Create int4 22.7 s.
        "cuda-gt1030": { int8: 7.14, mixed: 5.07, int4: 3.69 } },
      areaExp: { "cpu": 1.1, "cuda-gt1030": 1.07 },
      // The prompt alone vs with the picture (Edit): GT 1030 3.6-4.5 s / 9.3 s.
      promptSec: { "cuda-gt1030": 4 }, promptEditSec: { "cpu": 5, "cuda-gt1030": 9.3 },
      // Edit: the reference picture's tokens join the sequence, 8.66 s/step at 512x512 (x2.36; mixed 9.27, int4 9.57);
      // the prompt with the picture 5.6 s instead of 1.1. Local edits are clean: a red coat, a yellow umbrella, snow,
      // the rest of the picture stays. LoRA not measured: the Z-Image factor.
      // The prompt: 0.4-2.8 s alone, 3.5-5.6 s with the picture (Edit); the default 2.5 s sits between them. UI, CPU int8
      // 512x512, 4 steps: Create 14.3-19.7 s (estimate 17), Edit 39 s (estimate 35 with 1.1 s for the prompt).
      slowdown: { "cpu": { controlnet: 2.36, lora: 1.22, edit: 2.36 }, "cuda-gt1030": { controlnet: 2.16, lora: 1.1, edit: 2.16 } },
      edit: true,
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 2 }, { id: "normal", label: "Normal", steps: 4 }, { id: "quality", label: "Quality", steps: 8 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 2048, long: 2048 },
      weakSide: 768,
    },
    {
      // FLUX.1 Kontext dev (Black Forest Labs, 12B; FLUX.1 [dev] non-commercial licence: we only link to the official
      // page). Edits by instruction, the best at big changes (a sunny day: dry street, trees, shadows, the same man).
      // Not distilled: 20 steps, CFG 1, distilled guidance 2.5. The Alimama (Alibaba) turbo LoRA FLUX.1-Turbo-Alpha
      // keeps the same picture at 4-8 steps: the Fast and Normal speeds switch it on. Office CPU, 2026-12-13
      // (doc/notes-office.md): sd-cli, 512x512, euler + simple, T5-XXL int8 + CLIP-L.
      id: "flux1-kontext", name: "FLUX.1 Kontext dev", role: "editing, best at big changes, slow",
      arch: "1379528454", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev",
      // Peak of an Edit run: int4 6.7 GB (7.8 with the turbo LoRA); int8 12.1 GB and the pagefile on 16 GB.
      cfg: 1, guidance: 2.5, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 1.1,
      // CPU Create: int4 21.2 s/step; int8 21.0 (Edit 40.1 / 1.91). mixed and bf16 not measured (bf16: 24 GB, no 16 GB PC).
      secPerStep512: { "cpu": { int8: 21.0, mixed: 21.2, int4: 21.2, original: 170 },
        // GT 1030 (home, 2026-12-13, sd-cli, Edit 512x512 without the LoRA): int4 35.74, bf16 62.74 s/step (22.7 GB RAM).
        // Create is not measured there: Edit / 1.91, the CPU's factor. int8 / mixed: the CPU row, rough.
        "cuda-gt1030": { int4: 18.7, original: 32.8 } },
      // Edit int4: 40.5 s/step (x1.91); with the turbo LoRA 54-55 s/step (x1.35). The prompt (T5 + CLIP) 3.9-4.7 s.
      // GT 1030: the turbo LoRA (forward) 41.3 against 35.7 s/step, x1.16.
      slowdown: { "cpu": { controlnet: 1.91, lora: 1.35, edit: 1.91 }, "cuda-gt1030": { controlnet: 1.91, lora: 1.16, edit: 1.91 } },
      promptSec: { "cpu": 4.3, "cuda-gt1030": 6.6 },
      edit: true,
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      // Edit int4 512x512: 4 steps + LoRA 248 s, 8 steps + LoRA 462-472 s, 20 steps without 840 s; 4 and 8 with the LoRA
      // look like 20 without it (kx-grid.png).
      // The presets are for the model alone; with a turbo LoRA the person sets 4-8 steps in the counter.
      speeds: [{ id: "fast", label: "Fast", steps: 12 }, { id: "normal", label: "Normal", steps: 20 }, { id: "quality", label: "Quality", steps: 28 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 2048, long: 2048 },
      weakSide: 512,
    },
    {
      // Anima Turbo v1.2 (CircleStone Labs and Comfy Org; 2B anime DiT on Cosmos-Predict2, Qwen3 0.6B text encoder,
      // Qwen-Image VAE). Non-commercial license: we only link to the official page. Distilled: CFG 1, 8-12 steps.
      // Office CPU, 2026-12-12 (doc/notes-office.md): sd-cli, 512x512, 8 steps, seed 42, euler, discrete.
      controlStrength: 1, // LLLite: 1.0 is the trained strength
      id: "anima-turbo", distilled: true, name: "Anima Turbo", role: "anime and illustrations",
      arch: "641b8eaf80", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/circlestone-labs/Anima",
      // Peak of the whole run: int8 2.21, mixed and int4 2.02 GB (bf16: 4.03 GB, 34.2 s/step); 768x768 int8 4.31.
      cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU int8 4.69 s/step, mixed 4.96, int4 5.32 (bf16 34.2, seven times slower).
      // GT 1030 (home, A8, sd-cli, CUDA, --offload-to-cpu): int8 7.12, mixed 5.47, int4 4.16, bf16 5.62 (int8 is the
      // slowest there, as with klein: int4 stays in VRAM).
      secPerStep512: { "cpu": { int8: 4.69, mixed: 4.96, int4: 5.32, original: 34.2 },
        "cuda-gt1030": { int8: 7.12, mixed: 5.47, int4: 4.16, original: 5.62 } },
      // 768x768 int8: 12.41 s/step = x2.65 for x2.25 pixels. GT 1030: int4 10.36 (x2.49), int8 16.18 (x2.27), so 1.07.
      areaExp: { "cpu": 1.2, "cuda-gt1030": 1.07 },
      promptSec: { "cuda-gt1030": 0.7 },
      // No ControlNet: Anima's ControlNet-LLLite (kohya-ss) is not in sd.cpp. LoRA: Aesthetic + turbo LoRA
      // 6.16 s/step against 4.62 without (sd-cli, merge mode); GT 1030 8.64 against 7.12 (forward).
      slowdown: { "cpu": { controlnet: 1, lora: 1.33 }, "cuda-gt1030": { controlnet: 1, lora: 1.21 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 6 }, { id: "normal", label: "Normal", steps: 8 }, { id: "quality", label: "Quality", steps: 12 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 1536, long: 1536 },
      weakSide: 768,
    },
    {
      // Anima Aesthetic v1.1: the fine-tuned full model, 30-50 steps at CFG 4-5 (author). With the official turbo LoRA
      // it works like Turbo at CFG 1 and 8 steps. 512x512, 30 steps, CFG 4: 9.03 s/step, 294 s (office CPU int8).
      controlStrength: 1, // LLLite: 1.0 is the trained strength
      id: "anima-aesthetic", name: "Anima Aesthetic", role: "anime, slower and more detailed",
      arch: "641b8eaf80", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/circlestone-labs/Anima",
      cfg: 4, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // At CFG 1 (the estimate doubles it above 1): 4.62 s/step; 9.03 at CFG 4.
      // bf16: the Turbo number (same network, 34.2 s/step).
      // GT 1030 (home, A8): int8 the Turbo number; bf16 11.2 s/step at CFG 4 (UI), so 5.6 at CFG 1.
      secPerStep512: { "cpu": { int8: 4.62, original: 34.2 }, "cuda-gt1030": { int8: 7.12, original: 5.6 } },
      areaExp: { "cpu": 1.2, "cuda-gt1030": 1.07 },
      promptSec: { "cuda-gt1030": 0.7 },
      slowdown: { "cpu": { controlnet: 1, lora: 1.33 }, "cuda-gt1030": { controlnet: 1, lora: 1.21 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 20 }, { id: "normal", label: "Normal", steps: 30 }, { id: "quality", label: "Quality", steps: 40 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 1536, long: 1536 },
      weakSide: 768,
    },
    {
      // Any other architecture: neutral settings to start from.
      id: "other", name: "", generic: true, page: "", cfg: 1, sampler: "euler", scheduler: "simple", loraMode: "forward", ramLoraGB: 0.2,
      secPerStep512: { "cpu": { int8: 12 } }, slowdown: { "cpu": { controlnet: 1.6, lora: 1.2, edit: 2 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 8 }, { id: "normal", label: "Normal", steps: 20 }, { id: "quality", label: "Quality", steps: 30 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 2048, long: 2048 },
      weakSide: 512,
    },
  ],
  // Every sampler and scheduler sd.cpp takes (src/core/option_types.cpp); every model starts with euler + simple
  // (user, 2026-12-12). Not every pair suits every model: "karras" leaves a dot pattern on Z-Image Turbo (home, T4).
  // "dpm++2m_sde" and "dpm++2m_sde_bt" are left out: sd.cpp adds their noise as for SD 1.5, not as for flow models, which ours are;
  // on Wan 2.2 the colours burn out (home, 2026-12-30).
  // "llada_image" is left out: it is for LLaDA, a text-diffusion model, not for pictures.
  samplers: ["euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm",
    "ddim_trailing", "tcd", "res_multistep", "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp", "euler_ge",
    "lms"],
  schedulers: ["discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep", "kl_optimal",
    "lcm", "bong_tangent", "ltx2", "logit_normal", "flux2", "flux", "beta"],
};

// Size ratios measured on Z-Image Turbo: bf16 12.3 GB -> int8 6.18, mixed 4.17, int4 3.10 GB.
const QUANT_TARGETS = [
  { id: "int8", ratio: 0.50, hint: "Best quality, about half the size of bf16. Identical to Comfy-Org int8 files." },
  { id: "mixed", ratio: 0.34, hint: "Feed-forward layers in int4, the rest in int8: a third of the size of bf16, quality close to int8." },
  { id: "int4", ratio: 0.25, hint: "A quarter of the size of bf16, for PCs with little RAM or VRAM; some loss of detail." },
];
// The way back from Quantization goes to the mode the person came from.
let modeBefore = "create";
function toggleQuant() {
  const s = S(), settings = s.settingsOpen || s.helpOpen;
  s.settingsOpen = s.helpOpen = false;
  if (settings && s.mode === "quant") return; // it was under the settings
  if (s.mode === "quant") s.mode = modeBefore;
  else { modeBefore = s.mode; s.mode = "quant"; }
}
// Settings and Help take the place of the panel, one at a time.
function toggleSettings() { const s = S(); s.helpOpen = false; s.settingsOpen = !s.settingsOpen; showPanel(); }
function toggleHelp() { const s = S(); s.settingsOpen = false; s.helpOpen = !s.helpOpen; showPanel(); }
// On a phone the panel lies under the picture: go to what was opened there, and back to the top when it is closed.
function showPanel() {
  Alpine.nextTick(() => {
    const dock = document.querySelector(".dock"), scroller = document.scrollingElement;
    if (dock.offsetTop < innerHeight / 3 && scroller.scrollTop === 0) return; // beside the picture
    if (S().helpOpen || S().settingsOpen) dock.scrollIntoView(); else scroller.scrollTop = 0;
  });
}
// The program's own list (convert.DefaultExclude), shown in the empty field; a Go test keeps the two the same. Only a list
// typed in by the person is sent: the page used to send this one, which had stayed behind (found 2026-12-25).
const DEFAULT_EXCLUDE = "(?i)(embed|final_layer|lm_head|norm|^proj_out|^model\\.diffusion_model\\.(audio_)?proj_out|adaln_single\\.linear|^img_in|^emb_in|^txt_in|^time_in|^ref_time_in|^vector_in|^guidance_in|^x_embedder|^context_embedder|modulation_out|llm_adapter|^shared(\\.|$)|^lq_proj|^head\\.|^time_projection)";

const MODES = [
  { id: "create", label: "Create", tab: "Image/Video" }, // one tab: the model decides which of the two it is (user, 2026-12-27)
  { id: "video", label: "Video", tab: "Image/Video" },
  { id: "img2img", label: "IMG2IMG" },
  { id: "edit", label: "Edit" },
  { id: "inpaint", label: "Inpaint" },
  { id: "outpaint", label: "Outpaint" },
  { id: "controlnet", label: "ControlNet" },
  { id: "upscale", label: "Upscale" }, // for any picture, whatever the model
];
// The same in sight, at the bottom of the tab: few people hover over a tab (user, 2026-12-28).
const otherKindText = () => S().mode !== "create" ? "" : t(makesVideo() ? "If a picture model is picked above, this tab shows the picture settings." : "If a video model is picked above, this tab shows the video settings.");
const MODE_TIP = "The model decides: one for pictures makes an image, one for videos makes a video";
const MODE_TAB = { create: null, video: "Basics", img2img: "Image", edit: "Image", inpaint: "Mask", outpaint: "Extend", controlnet: "Control", upscale: "Image", quant: null };
const QUANT_TABS = ["Convert", "Compare"];
const UP_TABS = ["Image", "Video"]; // each with its own input, model and size (user, 2026-12-25)
const SHARED_TABS = ["Basics", "Styles"];
// Inpaint and outpaint must blend with the picture that is already there, so a style would pull them apart.
const STYLE_MODES = ["create", "img2img", "controlnet"];
const stylesOn = () => STYLE_MODES.includes(S().mode);

// Saved in localStorage and shared with the separate dock window.
const PERSIST = [
  "theme", "bigger", "dock", "lang", "helpLang", "backend", "weights", "vaeTilingBy", "livePreview", "hwKey", "pcTest", "updateLater",
  "mode", "sub", "prompt", "model", "speed", "ratio", "portrait", "side", "custom", "count", "seed", "seedMode", "negative",
  "styles", "loras", "fastFile", "steps", "cfg", "sampler", "scheduler", "img2img", "inpaint", "outpaint", "quant", "te", "clip", "vae", "tae", "taeDecode", "cnModel", "extraPick", "halfPick", "pairs", "pairsOf", "halfSteps", "kinds", "loaderOpen", "setFor", "upFile", "upScale", "vidFile", "vidScale", "vidSpeed", "vidFPS", "soundAs", "upSpeed", "clipSec", "clipVAE", "clipSound", "clipHires", "shapes",
];
// Shared with the dock window: everything except where the dock is (that belongs to each window);
// images are shared but not saved.
const SYNC = PERSIST.filter((k) => k !== "dock")
  .concat(["input", "inputW", "inputH", "refs", "mask", "controls", "selControl", "upInput", "vidInput", "upFrom", "upTo", "vidMute", "clipFirst", "clipLast"]); // a video without its sound is a choice for that video only
const STORE_KEY = "sdengine.ui.v1";

// ====================================================================== i18n
// Translations live in lang/<code>.json, one file per language, so anyone can fix their language and send a
// pull request (see lang/README.md). Keys are the English texts; a missing key shows the English text.
// lang/index.json lists the languages offered in Settings.

function t(key) {
  const lang = window.Alpine ? Alpine.store("ui").lang : "en";
  const d = window.Alpine ? Alpine.store("i18n").dicts[lang] : null;
  return (d && d[key]) || key;
}

// The browser's language when we have it, else English (checked again once lang/index.json is read).
function browserLang() {
  const base = (navigator.language || "en").toLowerCase().split("-")[0];
  return /^[a-z]{2,3}$/.test(base) ? base : "en";
}

async function loadLang(code) {
  const st = Alpine.store("i18n");
  if (code === "en" || st.dicts[code]) return;
  try {
    const r = await fetch(`lang/${code}.json`);
    if (!r.ok) throw new Error(r.status);
    st.dicts[code] = await r.json();
  } catch (e) {
    console.warn(`language ${code}:`, e);
    if (Alpine.store("ui").lang === code) Alpine.store("ui").lang = "en";
  }
}

// The help: one file per language, help/<code>.html, a chapter for every <h2 id>. It has its own language, so that one can
// read it in Ukrainian beside an English interface (user, 2026-12-27); until one is picked it follows the interface.
const helpLang = () => S().helpLang || S().lang;
async function loadHelp(code) {
  const st = Alpine.store("i18n");
  if (st.help[code]) return;
  try {
    const r = await fetch(`help/${code}.html`);
    if (!r.ok) throw new Error(r.status);
    const page = new DOMParser().parseFromString(await r.text(), "text/html"), list = [];
    for (const el of page.body.children) {
      if (el.tagName === "H2") list.push({ id: el.id, title: el.textContent, html: "" });
      else list[list.length - 1].html += el.outerHTML;
    }
    st.help[code] = list;
  } catch (e) {
    console.warn(`help ${code}:`, e);
    if (code !== "en") S().helpLang = "en";
  }
}
// [[Start]] in the text is the name of a button. It is shown in the language of the interface, whatever the language of
// the help: these are the words the person sees on the screen.
function helpText(html) {
  const safe = (s) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
  return html.replace(/\[\[(.+?)\]\]/g, (_, key) => `<b class="ui-name">${safe(t(key))}</b>`);
}

async function loadLangList() {
  const st = Alpine.store("i18n");
  try {
    st.list = await (await fetch("lang/index.json")).json();
  } catch (e) {
    console.warn("lang/index.json:", e);
  }
  const s = Alpine.store("ui");
  if (!st.list.some((l) => l.code === s.lang)) s.lang = "en";
  if (!st.list.some((l) => l.code === s.helpLang)) s.helpLang = "";
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

// ====================================================================== store
function defaults() {
  const m = MOCK.models.find((x) => x.generic);
  return {
    theme: "dark", bigger: 0, dock: "right", lang: browserLang(), helpLang: "", hw: null, hwKey: "", offerLater: false, update: {}, updateLater: "", updateLooking: false, pcTest: {}, note: null, infoOpen: false, live: null, driver: "", outputDir: "", version: "", sdcpp: null, sdcppBuild: null, quantFiles: null,
    threads: 0, text_encoder_on: "auto", vae_on: "auto", attention: "auto", attentions: [], weights: "",
    // Without tiling, GPUs with 2 GB or less run out of memory in the VAE (home: OOM at 768x512, Vulkan device lost).
    vaeTiling: !!MOCK.hardware.gpu && MOCK.hardware.vramGB <= 2, vaeTilingBy: {}, vaeTilingFixed: false, livePreview: true,
    extraDirs: [],
    mode: "create",
    sub: { create: "Basics", img2img: "Image", edit: "Image", inpaint: "Mask", outpaint: "Extend", controlnet: "Control", upscale: "Image", quant: "Convert", video: "Basics" },
    prompt: "a cozy reading nook by a rainy window, warm lamp light, film photo",
    model: m.id, speed: m.defaultSpeed, ratio: "1:1", portrait: false, side: defaultSide(m), custom: null, count: 1, seed: 0, seedMode: "random", negative: "",
    styleQuery: "", styles: [], styleCat: "all", styleList: [], loras: [], fastFile: "", rescanning: false, te: {}, clip: {}, vae: {}, tae: {}, taeDecode: {}, cnModel: {}, kinds: {}, mapError: "", mapGuess: false, netTick: 0, rulesOn: false, setFor: "", loaderOpen: true,
    steps: 20, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler,
    img2img: { strength: m.img2imgStrength ?? 0.75 },
    inpaint: { brush: 40, denoise: 0.8, erase: false },
    outpaint: { left: false, right: true, top: false, bottom: false, px: 256 },
    quant: {
      source: "", target: "int8", output: "", group: 256, keepFloat: "", compareAfter: true,
      a: "", b: "", report: null,
      outside: [], // files picked from other folders: { path, kind }
      dir: "", // the folder the file browser showed last
    },
    job: { log: [] },
    upFile: "", upVae: "", upSpeed: {}, upScale: 2, comparePos: 50, compared: false,
    halfPick: {}, pairsOf: {}, pairs: [{ id: 1, files: ["", ""], w: [1, 0.5], on: true }], halfSteps: [3, 5], // a model in two files, see HALVES
    clipSec: 0, clipVAE: {}, clipSound: true, clipHires: 2, // Video: how long, in seconds; 0: as the model starts
    shapes: {}, // the size, the shape and the count of pictures while a video model is picked, and the other way round
    browse: null, // the open file browser: the listing of one folder (GET /api/quant/browse)
    // not saved
    clipFirst: "", clipLast: "", // Video: the first and the last picture, both may stay empty
    upInput: null, // Upscale, Image: { image, w, h, params of a picture made here }
    vidInput: null, vidFile: "", vidScale: 1, // Upscale, Video: { image, w, h, video: { id, name, fps, duration, audio } }
    vidSpeed: 1, vidFPS: 0, vidMute: false, soundAs: "mp3", // frames per second: 0 keeps those of the source
    upFrom: 0, upTo: 2, // the part of the video, in seconds
    upBusy: false, ffmpegCard: null, // a video is being read; FFmpeg is missing: { offer, download }
    partOn: false, partPaused: false, partAt: 0, // the chosen part is played in its field
    videoOn: false, playing: false, // the stage shows a video
    input: "", inputW: 0, inputH: 0, refs: [], mask: "", controls: [], selControl: 0, // refs: Edit and IMG2IMG, pictures 2 to 4
    engine: { status: "off", error: "", control: false, files: {} }, // from /api/status; "ready" generates for real
    learnTick: 0, // bumped when a speed was learned (learnStep)
    scanTick: 0, // bumped when the model folders were scanned: the catalog's "have" flags changed
    running: false, progress: 0, progressText: "", stopNow: false, mapBusy: false, hasResult: false, picTotal: 0, picDays: {}, pics: null, settingsOpen: false, helpOpen: false, helpAt: "start", getParts: [], picker: { kind: "", i: 0, dirs: {} }, maskEditor: false, showMask: true,
    dockOnly: new URLSearchParams(location.search).has("dock"),
  };
}

function loadSaved() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY)) || {};
    const out = {};
    for (const k of PERSIST) if (k in saved && !(k === "clip" && typeof saved[k] !== "object")) out[k] = saved[k]; // "clip" was spoiled for an hour on 2026-12-25
    return out;
  } catch (e) {
    return {};
  }
}

const pick = (obj, keys) => Object.fromEntries(keys.map((k) => [k, obj[k]]));
const deep = (v) => JSON.parse(JSON.stringify(v));

let channel = null;
let lastSync = "";
let synced = true; // the dock window waits for the main window's state before sending its own
let dockWin = null;

document.addEventListener("alpine:init", () => {
  // Alpine's own x-show shows an element with setTimeout but hides it at once: shown and hidden in quick succession, it
  // stayed on the screen (two tabs over each other, "Missing:" with nothing missing; 2026-12-24). Here both are at once.
  Alpine.directive("show", (el, { expression }, { effect, evaluateLater }) => {
    const value = evaluateLater(expression);
    effect(() => value((on) => { el.style.display = on ? "" : "none"; }));
  });
  Alpine.store("i18n", { dicts: {}, help: {}, list: [{ code: "en", name: "English" }] });
  const d = defaults();
  const saved = loadSaved();
  Alpine.store("ui", Object.assign({}, d, saved, { // a copy: d keeps the defaults for the checks below
    sub: Object.assign(d.sub, saved.sub || {}),
    quant: Object.assign(d.quant, saved.quant || {}, { report: null }),
  }));
  const s = Alpine.store("ui");
  if (s.dock === "window") s.dock = "right"; // a pop-up cannot reopen without a click
  if (!["dark", "light"].includes(s.theme)) s.theme = d.theme; // the gray one is gone (user, 2026-12-24)
  if (s.seed === 42 && s.seedMode === "random") s.seed = 0; // the old start value, which nobody chose (user, 2026-12-25)
  s.loras.splice(s.loras.some((l) => l.auto) ? 4 : 3); // the speed LoRA does not count
  s.controls.splice(MAX_CONTROLS);
  if (!MOCK.schedulers.includes(s.scheduler)) s.scheduler = d.scheduler; // a saved name sd.cpp no longer has
  if (!MOCK.samplers.includes(s.sampler)) s.sampler = d.sampler;
  loadStyles();
  watchEngine();
  resumeQuantJob();
  if (!s.dockOnly) watchUpdate();

  Alpine.effect(() => { document.documentElement.dataset.theme = s.theme; });
  // One LoRA row is always open, so it is seen that there is such a thing; it is off until a file is picked (user, 2026-12-25).
  // Added after this flush: the list on the page is drawn once per flush and would miss it.
  Alpine.effect(() => { if (!s.loras.length) setTimeout(() => { if (!s.loras.length) addLora(); }); });
  Alpine.effect(() => { document.documentElement.style.setProperty("--bigger", `${s.bigger}px`); }); // text size: +0, +1, +2 px
  Alpine.effect(() => { document.documentElement.lang = s.lang; loadLang(s.lang); });
  Alpine.effect(() => { if (s.helpOpen) loadHelp(helpLang()); });
  // The file list is read when the tab opens (headers only: quick), so files added meanwhile show up.
  Alpine.effect(() => { if (s.mode === "quant") loadQuantFiles(); });
  Alpine.effect(() => { if (onVideo() || s.mode === "video") setTimeout(checkFFmpeg); });
  loadLangList();

  // Keep the main window and the separate dock window in step. Only that pair talks: two ordinary tabs
  // must not, or each would overwrite the other's fields back and forth.
  channel = "BroadcastChannel" in window ? new BroadcastChannel("sdengine-ui") : null;
  const paired = () => s.dockOnly || s.dock === "window";
  if (channel) {
    synced = !s.dockOnly;
    Alpine.effect(() => {
      const json = JSON.stringify(pick(s, SYNC));
      if (!paired() || !synced || json === lastSync) return;
      lastSync = json;
      channel.postMessage({ type: "state", state: JSON.parse(json) });
    });
    channel.onmessage = (e) => {
      const msg = e.data;
      if (msg.type === "state" && paired()) {
        Object.assign(s, msg.state);
        // Record what we hold now (not what came in), so local clean-ups do not echo back.
        lastSync = JSON.stringify(pick(s, SYNC));
        synced = true;
      } else if (msg.type === "hello" && !s.dockOnly) {
        lastSync = "";
        channel.postMessage({ type: "state", state: deep(pick(s, SYNC)) });
      } else if (msg.type === "dock-closed" && !s.dockOnly && s.dock === "window") {
        s.dock = "right";
      } else if (msg.type === "dock-back" && s.dockOnly) {
        window.close();
      }
    };
    if (s.dockOnly) {
      channel.postMessage({ type: "hello" });
      window.addEventListener("pagehide", () => channel.postMessage({ type: "dock-closed" }));
    }
  }

  // Nothing here runs before the rules and the folders are read: until then every model looks unknown, and a reload would
  // throw away the mode and the settings of the person. "setFor" is the model whose settings are in the row now.
  // A new model brings its settings; a mode of the same model may change some of them (rules: overrides).
  let over = null;
  let noFast = false; // "Fast" was on before a mode that has none
  Alpine.effect(() => {
    if (!s.rulesOn || s.mode === "quant" || s.mode === "upscale") return;
    const m = model(), now = ((m.rule || {}).overrides || {})[s.mode] || {};
    if (s.setFor !== m.id) {
      const was = MOCK.models.find((x) => x.id === s.setFor), other = makesVideo(was) !== makesVideo(m);
      s.setFor = m.id;
      noFast = false;
      over = now;
      keepPairs(was); // before setSpeed(), which puts the new model's strengths into the pairs
      setSpeed(startSpeed(m));
      takePairs(m);
      if (other) setTimeout(() => swapShape(m)); // after this flush: the size buttons are drawn once per flush
      else {
        if (!sides().includes(s.side)) s.side = sides().filter((x) => x <= s.side).pop() || sides()[0];
        s.custom = null;
      }
      s.livePreview = previewByDefault();
      return;
    }
    if (over === null || JSON.stringify(over) === JSON.stringify(now)) return void (over = over || now);
    // A mode without "Fast" (ControlNet of Z-Image Turbo) goes at the normal speed; the next mode gets "Fast" back.
    let sp = m.speeds.find((x) => x.id === s.speed);
    const quick = m.speeds.find((x) => x.id === "fast");
    if (!sp) noFast = true;
    else if (noFast && quick) noFast = false, sp = sp.id === "normal" ? quick : sp;
    sp = sp || startSpeed(m);
    const all = settingsOf(m, sp), was = over;
    over = now;
    setTimeout(() => { // after this flush: Alpine does not draw a row twice in one, the marks of the speed stayed old
      s.speed = sp.id;
      for (const k of Object.keys(all)) if (k in was || k in now) s[k] = all[k];
    });
  });
  // The tab of a mode this model does not have is gone: go on in what the model is made for.
  Alpine.effect(() => {
    const lost = () => s.rulesOn && MODES.some((m) => m.id === s.mode) && !modesShown().some((m) => m.id === s.mode);
    if (lost()) setTimeout(() => { if (lost()) s.mode = mainMode(); });
    // A control type of the last model that this one does not follow.
    const c = s.mode === "controlnet" && s.rulesOn && curControl(), types = c ? cnAllTypes() : [];
    if (types.length && !types.some((x) => x.id === c.type)) setTimeout(() => setControlType(types[0].id));
  });

  // A model picked on the Quantization tab gets the format this PC runs best (int4 on the GT 1030, home, beta test
  // 2026-12-19); a text encoder or VAE gets int8. The person can still change it.
  let quantFor = ""; // only a newly picked source resets the format, not a reload of the file list
  Alpine.effect(() => {
    const f = quantSource();
    if (!f || quantKey(f) === quantFor) return;
    quantFor = quantKey(f);
    const m = f.kind === "diffusion_models";
    const w = m ? bestClass(f.out || {}, HW(), false) : "";
    // Written after this flush: a write from inside an effect left the summary line on the old format while the
    // button showed the new one (home, qwen_3_4b: int8 lit, "_int4" file, 2026-12-19).
    setTimeout(() => { s.quant.target = ["int8", "mixed", "int4"].includes(w) ? w : "int8"; });
  });

  // A control image keeps a type the picked ControlNet file has (Anima: one file per type).
  Alpine.effect(() => {
    const types = cnPart().types || [], best = cnStrength();
    // Each file has its own usual strength; one the person moved stays.
    if (s.rulesOn) for (const c of s.controls) if (c.usual === undefined || (c.strength === c.usual && c.usual !== best)) Object.assign(c, { strength: best, usual: best });
    for (const c of s.controls)
      if (types.length && !types.some((ty) => ty.id === c.type)) Object.assign(c, { type: types[0].id, ready: null });
  });

  // The upscaler doubles the size: it has larger sizes of its own, and both sides must halve.
  Alpine.effect(() => {
    if (!s.rulesOn || s.mode !== "video" || !s.scanTick) return;
    const a = alignNow(), off = () => s.custom && (s.custom.w % a || s.custom.h % a), lost = () => !s.custom && !activeSide();
    if (off() || lost()) setTimeout(() => {
      if (lost()) s.side = defaultSide();
      else if (off()) s.custom = { w: snap(s.custom.w), h: snap(s.custom.h) };
    });
  });

  // Save after the effects above: Alpine runs an effect once per flush, so a save that ran before the model
  // switch wrote its steps and scheduler would miss them (found with klein: a reload brought back 8 steps).
  Alpine.effect(() => {
    const json = JSON.stringify(pick(s, PERSIST));
    if (!s.dockOnly) localStorage.setItem(STORE_KEY, json);
  });

  // Redraw the dock preview whenever what it shows changes.
  Alpine.effect(() => {
    void [s.mode, s.sub[s.mode], s.input, s.mask, s.selControl, JSON.stringify(s.outpaint), JSON.stringify(s.controls)];
    requestAnimationFrame(renderPreview);
  });
});

// ====================================================================== helpers used by the markup
const S = () => Alpine.store("ui");
// Reading scanTick makes every view of the catalog refresh after a folder scan (MOCK itself is not reactive).
const model = () => (void S().scanTick, MOCK.models.find((m) => m.id === S().model) || MOCK.models.find((m) => m.generic));
// Picture size = shape (aspect ratio) x size class (pixel count of a square with that side),
// rounded to the model's alignment. Custom width/height override both.
const RATIOS = ["1:1", "5:4", "4:3", "3:2", "16:9", "21:9"];
const SIDES = [512, 768, 1024, 1536, 2048, 3072, 4096];
// What a PC can do is decided by its properties (memory, threads), never by a card's or a processor's name (user,
// 2026-12-22): our two test PCs are examples, not the limits. A card whose memory is unknown counts as small.
const smallCard = (hw = HW()) => !!hw.gpu && !(hw.vramGB > 4.5);
const weakPC = (hw = HW()) => hw.gen === "old" || (hw.gpu ? smallCard(hw) : hw.threads < 16);
// The picture size a model starts with: 1024, or the model's smaller one on a weak PC.
const defaultSide = (m = model(), hw = HW()) => makesVideo(m) ? (hiresOn(m) ? (weakPC(hw) ? 768 : 960) : weakPC(hw) ? Math.max(384, (m.size.list || [0])[0]) : m.rule.side.start || 512) : m.size.floor || measuredSide(m, hw) || Math.min(weakPC(hw) ? m.weakSide || 768 : 1024, m.size.maxSide);
const makesVideo = (m = model()) => !!(m && ruleModes(m.rule).video);
// A video has as many pictures as frames, so its usual size is far smaller. Each kind keeps its own size, shape and count.
function swapShape(m) {
  const s = S(), video = makesVideo(m), now = { side: s.side, ratio: s.ratio, portrait: s.portrait, custom: s.custom, count: s.count };
  const own = s.shapes[video ? "video" : "picture"] || { side: defaultSide(m), ratio: video ? "16:9" : "1:1", portrait: false, custom: null, count: 1 };
  s.shapes = { [video ? "picture" : "video"]: now };
  Object.assign(s, own);
}
const sides = () => { // the rule "floor": a model that was only taught from this size up
  const { maxSide: max, list } = model().size, floor = hiresOn() ? clipRule().hires.min : model().size.floor || 0, all = (list || SIDES).filter((x) => x <= max && x > floor);
  return [floor, ...all, max].filter((x, i, list) => x && list.indexOf(x) === i);
};
// How much a size must shrink to stay within the model: its area, and its longest side when that is limited too.
const shrink = (w, h, { maxSide, long } = model().size) => Math.min(1, (long || Infinity) / Math.max(w, h), Math.sqrt((maxSide * maxSide) / (w * h)));
const sideLabel = (x) => (x >= 1536 ? `${+(x / 1024).toFixed(1)}K` : `${x}`);
// Some modes want other sides (Ideogram 4.6 edits in steps of 32).
const alignNow = (m = model()) => ({ 2: 2, 1.5: 3 }[hiresScale(m)] || 1) * ((((m.rule || {}).overrides || {})[S().mode] || {}).align || m.size.align);
const snap = (v) => { const a = alignNow(); return Math.max(a, Math.round(v / a) * a); };
function presetSize(r = S().ratio, side = S().side, portrait = S().portrait) {
  const [a, b] = r.split(":").map(Number), area = side * side;
  let w = Math.sqrt((area * a) / b), h = area / w;
  const k = shrink(w, h), long = model().size.long || Infinity;
  [w, h] = [w * k, h * k];
  if (portrait) [w, h] = [h, w];
  if (alignNow() >= 96) { // so coarse that rounding each side alone would change the shape: 1280x720 to 1248x768
    const a = alignNow(), near = (v) => [Math.floor(v / a) * a, Math.ceil(v / a) * a].filter((x) => x >= a && x <= long), off = (x, y) => Math.abs(Math.log((x * h) / (y * w)));
    const [[x, y]] = near(w).flatMap((x) => near(h).map((y) => [x, y])).sort((p, q) => off(...p) - off(...q));
    return { w: x, h: y };
  }
  return { w: Math.min(snap(w), long), h: Math.min(snap(h), long) };
}
// Wide shapes reach the model's largest side early: at 16:9 and a limit of 2048, 2K is the same picture as 1.5K. A size
// that changes nothing is not offered (user, 2026-12-25); the choice itself is kept for the other shapes.
const sameSize = (a, b) => { const p = presetSize(undefined, a), q = presetSize(undefined, b); return p.w === q.w && p.h === q.h; };
const shapeSides = () => sides().filter((x, i, all) => !i || !sameSize(x, all[i - 1]));
// A video's size is known by its real sides ("960" for 1280x704 told nothing; user, 2026-12-28).
const shapeLabel = (x) => { const p = presetSize(undefined, x); return makesVideo() ? `${p.w}×${p.h}` : sideLabel(x); };
const activeSide = () => sides().find((x) => sameSize(x, S().side));
const pickedSize = () => S().custom || presetSize();
function setCustom(key, v) {
  const cur = pickedSize(), m = model().size;
  const other = key === "w" ? "h" : "w", area = m.maxSide * m.maxSide, a = alignNow();
  if (makesVideo()) return void (S().custom = { [key]: Math.min(CLIP_SIDE_MAX, snap(Number(v) || cur[key])), [other]: cur[other] }); // clipSizeRisk() warns
  const side = Math.min(m.long || 2 * m.maxSide, snap(Number(v) || cur[key]));
  // The side just typed stays, the other one gives way when the picture would be larger than the model draws.
  S().custom = { [key]: side, [other]: Math.max(a, Math.min(cur[other], Math.floor(area / side / a) * a)) };
}
function shapeIcon(r) {
  const [a, b] = r.split(":").map(Number), [w, h] = S().portrait ? [b, a] : [a, b], k = 14 / Math.max(w, h);
  return `width:${Math.round(w * k)}px;height:${Math.round(h * k)}px`;
}
// Falls back to the first tab when a saved tab no longer exists.
const curSub = () => (subtabs().includes(S().sub[S().mode]) ? S().sub[S().mode] : subtabs()[0]);
const subtabs = () => (S().mode === "quant" ? QUANT_TABS : S().mode === "video" ? [MODE_TAB.video] : S().mode === "upscale" ? UP_TABS
  : (MODE_TAB[S().mode] ? [MODE_TAB[S().mode]] : []).concat(SHARED_TABS.filter((x) => x !== "Styles" || stylesOn())));
const usesRatio = () => S().mode === "create" || S().mode === "video" || S().mode === "controlnet";
// IMG2IMG and Edit: the shape is the input's, the size class is chosen as in Create (user, 2026-12-24: a phone photo
// always became 1024, four times the work of 512). A picture smaller than that keeps its size. Inputs are kept at most
// INPUT_SIDE long (toDataURL), so larger classes are not offered.
const INPUT_SIDE = 1024;
const scalesInput = () => S().mode === "img2img" || S().mode === "edit";
const inputSides = () => sides().filter((x) => x <= INPUT_SIDE);
const enlarges = () => (((model().rule || {}).side || {}).enlarge || []).includes(S().mode);
function inputSizeAt(side) {
  const { inputW: w, inputH: h } = S(), r = Math.sqrt(w * h);
  // A smaller picture is enlarged to the size the model needs; to the chosen one where a small picture gets only small changes
  // (Kontext at 512 leaves the night when a day is asked, at 1024 it does not; user, 2026-12-29).
  const k = Math.max(enlarges() ? side / r : Math.min(1, side / r), (model().size.floor || 0) / r);
  return engineSize(w * k, h * k);
}
const sizeAt = (side) => (usesRatio() ? presetSize(undefined, side) : inputSizeAt(side));
const hasResult = () => S().hasResult;
const loraInfo = (file) => inFolder("loras").find((x) => x.file === file) || { file, have: false };

// The PC: what FrugalSDCPP detected (CPU, RAM) and the device sd-server reported; example numbers until the program answers.
function HW() {
  const st = window.Alpine && Alpine.store("ui"); // undefined while the store is being made
  return (st && st.hw) || MOCK.hardware;
}

// "key" picks the measured rows of the catalog: "cpu", "cuda-gt1030", "vulkan-gt1030"; another GPU gets its own
// key, which has no rows yet, so its estimates fall back to the CPU numbers.
function hwFromStatus(st) {
  const h = st.hardware || {}, b = st.sdcpp || {};
  // What sd-server reports once it runs; before that, the card the downloaded build is for.
  let d = st.device || {};
  if (!d.backend && b.build) {
    const backend = { cuda12: "CUDA", vulkan: "Vulkan" }[b.build] || "CPU";
    d = backend === "CPU" || !b.gpu ? { backend: "CPU" } : { backend, name: b.gpu.name, vram_mb: b.gpu.vram_mb, compute: b.gpu.compute };
  }
  const gpu = d.backend && d.backend !== "CPU" ? d.name : null;
  const short = gpu ? gpu.replace(/^(NVIDIA GeForce|NVIDIA|AMD Radeon|AMD|Intel\(R\)|Intel)\s*/i, "").replace(/\s+/g, "").toLowerCase() : "";
  return {
    key: gpu ? `${d.backend.toLowerCase()}-${short}` : "cpu",
    cpu: h.cpu || MOCK.hardware.cpu, threads: h.threads || MOCK.hardware.threads,
    ramGB: h.ram_gb ? Math.round(h.ram_gb) : MOCK.hardware.ramGB,
    gpu, vramGB: Math.round((d.vram_mb || (gpu && b.gpu && b.gpu.vram_mb) || 0) / 102.4) / 10, backend: gpu ? d.backend : "CPU",
    gen: generation(d), cpuKind: d.cpu_kind || "", os: h.os || "",
    idle: gpu || !(h.gpus || []).length ? "" : h.gpus[0].name, // a card that is there, but the processor does the work
  };
}

// The generation of the device, from what the chip says it can do (user, 2026-12-22: a 3050 and a 5050 have the same
// 8 GB and are quite different). "old": no matrix cores (GTX 10 and older, Radeon before RX 7000): int4 is
// clearly faster than int8 there; "mid": matrix cores, no bf16 (RTX 20); "new": bf16 in hardware (RTX 30 and
// later). A processor: "old" without AVX2, "mid" with it, "new" with VNNI. "": not known (yet).
const CPU_OLD = ["x64", "sse42", "sandybridge", "ivybridge", "piledriver"], CPU_MID = ["haswell", "skylakex", "cannonlake"];
function generation(d) {
  if (d.backend === "CUDA") return !d.compute ? "" : d.compute < 7 ? "old" : d.compute < 8 ? "mid" : "new";
  if (d.backend === "Vulkan") return !d.matrix ? "" : d.matrix === "none" ? "old" : d.bf16 ? "new" : "mid";
  return !d.cpu_kind ? "" : CPU_OLD.includes(d.cpu_kind) ? "old" : CPU_MID.includes(d.cpu_kind) ? "mid" : "new";
}

// Called with each engine status: the first time a PC (or device) is seen, the settings that depend on it are
// set to its defaults (weights, picture size); later the user's own choice stays.
function applyHardware(st) {
  const s = S(), hw = hwFromStatus(st);
  // This PC's processor and memory are known even when the engine is off (a broken config.json): show them, not
  // the mockup's (home, 2026-12-20). The defaults below wait until the device is known.
  if (st.hardware && st.hardware.cpu) s.hw = hw;
  if (!(st.device && st.device.backend) && !(st.sdcpp && st.sdcpp.build)) return;
  s.hw = hw;
  // config.json and the card's memory decide until the person ticks it, for each device on its own.
  const own = (s.vaeTilingBy || {})[hw.key];
  s.vaeTilingFixed = !!st.vae_tiling_fixed; // a small card on Vulkan: the server tiles whatever is asked
  s.vaeTiling = s.vaeTilingFixed || (own === undefined ? !!st.vae_tiling && !st.vae_on_cpu : own);
  // The generation is known for sure only once the engine runs: then the defaults are set again, except what the
  // person has changed meanwhile.
  // hwKey is kept in the browser ("cuda-gt1030|old"; without "|" from an older version), hwDefaults is not.
  const key = `${hw.key}|${hw.gen}`, m = model(), was = s.hwDefaults, [seen, seenGen] = s.hwKey.split("|");
  if (s.hwKey === key || (seen === hw.key && !hw.gen)) return;
  const same = seen === hw.key, refine = same && seenGen === "" && !!was && was.model === m.id;
  s.hwKey = key;
  if (same && !refine) return;
  const now = { model: m.id, side: defaultSide(m) };
  s.hwDefaults = now;
  if (refine) {
    if (s.side === was.side) s.side = now.side;
    return;
  }
  s.livePreview = previewByDefault();
  // Another device, for example CUDA in the place of Vulkan: the size the person picked stays (Debian, 2026-12-26: 512
  // became 768). After a reload it is not known who set the size, so it only gets smaller.
  if (!seen) s.side = now.side;
  else if (!was || was.model !== m.id) s.side = Math.min(s.side, now.side);
  else if (s.side === was.side) s.side = now.side;
}

// "Report a problem": a new GitHub issue with what helps to find the cause; nothing is sent until the person
// presses Submit there, and they see (and can edit) every line first. No file paths: they may hold a user name.
const ISSUES = "https://github.com/Rogala/FrugalSDCPP/issues/new";
function reportURL() {
  const s = S(), e = s.engine || {}, m = model();
  const { w, h } = outputSize();
  const learned = learnedStep(m);
  const body = [
    "**What happened**", "", "", "**What I expected**", "", "", "---",
    `FrugalSDCPP: ${s.version || "?"}`,
    `PC: ${hwText(true)}`,
    `Free: ${s.live ? `${s.live.free_ram_gb.toFixed(1)} GB RAM, ${s.live.free_disk_gb.toFixed(0)} GB disk${s.live.battery ? ", on battery" : ""}` : "?"}${s.driver ? ` · NVIDIA driver ${s.driver}` : ""}`,
    `PC check: ${pcResult() && pcResult().speed ? JSON.stringify(pcResult().speed) : "not done"}`,
    `Engine: ${e.status || "?"}${e.error ? ` (${e.error.split(/[A-Z]:\\/)[0].trim()})` : ""}`,
    `Build: ${buildText(true) || "?"}${s.sdcppBuild && s.sdcppBuild.patches ? ` (patches ${s.sdcppBuild.patches})` : ""}`,
    `Attention: ${s.attention}`,
    `Model: ${m.name} · ${fileName(ditPart())} · ${fileName(tePart())} · ${fileName(vaePart())}`,
    `Mode: ${s.mode}, ${w}x${h}, ${s.steps} steps, ${s.sampler} / ${s.scheduler}`,
    `Measured here: ${learned != null ? `${learned} s/step at 512x512` : "no picture yet"}`,
    "", "Please attach the end of `logs/sd-server.log` if the engine failed.",
  ].join("\n");
  return `${ISSUES}?labels=beta&title=${encodeURIComponent("[beta] ")}&body=${encodeURIComponent(body)}`;
}

// english: for the GitHub report, which is read in English whatever the interface language (home, 2026-12-19).
function hwText(english = false) {
  const h = HW(), tr = english ? (x) => x : t;
  const gpu = h.gpu ? `${h.gpu}${h.vramGB ? ` ${h.vramGB} GB` : ""}` : h.idle ? tr("{gpu}: not used").replace("{gpu}", h.idle) : tr("no GPU");
  return `${h.cpu} · ${tr("threads: {n}").replace("{n}", h.threads)} · ${h.ramGB} GB RAM · ${gpu} · ${h.backend}`;
}

function layoutClass() {
  return { "dock-left": S().dock === "left" };
}
function dockShown() {
  return S().dockOnly || S().dock === "left" || S().dock === "right" || S().settingsOpen || S().helpOpen;
}
// The dock takes a fixed third of the window (never narrower than its controls need).
function dockStyle() {
  return S().dockOnly ? "" : "width:calc(100vw / 3);min-width:400px";
}

// ---------------------------------------------------------------- model bundle
// What was found in the model folders (scanModels): { file, have, gb, arch, format }, "file" with its sub-folders. The
// diffusion models are kept by profile, in m.dit.
const FOLDER = { upscale_models: [], latent_upscale_models: [], text_encoders: [], vae: [], controlnet: [], loras: [], tokenizers: [], uncond: [] };
// The first reading of a big library on a hard disk takes a minute; the next start knows the files (logs/model-files.json).
const scanning = () => S().engine.server && !S().scanTick;
const inFolder = (kind) => (void S().scanTick, FOLDER[kind]);
for (const m of MOCK.models) m.dit = {};
// The catalog above holds what was measured (times); everything else about a model comes from its rule. A model with a rule
// and no times of its own gets the neutral ones and a rough estimate until its first picture.
function applyRules() {
  if (MOCK.ruled || !RULES.models.length) return;
  MOCK.ruled = true;
  const plain = MOCK.models.find((m) => m.generic), times = MOCK.models;
  MOCK.models = RULES.models.map((r) => {
    const own = times.find((m) => m.id === r.id), side = r.side || {}, min = (r.steps || {}).min, best = (r.steps || {}).best || 20;
    const normal = { id: "normal", label: "Normal", steps: best }, fast = min && min < best ? { id: "fast", label: "Fast", steps: min } : null;
    return Object.defineProperty(Object.assign({}, plain, own, {
      id: r.id, name: r.name, role: own ? own.role : r.for || "", generic: false, untimed: !own, rule: r, page: r.page || "",
      cfg: r.cfg ?? 1, guidance: r.guidance || 0, sampler: r.sampler || "euler", scheduler: r.scheduler || "simple", defaultSpeed: "normal",
      size: { align: Math.max(8, r.align || 16), maxSide: side.max || 1024, long: side.long || 0, floor: side.floor || 0, list: side.list }, dit: {},
    }), "speeds", { enumerable: true, get() { // "Fast" is a speed LoRA when the folder has one for this model
      const l = fastLora(this), here = (((r.overrides || {})[S().mode]) || {}).steps || {};
      // A mode may need all the steps: the ControlNets of Z-Image Turbo are made for 8, with 4 the picture is grainy.
      const quick = l ? { id: "fast", label: "Fast", steps: l.steps, lora: l } : here.min >= best ? null : fast;
      return quick ? [quick, normal] : [normal];
    } });
  }).concat(plain);
}
// Speed LoRAs (rules: fast_lora) make a picture in 4-10 steps. The file is known by its weights, whatever its name (user,
// 2026-12-25). Of several, the one the person picked in the list, else the one with the fewest steps.
const speedLora = (f, m) => (f && f.print && ((m.rule || {}).fast_lora || []).find((l) => l.prints.includes(f.print))) || null;
// Distilled guidance: a speed LoRA may need another value than its model (FLUX.2 dev: 4, with the Turbo LoRA 2.5, as its author says).
const guidanceNow = () => ((speedNow() || {}).lora || {}).guidance || model().guidance || 0;
function fastLora(m) {
  const all = inFolder("loras").map((f) => { const l = speedLora(f, m); return l && Object.assign({ file: f.file }, l); }).filter(Boolean);
  return all.find((l) => l.file === S().fastFile) || all.sort((a, b) => a.steps - b.steps)[0] || null;
}
const LORA_NOTE = "often needs a trigger word from its author's page";
// The row of the speed LoRA follows the speed: "Fast" puts it in, another speed takes it out. Written after this flush, like
// every change of this list (see addLora).
function syncFast() {
  setTimeout(() => {
    const s = S(), sp = speedNow(), want = sp && sp.lora ? sp.lora.file : "", rows = s.loras, have = rows.find((l) => l.auto);
    if (have && want) have.on = true; // "Fast" without its LoRA gives only noise
    if ((have ? have.name : "") === want && !(want && rows.some((l) => !l.auto && l.name === want))) return;
    const rest = rows.filter((l) => !l.auto && (!want || (l.name && l.name !== want)));
    s.loras = want ? [{ id: Date.now() + uid++, name: want, weight: 1, on: true, auto: true }, ...rest] : rest;
  });
}
const speedNow = (m = model()) => m.speeds.find((x) => x.id === S().speed);
// A speed LoRA picked by hand is the "Fast" speed with that file.
function pickLora(it, i) {
  const s = S(), l = speedLora(it, model());
  if (!l) return void Object.assign(s.loras[i], { name: it.file, on: true, auto: false });
  s.fastFile = it.file;
  if (!s.loras[i].auto) Object.assign(s.loras[i], { name: "", on: false });
  setSpeed(model().speeds.find((x) => x.id === "fast"));
}
// Without its LoRA the few steps give only noise: the model goes back to its own speed.
function dropLora(i) {
  if (S().loras[i].auto) return setSpeed(normalSpeed());
  S().loras.splice(i, 1);
}
const normalSpeed = (m = model()) => m.speeds.find((x) => x.id === m.defaultSpeed) || m.speeds[0];
const weightsOf = (m = model()) => (void S().scanTick, m.dit[S().weights] ? S().weights : "");
// The format class a file counts as in the estimates: int8 / mixed / int4 / original (any float one).
const wclass = (w = weightsOf(), m = model()) => (m.dit[w] || {}).cls || "int8";
const weightName = (w = weightsOf(), m = model()) => { const d = m.dit[w]; return !d ? "" : d.cls === "original" ? d.format || "bf16" : d.cls; };
// Our engine keeps fp8 as it is: flux-2-klein-9b-fp8, a file of 9.43 GB, takes 9.43 GB (2026-12-25). Measured peaks are
// the file's size plus 0.1-0.3 GB.
const ramOf = (d) => (d.gb || 0) + 0.2;
// The files that are the same model in another format, by the name without the format: only between those the program
// may switch by itself (the test of this PC, "Faster").
const stemOf = (f) => baseName(f).replace(/\.safetensors$/i, "").replace(/[-_.](fsdcpp|sdengine|convrot|scaled|mixed|int8|int4|b?f16|fp?16|fp32|fp8|fp4|nvfp4)(?=[-_.]|$)/gi, "").toLowerCase();
const siblings = (m = model(), cur = weightsOf(m)) => Object.keys(m.dit).filter((w) => stemOf(w) === stemOf(cur));
// The best format for this PC, from its memory; gb: the size of the file in each format there is. A graphics card: the
// best quality that fits its memory whole, with 1.5 GB left for the work buffers and the desktop (sd.cpp moves the
// encoder and the VAE out while it samples); when none fits, int4, which keeps the largest part on the card (GT 1030:
// int4 is twice as fast as int8). The original only on a card with bf16 in hardware. The processor: int8 is the fastest
// and closest to the original there, so the first whose peak stays within 60 % of the RAM; never the original (7-10
// times slower).
function bestClass(gb, hw = HW(), withOriginal = true) {
  const has = (w) => gb[w] > 0 && (w !== "original" || (withOriginal && hw.gen === "new" && hw.vramGB > 0 && gb[w] + 1.5 <= hw.vramGB));
  const all = ["original", "int8", "mixed", "int4"].filter(has), rest = restGB() + controlGB();
  if (!all.length) return "int8";
  // RAM: the sum of the files and 2 GB (user, 2026-12-25; 40 pictures on 4 PCs: the real peak was at most 1.8 GB over the sum).
  let fit = all.filter((w) => gb[w] + rest + 2 <= hw.ramGB);
  if (!fit.length) return all[all.length - 1];
  // Of those that fit, the one that was faster in the PC test; within 15 % the better quality.
  const step = testedStep(hw), known = fit.filter((w) => step[w]);
  if (known.length > 1) return known.find((w) => step[w] <= Math.min(...known.map((x) => step[x])) * 1.15);
  if (!hw.gpu) return fit[0];
  if (hw.gen === "old" && fit.includes("int4")) return "int4"; // GT 1030: its int8 kernel is the limit, not the memory
  return fit.find((w) => hw.vramGB > 0 && gb[w] + 1.5 <= hw.vramGB) || fit[fit.length - 1];
}
// The ControlNet file stays in memory with the rest: int8 + int8 + ControlNet took 12.6 GB and stopped a PC with 16 GB (2026-12-25).
const controlGB = () => (S().mode === "controlnet" ? cnPart().gb || 0 : 0);
const restGB = () => extraParts().reduce((sum, x) => sum + x.part.gb, 0) + (tePart().gb || 0) + (clipPart() ? clipPart().gb || 0 : 0) + (vaePart().gb || 0);
// Seconds a step of each format in the PC test; an older test kept only its ratio to the catalog.
function testedStep(hw = HW()) {
  if ((pcResult(hw) || {}).raw) return pcResult(hw).raw;
  const sp = pcSpeed(hw), row = STEP_SCALE[rateKey(hw)] || STEP_SCALE.cpu, out = {};
  for (const w of Object.keys(sp)) if (row[w]) out[w] = sp[w] * row[w];
  return out;
}
const STEP_SCALE = MOCK.models[0].secPerStep512; // Z-Image Turbo, measured in every format
// The picked model's file in its best format for this PC, among those in the folder; the picked one if it has no other.
function bestFile(m = model(), hw = HW()) {
  const by = {}, gb = {};
  for (const w of siblings(m)) if (partOK(m.dit[w]) && !by[m.dit[w].cls]) { by[m.dit[w].cls] = w; gb[m.dit[w].cls] = m.dit[w].gb; }
  return by[bestClass(gb, hw)] || weightsOf(m);
}
// The live preview is on by default. CUDA on Linux does not borrow RAM: with a preview decoded by a file a 512x512 picture
// peaks at 1951 of the GT 1030's 1984 MB, without it at 1510, and one more window on the desktop ended the engine (home,
// 2026-12-23).
const previewByDefault = () => !(HW().backend === "CUDA" && HW().os === "linux" && HW().vramGB <= 2.5);
// Every list shows the file name exactly as it is in the folder (user, 2026-12-19).
const fileName = (p) => (p ? p.file : "");
const baseName = (f) => String(f || "").split("/").pop(); // a file in a sub-folder is "sub/name"
const NO_PART = { file: "", have: false, gb: 0 };
const ditPart = (m = model()) => m.dit[weightsOf(m)] || NO_PART;
// Files stable-diffusion.cpp cannot load: models in several parts and NVFP4 layers (Comfy-Org's qwen_3_4b_fp8_mixed). The Quantization tab
// turns them into int8 (beta test, 2026-12-19). Filled by scanModels from the files' formats.
const UNREADABLE = new Set();
const needsConvert = (p) => !!p && !!p.have && UNREADABLE.has(fileName(p));
// The mark after a file in a picker: missing ✗, to be converted first ⚠.
const fileMark = (p) => (!p || !p.have || p.broken ? " ✗" : needsConvert(p) ? " ⚠" : "");
const partOK = (p) => !!p && !!p.have && !p.broken && !needsConvert(p);
// A picked file nobody can read: a download that stopped half-way, most often. The engine would only say that it ended.
const BROKEN = "This file is damaged or was not downloaded to the end, download it again";
const brokenPart = () => [...bundle().map((b) => b.part), ...extraParts().map((x) => x.part), S().mode === "controlnet" ? cnPart() : null].find((p) => p && p.have && p.broken);
// The text encoder and the VAE of a known model are put in by its rule: the file in the folder that fits, whatever its name
// (user, 2026-12-25). The person's own choice, kept for each model, wins unless it is known to belong to another model.
const partsKey = () => (halves() ? plainHalf(stemOf(ditPart().file)) : stemOf(ditPart().file));
const rule = () => model().rule || null;

// ---- HALVES: a model in two files that work one after the other (Wan 2.2 14B: high noise begins the video, low noise finishes
// it). Its LoRAs come in pairs too, each half has its own strength and its own steps (user, 2026-12-30). The names tell the
// halves apart, nothing inside the files does: "high" or HN, "low" or LN.
const halves = (m = model()) => (m.rule || {}).halves || null;
const HALF = [/high[ _-]?noise|(?<![a-z])(?:high|hn)(?![a-z])/gi, /low[ _-]?noise|(?<![a-z])(?:low|ln)(?![a-z])/gi];
const HALF_NAME = ["Beginning", "Finish"], HALF_NOTE = ["high noise", "low noise"];
const halfOf = (f) => HALF.findIndex((r) => baseName(f).search(r) >= 0);
const plainHalf = (f) => HALF.reduce((s, r) => s.replace(r, "#"), String(f || "")).toLowerCase();
// The other half: the same name in the same folder with the other word.
const otherHalf = (list, f) => list.find((x) => halfOf(x.file) === 1 - halfOf(f) && halfOf(f) >= 0 && plainHalf(x.file) === plainHalf(f));
const halfFiles = () => Object.values(model().dit).filter(partOK);
function halfPart(i) {
  const d = ditPart(), own = ((S().halfPick || {})[partsKey()] || {})[i], find = halfFiles().find((f) => f.file === own);
  if (!d.have || find) return find || NO_PART;
  return halfOf(d.file) === i ? d : (halfOf(d.file) < 0 ? i === 0 && d : otherHalf(halfFiles(), d.file)) || NO_PART;
}
// The first list brings both halves; the second one changes only the finish.
const setFinish = (it) => { const k = partsKey(), all = S().halfPick || {}; S().halfPick = Object.assign({}, all, { [k]: { 1: it.file } }); };
const setHalfSteps = (i, v) => {
  const s = S(), n = Math.min(MAX_STEPS, Math.max(1, Math.round(Number(v)) || halves().steps[i]));
  s.halfSteps = s.halfSteps.map((x, k) => (k === i ? n : x));
  s.steps = s.halfSteps[0] + s.halfSteps[1];
};
const newPair = (w = [1, 1]) => ({ id: Date.now() + uid++, files: ["", ""], w: [...w], on: true });
// The pairs belong to the model: those of Wan 2.2 14B from text spoil the one from a picture (home, 2027-01-01).
const copyOf = (x) => JSON.parse(JSON.stringify(x));
const keepPairs = (m) => { if (m && halves(m)) S().pairsOf = Object.assign({}, S().pairsOf, { [m.id]: copyOf(S().pairs) }); };
const takePairs = (m) => { if (halves(m)) S().pairs = copyOf((S().pairsOf || {})[m.id] || [newPair(halves(m).lora)]); };
const addPair = () => { if (S().pairs.length < 3) S().pairs.push(newPair()); };
function dropPair(i) {
  S().pairs.splice(i, 1);
  if (!S().pairs.length) S().pairs.push(newPair(halves() ? halves().lora : [1, 1]));
}
// A LoRA for one half brings the one for the other half, unless the person has put another one there.
function pickPair(it, at) {
  const p = S().pairs[at >> 1], i = at & 1, list = inFolder("loras"), was = p.files[i], other = p.files[1 - i], mate = otherHalf(list, it.file);
  const auto = !other || (was && (otherHalf(list, was) || {}).file === other);
  p.files = p.files.map((f, k) => (k === i ? it.file : auto ? (mate ? mate.file : "") : f));
  p.on = true;
}
const livePairs = () => S().pairs.filter((p) => p.on && p.files.some(Boolean));
const pairLoras = () => livePairs().flatMap((p) => p.files.map((f, i) => f && { path: f, multiplier: Number(p.w[i]), is_high_noise: i === 0 }).filter(Boolean));
const HALF_MISSING = "This model is two files, one begins the video and the other finishes it: the second one is not chosen.";
// A renamed file whose layers fit several models and whose name says nothing: the person tells which it is, once.
const unsureKinds = () => ruleUnsure("models", ditPart());
function setKind(id) {
  S().kinds = Object.assign({}, S().kinds, { [ditPart().file]: id });
  scanModels();
}
// What the rule wants in a row of the Model block: ids of encoders or VAEs, [] = the model has no such part, null = unknown.
function wanted(field) {
  const r = rule();
  if (!r) return null;
  if (field === "vae") return r.vae || null;
  if (!r.encoders) return null;
  const clip = (ids) => ids.some((id) => (ruleById("encoders", id) || {}).slot === "clip_l");
  return (field === "clip" ? r.encoders.find(clip) : r.encoders.find((x) => !clip(x) && !x.some((id) => (ruleById("encoders", id) || {}).slot === "llm_vision"))) || [];
}
const RULE_KIND = { te: "encoders", clip: "encoders", vae: "vaes" };
const partIds = (field, f) => candidates(RULE_KIND[field], f).map((x) => x.id);
// true: fits, false: belongs to something else, null: a file nobody described.
function partFits(field, f) {
  const want = wanted(field), ids = partIds(field, f);
  return !want || !ids.length ? null : ids.some((id) => want.includes(id));
}
// Of the fitting files the smallest loss that leaves room for the model: int8, mixed, int4, then the big originals.
function autoPart(field, folder) {
  if (!(wanted(field) || []).length) return NO_PART;
  const files = inFolder(folder).filter((f) => partOK(f) && partFits(field, f)), order = ["int8", "mixed", "int4"];
  const rank = (f) => { const i = order.indexOf(f.format); return i < 0 ? order.length : i; };
  // A VAE is small: the first of the rule's list, and not one squeezed to fp8.
  const want = wanted(field), listed = (f) => (field === "vae" ? want.indexOf(partIds(field, f).find((id) => want.includes(id))) * 2 + (/fp8/.test(f.format) ? 1 : 0) : 0);
  const named = (f) => (candidates(RULE_KIND[field], f).some((x) => nameFits(x, f.file)) ? 0 : 1);
  files.sort((a, b) => named(a) - named(b) || listed(a) - listed(b) || rank(a) - rank(b) || a.gb - b.gb || a.file.localeCompare(b.file));
  if (field === "vae" && files.length) return files[0];
  const room = files.filter((f) => ditPart().gb + ramOf(f) + controlGB() + 2 <= HW().ramGB);
  return room[0] || files.sort((a, b) => named(a) - named(b) || a.gb - b.gb)[0] || NO_PART;
}
function picked(field, folder, running) {
  const e = S().engine.files || {}, own = (S()[field] || {})[partsKey()], find = (x) => x && inFolder(folder).find((f) => f.file === x);
  const fits = (f) => f && !(RULE_KIND[field] && partFits(field, f) === false);
  if (fits(find(own))) return find(own);
  const auto = RULE_KIND[field] ? autoPart(field, folder) : NO_PART;
  if (auto.have) return auto;
  const cur = own === undefined && e.diffusion_model === ditPart().file ? find(e[running]) : null;
  return fits(cur) ? cur : NO_PART;
}
const tePart = () => { const p = picked("te", "text_encoders", "llm"); return p.have ? p : picked("te", "text_encoders", "t5xxl"); };
const vaePart = () => picked("vae", "vae", "vae");
// A model without a text encoder or a VAE of its own (it draws pixels) shows no row for it.
const usesPart = (field) => { const w = wanted(field); return !w || w.length > 0; };
// T5-XXL goes to sd-server as --t5xxl, with CLIP-L next to it for the models that have one; any other encoder as --llm.
const T5_ARCH = "0fa380a266"; // the hash of its layers (convert.Summary.Arch)
const usesT5 = () => { const p = tePart(); return p.have && (candidates("encoders", p).some((x) => x.slot === "t5xxl") || p.arch === T5_ARCH || /t5/i.test(baseName(p.file))); };
const clipPart = () => ((rule() && rule().encoders ? wanted("clip").length : usesT5()) ? picked("clip", "text_encoders", "clip_l") : null);
// The live preview: "" = built in (sd.cpp's rough colours), "vae" = the picture's VAE, else a tiny autoencoder file.
const taeOf = () => { const x = (S().tae || {})[partsKey()] || ""; return x === "vae" || inFolder("vae").some((f) => f.file === x) ? x : ""; };
const setTae = (x) => { S().tae = Object.assign({}, S().tae, { [partsKey()]: x }); };
const taeFile = () => !!taeOf() && taeOf() !== "vae";
const taeDecode = () => taeFile() && !!(S().taeDecode || {})[partsKey()];
const setTaeDecode = (on) => { S().taeDecode = Object.assign({}, S().taeDecode, { [partsKey()]: on }); };
// What the picked model can do (rules.js). A model nobody described gets the modes the engine does the same way for all.
const can = () => {
  const c = ruleModes(rule());
  if (rule() && rule().edit_lora_name && !editLora()) c.edit = 0;
  // LLaDA edits only with the connectors that have the picture encoder inside.
  if (c.edit && extraParts().some((x) => x.rule.edit_signs && x.part.have && !x.rule.edit_signs.includes(x.part.sign))) c.edit = 0;
  return c;
};
// Some models edit only with a LoRA made for it: with that file in the folder the Edit tab is there and it is put in by itself.
const editLora = () => { const n = (rule() || {}).edit_lora_name; return n ? inFolder("loras").find((f) => new RegExp(n, "i").test(f.file)) || null : null; };
// ControlNet: files made for this model, else what the model does by itself. Only the types that really work are shown.
// The files for a model and for its Turbo have the same layers: a renamed one counts for the picked model.
function cnRule(f) {
  const all = candidates("controlnets", f), mine = all.filter((r) => rule() && r.models.includes(rule().id)), named = ruleFor("controlnets", f);
  if (named && named.file_name && nameFits(named, f.file)) return named;
  return mine.find((r) => !r.file_name) || mine.find((r) => r.types.length > 1) || mine[0] || named;
}
const cnFits = (f) => { const r = cnRule(f); return r ? !!rule() && r.models.includes(rule().id) && cnEngineOK(r) : null; };
// The lite files need our engine patch z-image-control-lite: an engine without it draws a blur, so they are not offered there.
const NO_LITE = ["", "6024016a3261"];
const cnEngineOK = (r) => !r.lite || !S().sdcppBuild || !NO_LITE.includes(S().sdcppBuild.patches || "");
// The lighter format first (an original of 6.7 GB does not go with a model in 16 GB), then the file that can do more,
// then by size: a lite one leaves a weak PC room for a better format of the model, the full one holds the map stronger.
const cnFiles = () => {
  const rank = (f) => { const i = ["int8", "mixed", "int4"].indexOf(f.format); return i < 0 && f.gb > 2.5 ? 3 : 0; };
  const weak = HW().ramGB <= 16 || smallCard() ? 1 : -1;
  const one = (f) => (cnRule(f).types.length > 1 ? 0 : 1), more = (a, b) => cnRule(b).types.length - cnRule(a).types.length, size = (a, b) => weak * (a.gb - b.gb);
  // Small files (Anima's, a few MB) differ only in what they can do; on a weak PC the size of a large one comes first.
  const heavy = (a, b) => weak > 0 && Math.abs(a.gb - b.gb) > 0.5;
  return inFolder("controlnet").filter((f) => cnFits(f)).sort((a, b) => rank(a) - rank(b) || one(a) - one(b) || (heavy(a, b) ? size(a, b) : more(a, b) || size(a, b)));
};
function cnPart() {
  const c = can(), own = (S().cnModel || {})[partsKey()], files = c.cnFile ? cnFiles() : [], self = c.cnBuiltIn.length ? c.cnBuiltIn : c.cnEdit;
  if (own === "" && self.length) return cnSelf(c);
  const f = files.find((x) => x.file === own) || files[0];
  if (f) return Object.assign({ types: cnTypes(cnRule(f).types), rule: cnRule(f) }, f);
  if (self.length) return cnSelf(c);
  return Object.assign({ types: cnTypes(cnKnown().flatMap((r) => r.types)) }, NO_PART);
}
const cnSelf = (c) => Object.assign(EDIT_CONTROL(c.cnBuiltIn.length ? c.cnBuiltIn : c.cnEdit), { control: c.cnBuiltIn.length > 0, long: c.cnLong });
// The ControlNets there are for this model, in the folder or not: "Where to get" names them.
const cnKnown = () => (rule() ? RULES.controlnets.filter((r) => r.engine !== false && r.models.includes(rule().id)) : []);
// One control type may live in its own file (Anima: a file a type): a click on the type takes the file that has it.
const cnAllTypes = () => {
  const c = can(), ids = (c.cnFile ? cnFiles().flatMap((f) => cnRule(f).types) : []).concat(c.cnBuiltIn, c.cnEdit);
  return ids.length ? cnTypes(ids) : cnPart().types || [];
};
// A mode the model cannot do has no tab.
const MODE_ON = { create: (c) => c.create, video: (c) => !!c.video, img2img: (c) => c.img2img > 0, edit: (c) => c.edit > 0, inpaint: (c) => c.inpaint, outpaint: (c) => c.outpaint,
  controlnet: (c) => c.cnBuiltIn.length > 0 || c.cnEdit.length > 0 || (c.cnFile && cnKnown().length > 0), upscale: () => true };
// The first mode the rules say yes to: an editing model opens in Edit, FLUX.1 Canny in ControlNet.
function mainMode() {
  const m = (rule() || {}).modes || {}, shown = modesShown();
  const yes = (id) => (id === "controlnet" ? can().cnBuiltIn.length > 0 : id === "video" ? !!m.video : m[id] === true || m[id] > 0);
  return (shown.find((x) => yes(x.id)) || shown[0] || MODES[0]).id;
}
const modesShown = () => { const c = can(); return MODES.filter((m) => MODE_ON[m.id](c)); };
const schedulers = () => MOCK.schedulers;
// The files only a few models need: found by what is in them and put in by themselves; the person can pick another one that
// fits in the same list as for the other parts (user, 2026-12-27).
const EXTRA_ROLE = { tokenizer: "Tokenizer", connectors: "Connectors", uncond: "Unconditional model", audio_vae: "Audio VAE" };
const EXTRA_FOLDER = { tokenizer: "tokenizers", connectors: "connectors", uncond: "uncond", audio_vae: "audio_vae" };
const extraParts = () => ((rule() || {}).needs || []).map((id) => ruleById("extras", id)).filter(Boolean).map((x) => {
  const all = (inFolder(EXTRA_FOLDER[x.slot]) || []).filter((f) => extraFits(x, f) && partOK(f));
  // Connectors with the picture encoder inside can edit too; a second model in the format of the first.
  const best = (f) => ((x.edit_signs || []).includes(f.sign) ? 0 : 1) + (x.slot === "uncond" && f.format !== ditPart().format ? 1 : 0);
  const own = ownExtra(x.slot);
  return { rule: x, role: EXTRA_ROLE[x.slot], part: all.find((f) => f.file === own) || all.sort((a, b) => best(a) - best(b) || a.gb - b.gb)[0] || NO_PART };
});
// The person's own choice of such a file, kept for each model.
const ownExtra = (slot) => ((S().extraPick || {})[slot] || {})[partsKey()];
function setExtra(slot, file) {
  const all = S().extraPick || {};
  S().extraPick = Object.assign({}, all, { [slot]: Object.assign({}, all[slot], { [partsKey()]: file }) });
}
const extraPart = (slot) => (extraParts().find((x) => x.rule.slot === slot) || {}).part || NO_PART;
const extraFile = (slot) => { const x = extraParts().find((p) => p.rule.slot === slot); return x ? x.part.file : ""; };
function bundle() {
  const b = halves() ? [{ role: "Model", part: halfPart(0) }, { role: "Model, finish", part: halfPart(1) }] : [{ role: "Model", part: ditPart() }];
  if (usesPart("te")) b.push({ role: "Text encoder", part: tePart() });
  // Of a model nobody described we do not know whether it has a CLIP-L next to its T5: it may stay empty.
  if (clipPart() && (clipPart().have || rule())) b.push({ role: "CLIP-L", part: clipPart() });
  if (usesPart("vae")) b.push({ role: "VAE", part: vaePart() });
  for (const x of extraParts()) b.push({ role: x.role, part: x.part });
  return b;
}
// What is missing, by its real name: "Text encoder Qwen3 4B".
const partNames = (role) => (halves() && role.startsWith("Model") ? [rule()] : { "Text encoder": wanted("te"), "CLIP-L": wanted("clip"), "VAE": wanted("vae") }[role] || [])
  .map((id) => ruleById(role === "VAE" ? "vaes" : "encoders", id)).filter(Boolean).concat(extraParts().filter((x) => x.role === role).map((x) => x.rule));
const getSources = (role) => (role === "Upscaler" ? UPSCALERS.filter((x) => !onVideo() || x.id === "relayvsr") : role === "ControlNet" ? cnKnown() : role === "Tiny VAE" ? [clipTiny()].filter(Boolean) : role === "Video upscaler" ? hiresScales().filter((x) => !hiresPart(x).have).map((x) => ruleById("extras", hiresRule().upscalers[x])) : partNames(role)).filter((x) => x.page);
const missing = () => bundle().filter((b) => !b.part.have).map((b) => b.role);
// The Model block lists only its own files; a missing ControlNet is shown once, in the CONTROLNET tab.
// The name of the model for the picture's data: the file's own.
const modelName = () => baseName(ditPart().file).replace(/\.safetensors$/i, "");
// "Where to get": we never download by ourselves; we show the official page and where to put the file.
const PICK_FIRST = "Choose the model, its text encoder and its VAE first.";
const emptyFolders = () => bundle().filter((b) => !b.part.have && (partNames(b.role).length || !pickItems(ROLE_DIR[b.role]).length));
function downloadMissing() {
  const none = emptyFolders();
  if (!none.length) return say("bad", t(PICK_FIRST));
  S().getParts = none.map((b) => ({ role: b.role }));
}
// Offered to a person who has no model yet: those with our own profile, a fast one for pictures with text and those for videos.
const firstModels = () => (void S().scanTick, MOCK.models).filter((x) => !x.generic && x.id !== "mage-flow-edit-turbo" && // works, but the user does not recommend it (2026-12-24)
  (!x.untimed || ["qwen-image-21-turbo", "ltx-2.5-distilled", "ltx-2.3-distilled", "wan22-ti2v-5b", "wan22-t2v-14b", "wan22-i2v-14b", "flux2-klein-9b", "flux2-dev", "qwen-image-edit-2511", "boogu-image-turbo", "boogu-image-edit-turbo"].includes(x.id)));
// Which of them suit this PC, and in which format; from its memory and speed, never from a card's name. The rule "needs_gb":
// int8, int4: GB of all the files in that format (the model alone: "dit8", 0: it was tried from RAM); weak: a 512 picture took 3 minutes or less on our
// two weak PCs; vram: the smallest card it was tried on.
function adviceFor(m, hw = HW()) {
  const n = (m.rule || {}).needs_gb;
  if (!n || (weakPC(hw) && !n.weak) || (n.vram && !(hw.vramGB >= n.vram))) return "";
  const fits = (gb) => gb > 0 && gb + 2 <= hw.ramGB; // as bestClass()
  if (fits(n.int8) && (!hw.gpu || (hw.gen !== "old" && n.dit8 + 1.5 <= hw.vramGB))) return "int8";
  return fits(n.int4) ? "int4" : "";
}
// A model with "fallback_of" is weaker than that one: it is advised only where the better one does not fit.
const spare = (m) => { const best = m.rule && m.rule.fallback_of && MOCK.models.find((x) => x.id === m.rule.fallback_of); return !!best && !!adviceFor(best); };
const advised = () => firstModels().filter((m) => adviceFor(m) && !spare(m));
const alsoTested = () => firstModels().filter((m) => !adviceFor(m) && !(m.rule && m.rule.fallback_of));
const bundleOK = () => missing().length === 0;
function loaderSummary() {
  const on = halves() ? livePairs().length : liveLoras().length;
  return `${[ditPart(), tePart(), vaePart()].map((p) => baseName(p.file) || "—").join(" · ")}` + (on ? ` · LoRA ×${on}` : "");
}
const gbText = (p) => (p && p.gb ? `${p.gb.toFixed(2)} GB` : "");
// Sub-folders of the models folder, the same names ComfyUI uses.
const ROLE_DIR = { "Model": "diffusion_models", "Model, finish": "diffusion_models", "Text encoder": "text_encoders", "CLIP-L": "text_encoders", "VAE": "vae", "ControlNet": "controlnet",
  "Tokenizer": "text_encoders", "Connectors": "text_encoders", "Unconditional model": "diffusion_models", "Audio VAE": "vae", "Tiny VAE": "vae", "Video upscaler": "latent_upscale_models", "Upscaler": ["upscale_models", "diffusion_models", "vae"] };
async function recheckFiles() {
  if (!S().engine.server) {
    say("bad", t(GONE));
    return;
  }
  await scanModels();
  S().getParts = [];
  if (S().mode !== "upscale" && emptyFolders().length) downloadMissing();
}

// Reads the model folders: names and sizes (GET /api/models), format and architecture (/api/quant/files).
// The button of the top bar: gray while the folders are read. The Quantization tab has its own list.
async function rescan() {
  const s = S();
  s.rescanning = true;
  try {
    await Promise.all([scanModels(), s.mode === "quant" && loadQuantFiles()]);
    if (s.engine.server) say("ok", t("Model folders are read: {n} files").replace("{n}", filesFound));
  } finally { s.rescanning = false; }
}
let filesFound = 0;
async function scanModels() {
  let found, described = [];
  await rulesReady;
  applyRules();
  checkNets();
  try {
    found = await api("GET", "/api/models");
    filesFound = Object.values(found).reduce((n, list) => n + (Array.isArray(list) ? list.length : 0), 0);
    described = await api("GET", "/api/quant/files");
  } catch (e) {
    if (!found) return;
  }
  const info = new Map((described || []).map((f) => [`${f.kind}/${f.name}`, f]));
  const read = (kind) => (found[kind] || []).map((f) => {
    const d = info.get(`${kind}/${f.name}`) || {};
    return { file: f.name, have: true, gb: f.size_gb || 0, arch: d.arch, sign: d.sign || "", shapes: d.shapes, mark: d.mark, upscale: d.upscale || "", format: d.format || "", print: d.print || f.print || "",
      broken: d.format === "unreadable" && /\.safetensors$/i.test(f.name) };
  });
  for (const kind of Object.keys(FOLDER)) FOLDER[kind] = read(kind);
  FOLDER.upscale_models.push(...read("diffusion_models").filter((f) => f.upscale && f.upscale !== "relayvsr_raw"));
  FOLDER.uncond = read("diffusion_models").filter((f) => isExtra("uncond", f));
  FOLDER.connectors = FOLDER.text_encoders.filter((f) => isExtra("connectors", f));
  FOLDER.text_encoders = FOLDER.text_encoders.filter((f) => !isExtra("connectors", f));
  FOLDER.audio_vae = FOLDER.vae.filter((f) => isExtra("audio_vae", f));
  FOLDER.vae = FOLDER.vae.filter((f) => !isExtra("audio_vae", f));
  UNREADABLE.clear();
  for (const f of described || []) if (/nvfp4/.test(f.format || "") || f.parts) UNREADABLE.add(f.name);
  // A diffusion model gets the profile of its architecture (the server hashes the layer names: the same for any format
  // or file name), or the neutral one.
  for (const m of MOCK.models) m.dit = {};
  for (const d of read("diffusion_models")) {
    if (isExtra("uncond", d)) continue; // it goes with its model, by itself it draws nothing
    if (d.upscale || RULES.not_image.includes(d.sign)) continue; // the engine or this page cannot use it
    d.cls = ["int8", "mixed", "int4"].includes(d.format) ? d.format : "original";
    const r = ruleById("models", (S().kinds || {})[d.file]) || ruleFor("models", d), m = (r && MOCK.models.find((x) => x.id === r.id)) || MOCK.models.find((x) => x.generic);
    m.dit[d.file] = d;
  }
  // Nothing picked yet: the file the engine runs with already, from the person's config.json.
  S().scanTick++;
  const all = modelFiles(), cur = all.find((x) => x.file === S().weights) || all.find((x) => S().weights && baseName(x.file) === baseName(S().weights)) || (!S().weights && all.find((x) => x.file === (S().engine.files || {}).diffusion_model));
  if (cur) pickModel(cur);
  S().rulesOn = RULES.models.length > 0;
  // The file of the speed LoRA is gone from the folder, or renamed there.
  const row = S().loras.find((l) => l.auto);
  if (row && !loraInfo(row.name).have) speedNow() && speedNow().lora ? syncFast() : setSpeed(normalSpeed());
}

// ---- The file lists: the folder as it is, like in a file manager. Sub-folders first, a click opens one in place, then
// the files (user, 2026-12-24). One popup serves every row.
const modelFiles = () => (void S().scanTick, MOCK.models.flatMap((m) => Object.values(m.dit).map((d) => Object.assign({ model: m }, d))));
const pickItems = (folder) => (folder === "diffusion_models" ? modelFiles() : inFolder(folder));
// The files a row offers: those of another model are left out, those nobody described stay (a remade encoder may fit).
// Of a model in two files the second list has only what can finish this very model: nothing of the start, no other model.
const offered = (kind, i = 0) => pickItems(PICK[kind].folder).filter((f) => (kind === "finish" ? !!model().dit[f.file] && halfOf(f.file) !== 0 : kind === "pair" ? halfOf(f.file) !== 1 - (i & 1) : kind === "up" ? !onVideo() || forVideo(f) : kind === "upvae" ? upVAEFits(f) : kind === "vae" && f.upscale ? false : RULE_KIND[kind] ? partFits(kind, f) !== false : kind === "cn" ? cnFits(f) : EXTRA_ROLE[kind] ? extraParts().some((x) => x.rule.slot === kind && extraFits(x.rule, f)) : kind === "hires" ? !!scaleOf(f) : true));
function pickModel(it) {
  const s = S(), other = stemOf(it.file) !== stemOf(s.weights || it.file);
  s.model = it.model.id;
  s.weights = it.file;
  if (halves()) s.halfPick = Object.assign({}, s.halfPick, { [partsKey()]: undefined }); // its own other half comes with it
  // A LoRA is made for one model: another model starts with them off, the person ticks what fits.
  // The speed LoRA stays with the speed: another file of the same model needs it just as much (home, 2026-12-25).
  if (other) for (const l of s.loras) if (!l.auto) l.on = false;
}
const setPart = (field) => (it) => { S()[field] = Object.assign({}, S()[field], { [partsKey()]: it ? it.file : "" }); };
const PICK = {
  dit: { folder: "diffusion_models", cur: () => (halves() ? halfPart(0) : ditPart()), set: pickModel },
  finish: { folder: "diffusion_models", cur: () => (halves() ? halfPart(1) : NO_PART), set: setFinish },
  pair: { folder: "loras", cur: (i) => loraInfo(((S().pairs[i >> 1] || {}).files || [])[i & 1]), set: pickPair },
  te: { folder: "text_encoders", cur: () => tePart(), set: setPart("te") },
  clip: { folder: "text_encoders", cur: () => clipPart(), set: setPart("clip"), none: () => "none" },
  vae: { folder: "vae", cur: () => vaePart(), set: setPart("vae") },
  cn: { folder: "controlnet", cur: () => cnPart(), set: setPart("cnModel"), none: () => EDIT_CONTROL([]).label },
  up: { folder: "upscale_models", cur: () => upFile(), set: (it) => { S()[onVideo() ? "vidFile" : "upFile"] = it ? it.file : NO_MODEL; }, none: () => "No model" },
  upvae: { folder: "vae", cur: () => upVAE() || NO_PART, set: (it) => { S().upVae = it.file; } },
  // The upscaler inside a video model: the file says how much it enlarges, "No model" turns it off.
  hires: { folder: "latent_upscale_models", cur: () => hiresPart(hiresScale()), set: (it) => { if (it) setExtra("hires", it.file); S().clipHires = it ? scaleOf(it) : 0; }, none: () => "No model" },
  ...Object.fromEntries(Object.keys(EXTRA_ROLE).map((slot) => [slot, { folder: EXTRA_FOLDER[slot], dir: ROLE_DIR[EXTRA_ROLE[slot]], cur: () => extraPart(slot), set: (it) => setExtra(slot, it.file) }])),
  lora: { folder: "loras", cur: (i) => loraInfo((S().loras[i] || {}).name), set: pickLora },
};
const curFile = (kind, i = 0) => { const p = PICK[kind].cur(i); return p && p.have ? fileName(p) : ""; };
// The text on the button of a row.
function pickText(kind, i = 0) {
  const f = curFile(kind, i), p = PICK[kind];
  if (kind === "cn" && cnPart().builtin) return t(cnPart().label);
  if (kind === "up" && upFile().plain) return t("No model");
  if (f) return baseName(f) + (partOK(PICK[kind].cur(i)) ? "" : fileMark(PICK[kind].cur(i)));
  if (scanning()) return t("Reading the model folders…");
  if (kind === "hires" && offered(kind).length) return t("No model");
  return offered(kind, i).length ? t("Choose a file…") : `${t("No files in the folder")} ${kind === "up" && onVideo() ? "diffusion_models" : p.dir || p.folder}`;
}
// What is worth knowing about a file, under the mouse.
function pickTitle(it) {
  if (!it) return "";
  const m = it.model;
  return [fileName(it), m && !m.generic && `${t("Settings of")} ${m.name}${m.role ? ` — ${t(m.role)}` : ""}`,
    it.broken && t(BROKEN), needsConvert(it) && t("Convert this file first: the engine cannot read NVFP4 layers or a model in several parts.")].filter(Boolean).join("\n");
}
let pickerClosed = { at: 0, el: null }, pickerEl = null;
function openPicker(el, kind, i = 0) {
  // A click on the button of the open list closed it just now (light dismiss): leave it closed.
  if (pickerClosed.el === el && Date.now() - pickerClosed.at < 250) return;
  const dirs = {}, box = $("filePicker"), at = el.getBoundingClientRect();
  curFile(kind, i).split("/").slice(0, -1).reduce((p, d) => { const x = p + d + "/"; dirs[x] = true; return x; }, "");
  S().picker = { kind, i, dirs };
  pickerEl = el;
  const width = Math.min(Math.max(at.width, 380), innerWidth - 16), below = innerHeight - at.bottom - 8, up = below < 220 && at.top > below;
  Object.assign(box.style, { width: `${width}px`, left: `${Math.max(8, Math.min(at.left, innerWidth - width - 8))}px`,
    top: up ? "auto" : `${at.bottom + 2}px`, bottom: up ? `${innerHeight - at.top + 2}px` : "auto",
    maxHeight: `${Math.min(460, (up ? at.top : below) - 4)}px` });
  box.showPopover();
  Alpine.nextTick(() => (box.querySelector(".active") || box.querySelector("button") || box).focus());
  scanModels(); // files put into the folder meanwhile show up
}
function pickerToggled(e) {
  if (e.newState === "closed") { pickerClosed = { at: Date.now(), el: pickerEl }; S().picker = { kind: "", i: 0, dirs: {} }; }
}
function pickerRows() {
  const { kind, i, dirs } = S().picker;
  if (!kind) return [];
  const items = offered(kind, i), cur = curFile(kind, i), rows = [];
  const order = (a, b) => a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
  const walk = (prefix, depth) => {
    const inside = items.filter((x) => fileName(x).startsWith(prefix)), rest = (x) => fileName(x).slice(prefix.length);
    const folders = [...new Set(inside.filter((x) => rest(x).includes("/")).map((x) => rest(x).split("/")[0]))].sort(order);
    for (const d of folders) {
      const path = prefix + d + "/";
      rows.push({ key: path, dir: path, name: d, depth, open: !!dirs[path] });
      if (dirs[path]) walk(path, depth + 1);
    }
    for (const x of inside.filter((x) => !rest(x).includes("/")).sort((a, b) => order(fileName(a), fileName(b)))) {
      rows.push({ key: fileName(x), item: x, name: rest(x), depth, active: fileName(x) === cur });
    }
  };
  if (PICK[kind].none && (kind === "up" ? onVideo() : kind === "cn" ? can().cnEdit.length || can().cnBuiltIn.length : kind === "hires" || !rule())) rows.push({ key: "", none: true, name: t(PICK[kind].none()), depth: 0, active: kind === "up" ? !!upFile().plain : !cur });
  walk("", 0);
  return rows;
}
function pickerDo(row) {
  const p = S().picker;
  if (row.dir) { p.dirs = Object.assign({}, p.dirs, { [row.dir]: !p.dirs[row.dir] }); return; }
  PICK[p.kind].set(row.none ? null : row.item, p.i);
  $("filePicker").hidePopover();
}
function pickerKey(e) {
  const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (!step) return;
  e.preventDefault();
  const all = [...$("filePicker").querySelectorAll("button")];
  (all[all.indexOf(document.activeElement) + step] || all[step > 0 ? 0 : all.length - 1] || document.body).focus();
}

// Memory of a picture: the sum of the files it uses (user, 2026-12-25). Checked on 40 pictures of 4 PCs: the real peak was 2.6 GB
// under it to 1.8 GB over it, so 2 GB more must be free for the system.
const ramFiles = () => (halves() ? halfPart(0).gb + halfPart(1).gb : ditPart().gb) + restGB() + controlGB() + (jobLoras().length ? model().ramLoraGB || 0.3 : 0);
// Above about 1 megapixel the VAE's work buffer is larger than all the files (6.7 GB at 1024x1024, office, measured).
function ramDecode() {
  if (S().vaeTiling || !usesPart("vae") || S().mode === "video") return 0;
  const { w, h } = outputSize();
  return (vaePart().gb || 0) + vaeCost().buf512 * (w * h) / (512 * 512);
}
const ramPeak = () => Math.round(Math.max(ramFiles(), ramDecode()) * 10) / 10;
function fit() {
  const need = ramPeak(), have = HW().ramGB;
  if (need > have && ramFiles() <= have) return ["bad", "The picture is too big: choose a smaller size"]; // the VAE, not the model
  if (need > have) return ["bad", wclass() === "int4" ? "The model is too big for this PC" : "The model is too big: use int4"];
  if (need + 2 > have) return ["warn", "Memory is tight: close other programs"];
  return ["ok", ""]; // the card's memory only decides the speed: what does not fit there stays in RAM
}

// A speed preset sets the whole sampling row; editing that row afterwards un-highlights the preset.
function setSpeed(sp) {
  Object.assign(S(), { speed: sp.id }, settingsOf(model(), sp));
  if (halves()) { // a model for pictures wants other steps and strengths than the one for text
    S().halfSteps = [...halves().steps];
    S().pairs[0].w = [...halves().lora];
  }
  syncFast();
}
// CFG, sampler, scheduler and steps of the model, with what the rules change for the current mode.
function settingsOf(m, sp) {
  const o = ((m.rule || {}).overrides || {})[S().mode] || {}, st = o.steps || {}, l = sp.lora;
  if (l) return { steps: l.steps, cfg: l.cfg ?? 1, sampler: l.sampler || m.sampler, scheduler: l.scheduler || m.scheduler };
  return { steps: (sp.id === "fast" ? st.min : st.best) || sp.steps, cfg: o.cfg ?? m.cfg, sampler: o.sampler || m.sampler, scheduler: o.scheduler || m.scheduler };
}
// A weak PC starts with the least steps that still give a good picture, where we know them (user, 2026-12-25).
// With a speed LoRA only where we have seen its picture. A video starts so on every PC: all its steps take far too long.
const startSpeed = (m = model()) => ((weakPC() || makesVideo(m)) && m.speeds.find((x) => x.id === "fast" && m.rule && (!x.lora || x.lora.tried))) || m.speeds.find((x) => x.id === m.defaultSpeed) || m.speeds[0];
// Any number of steps, in the counter after the presets (user, 2026-12-23).
const MAX_STEPS = 100;
const customSteps = () => !model().speeds.some((x) => x.id === S().speed && x.steps === S().steps);
// An empty or wrong entry goes back to the preset's steps.
function fixSteps() {
  const m = model(), n = Math.round(Number(S().steps)), sp = m.speeds.find((x) => x.id === S().speed) || m.speeds[0];
  S().steps = n >= 1 ? Math.min(MAX_STEPS, n) : sp.steps;
  const same = m.speeds.find((x) => x.steps === S().steps);
  if (same && (same.lora || sp.lora) && same.id !== sp.id) setSpeed(same); // its LoRA and CFG too
  else if (same) S().speed = same.id; // typing 8 lights "Normal · 8"
}
function resetAdvanced() {
  const m = model();
  setSpeed(m.speeds.find((x) => x.id === S().speed) || startSpeed(m));
}


function outputSize() {
  const s = S();
  if (usesRatio() || !s.input) return pickedSize();
  if (scalesInput()) return inputSizeAt(s.side);
  let w = s.inputW, h = s.inputH;
  if (s.mode === "outpaint") {
    const o = s.outpaint;
    w += (o.left ? o.px : 0) + (o.right ? o.px : 0);
    h += (o.top ? o.px : 0) + (o.bottom ? o.px : 0);
  }
  return { w, h };
}

// What a field is for stands in the field while it is empty, so that it takes no line of its own.
const STRENGTH_NOTE = "Low keeps the picture, high changes more.";
const EDIT_NOTE = "Write what to change, for example: make it a sunny day; replace the cat with a dog. The model keeps the rest of the picture and draws it anew.";
const MASK_NOTE = "Paint over the part to redraw. The prompt describes what should appear there.";
const FRAME_NOTE = "The dashed frame is the original picture; new areas are drawn around it.";
const INPUT_SIZE_NOTE = "The result keeps the aspect ratio of the input picture. A larger picture is first made smaller to the size chosen under it, a smaller one keeps its size.";
const ENLARGE_NOTE = "The result keeps the aspect ratio of the input picture, which is first made larger or smaller to the size chosen under it.";
const inputNote = () => t(enlarges() ? ENLARGE_NOTE : INPUT_SIZE_NOTE);
function sizeNote() {
  const { w, h } = outputSize();
  if (scalesInput()) return inputNote();
  const base = S().mode === "outpaint" ? t("Size: input image plus the extension.") : t("Size follows the input image.");
  return S().input ? `${base} ${w}×${h}` : base;
}

// Decoding and encoding at 512x512 by hardware (seconds; they grow with area^decodeExp) and the decoder's memory in GB.
// Usual 8x VAEs with 16-32 channels are alike: measured 15.6-20 s on the i3-12100 and 15.6-17.9 s on the GT 1030; a tiny
// one (taef1, taef2, taew2_1) 1.7-3.5 s. Which one it is, is seen from the size of the file.
const FULL_VAE = { decode512: { "cpu": 16.1, "cuda-gt1030": 15.7, "vulkan-gt1030": 12.7 }, decodeExp: { "cuda-gt1030": 1.23 },
  encode512: { "cpu": 7.7, "cuda-gt1030": 7.4 }, buf512: 1.66 };
const TINY_VAE = { decode512: { "cpu": 1.8, "cuda-gt1030": 2.6 }, decodeExp: { "cuda-gt1030": 1.23 }, encode512: { "cpu": 7.7, "cuda-gt1030": 7.4 }, buf512: 0.48 };
const vaeCost = () => (taeDecode() ? TINY_VAE : FULL_VAE);

// The time of one picture in parts, so the progress line can count down from the real step rate.
// Cost factor at this area from measured [area, factor] points: straight lines between them on a log-log scale,
// the nearest segment past either end.
function areaFromPoints(pts, area) {
  let i = 1;
  while (i < pts.length - 1 && area > pts[i][0]) i++;
  const [a0, f0] = pts[i - 1], [a1, f1] = pts[i];
  const k = Math.log(f1 / f0) / Math.log(a1 / a0);
  return f0 * Math.pow(area / a0, k);
}

// The catalog's times were measured on two PCs. exactHW: this is one of them. Any other PC borrows the row of the
// nearest one as a first guess (a processor scaled by its threads), marked as rough, until its first picture.
const MEASURED_CPU = /i3-12100/, MEASURED_GPU = ["cuda-gt1030", "vulkan-gt1030"];
const exactHW = (hw = HW()) => (hw.gpu ? MEASURED_GPU.includes(hw.key) : MEASURED_CPU.test(hw.cpu));
const rateKey = (hw = HW()) => (!hw.gpu ? "cpu" : MEASURED_GPU.includes(hw.key) ? hw.key : "cuda-gt1030");
// Measured on the same i3 with the other builds (office, Anima int8): VNNI 4.73 s/step, AVX2 only 8.7 (x1.84),
// neither 93 (x20).
const guessScale = (hw = HW(), wc = "") => (exactHW(hw) ? 1 : pcFactor(hw, wc) || (hw.gpu ? 1
  : Math.pow(8 / Math.max(1, hw.threads || 8), 0.7) * ({ old: 20, mid: 1.84 }[hw.gen] || 1)));

// o: another choice to estimate instead of the picked one: {weights, size: {w, h}} (fasterChoice).
function estimateParts(o = {}) {
  if (S().mode === "video") return clipParts(o);
  const { w, h } = o.size || outputSize(), wt = o.weights || weightsOf();
  const area = (w * h) / (512 * 512), hw = rateKey(), exact = exactHW(), guess = guessScale(HW(), wclass(wt));
  let steps = Number(S().steps) || 1;
  // With a starting picture sd.cpp runs floor(steps x strength) + 1 steps, at most all of them
  // (home, T1, 8 steps: 0.3 -> 3, 0.6 -> 5, 0.75 and 0.8 -> 7). Below strength 1 the engine keeps it to steps - 1
  // (api.keepInput): all of them start from pure noise and lose the picture. Outpaint uses strength 1.
  const part = (k) => Math.min(k < 1 && steps > 1 ? steps - 1 : steps, Math.floor(steps * k + 1e-9) + 1);
  if (S().mode === "img2img") steps = part(S().img2img.strength);
  if (S().mode === "inpaint") steps = part(S().inpaint.denoise);
  const m = model(), row = m.secPerStep512[hw] || m.secPerStep512.cpu;
  // Attention grows faster than the linear layers, so the cost rises a bit faster than the pixel count.
  const exp = (m.areaExp || {})[hw] ?? 1.17;
  const points = (m.areaPoints || {})[hw];
  // The s/step at 512x512 measured on this PC (rule 1: any hardware) wins over the catalog; without it and without
  // catalog numbers for this hardware the estimate is rough (another PC's numbers).
  const wc = wclass(wt, m), learned = learnedStep(m, wt), catalog = (m.secPerStep512[hw] || {})[wc];
  const rough = learned == null && (catalog == null || !exact);
  let mult = (points ? areaFromPoints(points, area) : Math.pow(area, exp)) * (S().cfg > 1 ? 2 : 1);
  const slow = m.slowdown[hw] || m.slowdown.cpu;
  if (S().mode === "controlnet" && S().controls.length) mult *= 1 + (slow.controlnet - 1) * ((cnPart().rule || {}).lite ? 0.4 : 1); // lite: 15.8 s/step, x1.2 (i3-12100)
  // Each further picture is counted as much as the first one; not measured yet, so nothing is learned from such a job.
  // IMG2IMG has references only with a second picture, then all of them (generateReal).
  const further = scalesInput() && S().input ? Math.min(S().refs.length, maxPictures() - 1) : 0; // the rest is kept for a model that takes them
  const refPics = S().mode === "edit" || further ? 1 + further : 0;
  const more = S().mode === "edit" ? further : refPics;
  mult *= 1 + ((slow.edit || 2) - 1) * refPics;
  if (liveLoras().length) mult *= slow.lora;
  // A weight this hardware has no number for takes the CPU's (rough), or any number there is (Krea 2 has only int4), never NaN.
  let perStep = (learned ?? (row[wc] ?? (hw === "cpu" ? null : row.int8) ?? (m.secPerStep512.cpu || {})[wc] ?? row.int8 ?? Object.values(row)[0]) * guess) * mult;
  const sec = (table, fallback) => (table || {})[hw] ?? fallback;
  const vae = vaeCost(), decode512 = sec(vae.decode512, vae.decode512.cpu);
  // The built-in preview costs nothing that can be measured; one by a file or by the VAE is a rough guess, so on the
  // PCs of the catalog, whose steps are learned without the preview, nothing is learned from such a picture.
  let preview = !S().livePreview || !taeOf() ? 0 : (taeFile() ? TINY_VAE.decode512.cpu : decode512) * area * guess;
  const previewKnown = (!preview || !exact) && !more;
  // On a PC that is not in the catalog the preview's own cost is unknown, so steps are learned with it inside
  // (speedKey keeps the two apart).
  if (!exact && learned != null) preview = 0;
  perStep += preview;
  // A starting picture (or the ControlNet hint) is encoded by the VAE first.
  const picture = ["img2img", "edit", "inpaint", "outpaint"].includes(S().mode) || (S().mode === "controlnet" && S().controls.length);
  const encode = picture ? sec(vae.encode512, decode512 / 2) * area * (1 + more) : 0;
  // Plus the prompt (~2 s on CPU through sd-server, cached when it repeats) and the first job's loading.
  // Checked on CPU int8 at 512 through sd-server: Create 125-131 s, IMG2IMG 0.75 123 s, Inpaint 0.8 118 s,
  // ControlNet 0.8 187 s, Outpaint 768x512 193 s (stage 1). Outpaint comes out ~10 % high: at 768x512 a step
  // took 19.6 s with the preview, area^1.17 (fitted at 768 and 1024 squares) gives 21.7.
  // Edit: the text encoder also reads the picture (Mage-Flow GT 1030: 9.3 s against 4).
  const prompt = refPics && m.promptEditSec ? sec(m.promptEditSec, sec(m.promptSec, 2.5)) : sec(m.promptSec, 2.5);
  const other = exact ? 1 : learnedOver(m) ?? guess; // the parts around the steps, scaled to this PC
  return { steps, perStep, before: (prompt + encode) * other, decode: decode512 * Math.pow(area, sec(vae.decodeExp, 1)) * other,
    mult, preview, previewKnown, rough, exact, other, speedKey: speedKey(m, wt), overKey: overKey(m), unknown: learned == null && (!!m.generic || !!m.untimed) || rough && ( (!!HW().gpu && !exact && !pcFactor())) };
}

// Speeds measured on this PC: s/step at 512x512, CFG 1, no LoRA / ControlNet / Edit and no preview, by hardware,
// model and weights. Kept in the browser.
const SPEED_KEY = "sdengine-speed-2"; // -2: steps learned before the preview fix are dropped
// Models outside our list have nothing in common: each file keeps its own times.
const speedId = (m, w = weightsOf(m)) => (m.generic && m.dit[w] ? `other:${stemOf(w)}` : m.id);
const speedKey = (m = model(), w = weightsOf(m)) => `${HW().key || "cpu"}|${speedId(m, w)}|${weightName(w, m)}` + (!exactHW() && S().livePreview ? "|preview" : "");
const overKey = (m = model()) => `${HW().key || "cpu"}|${speedId(m)}|over`;
// Each key keeps the last 5 measures; the estimate takes their lower median, so one slow run (another program
// using the card: home, Kontext on the GT 1030, 85 s/step instead of 41) does not double the next estimates.
const learnedStep = (m = model(), w = weightsOf(m)) => learnedValue(speedKey(m, w));
// How the time around the steps (prompt, encode, decode) compares with the catalog's; null before the first picture.
const learnedOver = (m = model()) => learnedValue(overKey(m));
function learnedValue(key) {
  void S().learnTick; // localStorage is not reactive: this makes the estimate and the report follow new measures
  let v;
  try { v = (JSON.parse(localStorage.getItem(SPEED_KEY)) || {})[key]; } catch { return null; }
  if (v == null) return null;
  const a = [].concat(v).filter((x) => x > 0).sort((x, y) => x - y);
  return a.length ? a[Math.floor((a.length - 1) / 2)] : null;
}
// est: estimateParts() of this job, before it ran; seconds: the whole job.
function learnStep(perStep, est, seconds) {
  if (!est.previewKnown) return;
  learnValue(est.speedKey, (perStep - (est.exact ? est.preview : 0)) / est.mult);
  const around = (est.before + est.decode) / est.other;
  if (!est.exact && seconds > 0 && around > 0) learnValue(est.overKey, Math.max(0.1, seconds - est.steps * perStep) / around);
}
function learnValue(k, value) {
  if (!(value > 0) || !isFinite(value)) return;
  let all = {};
  try { all = JSON.parse(localStorage.getItem(SPEED_KEY)) || {}; } catch { /* a broken entry is replaced */ }
  all[k] = [].concat(all[k] ?? []).concat(Number(value.toPrecision(3))).slice(-5);
  localStorage.setItem(SPEED_KEY, JSON.stringify(all));
  S().learnTick++; // the estimate and the report read it again
}

function estimateSeconds(o) {
  const p = estimateParts(o);
  return p.before + p.steps * p.perStep + p.decode;
}

// Nobody waits 15 minutes for a picture (user, 2026-12-23: bf16 on the i3 took 907 s, int8 106 s). When one takes more
// than 5, the panel offers the nearest choice that does not: other weights from the folder first, then a smaller size.
// Nothing is forbidden. {weights, side (null: keep the size), sec}, or null when there is nothing clearly faster.
const LONG_WAIT_SEC = 300;
function fasterChoice() {
  if (S().mode === "quant" || S().mode === "upscale" || estimateParts().unknown) return null;
  if (!weightsOf()) return null;
  const now = estimateSeconds();
  if (now <= LONG_WAIT_SEC) return null;
  const m = model(), cur = weightsOf(m), ram = (w) => ramOf(m.dit[w]), { w, h } = outputSize();
  const weights = siblings(m, cur).filter((x) => x === cur || (partOK(m.dit[x]) && (ram(x) <= ram(cur) || ram(x) <= HW().ramGB * 0.6)));
  const smaller = usesRatio() || (scalesInput() && S().input) ? sides().filter((x) => { const p = sizeAt(x); return p.w * p.h < w * h; }).reverse() : [];
  let best = null;
  for (const side of [null, ...smaller]) {
    for (const x of weights) {
      const sec = estimateSeconds({ weights: x, size: side ? sizeAt(side) : undefined });
      if (sec < (best ? best.sec : now * 0.7)) best = { weights: x, side, sec };
    }
    if (best && best.sec <= LONG_WAIT_SEC) break;
  }
  return best;
}
function fasterText() {
  const f = fasterChoice();
  if (!f) return "";
  const p = f.side && sizeAt(f.side);
  return `${t("Faster")}: ${[f.weights !== weightsOf() && weightName(f.weights), p && `${p.w}×${p.h}`].filter(Boolean).join(", ")}, ~${fmtTime(f.sec)}`;
}
// 1024x1024 loses the Vulkan device of a GT 1030 2 GB in 2 runs of 3 (the engine restarts, the picture is lost), 896x896
// passes (home, 2026-12-23). Only on Windows: the same card on Linux made it in 5 starts of 5. A warning only.
function vulkanTooBig() {
  const { w, h } = outputSize();
  return S().mode !== "quant" && HW().os === "windows" && HW().backend === "Vulkan" && smallCard() && w * h > 896 * 896;
}
function useFaster() {
  const f = fasterChoice();
  if (!f) return;
  S().weights = f.weights;
  if (f.side) Object.assign(S(), { side: f.side, custom: null });
}

function fmtTime(sec) {
  sec = Math.round(sec); // round first: 299.6 s is "5 min 0 s", not "4 min 60 s" (home, A8)
  if (sec < 90) return `${sec} s`;
  return `${Math.floor(sec / 60)} min ${sec % 60} s`;
}

function estimateText() {
  // A card we never measured can be 100 times faster than ours: no number is better than a wrong one.
  const video = S().mode === "video";
  if (video && estimateParts().unknown) return t("The time will be known after the first video");
  if (estimateParts().unknown) return !HW().gpu ? t("The time will be known after the first picture") : t("The time on this graphics card will be known after the first picture");
  const n = Number(S().count) || 1, sec = estimateSeconds();
  return `${t("Estimated on this PC")}: ~${fmtTime(sec)} ${t(video ? "per video" : "per picture")}` + (n > 1 && !video ? `, ${t("{time} for {n} pictures").replace("{time}", `~${fmtTime(sec * n)}`).replace("{n}", n)}` : "") +
    (estimateParts().rough ? ` (${t("rough until the first picture")})` : "");
}

// ---- The PC test (user, 2026-12-22): on the first start, up to 3 minutes. Two cards with the same memory can differ
// many times in speed, and no table of names keeps up, so a short real picture is made with each kind of weights that
// is in the folder. The result sets the weights, the picture size and the time estimates of every model.
// s.pcTest = { "<device key>": { speed: { int8: 1.4 }, seconds } }: speed is the time against the catalog's row
// (rateKey), so it carries over to the other models; {skipped: true}: "Later".
const PC_TEST_SEC = 180;
// The progress is read every 0.3 s. A fast card makes the 3 steps between two readings, and the whole job was taken for one
// step (RTX 5060: 1.56 s instead of 0.2, so every other model was estimated 5-7 times too long; home, 2026-12-27). When
// less than a second was seen between two steps, the picture is made again with more of them.
const PC_TEST_STEPS = 3, PC_TEST_FAST_STEPS = 20;
const pcResult = (hw = HW()) => (S() && (S().pcTest || {})[hw.key]) || null;
const pcSpeed = (hw = HW()) => (pcResult(hw) || {}).speed || {};
const pcFactor = (hw = HW(), wc = "") => { const sp = pcSpeed(hw); return sp[wc] || sp.int8 || sp.int4 || sp.mixed || sp.original || 0; };
const pcTestReady = () => (engineReady() || (S().engine.status === "off" && /^files not found/.test(S().engine.error))) && !missing().length && bundle().every((b) => partOK(b.part));
const pcTestOffer = () => !S().running && S().mode !== "quant" && !makesVideo() && S().engine.server && !sdcppNeeded() && !offerShown() && !pcResult();
// The largest size whose picture at the model's usual speed takes at most 400 s on this PC (a 768x768
// Z-Image takes ~310 s on both our test PCs, plus a margin for a busy PC); 0: not tested here.
function measuredSide(m, hw) {
  if (!pcResult(hw)) return 0;
  const wc = wclass(bestFile(m, hw), m), f = pcFactor(hw, wc);
  if (!f) return 0;
  const rk = rateKey(hw), row = m.secPerStep512[rk] || m.secPerStep512.cpu, one = (row[wc] ?? row.int8 ?? row.int4) * f;
  const sp = m.speeds.find((x) => x.id === m.defaultSpeed) || m.speeds[0], exp = (m.areaExp || {})[rk] ?? 1.17;
  const time = (side) => sp.steps * one * Math.pow((side * side) / (512 * 512), exp) * (m.cfg > 1 ? 2 : 1);
  return [1024, 768].find((x) => x <= m.size.maxSide && time(x) <= 400 && !(x > 768 && smallCard(hw))) || 512;
}
function pcTestSkip() { S().pcTest = Object.assign({}, S().pcTest, { [HW().key]: { skipped: true } }); }
async function pcTest() {
  const s = S();
  if (s.running) return;
  if (missing().length) return downloadMissing();
  const m = model(), hw = HW(), rk = rateKey(hw), t0 = Date.now(), spent = () => (Date.now() - t0) / 1000;
  // The weights to try: what is in the folder, the default first, then the fastest candidates; the original only
  // where it may become the default.
  const by = (c) => siblings(m).find((w) => m.dit[w].cls === c && partOK(m.dit[w]));
  const list = [bestFile(m, hw), by("int4"), by("int8"), by("mixed")].filter((w, i, a) => w && a.indexOf(w) === i);
  if (!list.length) list.push(weightsOf(m));
  const speed = {}, raw = {};
  let toProcessor = false, next = 0;
  freshRun();
  s.running = true;
  s.progress = 0;
  unsay();
  try {
    for (const w of list) {
      const wc = wclass(w, m), known = Object.values(raw);
      // The next one is started only if it should finish in time, judged by the slowest so far.
      if (known.length && spent() + next * 1.2 > PC_TEST_SEC) break;
      s.progressText = `${t("Checking this PC")} · ${wc}`;
      await useFiles(Object.assign(engineFiles(), { diffusion_model: w }));
      const began = spent(), row = m.secPerStep512[rk] || m.secPerStep512.cpu;
      let job, a, b, late, stopping;
      for (let steps = PC_TEST_STEPS; ; steps = PC_TEST_FAST_STEPS) {
        const { id } = await api("POST", "/api/generate", { mode: "create", prompt: "a lighthouse on a rocky coast at sunset, photo",
          negative: "", width: 512, height: 512, seed: 42, steps, cfg: 1, sampler: "euler", scheduler: "simple", preview: false,
          loras: [], guidance: m.guidance || 0 });
        currentJob = id;
        a = b = null;
        late = stopping = false;
        for (;;) {
          await sleep(300);
          job = await api("GET", `/api/jobs/${id}`);
          if (job.step >= 1 && !a) a = b = { step: job.step, at: job.elapsed };
          else if (a && job.step > b.step && job.status !== "completed") b = { step: job.step, at: job.elapsed }; // a finished job's time has the decoding in it
          s.progress = Math.min(99, (spent() / PC_TEST_SEC) * 100);
          s.progressText = `${t("Checking this PC")} · ${wc} · ${Math.round(spent())} s`;
          // Only the first format makes the whole picture (that proves this PC can); the others stop after their
          // second step: cancelled at step 1, the engine still finishes the one it is in.
          const enough = known.length > 0 && !!a && steps === PC_TEST_STEPS;
          if ((run.stop || run.skip || enough || spent() > PC_TEST_SEC) && !stopping) { stopping = true; late = !enough; cancelJob(); }
          if (["completed", "failed", "cancelled"].includes(job.status)) break;
        }
        currentJob = "";
        if (run.now) await afterStop();
        if (run.stop || run.skip) return;
        const seen = !a ? 0 : (b.step > a.step ? b.at : job.status === "cancelled" ? job.elapsed : a.at) - a.at; // seconds between the first and the last reading
        if (steps !== PC_TEST_STEPS || late || job.status === "failed" || seen >= 1) break;
      }
      if (job.status === "failed") {
        const failed = await jobError(job);
        if (known.length) break; // what was measured before it stays
        throw failed;
      }
      if (known.length && a && b.step === a.step && !late && job.status === "cancelled") b = { step: a.step + 1, at: job.elapsed };
      // Out of time before two steps were seen: at least that slow.
      const step = b && b.step > a.step ? (b.at - a.at) / (b.step - a.step) : a ? a.at / a.step : spent() - began;
      next = (a ? a.at : 0) + step; // loading, the prompt and two steps
      raw[wc] = Number(step.toPrecision(3));
      // Against the catalog, for the estimates of other models: only a model that has its own row there.
      if (!m.untimed && !m.generic) speed[wc] = Number((step / (row[wc] ?? row.int8 ?? row.int4)).toPrecision(3));
      if (b && b.step > a.step && (exactHW(hw) || !s.livePreview)) learnValue(speedKey(m, w), step);
      if (late) break;
    }
    s.pcTest = Object.assign({}, s.pcTest, { [hw.key]: { speed, raw, seconds: Math.round(spent()) } });
    s.weights = bestFile(m);
    s.side = defaultSide(m);
    // Said on the spot (Debian, 2026-12-24: the card vanished without a word).
    const z = outputSize();
    const chosen = [weightName(), `${z.w}×${z.h}`, s.mode === "quant" ? "" : `~${fmtTime(estimateSeconds())} ${t("per picture")}`].filter(Boolean).join(" · ");
    say("ok", `${t("This PC is checked")}: ${chosen}`, `${t("This PC is checked")}: ${chosen}. ${t("You can change the format and the size at any time.")}`);
    s.progressText = "";
  } catch (e) {
    const text = `${t("The check of this PC failed")}: ${e.message}`;
    // A graphics card that cannot make even the test picture is a result too: offer the processor.
    if (onGPU()) toProcessor = confirm(`${text}\n\n${t("The graphics card engine failed. Check the processor instead? It is slower but works on any PC.")}`);
    else sayError(t("The check of this PC failed"), e);
  } finally {
    currentJob = "";
    s.running = false;
    s.progressText = "";
  }
  if (!toProcessor) return;
  try {
    await toCPU();
  } catch (e) {
    return sayError(t("engine failed"), e);
  }
  return pcTest();
}
// What would make the test (and every picture) slower than this PC can do. Free memory is judged only on the card,
// before the first picture: later the engine itself holds the weights.
function pcWarnings() {
  const l = S().live, out = [];
  if (!l) return out;
  if (l.battery) out.push(t("The laptop runs on its battery: connect the charger, it is slower without it."));
  if (ditPart().have && l.free_ram_gb && l.free_ram_gb < ramPeak() + 1) {
    out.push(`${t("Little free memory")}: ${l.free_ram_gb.toFixed(1)} / ~${ramPeak()} GB`);
  }
  return out;
}
// The result of the test, for Settings: seconds a step of each format that was tried.
const pcTested = () => { const r = pcResult(); return !!(r && r.speed); };
function pcTestText() {
  if (!pcTested()) return t("Not checked yet");
  const { raw = {}, speed, seconds } = pcResult(), list = Object.keys(raw).length ? Object.entries(raw).map(([w, v]) => `${w}: ${v} s/${t("step")}`) : Object.keys(speed);
  return [`✓ ${t("Checked")}`, ...list, seconds && `${seconds} s`].filter(Boolean).join(" · ");
}

// Style sets in the Fooocus JSON format: [{name, prompt with "{prompt}", negative_prompt}].
// Names look like "pa-<category>-<words>"; previews are <name with "_">.webp next to the set.
const STYLE_SETS = [{ id: "pixaroma", file: "styles/pixaroma.json", previews: "styles/pixaroma/" }];
const CAT_ALIAS = { illustrations: "illustration", "3d render": "3d", crafts: "craft" };
const capWords = (x) => x.replace(/\b\w/g, (c) => c.toUpperCase());

async function loadStyles() {
  const list = [];
  for (const set of STYLE_SETS) {
    let items = [];
    try { items = await (await fetch(set.file)).json(); } catch (e) { console.warn("styles:", set.file, e); }
    for (const x of items) {
      const parts = x.name.toLowerCase().split("-").slice(1);
      const cat = CAT_ALIAS[parts[0]] || parts[0];
      list.push({
        name: x.name, set: set.id, cat, label: capWords(parts.slice(1).join(" ") || parts[0]),
        prompt: x.prompt || "{prompt}", negative: x.negative_prompt || "",
        thumb: set.previews + x.name.toLowerCase().replace(/[^a-z0-9]/g, "_") + ".webp",
      });
    }
  }
  S().styleList = list;
  S().styles = S().styles.filter(styleByName); // drop names saved from older sets
}
const styleByName = (n) => S().styleList.find((x) => x.name === n);
function styleTitle(n) {
  const st = styleByName(n);
  return st ? `${t(catLabel(st.cat))}: ${st.label}` : n;
}
const catLabel = (c) => (c === "all" ? "All" : c === "selected" ? "Selected" : c === "3d" ? "3D" : capWords(c));
function styleCats() {
  const cats = [...new Set(S().styleList.map((x) => x.cat))].sort();
  return ["all", ...(S().styles.length ? ["selected"] : []), ...cats];
}
function filteredStyles() {
  const q = S().styleQuery.trim().toLowerCase(), c = S().styleCat;
  return S().styleList.filter((x) =>
    (c === "all" || (c === "selected" ? S().styles.includes(x.name) : x.cat === c)) &&
    (!q || x.name.toLowerCase().includes(q) || x.prompt.toLowerCase().includes(q)));
}
// Each style wraps the prompt in turn ("{prompt}" is replaced); negatives are joined.
function styledPrompt() {
  let prompt = S().prompt.trim();
  const neg = [S().negative.trim()];
  for (const n of stylesOn() ? S().styles : []) {
    const st = styleByName(n);
    if (!st) continue;
    prompt = st.prompt.includes("{prompt}") ? st.prompt.replace("{prompt}", prompt) : `${prompt}, ${st.prompt}`;
    neg.push(st.negative);
  }
  return { prompt, negative: neg.filter(Boolean).join(", ") };
}
function toggleStyle(name) {
  const st = S().styles, i = st.indexOf(name);
  i >= 0 ? st.splice(i, 1) : st.push(name);
}

let uid = 1;
function addLora() {
  if (ownLoras() >= 3) return;
  S().loras.push({ id: Date.now() + uid++, name: "", weight: 1, on: false });
}
const ownLoras = () => S().loras.filter((l) => !l.auto).length;
// A row without a file is only a place to pick one.
const liveLoras = () => S().loras.filter((l) => l.on && l.name);
// The type buttons above the preview change the selected control image (or add one).
const curControl = () => S().controls[S().selControl];
const curControlType = () => (curControl() ? curControl().type : null);
function setControlType(id) {
  if (!cnPart().types.some((ty) => ty.id === id)) { // in another file, or in the model itself
    const f = cnFiles().find((x) => cnRule(x).types.includes(id));
    setPart("cnModel")(f || null);
  }
  if (!S().controls.length) addControl();
  curControl().type = id;
  curControl().ready = null;
}
// The chosen type needs a map that we cannot make: said in the line at the top.
const mapType = () => (cnPart().types || []).find((x) => x.id === curControlType());
function mapNote() {
  const ty = mapType();
  return ty && !typeReady(ty) ? t("{type}: put these files into models/preprocessors and this map is made from any picture. A ready map works without them.").replace("{type}", t(ty.label)) : "";
}
// Depth and pose are made by small neural nets (nets.js), files that are not in the program: which types have theirs.
const netsHave = { depth: false, pose: false };
async function checkNets() {
  for (const type of Object.keys(NET_MAPS)) {
    const have = await Promise.all(NET_FILES.filter((f) => f.type === type).map((f) => fetch(`preprocessors/${f.file}`, { method: "HEAD" }).then((r) => r.status === 200, () => false)));
    netsHave[type] = have.every(Boolean);
  }
  S().netTick++;
}
const typeReady = (ty) => (void S().netTick, ty.ready || !!netsHave[ty.id]);
const netFiles = () => NET_FILES.filter((f) => mapNote() && f.type === curControlType());
// The map of a picture (maps.js); a picture that is a map already is used as it is.
// Depth and pose take seconds, so the last maps are kept: the preview and the picture use the same one.
const madeMaps = new Map();
function controlMap(img, w, h, type, ready = isMap(img, type), cn = cnPart()) {
  if (ready) return forPaper(plainCopy(img, w, h), type, cn);
  if (!NET_MAPS[type]) return forPaper(lightMap(img, w, h, type, cn.long), type, cn);
  if (!netsHave[type]) return plainCopy(img, w, h);
  const key = `${type}|${w}x${h}|${plainCopy(img, 64, 64).toDataURL()}`;
  if (!madeMaps.has(key)) {
    if (madeMaps.size > 3) madeMaps.delete(madeMaps.keys().next().value);
    const made = NET_MAPS[type](img, w, h);
    madeMaps.set(key, made);
    made.catch(() => madeMaps.delete(key));
  }
  return madeMaps.get(key);
}
// Some ControlNets were trained on dark lines on white paper (rules: "invert" names those types): a dark map is turned over.
function forPaper(c, type, cn) {
  return ((cn.rule || {}).invert || []).includes(type) && looksLikeMap(pixels(c), type) ? negative(c) : c;
}
function negative(c) {
  const g = c.getContext("2d");
  g.globalCompositeOperation = "difference";
  g.fillStyle = "#fff";
  g.fillRect(0, 0, c.width, c.height);
  return c;
}
const pixels = (img) => plainCopy(img, 128, 128).getContext("2d").getImageData(0, 0, 128, 128).data;
function lightMap(img, w, h, type, long) {
  if (type === "canny") return edges(img, w, h);
  if (MAPS[type]) return makeMap(type, img, w, h, long);
  return plainCopy(img, w, h, type);
}
// Whether the picture is such a map already is guessed from its colours; the tick in the tab says it and the person can change it.
function isMap(img, type) {
  return looksLikeMap(pixels(img), type) || (type === "lineart" && looksLikeMap(pixels(negative(plainCopy(img, 128, 128))), type));
}
function plainCopy(img, w, h, type) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  if (type === "gray") g.filter = "grayscale(1)";
  g.drawImage(img, 0, 0, w, h);
  return c;
}
// One control image for now (decided 2026-12-10); raise to 4 like Fooocus when it is needed.
const MAX_CONTROLS = 1;
const cnStrength = () => (cnPart().rule || {}).strength || (cnPart().control && ruleOptions().control_strength) || model().controlStrength || 0.7;
function addControl() {
  if (S().controls.length >= MAX_CONTROLS) return;
  const types = cnPart().types || [];
  S().controls.push({ id: Date.now() + uid++, type: (types.find((ty) => ty.id === "canny") || types[0] || { id: "canny" }).id,
    strength: cnStrength(), usual: cnStrength(), image: "" });
  S().selControl = S().controls.length - 1;
}

// ====================================================================== dock placement
function openDockWindow() {
  if (S().dockOnly) return;
  const w = Math.max(420, Math.round(screen.availWidth / 3));
  dockWin = window.open(`${location.pathname}?dock=1`, "sdengine-dock", `popup,width=${w},height=${Math.min(screen.availHeight, 960)}`);
  if (!dockWin) {
    say("warn", t("The browser blocked the new window. Allow pop-ups for this page."));
    return;
  }
  S().dock = "window";
  S().settingsOpen = S().helpOpen = false;
}

function dockBack() {
  if (S().dockOnly) {
    channel && channel.postMessage({ type: "dock-closed" });
    window.close();
    return;
  }
  if (S().dock === "window") {
    channel && channel.postMessage({ type: "dock-back" });
    if (dockWin && !dockWin.closed) dockWin.close();
  }
  S().dock = "right";
}

// ====================================================================== images
const loaded = new Map();
function loadImage(src) {
  if (loaded.has(src)) return loaded.get(src);
  const p = new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = src;
  });
  loaded.set(src, p);
  if (loaded.size > 24) loaded.delete(loaded.keys().next().value);
  return p;
}

// Input pictures are kept at most INPUT_SIDE on the long side, so a 4000 px photo never reaches the engine.
function toDataURL(img, maxSide = INPUT_SIDE) {
  const k = Math.min(1, maxSide / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.round(img.width * k);
  c.height = Math.round(img.height * k);
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL("image/png");
}

function readFile(file, cb, side) {
  if (!file) return;
  const bad = () => say("bad", `${file.name}: ${t("This file is not a picture that can be opened.")}`);
  if (!file.type.startsWith("image/")) return bad();
  const url = URL.createObjectURL(file);
  loadImage(url).then((img) => cb(toDataURL(img, side)), bad).finally(() => URL.revokeObjectURL(url));
}
function pickFile(cb, side) {
  const inp = document.createElement("input");
  inp.type = "file";
  inp.accept = "image/*";
  inp.onchange = () => readFile(inp.files[0], cb, side);
  inp.click();
}
function dropFile(e, cb) {
  readFile(e.dataTransfer.files[0], cb);
}

function setInput(dataURL) {
  loadImage(dataURL).then((img) => {
    Object.assign(S(), { input: dataURL, inputW: img.width, inputH: img.height, mask: "" });
  });
}
// Edit and IMG2IMG take up to four pictures (user, 2026-12-24): the input is number 1 and gives the result its size, "refs" holds
// the rest. The prompt names them by number. The engine takes several for any model; whether it uses them is up to it.
// Cells shown: what the model takes (rules), as 1, 2 or 4; of three only two are shown (user, 2026-12-25).
const maxPictures = () => {
  const n = S().mode === "edit" ? can().edit : can().img2img;
  return n >= 4 ? 4 : n >= 2 ? 2 : 1;
};
const editPictures = () => (S().input ? [S().input, ...S().refs.slice(0, maxPictures() - 1).map((r) => r.image)] : []);
function setPicture(i, dataURL) {
  if (i === 0) return setInput(dataURL);
  loadImage(dataURL).then((img) => {
    const refs = S().refs;
    if (i > refs.length && refs.length >= maxPictures() - 1) return;
    refs.splice(i - 1, 1, { image: dataURL, w: img.width, h: img.height });
  });
}
function addPictures(files) {
  const free = maxPictures() - editPictures().length;
  [...files].filter((f) => f.type.startsWith("image/")).slice(0, free).forEach((f, n) =>
    readFile(f, (d) => (S().input || n ? setPicture(maxPictures(), d) : setInput(d))));
}
// A cell: a full one gets another picture, an empty one the next free number (the numbers have no gaps: the
// engine counts the pictures in order). Several files fill several cells.
const pickSlot = (i) => (editPictures()[i] ? pickFile((d) => setPicture(i, d)) : pickPictures());
function dropPictures(i, files) {
  if (files.length === 1 && editPictures()[i]) readFile(files[0], (d) => setPicture(i, d));
  else addPictures(files);
}
function pickPictures() {
  const inp = document.createElement("input");
  inp.type = "file";
  inp.accept = "image/*";
  inp.multiple = true;
  inp.onchange = () => addPictures(inp.files);
  inp.click();
}
// Without number 1 the next picture takes its place.
function removePicture(i) {
  const s = S();
  if (i > 0) return s.refs.splice(i - 1, 1);
  const next = maxPictures() > 1 ? s.refs.shift() : null; // with one cell the kept pictures are not seen
  Object.assign(s, next ? { input: next.image, inputW: next.w, inputH: next.h, mask: "" } : { input: "", mask: "" });
}
function useResultAsInput() {
  if (hasResult()) setInput($result().toDataURL("image/png"));
}
// The one control picture (the engine takes one); "" takes it away and keeps its type and strength.
function setControlImage(dataURL) {
  if (!S().controls.length) addControl();
  Object.assign(curControl(), { image: dataURL, ready: null });
}
function useInputForControl() {
  const src = S().input || (hasResult() ? $result().toDataURL("image/png") : "");
  if (src) setControlImage(src);
}
function previewSource() {
  const s = S();
  if (s.mode === "controlnet") {
    const c = s.controls[s.selControl];
    return c && c.image ? c.image : "";
  }
  return s.input;
}
function previewEmptyClick() {
  pickFile(S().mode === "controlnet" ? setControlImage : setInput);
}

// Canny edges, ported from stable-diffusion.cpp (MIT, Copyright (c) 2023 leejet): sd::preprocess_canny in
// src/core/util.cpp with its helpers in src/runtime/preprocessing.hpp, at the defaults of DGL image::canny
// (high 0.08, low 0.04, weak 0.5, strong 1). Three faults of the original are fixed here (user, 2026-12-24): the
// angle ranges were compared the wrong way round and with the wrong neighbours, so some near-vertical edges vanished
// and others came out 6 pixels thick; two of the 8 neighbours of a weak edge were not looked at; values below the low
// threshold stayed as a faint haze.
function edges(img, w, h, high = 0.08, low = 0.04, weak = 0.5, strong = 1) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, w, h);
  const src = g.getImageData(0, 0, w, h), n = w * h;
  const gray = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    gray[i] = (0.2989 * src.data[i * 4] + 0.587 * src.data[i * 4 + 1] + 0.114 * src.data[i * 4 + 2]) / 255;
  }
  // Correlation with zero padding, as convolve_tensor does.
  const conv = (inp, k, size, pad) => {
    const out = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let sum = 0;
        for (let ky = 0; ky < size; ky++) {
          const iy = y + ky - pad;
          if (iy < 0 || iy >= h) continue;
          for (let kx = 0; kx < size; kx++) {
            const ix = x + kx - pad;
            if (ix >= 0 && ix < w) sum += inp[iy * w + ix] * k[ky * size + kx];
          }
        }
        out[y * w + x] = sum;
      }
    }
    return out;
  };
  const sigma = 1.4, gk = new Float32Array(25);
  for (let y = 0; y < 5; y++) {
    for (let x = 0; x < 5; x++) {
      gk[y * 5 + x] = Math.exp(-(((y - 2) ** 2 + (x - 2) ** 2) / (2 * sigma * sigma))) / (2 * Math.PI * sigma * sigma);
    }
  }
  const blurred = conv(gray, gk, 5, 2);
  const iX = conv(blurred, [-1, 0, 1, -2, 0, 2, -1, 0, 1], 3, 1);
  const iY = conv(blurred, [1, 2, 1, 0, 0, 0, -1, -2, -1], 3, 1);
  const G = new Float32Array(n);
  let max = 0;
  for (let i = 0; i < n; i++) max = Math.max(max, (G[i] = Math.hypot(iX[i], iY[i])));
  if (max > 0) for (let i = 0; i < n; i++) G[i] /= max;
  // Non-maximum suppression; theta = atan2(iY, iX) as tensor_arctan2(iX, iY) computes it.
  const r = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      let a = (Math.atan2(iY[i], iX[i]) * 180) / Math.PI;
      if (a < 0) a += 180;
      // The step to the next pixel along the gradient; iY is positive when it is brighter above.
      const d = a < 22.5 || a >= 157.5 ? 1 : a < 67.5 ? 1 - w : a < 112.5 ? -w : -w - 1;
      // Of two equal neighbours (a sharp edge lies between them) one is kept: lines one pixel wide. The tolerance is
      // for rounding, which would keep both or none.
      r[i] = G[i] > G[i + d] + 1e-5 && G[i] >= G[i - d] - 1e-5 ? G[i] : 0;
    }
  }
  // Hysteresis (threshold_hystersis).
  let rmax = -Infinity;
  for (let i = 0; i < n; i++) rmax = Math.max(rmax, r[i]);
  const ht = rmax * high, lt = ht * low;
  for (let i = 0; i < n; i++) {
    if (r[i] >= ht) r[i] = strong;
    else r[i] = r[i] > 0 && r[i] >= lt ? weak : 0;
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) if (!(x >= 3 && x <= w - 3 && y >= 3 && y <= h - 3)) r[y * w + x] = 0;
  }
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (r[i] !== weak) continue;
      const near = r[i - w + 1] === strong || r[i + 1] === strong || r[i - w] === strong ||
        r[i + w] === strong || r[i - w - 1] === strong || r[i - 1] === strong ||
        r[i + w - 1] === strong || r[i + w + 1] === strong;
      r[i] = near ? strong : 0;
    }
  }
  const out = g.createImageData(w, h);
  for (let i = 0; i < n; i++) {
    const v = Math.round(Math.min(1, Math.max(0, r[i])) * 255);
    out.data[i * 4] = out.data[i * 4 + 1] = out.data[i * 4 + 2] = v;
    out.data[i * 4 + 3] = 255;
  }
  g.putImageData(out, 0, 0);
  return c;
}

function checker(g, w, h) {
  const css = getComputedStyle(document.documentElement);
  g.fillStyle = css.getPropertyValue("--checker-a");
  g.fillRect(0, 0, w, h);
  g.fillStyle = css.getPropertyValue("--checker-b");
  for (let y = 0; y < h; y += 32) for (let x = (y / 32) % 2 ? 32 : 0; x < w; x += 64) g.fillRect(x, y, 32, 32);
}

// ---------------------------------------------------------------- dock preview
const $ = (id) => document.getElementById(id);
const $result = () => $("result");

let previewRun = 0;
async function renderPreview() {
  const base = $("inBase"), maskC = $("inMask");
  if (!base) return;
  const s = S(), src = previewSource();
  if (!src || curSub() !== MODE_TAB[s.mode]) return;
  const img = await loadImage(src);
  const g = base.getContext("2d");

  if (s.mode === "controlnet") {
    const k = Math.min(1, 768 / Math.max(img.width, img.height));
    const w = Math.round(img.width * k), h = Math.round(img.height * k);
    base.width = w;
    base.height = h;
    const type = curControlType() || "canny", mine = ++previewRun; // a later redraw wins over a slow map
    g.drawImage(img, 0, 0, w, h); // until a map that takes seconds is ready
    try {
      const c = curControl(), ready = c && c.ready != null ? c.ready : isMap(img, type);
      s.mapGuess = ready;
      s.mapBusy = !ready && !!NET_MAPS[type] && !!netsHave[type]; // seconds on a slow PC: say so (Debian, 2026-12-26)
      const map = await controlMap(img, w, h, type, ready);
      if (mine !== previewRun || src !== previewSource() || s.mode !== "controlnet") return;
      g.drawImage(map, 0, 0);
      S().mapError = "";
    } catch (e) {
      if (mine === previewRun) S().mapError = e.code === "nobody" ? "No person was found in this picture: choose another type or picture." : e.message;
    } finally {
      if (mine === previewRun) s.mapBusy = false;
    }
    return;
  }

  if (s.mode === "outpaint") {
    const o = s.outpaint;
    const L = o.left ? o.px : 0, R = o.right ? o.px : 0, T = o.top ? o.px : 0, B = o.bottom ? o.px : 0;
    base.width = img.width + L + R;
    base.height = img.height + T + B;
    checker(g, base.width, base.height);
    g.drawImage(img, L, T);
    g.save();
    g.setLineDash([10, 6]);
    g.lineWidth = Math.max(2, base.width / 300);
    g.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent");
    g.strokeRect(L, T, img.width, img.height);
    g.restore();
    return;
  }

  base.width = img.width;
  base.height = img.height;
  g.drawImage(img, 0, 0);
  if (s.mode === "inpaint") {
    const drawn = s.mask ? await loadImage(s.mask) : null; // first, so that nothing is painted over meanwhile
    if (maskC.width !== img.width || maskC.height !== img.height) {
      maskC.width = img.width;
      maskC.height = img.height;
    }
    // This canvas, not maskCtx()'s own choice: with the full-screen editor open that is the editor's (user, 2026-12-24:
    // a mask painted there was missing here afterwards).
    const mg = maskCtx(maskC);
    mg.clearRect(0, 0, maskC.width, maskC.height);
    if (drawn) mg.drawImage(drawn, 0, 0);
  }
}

// ---------------------------------------------------------------- mask painting
// The same code paints on the small dock canvas (#inMask) and on the full-screen editor (#edMask).
// Brush size is in image pixels, so a stroke covers the same part of the picture in both.
const maskCanvas = () => (S().maskEditor ? $("edMask") : $("inMask"));
const maskCtx = (c = maskCanvas()) => c.getContext("2d", { willReadFrequently: true });
let painting = null;
const undo = [];
function maskPoint(e) {
  const c = maskCanvas(), r = c.getBoundingClientRect();
  return { x: ((e.clientX - r.left) / r.width) * c.width, y: ((e.clientY - r.top) / r.height) * c.height };
}
function maskStroke(a, b) {
  const g = maskCtx();
  g.globalCompositeOperation = S().inpaint.erase ? "destination-out" : "source-over";
  g.strokeStyle = g.fillStyle = "#ff3d68";
  g.lineCap = g.lineJoin = "round";
  g.lineWidth = S().inpaint.brush;
  g.beginPath();
  g.moveTo(a.x, a.y);
  g.lineTo(b.x, b.y);
  g.stroke();
  g.globalCompositeOperation = "source-over";
}
function pushUndo() {
  const c = maskCanvas();
  undo.push(maskCtx(c).getImageData(0, 0, c.width, c.height));
  if (undo.length > 30) undo.shift();
}
function maskDown(e) {
  if (!S().input || e.button > 0) return;
  e.target.setPointerCapture(e.pointerId);
  pushUndo();
  painting = maskPoint(e);
  maskStroke(painting, painting);
}
function maskMove(e) {
  if (S().maskEditor) moveRing(e);
  if (!painting) return;
  const p = maskPoint(e);
  maskStroke(painting, p);
  painting = p;
}
function maskUp() {
  if (!painting) return;
  painting = null;
  saveMask();
}
function maskUndo() {
  const c = maskCanvas();
  if (!undo.length) return;
  maskCtx(c).putImageData(undo.pop(), 0, 0);
  saveMask();
}
function saveMask() {
  const c = maskCanvas();
  if (!c.width || !S().input) return;
  const data = maskCtx(c).getImageData(0, 0, c.width, c.height).data;
  let any = false;
  for (let i = 3; i < data.length; i += 4) if (data[i]) { any = true; break; }
  const url = any ? c.toDataURL("image/png") : "";
  loaded.delete(S().mask);
  S().mask = url;
}
function maskClear() {
  const c = maskCanvas();
  pushUndo();
  maskCtx(c).clearRect(0, 0, c.width, c.height);
  S().mask = "";
}
function maskInvert() {
  const c = maskCanvas(), g = maskCtx(c);
  if (!c.width || !S().input) return;
  pushUndo();
  const img = g.getImageData(0, 0, c.width, c.height), d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const on = d[i + 3] > 0;
    d[i] = 255; d[i + 1] = 61; d[i + 2] = 104; d[i + 3] = on ? 0 : 255;
  }
  g.putImageData(img, 0, 0);
  saveMask();
}

// ---------------------------------------------------------------- full-screen mask editor
async function openMaskEditor() {
  const s = S();
  if (!s.input) return;
  undo.length = 0;
  s.maskEditor = true;
  const img = await loadImage(s.input), base = $("edBase"), mask = $("edMask");
  for (const c of [base, mask]) { c.width = img.width; c.height = img.height; }
  base.getContext("2d").drawImage(img, 0, 0);
  const g = maskCtx(mask);
  g.clearRect(0, 0, mask.width, mask.height);
  if (s.mask) g.drawImage(await loadImage(s.mask), 0, 0);
  fitMaskEditor();
}
function closeMaskEditor() {
  if (!S().maskEditor) return;
  S().maskEditor = false;
  undo.length = 0;
  $("maskEditor").open && $("maskEditor").close();
}
// Largest size that fits the editor area, keeping the picture's proportions.
function fitMaskEditor() {
  const area = $("edArea"), wrap = $("edWrap"), base = $("edBase");
  if (!area || !base.width) return;
  const k = Math.min(area.clientWidth / base.width, area.clientHeight / base.height);
  wrap.style.width = `${Math.floor(base.width * k)}px`;
  wrap.style.height = `${Math.floor(base.height * k)}px`;
}
window.addEventListener("resize", () => window.Alpine && S().maskEditor && fitMaskEditor());
function moveRing(e) {
  const c = $("edMask"), r = c.getBoundingClientRect(), ring = $("edRing");
  const d = (S().inpaint.brush * r.width) / c.width;
  Object.assign(ring.style, { width: `${d}px`, height: `${d}px`, left: `${e.clientX - d / 2}px`, top: `${e.clientY - d / 2}px` });
  ring.hidden = false;
}
function maskEditorKey(e) {
  const s = S();
  if (e.key === "[") s.inpaint.brush = Math.max(4, s.inpaint.brush - 8);
  else if (e.key === "]") s.inpaint.brush = Math.min(400, s.inpaint.brush + 8);
  else if (e.key === "b" || e.key === "B") s.inpaint.erase = false;
  else if (e.key === "e" || e.key === "E") s.inpaint.erase = true;
  else if ((e.ctrlKey || e.metaKey) && (e.key === "z" || e.key === "Z")) maskUndo();
  else return;
  e.preventDefault();
}

// ====================================================================== generation
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const run = { skip: false, stop: false, now: null, timer: 0 }; // now: the request of stopNow
function freshRun() {
  clearTimeout(run.timer);
  Object.assign(run, { skip: false, stop: false, now: null });
  S().stopNow = false;
  document.querySelector(".run-active").style.minWidth = "";
}

function checkInputs() {
  const s = S();
  if (halves() && halfPart(0).have !== halfPart(1).have) return HALF_MISSING;
  if (s.mode !== "quant" && !bundleOK()) return PICK_FIRST;
  const gone = scanning() ? null : jobLoras().find((l) => !loraInfo(l.path).have); // moved or renamed since it was picked
  if (gone) return t("This LoRA is no longer in the folder, pick it again: {file}").replace("{file}", gone.path);
  if (s.mode === "video" && clipRule().first && !s.clipFirst) return "Add the first picture: this model makes a video from it.";
  if (s.mode === "controlnet") {
    if (!cnPart() || !cnPart().have) return "Pick a ControlNet file for this mode.";
    if (!s.controls.some((c) => c.image)) return "Add a control image first.";
  }
  if (["img2img", "edit", "inpaint", "outpaint"].includes(s.mode) && !s.input) return "Add an input image first.";
  if (s.mode === "inpaint" && !s.mask) return "Paint a mask over the part to redraw first.";
  if (s.mode === "outpaint" && !["left", "right", "top", "bottom"].some((k) => s.outpaint[k])) return "Choose at least one side to extend.";
  return "";
}

async function generate() {
  const s = S();
  if (s.running || s.dockOnly) return;
  if (!s.engine.server) return say("bad", t(GONE));
  if (s.mode === "quant") return runConvert();
  unsay();
  if (s.mode === "upscale") return runUpscale();
  const problem = checkInputs();
  if (problem) {
    if (problem === PICK_FIRST) return toConvert() ? openConvert(toConvert()) : downloadMissing();
    say("warn", t(problem));
    return;
  }
  // An engine that is off because config.json names files that are not there starts with the picked files; any other
  // problem is shown. Nothing is ever simulated (home, 2026-12-19 and 2026-12-25: a fake picture looks like a real one).
  // A picked file the engine cannot read: say so and open the Quantization tab with it, instead of a load error.
  if (brokenPart()) return say("bad", `${t(BROKEN)}: ${baseName(fileName(brokenPart()))}`);
  const bad = [...(halves() ? [0, 1].map(halfPart) : [ditPart()]).map((p) => [p, "diffusion_models"]), [tePart(), "text_encoders"], [clipPart(), "text_encoders"], [vaePart(), "vae"]]
    .find(([p]) => needsConvert(p));
  if (s.engine.server && bad) {
    openConvert(bad);
    return;
  }
  if (s.engine.server && !engineReady()) {
    if (s.engine.status !== "off" || sdcppNeeded()) return; // the line at the top says why
    try {
      s.progressText = t("loading the picked model files…");
      const side = s.side;
      await useFiles();
      s.side = side; // the engine now tells more about the card, but the size was chosen before Generate
    } catch (e) {
      s.progressText = "";
      return sayError(t("engine off"), e);
    }
  }
  if (s.engine.server && !engineModes().includes(s.mode)) return say("warn", t("Pick a ControlNet file for this mode."));
  if (engineReady() && engineModes().includes(s.mode)) return s.mode === "video" ? makeVideo() : generateReal();
}
const SEED_MODES = [
  { id: "fixed", label: "fixed" }, { id: "increment", label: "+1" },
  { id: "decrement", label: "−1" }, { id: "random", label: "random" },
];
// Seeds go up to 2^53 - 1, the largest whole number a browser keeps exactly (16 digits);
// sd.cpp takes a 64-bit seed, so any of them passes through unchanged.
const MAX_SEED = Number.MAX_SAFE_INTEGER;
const randomSeed = () => Math.floor(Math.random() * 2 ** 21) * 2 ** 32 + Math.floor(Math.random() * 2 ** 32);
function nextSeed() {
  const s = S(), v = Number(s.seed) || 0;
  if (s.seedMode === "increment") s.seed = v >= MAX_SEED ? 0 : v + 1;
  else if (s.seedMode === "decrement") s.seed = Math.max(0, v - 1);
  else if (s.seedMode === "random") s.seed = randomSeed();
}
function skipRun() { run.skip = true; cancelJob(); }
// The engine stops at the end of a step. A step that does not fit into the card's memory takes minutes, so three seconds
// later the button offers to stop at once, which restarts the engine (home, 2027-01-01).
function stopRun() {
  if (S().stopNow) return stopAtOnce();
  if (run.stop) return;
  run.stop = true;
  if (S().mode === "quant" && S().quantFiles) {
    S().progressText = t("stopping after the current layer…");
    api("POST", "/api/quant/cancel").catch(() => {});
    return;
  }
  cancelJob();
  run.timer = setTimeout(() => {
    if (!S().running) return;
    const row = document.querySelector(".run-active");
    row.style.minWidth = `${row.offsetWidth}px`; // one button in the place of two: the prompt beside it does not move
    S().stopNow = true;
  }, 3000);
}
function stopAtOnce() {
  const clip = S().mode === "upscale" && !currentJob && upClip();
  if (run.now || (!clip && !currentJob)) return;
  S().progressText = t("restarting the engine…");
  run.now = api("POST", clip ? `/api/video/${clip.id}/cancel?now=1` : `/api/jobs/${currentJob}/cancel?now=1`).catch(() => null);
}
// After a job that was stopped at once: wait until the engine is there again.
async function afterStop() {
  const r = await run.now;
  run.now = null;
  if (r && r.restarted) await engineBack();
}

// ====================================================================== engine (FrugalSDCPP ui with config.json)
// The Go server starts sd-server and serves /api/. Without it nothing works, and the page says so (GONE).
const GONE = "The program does not answer. Start FrugalSDCPP again: this page connects by itself.";
// ControlNet needs a ControlNet file: engine.control_net in config.json or one picked in the ControlNet tab.
const engineModes = () => {
  const cn = cnPart();
  return ["create", "video", "img2img", "inpaint", "outpaint"].concat(["edit"],
    S().engine.control || (cn && cn.have) ? ["controlnet"] : []);
};
const engineReady = () => S().engine.status === "ready";

// The engine needs sides that are multiples of the model's "align" and not above its limits.
// An input picture of another size is scaled to the nearest such size, keeping its shape.
function engineSize(w, h) {
  const align = alignNow(), k = shrink(w, h);
  const snap = (v) => Math.max(align, Math.round((v * k) / align) * align);
  return { w: snap(w), h: snap(h) };
}

// The input picture drawn at exactly w x h, as a PNG data: URL.
async function inputAt(w, h, from) {
  const img = await loadImage(from.input);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, w, h);
  return c.toDataURL("image/png");
}

// A picture that fills w x h; what sticks out is cut off evenly.
function coverAt(img, w, h) {
  const c = document.createElement("canvas"), k = Math.max(w / img.naturalWidth, h / img.naturalHeight);
  const dw = img.naturalWidth * k, dh = img.naturalHeight * k;
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
  return c;
}

// Pictures 2 to 4 of Edit and IMG2IMG keep their own shape; none is larger than the result (w x h), or it would cost more than it.
async function refsAt(w, h, pictures, from) {
  const { align } = from, out = [];
  for (const r of from.refs.slice(0, pictures - 1)) {
    const img = await loadImage(r.image), k = Math.min(1, Math.sqrt((w * h) / (img.width * img.height)));
    const c = document.createElement("canvas");
    c.width = Math.max(align, Math.round((img.width * k) / align) * align);
    c.height = Math.max(align, Math.round((img.height * k) / align) * align);
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    out.push(c.toDataURL("image/png"));
  }
  return out;
}

// The painted mask (coloured strokes on a transparent canvas) as the engine's mask at w x h:
// white where the picture is redrawn, black where it is kept; soft stroke edges stay grey.
async function maskAt(w, h, from) {
  const img = await loadImage(from.mask);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h);
  for (let i = 0; i < d.data.length; i += 4) {
    const a = d.data[i + 3];
    d.data[i] = d.data[i + 1] = d.data[i + 2] = a;
    d.data[i + 3] = 255;
  }
  g.putImageData(d, 0, 0);
  return c.toDataURL("image/png");
}

// Outpaint as an inpaint job (sd-server has no outpaint mode). Found on the GT 1030 (home, item 9): grey new
// bands leave a hard seam, so the bands repeat the picture's edge pixels, blurred, and the mask reaches
// OUTPAINT_OVERLAP px into the original. The blur must see the picture next to the bands: blurring the bands
// alone darkens them at the border, and the model then draws a dark stripe there (office, 2026-12-11).
const OUTPAINT_OVERLAP = 32;
async function outpaintAt(w, h, s) {
  const o = s.outpaint, img = await loadImage(s.input);
  const tw = s.inputW + (o.left ? o.px : 0) + (o.right ? o.px : 0), th = s.inputH + (o.top ? o.px : 0) + (o.bottom ? o.px : 0);
  const kx = w / tw, ky = h / th;
  const x0 = Math.round((o.left ? o.px : 0) * kx), y0 = Math.round((o.top ? o.px : 0) * ky);
  const iw = Math.round(s.inputW * kx), ih = Math.round(s.inputH * ky);
  const W = img.naturalWidth, H = img.naturalHeight;
  // Edge pixels stretched over the new bands (corners from the corner pixels), then blurred.
  const fill = document.createElement("canvas");
  fill.width = w;
  fill.height = h;
  const f = fill.getContext("2d");
  const band = (sx, sy, sw, sh, dx, dy, dw, dh) => dw > 0 && dh > 0 && f.drawImage(img, sx, sy, sw, sh, dx, dy, dw, dh);
  f.drawImage(img, x0, y0, iw, ih);
  band(0, 0, 1, H, 0, y0, x0, ih);                          // left
  band(W - 1, 0, 1, H, x0 + iw, y0, w - x0 - iw, ih);       // right
  band(0, 0, W, 1, x0, 0, iw, y0);                          // top
  band(0, H - 1, W, 1, x0, y0 + ih, iw, h - y0 - ih);       // bottom
  band(0, 0, 1, 1, 0, 0, x0, y0);
  band(W - 1, 0, 1, 1, x0 + iw, 0, w - x0 - iw, y0);
  band(0, H - 1, 1, 1, 0, y0 + ih, x0, h - y0 - ih);
  band(W - 1, H - 1, 1, 1, x0 + iw, y0 + ih, w - x0 - iw, h - y0 - ih);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d");
  g.drawImage(fill, 0, 0); // under the blur, so the outer border does not fade into transparency either
  g.filter = "blur(8px)";
  g.drawImage(fill, 0, 0);
  g.filter = "none";
  g.drawImage(img, x0, y0, iw, ih);
  // Mask: the new bands plus the overlap into the original on the extended sides.
  const m = document.createElement("canvas");
  m.width = w;
  m.height = h;
  const mg = m.getContext("2d");
  mg.fillStyle = "#000";
  mg.fillRect(0, 0, w, h);
  mg.fillStyle = "#fff";
  const ov = OUTPAINT_OVERLAP;
  if (o.left) mg.fillRect(0, 0, x0 + ov, h);
  if (o.right) mg.fillRect(x0 + iw - ov, 0, w - x0 - iw + ov, h);
  if (o.top) mg.fillRect(0, 0, w, y0 + ov);
  if (o.bottom) mg.fillRect(0, y0 + ih - ov, w, h - y0 - ih + ov);
  // How the result is laid over the original afterwards: a ramp across the whole overlap. sd-server draws the
  // new part with a hard edge a few px inside the mask (office: jump 22 vs 4.5 normal on a lit pavement),
  // so the original fades into the new part over OUTPAINT_OVERLAP px instead.
  const b = document.createElement("canvas");
  b.width = w;
  b.height = h;
  const bg = b.getContext("2d");
  bg.fillStyle = "#000";
  bg.fillRect(0, 0, w, h);
  bg.globalCompositeOperation = "lighten"; // where two sides meet, the whiter one wins
  const ramp = (x, y, rw, rh, gx0, gy0, gx1, gy1) => {
    const gr = bg.createLinearGradient(gx0, gy0, gx1, gy1);
    gr.addColorStop(0, "#000");
    gr.addColorStop(1, "#fff");
    bg.fillStyle = gr;
    bg.fillRect(x, y, rw, rh);
  };
  if (o.left) ramp(0, 0, x0 + ov, h, x0 + ov, 0, x0, 0);
  if (o.right) ramp(x0 + iw - ov, 0, w - x0 - iw + ov, h, x0 + iw - ov, 0, x0 + iw, 0);
  if (o.top) ramp(0, 0, w, y0 + ov, 0, y0 + ov, 0, y0);
  if (o.bottom) ramp(0, y0 + ih - ov, w, h - y0 - ih + ov, 0, y0 + ih - ov, 0, y0 + ih);
  return { init: c.toDataURL("image/png"), mask: m.toDataURL("image/png"), blend: b.toDataURL("image/png") };
}

// After an inpaint or outpaint job: put the original pixels back outside the mask, so the kept part does not
// lose quality in the VAE round trip (home, item 9: ~39 dB otherwise). The blend lies just outside the mask,
// where the job kept the picture too: inside the mask the new content may differ a lot (outpaint overlap),
// and a blend there leaves a visible seam (office: jump 10.1 vs 4.5 normal with a 4 px blur on the edge).
// With blendURL (outpaint) that ramp is used as it is.
async function keepOriginal(canvas, initURL, maskURL, blendURL) {
  const [init, mask] = await Promise.all([loadImage(initURL), loadImage(blendURL || maskURL)]);
  const w = canvas.width, h = canvas.height;
  const soft = document.createElement("canvas");
  soft.width = w;
  soft.height = h;
  const sg = soft.getContext("2d", { willReadFrequently: true });
  if (!blendURL) sg.filter = "blur(8px)";
  sg.drawImage(mask, 0, 0, w, h);
  const a = sg.getImageData(0, 0, w, h).data;
  const og = document.createElement("canvas");
  og.width = w;
  og.height = h;
  const oc = og.getContext("2d", { willReadFrequently: true });
  oc.drawImage(init, 0, 0, w, h);
  const o = oc.getImageData(0, 0, w, h).data;
  const g = canvas.getContext("2d", { willReadFrequently: true });
  const r = g.getImageData(0, 0, w, h);
  for (let i = 0; i < r.data.length; i += 4) {
    // 1 = generated, 0 = original; for inpaint the mask and ~16 px ramp just outside it.
    const k = blendURL ? a[i] / 255 : Math.min(1, (a[i] / 255) * 2);
    for (let j = 0; j < 3; j++) r.data[i + j] = Math.round(r.data[i + j] * k + o[i + j] * (1 - k));
  }
  g.putImageData(r, 0, 0);
}

async function api(method, path, body) {
  const r = await fetch(path, { // it throws only when nobody answers
    method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined,
  }).catch(() => { throw new Error(t(GONE)); });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

let watching = false, offerDone = false, updateTries = 0;
async function watchEngine() {
  if (watching) return;
  watching = true;
  try { await watchEngineLoop(); } finally { watching = false; }
}
// What the page knows about the engine, from a whole /api/status. The replies of /api/engine… hold only a part of it:
// with them the old build's name and speeds stayed after a switch (home, 2026-12-25).
function showEngine(st) {
  if (S().note && S().note.text === t(GONE)) unsay(); // it answers again
  S().engine = { status: st.status, error: st.error || "", control: !!st.controlnet, files: st.files || {}, server: true };
  S().sdcpp = st.sdcpp || null;
  S().sdcppBuild = st.sdcpp_build || null;
  applyHardware(st);
}
async function engineSettled() {
  let st = await api("GET", "/api/status");
  while (st.status === "starting" || st.status === "restarting") {
    await sleep(500);
    st = await api("GET", "/api/status");
  }
  showEngine(st);
  return st;
}
async function watchEngineLoop() {
  for (;;) {
    const loading = offerLoading();
    try {
      const st = await api("GET", "/api/status");
      // The folders are read as soon as the server answers, also while the engine is off (files missing).
      const first = !S().scanTick;
      showEngine(st);
      S().outputDir = st.output_dir || "";
      S().version = st.version || "";
      if (loading && S().sdcpp && !S().sdcpp.offer) offerDone = true;
      S().live = st.live || null;
      S().threads = st.threads || 0; // 0: all of them
      for (const [part] of PLACES) S()[part] = st[part] || "auto";
      S().attention = st.attention || "auto";
      S().attentions = st.attentions || [];
      S().extraDirs = st.extra_model_dirs || [];
      S().driver = ((((st.hardware || {}).gpus || []).find((g) => g.driver)) || {}).driver || "";
      if (first) {
        restoreGallery();
        await scanModels();
        if (st.video_job) resumeMade(st.video_job);
        else resumeVideo();
      }
    } catch (e) {
      // The program was closed or is being restarted: the page says so and asks again until it is back.
      S().engine = { status: "off", error: "", control: false, files: {}, server: false };
      await sleep(3000);
      continue;
    }
    const st = S().engine.status, b = S().sdcpp;
    const waiting = b && (!b.installed || offerLoading()); // the engine starts by itself once its download is done
    // The downloaded faster engine is used as soon as no picture is being made.
    // "update_ready" comes from the server, so a page opened later or the engine that crashed gets it too; twice at most,
    // as each try restarts the engine.
    const update = !!(b && b.update_ready) && updateTries < 2;
    if ((offerDone || update) && (st === "ready" || st === "failed") && !S().running) {
      if (update) updateTries++;
      const done = await setBackend((S().sdcpp || {}).choice || "auto", true); // an update of the build picked in Settings keeps that choice
      offerDone = done === "busy"; // another page makes a picture: again later
      if (offerDone) await sleep(5000);
      continue;
    }
    if ((st === "off" || st === "failed") && !waiting) return;
    const pause = st === "ready" && !offerDone ? 10 : waiting && !b.installed && b.download.state !== "downloading" ? 3 : 1;
    for (let i = 0; i < pause; i++) {
      await sleep(1000);
      if (offerLoading()) break;
    }
  }
}

// The sd-server build this PC needs and has not got yet: the UI offers to download it.
function sdcppNeeded() {
  const b = S().sdcpp;
  return !!b && (!b.installed || b.download.state === "downloading");
}
function sdcppFor() {
  const g = (S().sdcpp || {}).gpu;
  return g ? `${g.name}${g.vram_mb ? ` ${Math.round(g.vram_mb / 102.4) / 10} GB` : ""}` : t("this processor");
}
function sdcppSize(n) {
  return n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`;
}
// A faster engine this PC can download while it works with the one it has (CUDA on Linux).
const sdcppOffer = () => (S().sdcpp || {}).offer || null;
const offerLoading = () => !!sdcppOffer() && sdcppOffer().download.state === "downloading";
const offerShown = () => !!sdcppOffer() && (!S().offerLater || offerLoading());
async function sdcppDownload() {
  try {
    await api("POST", "/api/sdcpp/download");
    const what = sdcppOffer() || S().sdcpp;
    what.download = { state: "downloading", done: 0, total: what.size };
    watchEngine();
  } catch (e) {
    sayError(t("Download failed"), e);
  }
}

// ---- A newer FrugalSDCPP. The server asks GitHub, downloads, checks and replaces the program's files, then starts again;
// this page waits for it and loads itself anew, as it comes from the program too.
const upd = () => S().update || {};
const updating = () => ["downloading", "unpacking", "waiting", "installing"].includes(upd().state);
const updateShown = () => !!upd().version && (updating() || S().updateLater !== upd().version);
function updateText() {
  const u = upd();
  switch (u.state) {
    case "downloading": return `${sdcppSize(u.done || 0)} / ${sdcppSize(u.total || u.size)}`;
    case "unpacking": return t("Unpacking and checking…");
    case "waiting": return t("Starts again when the work in progress is done…");
    case "installing": return t("Starting again…");
  }
  if (!u.supported) return t("This copy cannot update itself: unpack the new version over it.");
  return `${sdcppSize(u.size)} · ${t("Models, pictures and settings stay as they are.")}`;
}
let updateSaid = "";
function showUpdate(u) {
  // Another version answers now: its page is another one too.
  if (S().update.current && u.current !== S().update.current) {
    sessionStorage.setItem("updated", "1");
    return void location.reload();
  }
  S().update = u;
  if (sessionStorage.getItem("updated")) {
    sessionStorage.removeItem("updated");
    setTimeout(() => say("ok", t("FrugalSDCPP {version} is installed").replace("{version}", u.current)), 1500); // when the language is loaded
  }
  if (u.state === "failed" && u.error !== updateSaid) sayError(t("The update did not work, this version stays"), new Error(u.error));
  updateSaid = u.state === "failed" ? u.error : "";
}
async function watchUpdate() {
  for (let n = 0; ; n++) {
    try { showUpdate(await api("GET", "/api/update")); } catch { /* it starts again, or was closed: watchEngine says so */ }
    // The first answer of GitHub comes a moment after the start.
    await sleep(updating() ? 1000 : n < 5 ? 3000 : 60000);
  }
}
async function updateStart() {
  try {
    updateSaid = "";
    showUpdate(await api("POST", "/api/update/start"));
    while (updating()) {
      await sleep(1000);
      try { showUpdate(await api("GET", "/api/update")); } catch { /* it is starting again */ }
    }
  } catch (e) {
    sayError(t("The update did not work, this version stays"), e);
  }
}
async function updateLook() {
  S().updateLooking = true;
  try {
    showUpdate(await api("POST", "/api/update/look"));
    S().updateLater = "";
  } catch (e) {
    sayError(t("Could not ask GitHub"), e);
  }
  S().updateLooking = false;
}
async function updateCheck(box) {
  try { showUpdate(await api("POST", "/api/update/check", { on: box.checked })); } catch (e) { box.checked = upd().check; sayError("", e); }
}

// Which stable-diffusion.cpp runs: shown in the top bar, sent in the problem report, quoted in the release notes.
// Our builds carry the FrugalSDCPP patches; a CUDA build without them is the official one (an older download).
function buildText(english = false) {
  const i = S().sdcppBuild;
  if (!i) return "";
  const tr = english ? (x) => x : t;
  const kind = { cpu: "CPU", vulkan: "Vulkan", cuda12: "CUDA 12" }[i.build] || i.build;
  return `sd.cpp ${i.version} · ${kind} · ${i.patches ? tr("with FrugalSDCPP patches") : tr("official build")}`;
}
// ---- The information line after Help: the only place where the program says something, so that people know where to look
// (user, 2026-12-25). Red: does not work. Yellow: works, but mind this. Blue: busy. Green: ready or done. Two at most, a
// line between them; a click shows all of them in full.
// say(): what has just happened. Red stays until the next Start or its cross, the others go by themselves.
let sayTimer = 0;
function say(tone, text, full = "") {
  clearTimeout(sayTimer);
  S().note = { tone, text, full: full && full !== text ? full : "" };
  if (tone !== "bad") sayTimer = setTimeout(unsay, tone === "ok" ? 30000 : 15000);
}
function unsay() { clearTimeout(sayTimer); S().note = null; S().infoOpen = false; }
const sayError = (what, e) => say("bad", `${what ? what + ": " : ""}${(e && (e.short || e.message)) || e}`, `${what ? what + ": " : ""}${(e && e.message) || e}`);
const TONES = ["bad", "warn", "info", "ok"];
function infoLines() {
  const s = S(), out = [], add = (tone, text, full = "") => text && !out.some((x) => x.text === text) && out.push({ tone, text, full });
  if (s.note) out.push(Object.assign({ note: true }, s.note));
  if (s.running || s.progressText) add("info", s.progressText);
  else if (s.mapBusy && s.mode === "controlnet") add("info", t("making the control map…"));
  const engine = { failed: "bad", ready: "ok" }[engineColor()] || (["starting", "restarting"].includes(s.engine.status) || engineIdle() ? "info" : s.engine.server === false ? "bad" : "warn");
  if (engine !== "ok") add(engine, engineText(), s.engine.status === "failed" ? "" : engineIdle() || noFiles() ? "" : s.engine.error);
  const load = (sdcppOffer() || s.sdcpp || {}).download;
  if (load && load.state === "failed") add("bad", `${t("Download failed")}: ${load.error}`);
  if (s.mode === "controlnet" && !scanning()) {
    if (mapNote()) add("warn", t("{type}: files for the map are missing").replace("{type}", t(mapType().label)), mapNote());
    if (s.mapError) add("warn", t(s.mapError));
  }
  if (s.mode !== "quant" && s.mode !== "upscale" && !s.dockOnly && !scanning()) {
    if (ditPart().have) { const [tone, text] = fit(); if (tone !== "ok") add(tone, t(text)); }
    if (ditPart().have && model().rule && !model().rule.tested) add("info", t("This model was not tested by us"), t("This model was not tested by us: its settings come from its author's page. It may work differently than expected."));
    if (s.mode === "video" && ditPart().have && halves() && !livePairs().length && Number(s.cfg) <= 1 && s.halfSteps[0] + s.halfSteps[1] < 20) add("warn", t("No pair of speed LoRAs: this model is set for it, without it things move differently. Add the pair in both halves of the model."));
    if (s.mode === "video" && ditPart().have) for (const risk of [clipCut(), clipRisk(), clipSizeRisk()]) add("warn", risk);
    for (const n of modelNotes()) add(n.tone, t(n.text));
    if (cardUnused()) add("warn", t("The graphics card is not used"), t("The graphics card is not used: the engine cannot see it and works on the processor. Update the card's driver; in Docker, start with --runtime nvidia --gpus all (NVIDIA)."));
    if (vulkanTooBig()) add("warn", t("This size may fail: choose 768 or smaller"), t("This size often fails on a small graphics card with Vulkan: choose 768 or smaller"));
    if (pcTestOffer()) for (const w of pcWarnings()) add("warn", w);
  }
  if (!out.length) add("ok", engineText());
  return out.sort((a, b) => TONES.indexOf(a.tone) - TONES.indexOf(b.tone));
}
// What we saw with a model and the rules cannot simply forbid: "format" is the weights it is about; "mode" with "below" is
// a side: the note is there while the picture is clearly smaller than that square.
function modelNotes() {
  if (!ditPart().have) return [];
  const { w, h } = outputSize(), side = Math.sqrt(w * h);
  return ((model().rule || {}).notes || []).filter((n) => (!n.format || n.format === wclass()) && (!n.mode || n.mode === S().mode) && (!n.no_fast || !fastLora(model())) && (!n.below || side < n.below * 0.9));
}
// Nothing for the person to do: the engine runs, or Generate will start it (config.json names other files than the folders
// have). Both read "ready to work": which of the two it is changes nothing for them (user, 2026-12-25).
const engineIdle = () => { const e = S().engine; return e.status === "ready" || (e.status === "off" && e.server && /^files not found/.test(e.error) && !sdcppNeeded()); };
// The only warning about files that are not picked is this line (user, 2026-12-25), so it is red and says it whenever one is missing.
const engineColor = () => (S().mode !== "upscale" && brokenPart() ? "failed" : !engineIdle() ? S().engine.status : scanning() ? "" : bundleOK() || S().mode === "upscale" ? "ready" : "failed");
// A row is empty, but its folder has a file for it that only needs converting (home, 2026-12-25: FLUX.2 klein 9B with an
// NVFP4 encoder): the person is told which file, instead of "pick a file".
function toConvert() {
  for (const kind of ["te", "clip", "vae"]) {
    if (!usesPart(kind)) continue;
    const p = PICK[kind].cur();
    if (!p || p.have) continue;
    const f = offered(kind).find((x) => UNREADABLE.has(fileName(x)) && partFits(kind, x)); // surely of this model, not just unknown
    if (f) return [f, PICK[kind].folder];
  }
  return null;
}
function openConvert([f, folder]) {
  const s = S();
  say("warn", `${t("Convert this file to int8 first")}: ${baseName(fileName(f))}`, `${fileName(f)}: ${t("the engine cannot read this file as it is (NVFP4 layers or a model in several parts). Convert it to int8 on the Quantization tab; the new file is picked by itself.")}`);
  s.quant.source = `${folder}/${fileName(f)}`;
  s.quant.target = "int8";
  modeBefore = s.mode;
  s.mode = "quant";
}
// The engine says in English which files its config names; the page says it in its own words.
const noFiles = () => /^files not found/.test(S().engine.error || "");
function engineText() {
  const e = S().engine;
  if (engineIdle() && S().mode === "upscale") return t(scanning() ? "Reading the model folders…" : "ready to work"); // needs no image model
  if (S().mode !== "upscale" && !scanning() && brokenPart()) return `${t(BROKEN)}: ${baseName(fileName(brokenPart()))}`;
  const file = engineIdle() && !scanning() && !bundleOK() && toConvert();
  if (file) return `${t("Convert this file to int8 first")}: ${baseName(fileName(file[0]))}`;
  const gone = engineIdle() && !scanning() && extraParts().filter((x) => !x.part.have);
  if (gone && gone.length && bundle().every((b) => b.part.have || gone.some((x) => x.role === b.role)))
    return `${t("The model needs one more file")}: ${gone.map((x) => x.rule.name).join(", ")}`;
  if (engineIdle()) return t(scanning() ? "Reading the model folders…" : bundleOK() ? "ready to work" : PICK_FIRST);
  if (e.status === "starting") return t("engine starting…");
  if (e.status === "restarting") return t("engine restarting…");
  if (e.status === "failed") return `${t("engine failed")}: ${e.error}`;
  if (noFiles()) return t(bundleOK() ? "engine off" : PICK_FIRST); // the engine is not downloaded yet either
  if (e.error) return `${t("engine off")}: ${t(e.error)}`; // e.g. model files missing: say which
  return t(e.server === false ? GONE : e.server ? "engine off" : "engine starting…"); // no answer yet: the page has just opened
}

// The files picked in the Model block (and the ControlNet tab). sd-server is restarted with them when they
// differ from the ones it runs with; it loads the weights only for the first job, so that takes seconds.
// The ControlNet goes only to ControlNet jobs: once it has run, sd-server keeps its weights in RAM until it
// restarts (home, stage 1: 13.7 GB idle on the GT 1030 PC), so the next job of another mode restarts it without.
function engineFiles() {
  const cn = cnPart(), clip = clipPart();
  return { diffusion_model: halves() ? halfPart(1).file : ditPart().file, high_noise: halves() ? halfPart(0).file : "", ...(usesT5() ? { llm: "", t5xxl: tePart().file, clip_l: clip ? clip.file : "" } : { llm: tePart().file }),
    vae: vaePart().file, control_net: S().mode === "controlnet" && cn.have && !cn.builtin ? cn.file : "",
    tae: clipFast() ? tinyPart().file : taeOf() || "none", tae_decode: clipTiny() ? clipFast() : taeDecode(),
    bare: !usesPart("te") || !usesPart("vae"), model_args: ruleOptions().model_args || "", auto_attention: ruleOptions().attention || "",
    tokenizer: extraFile("tokenizer"), connectors: extraFile("connectors"), uncond: extraFile("uncond"), audio_vae: extraFile("audio_vae"),
    video_upscaler: hiresPart(hiresScale()).file };
}
// The engine without an image model: Upscale needs none.
const NO_FILES = { diffusion_model: "", llm: "", vae: "", control_net: "", bare: true };
async function useFiles(want = engineFiles()) {
  const s = S(), cur = s.engine.files || {};
  if (Object.keys(want).every((k) => (want[k] || "") === (cur[k] || ""))) return;
  s.progressText = t("loading the picked model files…");
  await api("POST", "/api/engine", want);
  const st = await engineSettled();
  if (st.status !== "ready") throw new Error(st.error || st.status);
}

// Values of a model that the engine does not set by itself. Fixed sigmas belong to one number of steps.
const ruleOptions = () => (rule() || {}).engine_options || {};
function jobOptions() {
  const o = ruleOptions(), out = {};
  if (o.flow_shift) out.flow_shift = o.flow_shift;
  const l = (speedNow() || {}).lora, sigmas = l ? l.custom_sigmas : o.custom_sigmas;
  if (Array.isArray(sigmas) && sigmas.length === S().steps + 1) out.custom_sigmas = sigmas;
  if (o.extra_sample_args) out.extra_sample_args = o.extra_sample_args;
  return out;
}
const jobLoras = () => {
  if (halves()) return pairLoras();
  const list = liveLoras().map((l) => ({ path: l.name, multiplier: Number(l.weight) })), own = S().mode === "edit" && editLora();
  return own && !list.some((l) => l.path === own.file) ? list.concat({ path: own.file, multiplier: 1 }) : list;
};
let currentJob = "";
let retryOnCPU = false;
// A graphics card build that found no card computes on the processor without a word (Docker without
// "--runtime nvidia", a missing driver; home, 2026-12-23).
const cardUnused = () => onGPU() && S().engine.status === "ready" && HW().backend === "CPU";
// The engine runs a graphics card build (CUDA or Vulkan), so the processor build is a way out when it fails.
const onGPU = () => !!S().sdcpp && S().sdcpp.build && S().sdcpp.build !== "cpu";
async function toCPU() {
  await restartOn(api("POST", "/api/engine/cpu"));
}
// Settings → Backend: the builds in the sdcpp folder; the choice is kept in config.json ("sd_server").
const BACKEND_NAMES = { cpu: "CPU", vulkan: "Vulkan", cuda12: "CUDA 12" };
async function setBackend(build, quiet = false) {
  const s = S();
  s.progressText = t("restarting the engine…");
  try {
    await restartOn(api("POST", "/api/engine/build", { build, quiet }));
    s.progressText = "";
    return true;
  } catch (e) {
    const busy = quiet && /being made/.test(e.message || "");
    s.progressText = "";
    if (!busy) sayError(t("engine failed"), e);
    return busy ? "busy" : false;
  }
}
// Settings → CPU threads: kept in config.json, sd-server restarts with it. Empty: all of them.
async function setThreads(input) {
  const s = S(), n = Math.min(HW().threads, Math.max(0, Math.round(Number(input.value) || 0)));
  input.value = n || "";
  if (n === s.threads) return;
  try {
    const r = await api("POST", "/api/engine/threads", { threads: n });
    s.threads = n;
    if (r.restarted) {
      s.progressText = t("restarting the engine…");
      await restartOn(Promise.resolve(r));
      s.progressText = "";
    }
  } catch (e) {
    input.value = s.threads || "";
    s.progressText = "";
    sayError("", e);
  }
}
// Settings → where the text encoder and the VAE are computed, and the attention: kept in config.json, sd-server restarts with it.
const PLACES = [["text_encoder_on", "Text encoder"], ["vae_on", "VAE"]];
async function setPlace(part, on) {
  const s = S();
  try {
    const r = await api("POST", "/api/engine/place", { part, on });
    s[part] = on;
    if (r.restarted) {
      s.progressText = t("restarting the engine…");
      await restartOn(Promise.resolve(r));
    }
  } catch (e) {
    sayError("", e);
  }
  s.progressText = "";
}
function setTiling(on) {
  const s = S();
  s.vaeTiling = on;
  s.vaeTilingBy = Object.assign({}, s.vaeTilingBy, { [HW().key]: on });
}
// Settings → Folders: more models folders to search, one per line; the server checks them and keeps them in config.json.
async function setFolders(input) {
  const s = S();
  try {
    const r = await api("POST", "/api/engine/folders", { dirs: input.value.split("\n") });
    s.extraDirs = r.dirs;
    input.value = r.dirs.join("\n");
    if (r.restarted) {
      s.progressText = t("restarting the engine…");
      await restartOn(Promise.resolve(r));
      s.progressText = "";
    }
    await scanModels();
  } catch (e) {
    s.progressText = "";
    sayError(t("Folders"), e); // the text stays in the field to be corrected
  }
}
async function restartOn(request) {
  const r = await request || {}, st = await engineSettled();
  // Off in the reply: the engine waits for the model files, and Generate starts it on the new build.
  if (st.status !== "ready" && !(r.state && r.state.status === "off" && st.status === "off")) throw new Error(st.error || st.status);
}
// The error of a failed job. After a reset of the graphics driver the server restarts the engine: wait for it, and
// switch VAE tiling on, as the whole VAE in one go is what hangs the driver on Vulkan (home, 2026-12-22).
async function engineBack() {
  S().progressText = t("restarting the engine…");
  await restartOn(null);
}
// The engine names a file it cannot use as "line 42, column 15: ... '<path>' ...": name the file and say what to do instead.
function fileFault(e) {
  const text = (e && e.message) || "", name = (m) => m[1].split(/[\\/]/).pop();
  const lora = /LoRA '(.+)' has no matching model weights/.exec(text), part = /cannot load component from '([^']+)'/.exec(text);
  if (lora) return { short: `${t("This LoRA is for another model")}: ${name(lora)}`, message: `${name(lora)}: ${t("this LoRA is made for another model. Pick one made for this model, or turn it off.")}` };
  if (part) return { short: `${t("Convert this file to int8 first")}: ${name(part)}`, message: `${name(part)}: ${t("the engine cannot read this file. Convert it to int8 on the Quantization tab, then pick the new file.")}` };
  return null;
}
// The attentions of Settings: only what this card may run is offered. All but the automatic one wait for people to try them on
// their cards (user, 2026-12-31), so a failure with one names it and the way back.
const ATTENTIONS = { flash: "Flash Attention", "sage2++": "SageAttention 2++", sage1: "SageAttention 1", sage: "SageAttention", int8: "INT8 Attention", spark: "Spark Attention" };
// Home, 2027-01-01, RTX 5060, Z-Image 1024 and Wan 2.2 14B (seconds a step: Flash 31.7, Sage 1 23.7, Sage 2++ 16.7, INT8 16.4,
// Spark 15.7, Sol 13.3). Spark is the same as Flash on pictures; Sol drew signs and a hand nobody asked for, so it is not offered.
const ATTENTION_NOTES = { "sage2++": "", sage1: "", int8: "", spark: "faster only in videos" };
const attentionList = () => [["auto", t("Auto (recommended)") + (S().attentions.includes("sage2++") ? ": " + ATTENTIONS[ruleOptions().attention || "sage2++"] : "")], ["flash", ATTENTIONS.flash],
  ...S().attentions.map((a) => [a, ATTENTIONS[a] + (ATTENTION_NOTES[a] === "" ? "" : " · " + t(ATTENTION_NOTES[a] || "not tested by us yet"))])];
function attentionFault(e) {
  const a = S().attention;
  if ((e && e.tryAgain) || !S().attentions.includes(a) || a === "sage2++") return null;
  const hint = t("this card or model may not support it. Set Attention in Settings back to Auto and please report it to us.");
  return { short: `${ATTENTIONS[a]}: ${hint}`, message: `${ATTENTIONS[a]}: ${hint}\n${(e && e.message) || e}` };
}
// The engine draws without a LoRA that has no layer for this model and says so only in its log.
function loraNote(job) {
  const files = (job.status === "completed" && job.unused_loras) || [];
  if (files.length) say("warn", `${t("This LoRA is for another model")}: ${files.join(", ")}`, `${files.join(", ")}: ${t("this LoRA is made for another model. Pick one made for this model, or turn it off.")}`);
}
async function jobError(job, w, h) {
  if (job.restarted) await engineBack();
  if (job.out_of_vram) { // CUDA on Linux, GT 1030, 1024x1024 (home, 2026-12-23)
    const small = w * h <= 512 * 512;
    const e = new Error(t("The graphics card has too little free memory for this picture.") +
      (small ? "" : " " + t("Choose a smaller size, or close other programs that use the card.")));
    e.short = small ? t("Too little memory on the graphics card") : t("Too little memory on the graphics card: choose a smaller size");
    e.tryAgain = !small; // at 512 there is nothing smaller: offer the processor
    return e;
  }
  if (!job.restarted) return new Error(job.error || "sd-server failed");
  if (job.refused) return Object.assign(new Error(t("The engine stopped because this model cannot take this kind of input (for example reference pictures in Edit or IMG2IMG). It has been restarted. Pick another model or mode.")), { tryAgain: true, short: t("this model does not take these pictures") });
  if (job.crashed) return new Error(t("The engine stopped unexpectedly and has been restarted."));
  const e = new Error(t("The graphics driver stopped responding. The engine has been restarted, so you can go on."));
  e.short = t("the graphics driver crashed, press Start again");
  if (HW().backend === "Vulkan" && !S().vaeTiling) {
    setTiling(true);
    e.message += " " + t("VAE tiling is now on, it usually prevents this. Press Start again.");
    e.tryAgain = true; // on the card, not on the processor
  }
  return e;
}
function cancelJob() {
  if (!currentJob) return;
  S().progressText = t("stopping at the end of the step…");
  api("POST", `/api/jobs/${currentJob}/cancel`).catch(() => {});
}

function drawDataURL(canvas, url, w = 0, h = 0) {
  return loadImage(url).then((img) => {
    canvas.width = w || img.naturalWidth;
    canvas.height = h || img.naturalHeight;
    canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  });
}

// One job per picture, so the seed rule ("after generate") and Skip work the same as in the simulation.
async function generateReal() {
  const s = S();
  freshRun();
  s.running = true;
  s.progress = 0;
  s.progressText = ""; // not the last job's line (home, stage 1: "decoding… · 521 s" stayed a few seconds)
  $("placeholder").hidden = true;
  const canvas = $result();
  canvas.hidden = false;
  const count = Number(s.count) || 1, steps = Number(s.steps) || 1;
  const fromInput = ["img2img", "edit", "inpaint", "outpaint"].includes(s.mode);
  const { w, h } = fromInput ? (() => { const o = outputSize(); return engineSize(o.w, o.h); })() : outputSize();
  // Inpaint has no styles: the new part must match the picture (styledPrompt follows stylesOn).
  const { prompt, negative } = styledPrompt();
  // Everything the job needs, as it is now: the person may look at another model or mode while this one is drawn.
  const est = estimateParts(), one = estimateSeconds(), want = engineFiles();
  const job0 = {
    mode: s.mode, prompt: s.prompt, model: modelName(), weights: weightName(), cfg: Number(s.cfg) || 1, sampler: s.sampler, scheduler: s.scheduler,
    styles: stylesOn() ? [...s.styles] : [], loras: jobLoras(), guidance: guidanceNow(), options: jobOptions(), tiling: s.vaeTiling,
    control: s.mode === "controlnet" ? { ...(curControl() && curControl().image ? curControl() : s.controls.find((x) => x.image)) } : null,
    cn: cnPart(), pictures: maxPictures(), from: { input: s.input, inputW: s.inputW, inputH: s.inputH, mask: s.mask, refs: [...s.refs], outpaint: { ...s.outpaint }, align: alignNow() },
    strength: Number(s.mode === "inpaint" ? s.inpaint.denoise : s.img2img.strength),
  };
  try {
    await useFiles(want);
    let init = {}, blend = null;
    if (job0.mode === "img2img") {
      init = { init_image: await inputAt(w, h, job0.from), strength: job0.strength };
      // Picture 1 goes among the references too, so that the numbers in the prompt are the numbers of the cells.
      if (job0.from.refs.length && job0.pictures > 1) init.ref_images = [init.init_image, ...(await refsAt(w, h, job0.pictures, job0.from))];
    }
    // Edit: the picture is a reference; the model draws a new one at its size from the instruction.
    if (job0.mode === "edit") init = { ref_images: [await inputAt(w, h, job0.from), ...(await refsAt(w, h, job0.pictures, job0.from))] };
    if (job0.mode === "inpaint") {
      init = { init_image: await inputAt(w, h, job0.from), mask_image: await maskAt(w, h, job0.from), strength: job0.strength };
    }
    if (job0.mode === "controlnet") {
      // One control picture for now (MAX_CONTROLS); it is cropped to the picture's shape, then made into the map.
      const c = job0.control;
      const img = await loadImage(c.image), ready = c.ready ?? isMap(img, c.type); // the whole picture, as the tick shows
      const fit = coverAt(img, w, h);
      if (NET_MAPS[c.type]) s.progressText = t("making the control map…");
      let made;
      try { made = await controlMap(fit, w, h, c.type, ready, job0.cn); } catch (e) {
        throw e.code === "nobody" ? new Error(t("No person was found in this picture: choose another type or picture.")) : e;
      }
      if (NET_MAPS[c.type]) { await NETS.queue; freeNets(); } // the engine needs the memory now
      const map = made.toDataURL("image/png");
      init = job0.cn.control ? { control_image: map, control_strength: Number(c.strength) || 1, control_built_in: true } : job0.cn.builtin ? { ref_images: [map], editControl: c.type }
        : { control_image: map, control_strength: Number(c.strength) };
    }
    if (job0.mode === "outpaint") {
      // The new part is drawn from scratch, as home tested (strength 1.0).
      const op = await outpaintAt(w, h, job0.from);
      init = { init_image: op.init, mask_image: op.mask, strength: 1 };
      blend = op.blend;
    }
    let retried = -1, noPreview = false;
    for (let n = 0; n < count && !run.stop; n++) {
      run.skip = false;
      const seed = (Number(s.seed) || 0) + (s.seedMode === "fixed" ? n : 0);
      s.progressText = `${t("Image")} ${n + 1}/${count} · ${t("in queue")}`;
      // Time left: the steps go at the rate measured in this job once two steps are seen, else at the estimate.
      // "first" and "last" are the moments the step number changed, so the time inside a step does not count twice.
      let first = null, last = null;
      const left = (job) => {
        if (job.step >= 1 && !first) first = last = { step: job.step, elapsed: job.elapsed };
        else if (first && job.step > last.step) last = { step: job.step, elapsed: job.elapsed };
        if (last && last.step > first.step) est.perStep = (last.elapsed - first.elapsed) / (last.step - first.step);
        const inStep = last ? job.elapsed - last.elapsed : 0;
        // sd-server reports the steps done ("completed"), so the current one is still to come.
        return Math.max(0, (job.steps - job.step) * est.perStep - inStep) + est.decode + (count - n - 1) * one;
      };
      // ControlNet through Edit: sd-server gets an Edit job with the map as reference and the instruction first.
      const { editControl, ...sent } = init;
      const { id } = await api("POST", "/api/generate", {
        mode: editControl ? "edit" : job0.mode, prompt: editControl ? EDIT_CONTROL_TEXT[editControl] + prompt : prompt,
        negative, width: w, height: h, seed, steps, cfg: job0.cfg,
        sampler: job0.sampler, scheduler: job0.scheduler, preview: s.livePreview && !noPreview, vae_tiling: job0.tiling,
        loras: job0.loras, guidance: job0.guidance,
        ...job0.options, ...sent,
      });
      currentJob = id;
      if (run.stop || run.skip) cancelJob();
      let job, shown = "";
      for (;;) {
        await sleep(700);
        job = await api("GET", `/api/jobs/${id}`);
        const head = `${t("Image")} ${n + 1}/${count}`;
        // sd-server stages: loading, conditioning, vae_encode, sampling (with steps), vae_decode. Between steps it
        // reports "preparing" while the preview frame is made (office CPU, 2026-12-11), and a finished job has no
        // stage: once the steps have started, only the decode replaces the step line.
        if (job.status === "queued") s.progressText = `${head} · ${t("in queue")}`;
        else if (job.steps) {
          s.progress = ((n + job.step / job.steps) / count) * 100;
          if (!run.stop && !run.skip) s.progressText = `${head} · ${t("step")} ${job.step}/${job.steps} · ${t("{time} left").replace("{time}", `~${fmtTime(left(job))}`)}`;
        } else if (!run.stop && !run.skip && (!first || job.stage === "vae_decode")) {
          const stage = { conditioning: t("encoding the prompt…"), vae_encode: t("encoding the picture…"), vae_decode: t("decoding…") }[job.stage]
            || t("loading models…");
          s.progressText = `${head} · ${stage} · ${Math.round(job.elapsed || 0)} s`;
        }
        if (job.preview && job.preview !== shown && s.livePreview) {
          shown = job.preview;
          await drawDataURL(canvas, job.preview, w, h); // a small one is stretched: the picture does not jump in size
        }
        if (["completed", "failed", "cancelled"].includes(job.status)) break;
      }
      currentJob = "";
      if (run.now) await afterStop();
      // The step rate this job had, between the first and the last step change seen (rule 1: learn this PC).
      if (job.status === "completed" && first && last && last.step > first.step) {
        learnStep((last.elapsed - first.elapsed) / (last.step - first.step), est, job.seconds); // est: the settings of this job
      }
      // Too little card memory: a restarted engine has more of it free, so the same picture gets one more try, without
      // the live preview, which needs memory too.
      if (job.status === "failed" && job.out_of_vram && job.restarted && retried !== n) {
        await engineBack();
        retried = n;
        noPreview = true;
        if (!run.skip) n--;
        continue;
      }
      if (job.status === "failed") throw await jobError(job, w, h);
      loraNote(job);
      if (job.status !== "completed" || !job.images || !job.images.length) continue;
      await drawDataURL(canvas, job.images[0]);
      if (init.mask_image) await keepOriginal(canvas, init.init_image, init.mask_image, blend);
      nextSeed();
      const params = {
        mode: job0.mode, prompt: job0.prompt, model: job0.model, weights: job0.weights, seed, steps, cfg: job0.cfg,
        sampler: job0.sampler, scheduler: job0.scheduler, size: `${canvas.width}x${canvas.height}`,
        styles: job0.styles, finalPrompt: prompt, seconds: job.seconds,
        ...(fromInput ? { strength: init.strength } : {}),
        ...(job0.mode === "controlnet" ? { controlType: job0.control.type, controlStrength: init.control_strength } : {}),
        loras: job0.loras.map((l) => `${l.path}:${l.multiplier}`),
      };
      // Qwen-Image-Layered returns the whole picture and then its transparent layers: all of them are kept, the whole one last.
      for (let i = job.images.length - 1; i > 0; i--) {
        const layer = document.createElement("canvas"), own = { ...params, layer: i };
        await drawDataURL(layer, job.images[i]);
        own.file = await savePicture(layer, own, negative);
        addToGallery(layer, own);
      }
      params.file = await savePicture(canvas, params, negative);
      addToGallery(canvas, params);
    }
  } catch (e) {
    // A graphics card build that crashes (Vulkan on a card nobody here tested, e.g. AMD) must not leave the person
    // without a picture: offer the processor build, which comes with FrugalSDCPP (rule 1: any hardware).
    const same = s.mode === job0.mode && modelName() === job0.model; // the retry reads the settings on the page
    const file = fileFault(e) || attentionFault(e); // the processor would not take that file either
    if (!e.tryAgain && !file && same && onGPU() && confirm(`${t("Generation failed")}: ${e.message}\n\n${t("The graphics card engine failed. Make this picture on the processor instead? It is slower but works on any PC.")}`)) {
      retryOnCPU = true;
    } else {
      sayError(t("Generation failed"), file || e);
    }
  } finally {
    currentJob = "";
    s.running = false;
    s.progressText = "";
    if (gallery[active] && (run.stop || run.skip)) showFromGallery(active);
    else emptyStage();
  }
  if (retryOnCPU) {
    retryOnCPU = false;
    try {
      s.progressText = t("restarting the engine on the processor…");
      await toCPU();
    } catch (e) {
      return sayError(t("engine failed"), e);
    }
    return generate();
  }
}

// ====================================================================== Video
// A model that makes videos (LTX-2.3, Wan 2.2 5B), from the prompt and, when they are given, from the first and the last picture. The
// program waits for the engine and saves the MP4 by itself (internal/api/makevideo.go): this page may be closed meanwhile.
const CLIP_LENGTHS = [1, 2, 3, 5, 8, 10, 15];
const CLIP_SIDE = 1920; // a picture for a video is kept at most this long
const clipRule = () => can().video || { fps: 24, step: 8 };
// The person decides what to try: no length and no size is closed, the page only says what may go wrong (user, 2027-01-01).
// What we measured: with the Turbo LoRA of Wan 2.2 5B a longer video from text fades, and 5 s of 1280x704 runs out of 8 GB
// (home, 2026-12-28). LTX-2.3 int4 on 8 GB: 15 s of 1280x704 (325 million pixels) fit, 15 s of 1344x768 (373) do not. With
// pictures it takes far more: 5 s of 1024x576 (71) go at 16 s a step, 8 s (114) at 374 s, 10 s (142) run out of memory.
const CLIP_MAX = 120, CLIP_TRIED = 15; // seconds: the most the field takes (3000 frames in makevideo.go), the longest we made
const CLIP_SIDE_MAX = 4096; // as in makevideo.go
function clipRisk(x = clipLength()) {
  const own = ((speedNow() || {}).lora || {}).video || {}, { max, max_8gb, max_8gb_pictures } = clipRule(), { w, h } = outputSize();
  const given = clipPictures().some((p) => S()[p.key]), most = (given && max_8gb_pictures) || own.max_8gb || max_8gb;
  if (most && onGPU() && HW().vramGB > 0 && HW().vramGB < 9 && (w * h * clipFrames(x)) / 1e6 > most)
    return t(given && max_8gb_pictures ? "With pictures this video may not fit into the graphics card's memory or may be very slow. You can try; smaller, shorter or without pictures is safer." : "This video may not fit into the graphics card's memory or may be very slow. You can try; smaller or shorter is safer.");
  return x > Math.min(max || CLIP_TRIED, given ? Infinity : own.text_max || Infinity) ? t("Longer than was tested with this model: the end of the video may get worse. You can try.") : "";
}
// 3%: the sides are rounded to the model's step.
function clipSizeRisk() {
  const { w, h } = outputSize(), { maxSide, long } = model().size;
  return w * h > maxSide * maxSide * 1.03 || Math.max(w, h) > (long || Infinity) ? t("Larger than was tested with this model: the picture may break. You can try.") : "";
}
// Until the person chooses a length, each model starts with its own: Wan 2.2 14B squeezes the movement of the prompt into 2 s
// and it looks too fast, 3 s are fine (user, 2027-01-01).
const clipLength = () => S().clipSec || clipRule().start || 2;
const setClipLength = (v) => { if (Number(v) > 0) S().clipSec = Math.min(CLIP_MAX, Number(v)); };
const clipHasSound = () => clipRule().sound !== false;
const clipFrames = (sec = clipLength()) => { const { fps, step } = clipRule(); return Math.round((sec * fps) / step) * step + 1; };
// The model's own upscaler: the video is made smaller, enlarged before it is decoded and finished in a few more steps
// (home, 2026-12-27, RTX 5060: 3 s at 1280x704 in 184 s). Found by itself; without the file the switch is there, but closed.
const hiresRule = (m = model()) => (ruleModes(m.rule).video || {}).hires || null;
const hiresScales = (m = model()) => Object.keys((hiresRule(m) || {}).upscalers || {}).map(Number).sort();
function hiresPart(scale, m = model()) {
  const h = hiresRule(m), x = h && ruleById("extras", h.upscalers[scale]);
  const all = x ? inFolder("latent_upscale_models").filter((f) => extraFits(x, f)) : [];
  return all.find((f) => f.file === ownExtra("hires")) || all[0] || NO_PART;
}
// How much this file enlarges a video of the picked model; 0: it belongs to another model.
const scaleOf = (f) => hiresScales().find((n) => extraFits(ruleById("extras", hiresRule().upscalers[n]) || {}, f)) || 0;
// The scale in use: the chosen one, or the other when only that file is there; 0: off.
function hiresScale(m = model()) {
  const want = S().clipHires === true ? 2 : Number(S().clipHires) || 0;
  return !want ? 0 : [want, ...hiresScales(m)].find((x) => hiresPart(x, m).have) || 0;
}
const hiresOn = (m = model()) => hiresScale(m) > 0;
// A tiny VAE in place of the model's own: 5 s of 864x480 in 23 s, not 112 (home, RTX 5060, 2026-12-28). The engine reads the
// first picture with it too, which makes that video softer, so with a picture the exact one is taken until the person chooses.
const clipTiny = () => (S().mode === "video" && ruleById("extras", clipRule().tiny)) || null;
const tinyPart = () => { const x = clipTiny(); return (x && inFolder("vae").find((f) => extraFits(x, f))) || NO_PART; };
const clipVAEFor = () => (clipPictures().some((p) => S()[p.key]) ? "picture" : "text");
const clipFast = () => tinyPart().have && ((S().clipVAE || {})[clipVAEFor()] || (clipVAEFor() === "text" ? "fast" : "exact")) === "fast";
const setClipVAE = (x) => { S().clipVAE = Object.assign({}, S().clipVAE, { [clipVAEFor()]: x }); };
const clipInfo = () => `${t("{n} frames").replace("{n}", clipFrames())} · ${clipRule().fps} FPS`;
const clipPictures = () => [
  { key: "clipFirst", label: "First picture", note: clipRule().first ? "The video begins with it. This model needs it." : "The video begins with it. Without pictures it is made from the text alone." },
  { key: "clipLast", label: "Last picture", note: "The video ends with it." },
].slice(0, clipRule().pictures ?? 2);
// The shape of the list that is nearest to a picture.
function nearestRatio(w, h) {
  const want = Math.abs(Math.log(w / h)), off = (r) => { const [a, b] = r.split(":").map(Number); return Math.abs(Math.log(a / b) - want); };
  return [...RATIOS].sort((a, b) => off(a) - off(b))[0];
}
// A picture of another shape than the video is cut in the middle: a square portrait in 16:9 lost the top of the head (user, 2027-01-01).
const clipShapes = {}; // the sides of the pictures given, by their key
function clipCut() {
  const { w, h } = outputSize();
  for (const { key } of clipPictures()) {
    const p = S()[key] && clipShapes[key];
    if (!p) continue;
    const k = (p.w / p.h) / (w / h); // below 1 the picture is taller than the video
    if (Math.min(k, 1 / k) > 0.88) continue; // the nearest shape of the list may cut as much as this
    const r = nearestRatio(p.w, p.h), shape = p.h > p.w ? r.split(":").reverse().join(":") : r;
    return t(k < 1 ? "The top and the bottom of the picture will be cut off. To keep all of it, choose {shape} in Shape." : "The sides of the picture will be cut off. To keep all of it, choose {shape} in Shape.").replace("{shape}", shape);
  }
  return "";
}
// The first picture given brings its shape.
function setClipPicture(key, dataURL) {
  const s = S(), only = !s.clipFirst && !s.clipLast;
  return loadImage(dataURL).then((img) => {
    clipShapes[key] = { w: img.width, h: img.height };
    s[key] = dataURL;
    if (!only) return;
    Object.assign(s, { ratio: nearestRatio(img.width, img.height), portrait: img.height > img.width, custom: null });
  });
}
const pickClipPicture = (key) => pickFile((d) => setClipPicture(key, d), CLIP_SIDE);
const useResultInVideo = () => { if (hasResult()) setClipPicture("clipFirst", $result().toDataURL("image/png")); };

// The time grows with the tokens: the area by the number of frames. Both parts are learned from the videos made on this PC.
const clipKey = (w, part) => `${HW().key || "cpu"}|${speedId(model(), w)}|${weightName(w)}|video ${part}`;
function clipParts(o = {}) {
  const { w, h } = o.size || outputSize(), wt = o.weights || weightsOf(), steps = o.steps || Number(S().steps) || 1, scale = o.scale ?? hiresScale();
  const mult = (w * h * (((o.frames || clipFrames()) - 1) / clipRule().step + 1) * ((o.cfg ?? S().cfg) > 1 ? 2 : 1)) / 1e6;
  // With pictures a step takes twice as long (home, RTX 5060: 11.6 against 5.2 s), so those videos are learned apart.
  const given = clipPictures().some((p) => S()[p.key]) ? " with pictures" : "", keys = [clipKey(wt, `step${given}`), clipKey(wt, `rest${given}${clipFast() ? " fast" : ""}`)];
  const [step, rest] = keys.map(learnedValue);
  // With the upscaler the first steps are made at a smaller size: big = how many times a step of the second pass is longer.
  // A model in two files counts twice as well: its two passes are of one size.
  const two = halves() ? o.halfSteps || S().halfSteps : null;
  const more = two ? two[1] : scale ? hiresRule().sigmas.length - 1 : 0, big = (scale || 1) ** 2, full = (step || 0) * mult;
  return { two: !!two, steps: two ? two[0] : steps, more, big, perStep: full / big, moreStep: full, before: 0, decode: (rest || 0) * mult + more * full, rest: (rest || 0) * mult, mult, size: [w, h], unknown: step == null, rough: false, keys };
}

async function makeVideo() {
  const s = S();
  if (s.ffmpegCard) return say("warn", t("Videos need FFmpeg, a free program of its own. It is not on this PC yet."));
  freshRun();
  Object.assign(s, { running: true, progress: 0, progressText: "" });
  // Everything the job needs, as it is now: the person may change the settings while it runs.
  const { w, h } = outputSize(), count = Number(s.count) || 1, est = clipParts(), want = engineFiles(),
    pictures = [s.clipFirst, s.clipLast].map((x, i) => (i < clipPictures().length ? x : ""));
  const { prompt, negative } = styledPrompt();
  const job = {
    mode: "video", prompt, negative, width: w, height: h, steps: Number(s.steps) || 1, cfg: Number(s.cfg) || 1, sampler: s.sampler, scheduler: s.scheduler,
    frames: clipFrames(), fps: clipRule().fps, mute: !s.clipSound || !clipHasSound(), preview: s.livePreview, loras: jobLoras(), guidance: guidanceNow(), ...jobOptions(),
    ...(halves() ? { steps: s.halfSteps[1], high_steps: s.halfSteps[0] } : {}), ...(clipRule().tile ? { tile: clipRule().tile } : {}),
    ...(hiresOn() ? { hires_sigmas: hiresRule().sigmas, hires_scale: hiresScale() } : {}),
    vae_tiling: s.vaeTiling || !(HW().vramGB >= 16), // whole, even a short video needs more memory than the model
  };
  const about = { mode: "video", prompt: s.prompt, finalPrompt: prompt, model: modelName(), weights: weightName(), steps: job.steps + (job.high_steps || 0), highSteps: job.high_steps, cfg: job.cfg, sampler: job.sampler, scheduler: job.scheduler,
    size: `${w}x${h}`, frames: job.frames, fps: job.fps, ...(hiresOn() ? { upscaler: baseName(hiresPart(hiresScale()).file).replace(/\.safetensors$/i, ""), upscaleBy: hiresScale() } : {}),
    loras: job.loras.map((l) => `${l.path}:${l.multiplier}${l.is_high_noise ? ":high" : ""}`) };
  $("placeholder").hidden = true;
  $result().hidden = false;
  try {
    await useFiles(want);
    const [first, last] = await Promise.all(pictures.map(async (x) => (x ? coverAt(await loadImage(x), w, h).toDataURL("image/png") : "")));
    for (let n = 0; n < count && !run.stop; n++) {
      run.skip = false;
      const seed = (Number(s.seed) || 0) + (s.seedMode === "fixed" ? n : 0);
      const { id } = await api("POST", "/api/generate/video", { ...job, seed, init_image: first, end_image: last, parameters: parametersText({ ...about, seed }, negative) });
      if (await followMade(id, { n, count, est })) nextSeed();
    }
  } catch (e) {
    sayError(t("Generation failed"), fileFault(e) || attentionFault(e) || e);
  } finally {
    madeEnd();
  }
}
function madeEnd() {
  currentJob = "";
  Object.assign(S(), { running: false, progressText: "" });
  if (gallery[active]) showFromGallery(active);
  else emptyStage();
}
// Follows a video to its end; true: it is there. est: the expected times and the size.
async function followMade(id, { n = 0, count = 1, est = null } = {}) {
  const s = S(), head = `${t("Video")}${count > 1 ? ` ${n + 1}/${count}` : ""}`;
  let job, first = null, last = null, shown = "", lost = 0, pass = 0, half = 0; // half: s/step of the pass before the upscaler
  currentJob = id;
  if (run.stop || run.skip) cancelJob();
  for (;;) {
    await sleep(1000);
    try {
      job = await api("GET", `/api/jobs/${id}`);
      lost = 0;
    } catch (e) {
      if (++lost > 20) throw e; // it takes long: a short break of the network does not end it
      continue;
    }
    if (["completed", "failed", "cancelled"].includes(job.status)) break;
    job.step = job.step || 0; // the program leaves a zero out
    if (job.preview && job.preview !== shown && s.livePreview) {
      shown = job.preview;
      await drawDataURL($result(), job.preview, ...(est ? est.size : []));
    }
    if (job.steps && job.pass > (pass || job.pass)) { // the second pass, at the full size
      half = last && last.step > first.step ? (last.elapsed - first.elapsed) / (last.step - first.step) : 0;
      first = last = null;
    }
    if (job.steps) pass = job.pass || 0;
    const second = pass > 1;
    if (job.step >= 1 && (!last || job.step > last.step)) { last = { step: job.step, elapsed: job.elapsed }; first = first || last; }
    if (job.steps) {
      const more = est ? est.more : 0, done = second ? est ? est.steps + est.big * job.step : job.step : job.step;
      s.progress = ((n + Math.min(1, done / (est && more ? est.steps + est.big * more : job.steps))) / count) * 100;
    }
    if (run.stop || run.skip) continue;
    const rate = last && last.step > first.step ? (last.elapsed - first.elapsed) / (last.step - first.step) : !est ? 0 : second ? est.big * half || est.moreStep : est.perStep;
    const after = !est ? 0 : est.more && !second ? est.rest + est.big * rate * est.more : est.rest;
    const stage = { conditioning: "encoding the prompt…", vae_encode: "encoding the picture…", vae_decode: "decoding…", encoding: "saving the video…", saving: "saving the video…" }[job.stage];
    if (job.status === "queued") s.progressText = `${head} · ${t("in queue")}`;
    else if (job.steps) {
      const left = rate && Math.max(0, (job.steps - job.step) * rate - (last ? job.elapsed - last.elapsed : 0)) + after;
      s.progressText = `${head} · ${est && est.two ? `${t(HALF_NAME[second ? 1 : 0])} · ` : second ? `${t("Upscaler")}${est ? ` ×${Math.sqrt(est.big)}` : ""} · ` : ""}${t("step")} ${job.step}/${job.steps} · ${left > 1 ? t("{time} left").replace("{time}", `~${fmtTime(left)}`) : `${Math.round(job.elapsed || 0)} s`}`; // decoding takes longer than nothing: no "1 s left" for a minute
    } else if (stage || !first) s.progressText = `${head} · ${t(stage || "loading models…")} · ${Math.round(job.elapsed || 0)} s`;
  }
  currentJob = "";
  if (run.now) await afterStop();
  if (job.status === "failed") {
    if (job.restarted) await engineBack();
    throw new Error(job.out_of_vram ? t("Not enough memory for this video: choose a smaller size or a shorter one.") : job.crashed ? t("The engine stopped unexpectedly and has been restarted.") : job.error);
  }
  if (job.status !== "completed") return false;
  if (est && !est.resumed && last && last.step > first.step) {
    const perStep = (last.elapsed - first.elapsed) / (last.step - first.step);
    const more = pass > 1 ? est.more : 0, first8 = more ? half || perStep / est.big : perStep, rest = Math.max(0, job.seconds - first8 * est.steps - perStep * more);
    learnValue(est.keys[0], perStep / est.mult);
    learnValue(est.keys[1], rest / est.mult);
    Object.assign(est, { perStep: first8, moreStep: perStep, rest, decode: rest + perStep * more }); // for the next one of this job
  }
  await addVideo(job);
  loraNote(job);
  return true;
}
// The page was opened again while a video is being made.
async function resumeMade(id) {
  const s = S();
  if (s.dockOnly || s.running) return;
  freshRun();
  Object.assign(s, { running: true, progress: 0, progressText: "" });
  $("placeholder").hidden = true;
  $result().hidden = false;
  try {
    // The settings of the video itself: the ones on the page may be others by now.
    const p = readParameters((await api("GET", `/api/jobs/${id}`)).parameters), [w, h] = (p.size || "").split("x").map(Number);
    const est = w > 0 && h > 0 && makesVideo() ? clipParts({ size: { w, h }, frames: p.frames, steps: p.steps, halfSteps: p.highSteps ? [p.highSteps, p.steps - p.highSteps] : undefined, cfg: p.cfg, scale: hiresRule() && p.upscaleBy || 0 }) : null;
    await followMade(id, { est: est && Object.assign(est, { resumed: true }) });
  } catch (e) { sayError(t("Generation failed"), e); } finally { madeEnd(); }
}

// ====================================================================== Upscale
// Any picture made larger: ESRGAN and MoSR nets of upscale_models, or SeedVR2 and RelayVSR from diffusion_models with their VAE. The engine
// tells by itself which files it reads, so the list has no others (user, 2026-12-25: a tab of its own, only file and size).
const UPSCALERS = [
  { id: "x4plus", name: "Real-ESRGAN x4plus", page: "https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0" },
  { id: "anime6b", name: "Real-ESRGAN x4plus anime 6B", page: "https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4" },
  { id: "mosr", name: "4xNomos2 hq MoSR", page: "https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_mosr" },
  { id: "seedvr2", name: "SeedVR2 3B", page: "https://huggingface.co/Comfy-Org/SeedVR2" },
  { id: "relayvsr", name: "RelayVSR ×2", page: "https://huggingface.co/lightx2v/RelayVSR_X2" },
];
const UP_MAX = 4096; // the longest side of the result (internal/api/upscale.go)
const UP_VIDEO_MAX = 1920; // the same of a video (internal/api/video.go)
const UP_INPUT_SIDE = UP_MAX / 2; // a larger photo is made smaller first, so that ×2 is always possible
// The models of diffusion_models have a VAE of their own each: it is put in by itself, the row in the tab shows which (user, 2026-12-25).
const upVAEKind = () => { const k = PICK.up.cur().upscale || ""; return k === "seedvr2" || k.startsWith("relayvsr") ? `${k}_vae` : ""; };
// Videos are enlarged by RelayVSR: it looks at 16 frames together, so nothing flickers. With one such file there is nothing to choose.
const onVideo = () => S().mode === "upscale" && curSub() === "Video";
const upInput = () => S()[onVideo() ? "vidInput" : "upInput"];
const upClip = () => (upInput() || {}).video || null;
const forVideo = (f) => /^relayvsr_x\d$/.test(f.upscale || "");
// A video can also be cut and changed in speed, frames and sound without a model: seconds instead of hours (user, 2026-12-25).
const NO_MODEL = "-"; // in vidFile
const PLAIN = { file: "", have: true, gb: 0, plain: true };
function upFile() {
  if (onVideo() && S().vidFile === NO_MODEL) return PLAIN;
  const all = inFolder("upscale_models").filter((f) => !onVideo() || forVideo(f));
  return all.find((f) => f.file === S()[onVideo() ? "vidFile" : "upFile"]) || (onVideo() && all.length === 1 && all[0]) || NO_PART;
}
// The Video tab has the VAE row before a model is there too.
const upVAEFits = (f) => (upVAEKind() ? f.upscale === upVAEKind() : onVideo() && /^relayvsr_x\d_vae$/.test(f.upscale || ""));
const upVAE = () => { const all = offered("upvae"); return all.find((f) => f.file === S().upVae) || all[0]; };
// RelayVSR has a model for each factor: "relayvsr_x2" makes ×2 only.
const upOnly = () => Number((/_x(\d)$/.exec(PICK.up.cur().upscale || "") || [])[1]) || 0;
const upFits = (k) => { const p = upInput(); return !p || (onVideo() && k === 1) || Math.max(p.w, p.h) * k <= (onVideo() ? UP_VIDEO_MAX : UP_MAX); };
// A picture: the sizes a net makes. A video also ×1 and ×1.5: it is made smaller first, so that the net ends at that size.
// ×1 cleans it; ×1.5 takes our own 1280x704 to the largest size there is, 1920x1056.
const upSteps = () => (upFile().plain ? [1] : onVideo() ? [1, 1.5, 2, 4].filter((k) => k <= (upOnly() || 2)) : [2, 4].filter((k) => !upOnly() || k === upOnly()));
const upScales = () => upSteps().filter(upFits);
const upScale = () => { const k = S()[onVideo() ? "vidScale" : "upScale"]; return upScales().includes(k) ? k : onVideo() ? 1 : upOnly() || 2; };
const upSize = () => { // as videoSize() of internal/api/video.go
  const p = upInput(), k = upScale();
  if (!onVideo()) return [p.w * k, p.h * k];
  const long = Math.max(p.w, p.h) * k, cut = long > UP_VIDEO_MAX && !upFile().plain ? UP_VIDEO_MAX / long : 1;
  return [p.w, p.h].map((v) => Math.max(2, Math.floor(Math.floor(v * k * cut) / 2) * 2));
};
const upSizeText = () => { const p = upInput(); return p ? `${p.w}×${p.h} → ${upSize().join("×")}` : ""; };
const upLimit = () => onVideo() && upFile().plain ? "" : `≤ ${onVideo() ? UP_VIDEO_MAX : UP_MAX} px`;
const upscaleSummary = () => [PICK.up.cur().have ? pickText("up") : t("Choose a file…"), upSizeText() || t(onVideo() ? "Add a video first." : "Add an input image first.")].join(" · ");
const upHint = () => t(upBetween() ? "The missing frames are drawn from the ones beside them: fast motion may smear." : upFile().plain ? "Only the part, the speed, the frames and the sound change: it takes seconds." : onVideo() ? "×1 keeps the size and cleans a blurred or compressed video; a sharp one gets no better." : upVAEKind() ? "This model draws small details anew: slower, and it needs more memory." : "Makes the picture larger and sharper; nothing new is drawn.");
function setUpInput(image, params = null) {
  return loadImage(image).then((img) => { S().upInput = { image, w: img.width, h: img.height, params }; });
}
// The button under a finished picture, in the strip and in the menu of the right button.
async function toUpscale(idx) {
  const p = picAt(idx);
  if (!p || p.video) return;
  if (idx === "shown") closePictures();
  if ($("viewer").open) $("viewer").close();
  await setUpInput(toDataURL(p.canvas, UP_INPUT_SIDE), p.params);
  S().settingsOpen = S().helpOpen = false;
  upTab("Image");
}
function upTab(tab) {
  S().sub.upscale = tab;
  S().mode = "upscale";
}
// Stopped before the first picture: the empty field says again what comes here.
function emptyStage() {
  if (S().hasResult) return;
  $result().hidden = true;
  $("placeholder").hidden = false;
}
const enlargeShown = () => S().hasResult && !S().videoOn && !S().running && !["quant", "upscale"].includes(S().mode);

async function runUpscale() {
  const s = S(), file = PICK.up.cur(), input = upInput(), scale = upScale(), big = !!upVAEKind(), vae = big && upVAE();
  if (!file.have) return offered("up").length ? say("warn", t("Choose a file that enlarges the picture first.")) : void (s.getParts = [{ role: "Upscaler" }]);
  if (!input) return say("warn", t(onVideo() ? "Add a video first." : "Add an input image first."));
  if (input.video) return runVideo();
  if (big && !vae) return say("bad", t("This model needs its own VAE: put it into models/vae."));
  if (!upFits(scale)) return say("bad", t("The result can be at most 4096 pixels long"));
  if (!engineReady() && (s.engine.status !== "off" || sdcppNeeded())) return; // the line at the top says why
  freshRun();
  Object.assign(s, { running: true, progress: 0, progressText: t("loading models…") });
  $("placeholder").hidden = true;
  const canvas = $result();
  canvas.hidden = false;
  try {
    // The nets are small and work beside the image model. SeedVR2 and RelayVSR are as large as one: it gets the memory for itself, and the
    // image model is loaded again for the next picture.
    if (big || !engineReady()) await useFiles(NO_FILES);
    await drawDataURL(canvas, input.image);
    const { id } = await api("POST", "/api/upscale", { image: input.image, kind: big ? "diffusion_models" : "upscale_models", file: file.file, vae: big ? vae.file : "", scale });
    currentJob = id;
    if (run.stop || run.skip) cancelJob();
    let job, first = null;
    for (;;) {
      await sleep(700);
      job = await api("GET", `/api/jobs/${id}`);
      if (["completed", "failed", "cancelled"].includes(job.status)) break;
      if (run.stop || run.skip) continue;
      const done = job.part || 0;
      if (!big && done && !first) first = { done, elapsed: job.elapsed };
      const rate = first && done > first.done ? (job.elapsed - first.elapsed) / (done - first.done) : 0;
      if (!big && job.parts) s.progress = (done / job.parts) * 100;
      const stage = { loading: t("loading models…"), vae_encode: t("encoding the picture…"), vae_decode: t("decoding…") }[job.stage] || t("enlarging the picture…");
      s.progressText = [stage, job.parts && `${done}/${job.parts}`, rate && done < job.parts ? t("{time} left").replace("{time}", `~${fmtTime(rate * (job.parts - done))}`) : `${Math.round(job.elapsed || 0)} s`].filter(Boolean).join(" · ");
    }
    currentJob = "";
    if (run.now) await afterStop();
    if (job.status === "failed") throw await jobError(job, input.w * scale, input.h * scale);
    if (job.status !== "completed" || !job.images || !job.images.length) return;
    const before = document.createElement("canvas");
    await drawDataURL(before, input.image);
    await drawDataURL(canvas, job.images[0]);
    const params = Object.assign({}, input.params, { mode: "upscale", size: `${canvas.width}x${canvas.height}`, seconds: job.seconds,
      upscaler: baseName(file.file).replace(/\.(safetensors|pth)$/i, ""), upscaleBy: scale });
    delete params.file;
    params.file = await savePicture(canvas, params, params.negative);
    s.comparePos = 50;
    addToGallery(canvas, params, "", before);
  } catch (e) {
    sayError(t("Upscale failed"), e);
  } finally {
    currentJob = "";
    s.running = false;
    s.progressText = "";
    if (gallery[active]) showFromGallery(active);
    else emptyStage();
  }
}

// ---- Videos. The Go server cuts them into frames with FFmpeg and enlarges the chosen part 16 frames at a time (/api/video).
const VIDEO_FILE = /\.(mp4|m4v|mov|mkv|webm|avi|mpg|mpeg|ts|m2ts|mts|flv|wmv|3gp|ogv)$/i;
const upDuration = () => (upClip() || {}).duration || 0;
const clock = (sec) => { const s = Math.max(0, sec || 0), m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; };
const frameURL = (id, at) => `/api/video/${id}/frame?t=${Number(at || 0).toFixed(2)}`;
function pickUpInput() {
  const inp = document.createElement("input");
  inp.type = "file";
  inp.accept = onVideo() ? "video/*,.mkv,.avi,.ts,.m2ts,.mts,.flv,.wmv" : "image/*";
  inp.onchange = () => takeUpFile(inp.files[0]);
  inp.click();
}
function takeUpFile(file) {
  if (!file) return;
  // A file dropped on the other tab opens its own.
  if (file.type.startsWith("video/") || VIDEO_FILE.test(file.name)) {
    upTab("Video");
    return takeVideo(file);
  }
  upTab("Image");
  readFile(file, setUpInput, UP_INPUT_SIDE);
}
let waitingVideo = null; // the file that waits for FFmpeg
// The Video tab says at once that FFmpeg is missing, not after a file was chosen.
async function checkFFmpeg() {
  const st = await api("GET", "/api/video").catch(() => null);
  if (!st || st.ffmpeg || S().ffmpegCard) return;
  S().ffmpegCard = { offer: st.offer || null, download: st.download };
  if (st.download.state === "downloading") watchFFmpeg();
}
async function takeVideo(file) {
  const s = S();
  if (s.upBusy || s.running) return;
  s.upBusy = true;
  try {
    const st = await api("GET", "/api/video");
    if (!st.ffmpeg) {
      waitingVideo = file;
      s.ffmpegCard = { offer: st.offer || null, download: st.download };
      if (st.download.state === "downloading") watchFFmpeg();
      return;
    }
    const r = await fetch(`/api/video?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file }).catch(() => { throw new Error(t(GONE)); });
    const v = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(v.error || `${r.status} ${r.statusText}`);
    openVideo(v);
  } catch (e) {
    sayError(file.name, e);
  } finally {
    s.upBusy = false;
  }
}
function openVideo(v) {
  Object.assign(S(), { vidInput: { image: frameURL(v.id, 0), w: v.width, h: v.height, video: { id: v.id, name: v.name, fps: v.fps, duration: v.duration, audio: v.audio, plays: v.plays } },
    upFrom: 0, upTo: v.duration, vidMute: false });
}
async function getFFmpeg() {
  try {
    await api("POST", "/api/video/ffmpeg");
    watchFFmpeg();
  } catch (e) {
    sayError(t("Download failed"), e);
  }
}
async function watchFFmpeg() {
  for (;;) {
    const st = await api("GET", "/api/video").catch(() => null);
    if (!S().ffmpegCard) return;
    if (st) {
      S().ffmpegCard.download = st.download;
      if (st.ffmpeg) break;
      if (st.download.state === "failed") return sayError(t("Download failed"), new Error(st.download.error));
    }
    await sleep(700);
  }
  S().ffmpegCard = null;
  const file = waitingVideo;
  waitingVideo = null;
  if (file) takeVideo(file);
}
const upLen = () => { const v = upClip(); return v ? Math.max(1 / v.fps, Math.min(S().upTo, v.duration) - S().upFrom) : 0; };
// "1:05.5" or "65.5", also with a comma.
function readClock(text) {
  const parts = String(text).trim().replace(",", ".").split(":").map((x) => (x.trim() === "" ? NaN : Number(x)));
  return parts.reduce((sum, x) => sum * 60 + x, 0);
}
// Moves one end of the part; the ends never cross. The picture shows the frame at the end that moves.
let partTimer = 0;
function upSetPart(end, sec) {
  const s = S(), all = upDuration(), gap = Math.min(0.1, all);
  if (!all || !isFinite(sec)) return;
  const at = end === "upFrom" ? Math.max(0, Math.min(sec, s.upTo - gap)) : Math.min(all, Math.max(sec, s.upFrom + gap));
  stopPart();
  s[end] = at === all ? all : Math.round(at * 100) / 100;
  clearTimeout(partTimer);
  partTimer = setTimeout(() => upShowFrame(end === "upFrom" ? s.upFrom : Math.max(s.upFrom, s.upTo - 1.5 / upClip().fps)), 150);
}
// ---- The video played in its own field, from From (or a click on the bar) to its end, at the chosen speed and with the sound the
// result will have. From here / To here set the ends meanwhile, so nobody has to guess the times (user, 2026-12-25).
// A click on the picture plays and pauses it.
const upFieldText = () => (upClip() ? (S().partOn && !S().partPaused ? "Pause" : "Play") : onVideo() ? "Drop a video here or click to choose" : "Drop an image here or click to choose");
let part = null; // { shift }: where in the source the file being played begins
function stopPart() {
  if (!part) return;
  if (!part.ready && part.said) unsay();
  part = null;
  Object.assign(S(), { partOn: false, partPaused: false });
  const el = $("partVideo");
  el.pause();
  Object.assign(el, { ontimeupdate: null, onloadedmetadata: null, onloadeddata: null, onseeked: null, onerror: null });
  el.removeAttribute("src");
  el.load();
}
async function playPart(at) {
  const s = S(), v = upClip(), el = $("partVideo"), jump = at !== undefined;
  if (!v || s.running) return;
  if (part && part.ready && (!jump || v.plays)) {
    if (jump) el.currentTime = at;
    s.partPaused = !jump && !s.partPaused;
    return void (s.partPaused ? el.pause() : el.play().catch(() => stopPart()));
  }
  if (part && !jump) return; // still being opened
  stopPart();
  if (s.playing) toggleClip(); // not two videos at once
  // One that browsers do not play is converted while it plays, from this moment on.
  const from = jump ? at : s.upFrom, mine = (part = { shift: v.plays ? 0 : from, said: !v.plays });
  if (mine.said) say("info", t("preparing the video for the browser…"));
  Object.assign(s, { partPaused: false, partAt: from });
  try {
    await new Promise((ok, no) => {
      el.onerror = () => no(new Error(t("The browser cannot show this video")));
      if (v.plays) Object.assign(el, { onseeked: ok, onloadedmetadata: () => { el.currentTime = Math.max(0.001, from); } });
      else el.onloadeddata = ok;
      el.src = `/api/video/${v.id}/play` + (v.plays ? "" : `?from=${from}`);
    });
    if (part !== mine) return;
    if (mine.said) unsay();
    Object.assign(el, { playbackRate: s.vidSpeed, muted: s.vidMute });
    mine.ready = s.partOn = true;
    await el.play();
  } catch (e) {
    if (part !== mine) return; // stopped meanwhile
    stopPart();
    return sayError("", e);
  }
  const check = () => {
    if (part !== mine) return;
    if (s.running || !onVideo() || upClip() !== v) return stopPart();
    Object.assign(el, { playbackRate: s.vidSpeed, muted: s.vidMute }); // also when changed meanwhile
    s.partAt = Math.min(v.duration, el.currentTime + mine.shift);
    if (el.ended) upShowFrame(); // back to the start of the part, ready to be played again
  };
  el.ontimeupdate = check; // the only one that works while the page is hidden
  const step = () => { check(); if (part === mine) requestAnimationFrame(step); };
  step();
}
// From here / To here: the end goes to the moment on the screen and the video plays on. Behind the other end, the part moves there as it is.
function upPartHere(end) {
  const s = S(), all = upDuration(), len = upLen(), at = Math.round(s.partAt * 100) / 100, gap = Math.min(0.1, all);
  if (!s.partOn) return;
  if (end === "upFrom") Object.assign(s, { upFrom: Math.min(at, all - gap), upTo: at < s.upTo - gap ? s.upTo : Math.min(all, at + len) });
  else Object.assign(s, { upTo: Math.max(at, gap), upFrom: at > s.upFrom + gap ? s.upFrom : Math.max(0, at - len) });
}
// A click on the bar plays from there. The handles are 10 pixels wide, so the bar begins 5 pixels inside.
function upBarClick(e) {
  const r = e.currentTarget.getBoundingClientRect(), all = upDuration();
  if (all) playPart(Math.max(0, Math.min(all - 0.2, ((e.clientX - r.left - 5) / (r.width - 10)) * all)));
}
const upPartStyle = () => { const all = upDuration(); return all ? `--a:${S().upFrom / all};--b:${S().upTo / all}` : "--a:0;--b:1"; };
const VIDEO_SPEEDS = [0.5, 1, 2];
const SOUND_AS = ["mp3", "m4a", "wav", "flac"]; // SoundFormats of internal/video/ffmpeg.go
const VIDEO_FPS = [0, 24, 30, 48, 60];
// As Time() of internal/video/ffmpeg.go: the rate of the enlarged frames and, when it is higher, the rate of the result.
function upTiming() {
  const src = upClip().fps, play = src * S().vidSpeed, out = S().vidFPS || src;
  if (Math.abs(out / play - 1) < 0.02) return { play, out: play };
  return { play: Math.min(play, out), out };
}
const upLasts = () => upLen() / S().vidSpeed;
const upFrames = () => Math.max(1, Math.round(upLasts() * upTiming().play));
const upBetween = () => !!upClip() && upTiming().out > upTiming().play;
// The browser saves the file: the program may run on another PC.
function saveSound() {
  const s = S(), v = upClip();
  if (!v) return say("warn", t("Add a video first."));
  if (!v.audio) return say("warn", t("This video has no sound."));
  const a = document.createElement("a");
  a.href = `/api/video/${v.id}/sound?from=${s.upFrom}&to=${s.upFrom + upLen()}&speed=${s.vidSpeed}&format=${s.soundAs}`;
  a.download = "";
  a.click();
}
const upShowFrame = (at = S().upFrom) => { stopPart(); const v = upClip(); if (v) S().vidInput.image = frameURL(v.id, at); };
// What a frame takes on this PC is learned from every video: seconds for a million pixels of the result.
const upSpeedKey = () => `${((S().sdcppBuild || {}).backend || (S().sdcpp || {}).build || "")}|${PICK.up.cur().file}`;
function upTimeText() {
  const later = upFile().plain ? "" : t("the time is known after the first 16 frames");
  if (!upClip()) return later;
  const rate = S().upSpeed[upSpeedKey()], [w, h] = upSize();
  return `${[t("{n} frames").replace("{n}", upFrames()), rate ? `~${fmtTime((rate * upFrames() * w * h) / 1e6)}` : later].filter(Boolean).join(" · ")} → ${clock(upLasts())}, ${Math.round(upTiming().out * 10) / 10} FPS`;
}
async function runVideo() {
  // Read before the first wait: the person may go to another tab meanwhile.
  const s = S(), v = upClip(), key = upSpeedKey(), plain = !!upFile().plain, vae = plain ? { file: "" } : upVAE();
  const job = { file: PICK.up.cur().file, vae: vae && vae.file, from: s.upFrom, to: s.upFrom + upLen(), scale: upScale(), speed: s.vidSpeed, fps: s.vidFPS, mute: s.vidMute };
  if (!vae) return say("bad", t("This model needs its own VAE: put it into models/vae."));
  if (!plain && !engineReady() && (s.engine.status !== "off" || sdcppNeeded())) return; // the line at the top says why
  freshRun();
  Object.assign(s, { running: true, progress: 0, progressText: plain ? t("working on the video…") : t("loading models…") });
  try {
    if (!plain) await useFiles(NO_FILES);
    if (run.stop || run.skip) return;
    await api("POST", `/api/video/${v.id}/upscale`, job);
    await followVideo(v.id, key);
  } catch (e) {
    sayError(t("Upscale failed"), e);
  } finally {
    s.running = false;
    s.progressText = "";
    if (gallery[active]) showFromGallery(active);
    else emptyStage();
  }
}
// Also for a page that was opened again while the video is still being made.
async function followVideo(id, key) {
  const s = S();
  let job, asked = false, lost = 0;
  $("placeholder").hidden = true;
  $result().hidden = false;
  drawDataURL($result(), frameURL(id, s.upFrom)).catch(() => {});
  for (;;) {
    if ((run.stop || run.skip) && !asked) {
      asked = true;
      s.progressText = t("stopping at the end of the step…");
      await api("POST", `/api/video/${id}/cancel`).catch(() => {});
    }
    try {
      const st = await api("GET", "/api/video");
      if (!st.video || st.video.id !== id || !st.video.job) throw Object.assign(new Error(t("Upscale failed")), { gone: true });
      job = st.video.job;
      lost = 0;
    } catch (e) {
      if (e.gone || ++lost > 20) throw e; // a video takes long: a short break of the network does not end it
      await sleep(1500);
      continue;
    }
    if (job.status !== "running") break;
    s.progress = (job.done / job.frames) * 100;
    // The first part also loads the model, so the time left is counted from the others as soon as there is one.
    const n = job.done - job.first_done, rate = n > 0 ? (job.seconds - job.first_took) / n : job.done ? job.first_took / job.done : 0;
    if (!asked && job.done >= job.frames) s.progressText = t("finishing the video…"); // the frames between, the sound
    else if (!asked) s.progressText = [t(job.model ? "enlarging the video…" : "working on the video…"), `${job.done}/${job.frames}`,
      rate && job.done < job.frames ? t("{time} left").replace("{time}", `~${fmtTime(Math.max(1, job.first_took + rate * (job.frames - job.first_done) - job.seconds))}`) : `${Math.round(job.seconds)} s`].join(" · ");
    await sleep(1000);
  }
  if (run.now) await afterStop();
  if (job.done) s.upSpeed = Object.assign({}, s.upSpeed, { [key]: job.seconds / job.done / ((job.width * job.height) / 1e6) });
  if (job.path) {
    s.comparePos = 50;
    await addVideo(job, job.has_before ? `/api/video/${id}/before?t=${Date.now()}` : "");
  }
  if (job.status === "failed") throw new Error(job.out_of_vram ? t("Not enough memory on the graphics card.") : job.error);
  if (job.status === "cancelled" && job.path) say("info", t("Stopped. The finished part is saved."));
}
// A finished video, already saved by the program, on the stage and in the strip.
async function addVideo(job, before = "") {
  const s = S(), params = Object.assign(readParameters(job.parameters), { seconds: Math.round(job.seconds), file: job.path });
  const video = { after: picURL({ file: job.picture, time: new Date().toISOString() }, "file"), before };
  s.picTotal++;
  s.picDays[today()] = (s.picDays[today()] || 0) + 1;
  const frame = await firstFrame(video.after).catch(() => thumbFrame(job.picture, params.size)); // the video is saved: it always gets into the strip
  addToGallery(frame, params, "", before ? await firstFrame(before).catch(() => null) : null, video);
}
// Chrome does not load a video while its tab is in the background, and the page stood at "saving the video" (home,
// 2026-12-28; Chrome 159: no answer in 8 s in a hidden tab, 8 ms after the return): the wait has an end, and a second try.
const VIDEO_WAIT = 6000;
function loadVideo(src, tries = 2) {
  const v = document.createElement("video");
  return new Promise((ok, no) => {
    const bad = () => no(new Error(t("The browser cannot show this video")));
    const timer = setTimeout(() => {
      dropVideo(v);
      if (tries > 1) loadVideo(src, tries - 1).then(ok, no);
      else bad();
    }, VIDEO_WAIT);
    v.onloadeddata = () => { clearTimeout(timer); ok(v); };
    v.onerror = () => { clearTimeout(timer); bad(); };
    Object.assign(v, { loop: true, playsInline: true, preload: "auto", src });
  });
}
function dropVideo(v) { // gives its decoder and its connection back
  Object.assign(v, { onloadeddata: null, onerror: null });
  v.pause();
  v.removeAttribute("src");
  v.load();
}
function drawFrame(canvas, v) {
  if (canvas.width !== v.videoWidth || canvas.height !== v.videoHeight) Object.assign(canvas, { width: v.videoWidth, height: v.videoHeight });
  canvas.getContext("2d").drawImage(v, 0, 0);
  return canvas;
}
const firstFrame = async (src) => document.hidden ? Promise.reject(new Error("the tab is in the background")) : loadVideo(src).then((v) => { const c = drawFrame(document.createElement("canvas"), v); dropVideo(v); return c; });
// The small picture of a video that the program makes itself, at the size of the video.
async function thumbFrame(file, size) {
  const small = await savedThumb({ file, time: new Date().toISOString() }), [w, h] = (size || "").split("x").map(Number);
  if (!w || !h) return small;
  const c = Object.assign(document.createElement("canvas"), { width: w, height: h });
  c.getContext("2d").drawImage(small, 0, 0, w, h);
  return c;
}
// The open page finds a video it does not know: another page put it in, or this one was opened again.
async function resumeVideo() {
  const s = S(), v = s.dockOnly || s.running ? null : (await api("GET", "/api/video").catch(() => ({}))).video;
  if (!v || s.running) return;
  const going = v.job && v.job.status === "running";
  if (!going && s.vidInput) return;
  openVideo(v);
  if (!going) return;
  upTab("Video");
  Object.assign(s, { upFrom: v.job.from, upTo: v.job.to, vidSpeed: v.job.speed, vidFPS: v.job.fps, vidMute: v.job.mute, vidFile: v.job.model || NO_MODEL, vidScale: v.job.scale, running: true });
  upShowFrame();
  freshRun();
  followVideo(v.id, upSpeedKey()).catch((e) => sayError(t("Upscale failed"), e)).finally(() => {
    Object.assign(s, { running: false, progressText: "" });
    if (gallery[active]) showFromGallery(active);
    else emptyStage();
  });
}
// ---- Playing on the stage: the frames are drawn over the picture, so the line between before and after works as it does there.
let clip = null; // { item, a, b }: the result and, when it is there, the source
async function openClip(item) {
  closeClip();
  if (!item || !item.video) return;
  const mine = (clip = { item });
  S().videoOn = true;
  try {
    const [a, b] = await Promise.all([loadVideo(item.video.after), item.video.before ? loadVideo(item.video.before) : null]);
    if (clip !== mine || S().running) return;
    if (b) b.muted = true;
    Object.assign(mine, { a, b });
    drawFrame($result(), a);
    if (b && !item.before) { // finished while the tab was in the background
      item.before = drawFrame(document.createElement("canvas"), b);
      if (gallery[active] === item) showBefore();
    }
  } catch (e) {
    if (clip === mine && !document.hidden) sayError("", e);
  }
}
// The person comes back to a tab that finished its video in the background.
document.addEventListener("visibilitychange", () => { if (!document.hidden && clip && !clip.a && !S().running) openClip(clip.item); });
function closeClip() {
  if (clip) for (const v of [clip.a, clip.b]) if (v) dropVideo(v);
  clip = null;
  Object.assign(S(), { videoOn: false, playing: false });
}
function toggleClip() {
  const mine = clip;
  if (!mine || !mine.a) return;
  if (S().playing) { mine.a.pause(); if (mine.b) mine.b.pause(); S().playing = false; return; }
  stopPart(); // not two videos at once
  S().playing = true;
  mine.a.play().catch(() => { S().playing = false; });
  if (mine.b) mine.b.play().catch(() => {});
  const step = () => {
    if (clip !== mine || !S().playing) return;
    if (S().running || S().mode === "quant") return closeClip();
    drawFrame($result(), mine.a);
    if (mine.b) {
      if (Math.abs(mine.b.currentTime - mine.a.currentTime) > 0.06 && !mine.b.seeking) mine.b.currentTime = mine.a.currentTime;
      drawFrame($("before"), mine.b);
    }
    requestAnimationFrame(step);
  };
  step();
}
const isVideo = (file) => /\.mp4$/i.test(file || "");

// ---- Before and after: the old picture lies exactly over the new one, as wide as the line in the middle lets it.
const compareOn = () => S().compared && !S().running && S().mode !== "quant";
function showBefore() {
  const b = (gallery[active] || {}).before, c = $("before");
  S().compared = !!b;
  if (!b) return;
  c.width = b.width;
  c.height = b.height;
  c.getContext("2d").drawImage(b, 0, 0);
  requestAnimationFrame(placeBefore);
}
function placeBefore() {
  const r = $result();
  for (const el of [$("before"), $("compareBox")]) Object.assign(el.style, { left: `${r.offsetLeft}px`, top: `${r.offsetTop}px`, width: `${r.offsetWidth}px`, height: `${r.offsetHeight}px` });
}
addEventListener("DOMContentLoaded", () => { const o = new ResizeObserver(placeBefore); o.observe($result()); o.observe($("stage")); });
function compareDrag(e) {
  if (e.type === "pointerdown") e.target.setPointerCapture(e.pointerId);
  else if (!e.target.hasPointerCapture(e.pointerId)) return;
  const r = $("compareBox").getBoundingClientRect();
  S().comparePos = Math.max(0, Math.min(100, Math.round(((e.clientX - r.left) / r.width) * 1000) / 10));
}
function compareKey(e) {
  const by = { ArrowLeft: -5, ArrowRight: 5 }[e.key];
  if (!by) return;
  e.preventDefault();
  S().comparePos = Math.max(0, Math.min(100, S().comparePos + by));
}

// ---------------------------------------------------------------- gallery
const gallery = [];
let active = -1;

// Writes the picture into the output folder (outputs/<date>/ next to config.json) with its parameters inside
// the PNG, in the A1111 text form that Fooocus, ComfyUI and image viewers read. Returns the path, or "" if not saved.
// "name_int4 int4" -> "name_int4": the format is added only to a file name that does not tell it. Also for pictures
// saved before.
const oneFormat = (x) => (x || "").replace(/^(.+) (\S+)$/, (all, name, w) => (name.toLowerCase().includes(w.toLowerCase()) ? name : all));
function parametersText(p, negative) {
  const fields = [["Steps", p.steps], ["Sampler", p.sampler], ["Schedule type", p.scheduler], ["CFG scale", p.cfg],
    ["Seed", p.seed], ["Size", p.size], ["Model", p.model && oneFormat(`${p.model} ${p.weights || ""}`.trim())], ["Mode", p.mode],
    ["Denoising strength", p.strength], ["Control type", p.controlType], ["Control strength", p.controlStrength],
    ["Lora", p.loras && p.loras.length ? p.loras.join(" ") : null], ["Styles", p.styles && p.styles.length ? p.styles.join(" ") : null],
    ["High noise steps", p.highSteps], ["Frames", p.frames], ["FPS", p.fps], ["Layer", p.layer], ["Upscaler", p.upscaler], ["Upscale by", p.upscaleBy],
    ["Version", `FrugalSDCPP ${S().version || ""}`.trim()]];
  return `${p.finalPrompt || p.prompt || ""}\n` + (negative ? `Negative prompt: ${negative}\n` : "") +
    fields.filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}: ${v}`).join(", ");
}
async function savePicture(canvas, params, negative) {
  try {
    const r = await api("POST", "/api/save", {
      image: canvas.toDataURL("image/png"), parameters: parametersText(params, negative), mode: params.mode, seed: params.seed,
    });
    if (r.path) {
      S().picTotal++;
      S().picDays[today()] = (S().picDays[today()] || 0) + 1;
    }
    return r.path || "";
  } catch (e) {
    console.warn("not saved:", e);
    return "";
  }
}

// The picture becomes the input of IMG2IMG or of the open mode.
function asInput(canvas) {
  if (S().mode === "video") return setClipPicture("clipFirst", canvas.toDataURL("image/png"));
  setInput(canvas.toDataURL("image/png"));
  if (["create", "quant", "upscale"].includes(S().mode)) S().mode = "img2img";
  S().sub[S().mode] = MODE_TAB[S().mode] || "Basics";
}

// url: the picture was saved earlier and comes from the output folder (restoreGallery).
// video: { after, before } are the addresses of an enlarged video and its source.
function addToGallery(canvas, params, url = "", before = null, video = null) {
  const copy = document.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  copy.getContext("2d").drawImage(canvas, 0, 0);
  gallery.push({ canvas: copy, params, url, before, video });
  const idx = gallery.length - 1;

  const el = document.createElement("div");
  el.className = "thumb";
  el.title = Object.entries(params).map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`).join("\n");
  el.appendChild(copy);
  const actions = document.createElement("div");
  actions.className = "thumb-actions";
  const toInput = document.createElement("button");
  toInput.textContent = t("To input");
  toInput.onclick = () => asInput(copy);
  const reuse = document.createElement("button");
  reuse.textContent = t("Reuse");
  reuse.onclick = () => Object.assign(S(), { prompt: params.prompt, seedMode: "fixed", seed: params.seed });
  const enlarge = document.createElement("button");
  enlarge.textContent = t("Enlarge");
  enlarge.onclick = () => toUpscale(idx);
  if (video) {
    const open = document.createElement("button");
    open.textContent = t("Open the video");
    open.onclick = () => window.open(video.after);
    actions.append(open, ...(params.mode === "video" ? [reuse] : []));
    el.classList.add("video");
  } else actions.append(toInput, ...(params.prompt ? [reuse] : []), enlarge);
  el.appendChild(actions);
  copy.onclick = () => showFromGallery(idx);
  $("gallery").prepend(el);
  if (url) return; // the stage stays empty until the person picks one
  setActive(idx);
  S().hasResult = true;
  openClip(gallery[idx]);
}

function showFromGallery(idx) {
  const src = gallery[idx].canvas, c = $result();
  $("placeholder").hidden = true;
  c.width = src.width;
  c.height = src.height;
  c.getContext("2d").drawImage(src, 0, 0);
  c.hidden = false;
  setActive(idx);
  S().hasResult = true;
  if (!(clip && clip.item === gallery[idx] && clip.a)) openClip(gallery[idx]);
}

// ---- Pictures of the output folder (GET /api/pictures). A page opened again, or from another PC, starts with the last
// ones in the strip, and "Gallery" shows the rest (user, 2026-12-24: people who use the program over the network
// cannot open the folder). There are no accounts, so everybody sees all of them; nothing can be deleted here.
const STRIP = 12, PICS_PAGE = 60;
const picURL = (p, what) => `/api/pictures/${what}?name=${encodeURIComponent(p.file)}&t=${Date.parse(p.time)}`;
async function savedCanvas(p) {
  if (isVideo(p.file)) p.parameters = ((await api("GET", picURL(p, "info")).catch(() => ({}))).parameters || "").trimStart();
  return savedThumb(p);
}
async function savedThumb(p) {
  const img = new Image(), c = document.createElement("canvas");
  img.src = picURL(p, isVideo(p.file) ? "thumb" : "file");
  await img.decode();
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  c.getContext("2d").drawImage(img, 0, 0);
  return c;
}
// The Gallery button: how many pictures were made today, this month and this year (user, 2026-12-25).
const today = () => { const d = new Date(), two = (n) => String(n).padStart(2, "0"); return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`; };
const setPicDays = (days) => { S().picDays = Object.fromEntries(days.map((d) => [d.day, d.count])); S().picTotal = days.reduce((n, d) => n + d.count, 0); };
const madeIn = (n) => Object.entries(S().picDays).reduce((sum, [day, count]) => sum + (day.startsWith(today().slice(0, n)) ? count : 0), 0);
const madeText = () => ({ day: madeIn(10), month: madeIn(7), year: madeIn(4) });
async function restoreGallery() {
  if (S().dockOnly) return;
  try {
    const { pictures, total } = await api("GET", `/api/pictures?limit=${STRIP}`);
    S().picTotal = total;
    api("GET", "/api/pictures/days").then(setPicDays, () => {});
    const got = await Promise.all(pictures.map((p) => savedCanvas(p).then((c) => [c, p]).catch(() => null)));
    if (gallery.length) return; // a new picture was faster: the order would be wrong
    for (const [c, p] of got.filter(Boolean).reverse()) addToGallery(c, readParameters(p.parameters), picURL(p, "file"), null, isVideo(p.file) ? { after: picURL(p, "file") } : null);
  } catch (e) {
    console.warn("no saved pictures:", e);
  }
}
// The opposite of parametersText.
function readParameters(text) {
  const lines = (text || "").trim().split("\n"), at = lines.findLastIndex((l) => /^(Steps|Size): \d/.test(l)); // an own photo that was enlarged has no steps
  if (at < 0) return { prompt: lines.join("\n") };
  const head = lines.slice(0, at), n = head.findIndex((l) => l.startsWith("Negative prompt: "));
  const get = (k) => (new RegExp(`(?:^|, )${k}: ([^,]*)`).exec(lines[at]) || [])[1];
  const num = (k) => (get(k) === undefined ? undefined : Number(get(k)));
  const p = { mode: get("Mode"), prompt: head.slice(0, n < 0 ? at : n).join("\n"),
    negative: n < 0 ? undefined : head.slice(n).join("\n").slice("Negative prompt: ".length), model: get("Model") && oneFormat(get("Model")),
    seed: num("Seed"), steps: num("Steps"), cfg: num("CFG scale"), sampler: get("Sampler"), scheduler: get("Schedule type"),
    size: get("Size"), strength: num("Denoising strength"), loras: get("Lora"), upscaler: get("Upscaler"), upscaleBy: num("Upscale by"),
    highSteps: num("High noise steps"), frames: num("Frames"), videoSpeed: num("Video speed"), fps: num("FPS") };
  for (const k in p) if (p[k] === undefined) delete p[k];
  return p;
}
// Everything but the model files and LoRAs: those stay as the person picked them.
async function useSettings(p) {
  const s = S(), [w, h] = (p.size || "").split("x").map(Number);
  if (p.mode && p.mode !== "quant" && p.mode !== "upscale" && MODES.some((m) => m.id === p.mode)) s.mode = p.mode;
  await Alpine.nextTick(); // the mode brings its own steps and CFG first
  Object.assign(s, { prompt: p.prompt || "", negative: p.negative || "", styles: [] }); // the saved prompt has the styles in it
  if (Number.isFinite(p.seed)) Object.assign(s, { seed: p.seed, seedMode: "fixed" });
  if (p.steps >= 1) s.steps = p.steps;
  if (halves()) p.highSteps >= 1 && p.highSteps < p.steps ? (s.halfSteps = [p.highSteps, p.steps - p.highSteps]) : (s.steps = s.halfSteps[0] + s.halfSteps[1]);
  if (p.cfg >= 0) s.cfg = p.cfg;
  if (MOCK.samplers.includes(p.sampler)) s.sampler = p.sampler;
  if (MOCK.schedulers.includes(p.scheduler)) s.scheduler = p.scheduler;
  if (p.strength > 0 && s.mode === "img2img") s.img2img.strength = p.strength;
  if (p.strength > 0 && s.mode === "inpaint") s.inpaint.denoise = p.strength;
  if (s.mode === "video" && p.frames && p.fps) setClipLength(+((p.frames - 1) / p.fps).toFixed(2));
  if (s.mode === "video") s.clipHires = p.upscaler ? p.upscaleBy || 2 : 0;
  if (!usesRatio() || !(w > 0 && h > 0) || (p.upscaler && s.mode !== "video")) return; // the size of an enlarged picture is not one to draw at
  for (const ratio of RATIOS) for (const side of sides()) for (const portrait of [false, true]) {
    const z = presetSize(ratio, side, portrait);
    if (z.w === w && z.h === h) return void Object.assign(s, { ratio, side, portrait, custom: null });
  }
  s.custom = { w, h };
}

let shown = null; // the picture open in the window: { canvas, params, url }
// The window goes year, month, day, picture (user, 2026-12-24): 12 months in 3 columns, 31 days in 7, years as buttons.
async function openPictures() {
  S().pics = { days: [], year: "", month: "", day: "", list: [], total: 0, cur: -1, busy: false };
  try {
    const days = await api("GET", "/api/pictures/days"), v = S().pics;
    setPicDays(days);
    if (!v) return; // closed meanwhile
    v.days = days;
    v.year = pictureYears().filter((y) => y !== OTHER).pop() || (days.length ? OTHER : String(new Date().getFullYear()));
  } catch (e) {
    sayError(t("Gallery"), e);
  }
}
const openYear = (year) => Object.assign(S().pics, { year, month: "", day: "", list: [], cur: -1 });
async function openDay(day) {
  Object.assign(S().pics, { day, list: [], total: 0, cur: -1 });
  $("pictures").scrollTop = 0;
  await morePictures();
}
// One step up; from the year it closes the window.
function picturesUp() {
  const v = S().pics;
  if (!v) return;
  if (v.cur >= 0) v.cur = -1;
  else if (v.day) v.day = "";
  else if (v.month) v.month = "";
  else closePictures();
}
async function morePictures() {
  const v = S().pics;
  if (!v || !v.day || v.busy) return;
  const day = v.day;
  v.busy = true;
  try {
    const { pictures, total } = await api("GET", `/api/pictures?day=${encodeURIComponent(day)}&offset=${v.list.length}&limit=${PICS_PAGE}`);
    if (v.day !== day) return; // the person went on meanwhile
    const have = new Set(v.list.map((p) => p.file)); // pictures made meanwhile move the others down
    v.list.push(...pictures.filter((p) => !have.has(p.file)));
    v.total = total;
  } catch (e) {
    sayError(t("Gallery"), e);
  } finally {
    v.busy = false;
    if (S().pics === v && v.day && v.day !== day) morePictures();
  }
}
// Folders are days by their names; one somebody made by hand keeps its name and stands under "Other", after the years.
const OTHER = "other";
const dayDate = (day) => (/^\d{4}-\d\d-\d\d$/.test(day) ? new Date(`${day}T12:00:00`) : null);
function dayText(day) {
  const d = dayDate(day);
  if (!d) return day === "." ? t("Other") : day;
  return d.toLocaleDateString(S().lang, { day: "numeric", month: "long", year: "numeric" });
}
const picDays = () => (S().pics || { days: [] }).days;
function pictureYears() {
  const years = [...new Set(picDays().map((d) => (dayDate(d.day) ? d.day.slice(0, 4) : OTHER)))];
  return years.sort((a, b) => (a === OTHER) - (b === OTHER) || a.localeCompare(b));
}
const monthText = (key) => new Date(`${key}-15T12:00:00`).toLocaleDateString(S().lang, { month: "long" });
const picTile = (key, name, days, open) =>
  ({ key, name, count: days.reduce((n, d) => n + d.count, 0), cover: days[0] ? picURL({ file: days[0].cover, time: days[0].time }, "thumb") : "", open });
// The squares of the open year (12), of the open month (28 to 31), or the folders that are no days.
function pictureTiles() {
  const v = S().pics;
  if (!v || !v.year) return [];
  if (v.year === OTHER) return v.days.filter((d) => !dayDate(d.day)).map((d) => picTile(d.day, dayText(d.day), [d], () => openDay(d.day)));
  const two = (n) => String(n + 1).padStart(2, "0");
  if (!v.month) return Array.from({ length: 12 }, (_, i) => {
    const key = `${v.year}-${two(i)}`;
    return picTile(key, monthText(key), v.days.filter((d) => dayDate(d.day) && d.day.startsWith(key)), () => { v.month = key; });
  });
  const [y, m] = v.month.split("-").map(Number);
  return Array.from({ length: new Date(y, m, 0).getDate() }, (_, i) => {
    const key = `${v.month}-${two(i)}`;
    return picTile(key, String(i + 1), v.days.filter((d) => d.day === key), () => openDay(key));
  });
}
// The button that goes one level up says where to.
function picturesBack() {
  const v = S().pics;
  if (!v || !(v.day || v.month)) return "";
  if (v.cur >= 0) return dayText(v.day);
  if (v.day) return v.month ? monthText(v.month) : t("Other");
  return t("Gallery");
}
function picturesTitle() {
  const v = S().pics;
  if (v && v.cur >= 0) return "";
  return v && v.day ? dayText(v.day) : v && v.month ? monthText(v.month) : t("Gallery");
}
const shownPicture = () => { const v = S().pics; return (v && v.list[v.cur]) || null; };
const shownParams = () => readParameters((shownPicture() || {}).parameters);
// The settings of the shown picture as rows: name, value (user, 2026-12-24: one line of them was a heap).
function shownSettings() {
  const p = shownParams(), mode = MODES.find((m) => m.id === p.mode);
  return [["Mode", mode ? t(mode.label) : p.mode], ["Model", p.model], ["LoRA", p.loras], ["Size", (p.size || "").replace("x", " × ")],
    ["Steps", p.steps], ["CFG", p.cfg], ["Sampler", p.sampler], ["Scheduler", p.scheduler], ["Strength", p.strength], ["Seed", p.seed], ["Upscaler", p.upscaler && `${p.upscaler} ×${p.upscaleBy}`],
    ["Length", p.frames && p.fps && clock((p.frames - 1) / p.fps)], ["Speed", p.videoSpeed && `×${p.videoSpeed}`], ["FPS", p.fps],
    ["File", (shownPicture() || {}).file]].filter(([, v]) => v !== undefined && v !== "").map(([name, value]) => ({ name, value }));
}
async function showPicture(i) {
  const v = S().pics, p = v && v.list[i];
  if (!p) return;
  v.cur = i;
  shown = null;
  const big = $("allBig");
  big.width = p.width || 1;
  big.height = p.height || 1;
  try {
    const c = await savedCanvas(p);
    if (S().pics !== v || v.cur !== i) return; // the person went on meanwhile
    big.width = c.width;
    big.height = c.height;
    big.getContext("2d").drawImage(c, 0, 0);
    shown = { canvas: c, video: isVideo(p.file) ? { after: picURL(p, "file") } : null, params: Object.assign(readParameters(p.parameters), { file: p.file }), url: picURL(p, "file") };
  } catch (e) {
    sayError(t("Gallery"), e);
  }
}
function closePictures() {
  shown = null;
  S().pics = null;
}
function picturesKey(e) {
  const v = S().pics, by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (!v || v.cur < 0 || !by) return;
  e.preventDefault();
  if (v.list[v.cur + by]) showPicture(v.cur + by);
}
const picAt = (i) => (i === "shown" ? shown : gallery[i]);

function setActive(idx) {
  active = idx;
  showBefore();
  [...$("gallery").children].reverse().forEach((el, i) => el.classList.toggle("active", i === idx));
}

// ---- The picture over the whole page. It shows the gallery's picture number "viewed".
let viewed = -1;
function openViewer(idx = active) {
  if (gallery[idx] && gallery[idx].video && !S().running) return void window.open(gallery[idx].video.after);
  if (S().running || !gallery[idx]) return; // while a picture is made, the stage shows its preview
  drawViewer(idx);
  if (!$("viewer").open) $("viewer").showModal();
}
function drawViewer(idx = viewed) {
  const src = gallery[idx].canvas, c = $("viewBig");
  if (idx !== viewed || c.width !== src.width) {
    viewed = idx;
    c.width = src.width;
    c.height = src.height;
    c.getContext("2d").drawImage(src, 0, 0);
  }
  const k = Math.min(innerWidth / src.width, innerHeight / src.height);
  c.style.width = `${Math.floor(src.width * k)}px`;
  c.style.height = `${Math.floor(src.height * k)}px`;
  // The newest picture is first in the gallery, so "previous" (left) is a higher number.
  document.querySelector(".view-prev").hidden = idx + 1 >= gallery.length;
  document.querySelector(".view-next").hidden = idx <= 0;
}
function viewerMove(by) {
  if (!gallery[viewed + by]) return;
  drawViewer(viewed + by);
  if (!S().running) showFromGallery(viewed);
}
function viewerKey(e) {
  const by = { ArrowLeft: 1, ArrowRight: -1 }[e.key];
  if (!by) return;
  e.preventDefault();
  viewerMove(by);
}
addEventListener("resize", () => { if ($("viewer").open) drawViewer(); });

// ---- The right button: our menu on a finished picture, the browser's one only in text fields (Paste), none elsewhere
// (user, 2026-12-23: no "Inspect" there).
let menuPicture = -1;
// Browsers let a page copy pictures only on localhost or https. Opened from another PC over http, a finished picture
// gets the browser's own menu, whose "Copy image" works there (user, 2026-12-24).
const canCopy = () => !!(navigator.clipboard && window.ClipboardItem);
function pictureAt(el) {
  if (el.id === "viewBig") return viewed;
  if (el.id === "allBig") return "shown";
  if (el.id === "result") return S().running ? -1 : active;
  return el.closest(".thumb") ? gallery.findIndex((g) => g.canvas === el.closest(".thumb").querySelector("canvas")) : -1;
}
const hidePicMenu = () => $("picMenu").matches(":popover-open") && $("picMenu").hidePopover();
document.addEventListener("contextmenu", (e) => {
  if (e.target.closest("input, textarea")) return;
  hidePicMenu();
  menuPicture = pictureAt(e.target);
  if (picAt(menuPicture) && !canCopy()) return;
  e.preventDefault();
  if (!picAt(menuPicture)) return;
  const m = $("picMenu");
  $("picMenuEnlarge").hidden = !!picAt(menuPicture).video;
  $("picMenuOpen").hidden = menuPicture === "shown" || $("viewer").open || S().running;
  m.showPopover();
  m.style.left = `${Math.max(0, Math.min(e.clientX, innerWidth - m.offsetWidth - 4))}px`;
  m.style.top = `${Math.max(0, Math.min(e.clientY, innerHeight - m.offsetHeight - 4))}px`;
});
document.addEventListener("pointerdown", (e) => { if (!e.target.closest("#picMenu")) hidePicMenu(); }, true);
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || !$("picMenu").matches(":popover-open")) return;
  e.preventDefault(); // Escape closes the menu first, then the large picture
  hidePicMenu();
}, true);
addEventListener("blur", () => hidePicMenu());
function picMenuDo(action) {
  hidePicMenu();
  Promise.resolve(action(menuPicture)).catch((e) => sayError("", e));
}
const pictureBlob = (idx) => new Promise((done) => picAt(idx).canvas.toBlob(done, "image/png"));
const copyPicture = (idx) => navigator.clipboard.write([new ClipboardItem({ "image/png": pictureBlob(idx) })]);
async function savePictureAs(idx) {
  const { params, video } = picAt(idx), url = video ? video.after : picAt(idx).url, a = document.createElement("a");
  a.href = url || URL.createObjectURL(await pictureBlob(idx)); // the saved file has its parameters inside
  a.download = params.file ? params.file.split(/[\\/]/).pop() : `${params.mode || "picture"}-${params.seed}.png`;
  a.click();
  if (!url) setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

// ====================================================================== quantization
// The Go server lists the model files (GET /api/quant/files) and runs one convert or compare job at a time in the
// background (/api/quant/*). Without it the tab is empty.
const quantKey = (f) => (f.path ? `path:${f.path}` : `${f.kind}/${f.name}`);
const quantRef = (f) => (f.path ? { kind: f.kind, path: f.path } : { kind: f.kind, name: f.name });
const quantFiles = () => S().quantFiles || [];
const quantFind = (key) => quantFiles().find((f) => quantKey(f) === key);
// Convert lists only files it can convert: the originals (bf16, fp16, fp32, fp8, nvfp4). Converting an already
// converted file makes no sense (user, 2026-12-12); those stay in Compare, where they are needed.
// What people come to shrink first: the models themselves, then the encoders, then the rest.
const SOURCE_ORDER = ["diffusion_models", "text_encoders"];
const sourcePlace = (f) => (f.path ? 0 : SOURCE_ORDER.includes(f.kind) ? 1 + SOURCE_ORDER.indexOf(f.kind) : 9);
const convertSources = () => quantFiles().filter((f) => f.out).sort((a, b) => sourcePlace(a) - sourcePlace(b));
const quantSource = () => quantFind(S().quant.source);
const quantTarget = () => QUANT_TARGETS.find((q) => q.id === S().quant.target);
const quantReady = () => !!quantSource() && !S().running;
const KIND_LABEL = { diffusion_models: "Diffusion model", text_encoders: "Text encoder", controlnet: "ControlNet" };
// Bytes per weight of a source format; the targets' ratios are to bf16.
const FORMAT_BYTES = { bf16: 2, fp16: 2, fp32: 4, fp8: 1, nvfp4: 0.56, int8: 1.0, mixed: 0.7, int4: 0.5 };

async function loadQuantFiles() {
  try {
    const list = await api("GET", "/api/quant/files");
    // Files from other folders: read again, as they may be gone (or their disk is not connected now).
    const outside = await Promise.all((S().quant.outside || []).map((o) =>
      api("GET", `/api/quant/file?path=${encodeURIComponent(o.path)}`).then((f) => Object.assign(f, { kind: o.kind })).catch(() => null)));
    S().quantFiles = (list || []).filter((f) => !["vae", "loras", "latent_upscale_models"].includes(f.kind)).concat(outside.filter(Boolean));
  } catch (e) {
    S().quantFiles = null; // the program does not answer
  }
  const files = quantFiles(), q = S().quant;
  const pick = (want) => files.find(want);
  const src = quantFind(q.source);
  if (!src || (S().quantFiles && !src.out)) {
    const f = pick((f) => f.out && /bf16|fp16|fp32/.test(f.format)) || pick((f) => f.out);
    q.source = f ? quantKey(f) : "";
  }
  if (!files.length) return;
  if (!quantFind(q.a)) q.a = quantKey(pick((f) => f.ours) || files[0]);
  if (!quantFind(q.b)) q.b = quantKey(pick((f) => !f.ours && quantKey(f) !== q.a) || files[0]);
}

// ---- A source from any folder of this PC (user, 2026-12-24): a large original need not be copied into the models
// folder; only the result is written there.
async function browseTo(dir) {
  try {
    const l = await api("GET", `/api/quant/browse?dir=${encodeURIComponent(dir)}`);
    S().browse = l;
    S().quant.dir = l.dir;
  } catch (e) {
    if (S().browse) return sayError("", e); // stay where it was
    if (dir) return browseTo(""); // the last folder is gone: start from the drives
    sayError("", e);
  }
}
function browsePick(f) {
  const q = S().quant;
  // A file that lies in the model folders is in the list already, but there it has another name: both work.
  q.outside = [{ path: f.path, kind: f.kind }].concat(q.outside.filter((o) => o.path !== f.path)).slice(0, 8);
  S().quantFiles = quantFiles().filter((x) => x.path !== f.path).concat(f);
  q.source = quantKey(f);
  q.output = "";
  S().browse = null;
}
function outsideKind(f, kind) {
  f.kind = kind;
  S().quant.outside = S().quant.outside.map((o) => (o.path === f.path ? { path: o.path, kind } : o));
}
// Takes the file off the list; the file itself stays.
function outsideForget(f) {
  const q = S().quant;
  q.outside = q.outside.filter((o) => o.path !== f.path);
  S().quantFiles = quantFiles().filter((x) => x.path !== f.path);
  loadQuantFiles();
}
// The folder below models/ the result goes to, as the server decides it (quant.OutputDir).
const quantSub = (f) => (f.path ? "" : f.name.slice(0, -baseName(f.name).length));

function quantOutGB(q) {
  const src = quantSource();
  if (!src) return 0;
  if (src.out) return src.out[q.id] || 0; // exact, from the server
  const bytes = FORMAT_BYTES[src.format.split("+")[0]] || 2;
  return (src.size_gb / bytes) * 2 * q.ratio;
}
function quantSizeText(q) {
  const gb = quantOutGB(q);
  return gb ? `~${gb.toFixed(1)} GB` : "";
}

function quantDefaultOutput() {
  const src = quantSource();
  if (!src) return "";
  // The parts of a model are often all called "model" or "diffusion_pytorch_model": then the folder names it.
  const whole = baseName(src.name).replace(/-\d{5}-of-\d{5}(?=\.safetensors$)/i, ""), up = src.name.split("/").slice(0, -1).filter((x) => !/^(transformer|text_encoder|model|unet)$/i.test(x)).pop();
  const named = /^(model|diffusion_pytorch_model)\.safetensors$/i.test(whole) && up ? `${up}${/text_encoder/i.test(src.name) && !/text_encoder/i.test(up) ? "_text_encoder" : ""}.safetensors` : whole;
  const base = named.replace(/\.safetensors$/i, "").replace(/_(bf16|fp16|fp32|fp8|fp8_mixed|fp8_scaled|fp4_mixed|nvfp4)$/i, "");
  return `${base}_fsdcpp_${S().quant.target}.safetensors`;
}

function quantSummary() {
  const src = quantSource();
  if (!src) return `<span class="dim">${t("Choose a source model in the dock.")}</span>`;
  const q = quantTarget(), out = S().quant.output || quantDefaultOutput();
  const esc = (x) => String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  return `<div><b>${esc(src.name)}</b> (${esc(src.format)}, ${src.size_gb} GB) → <b>${q.id}</b>, ${quantSizeText(q)}</div>` +
    `<div class="dim">models/${esc(src.kind)}/${esc(quantSub(src))}${esc(out)}</div>`;
}

function jobLog(line) {
  S().job.log.push(line);
}

// Follows the server's job until it ends; returns the finished job.
async function followQuantJob() {
  const s = S();
  for (;;) {
    const j = await api("GET", "/api/quant/job");
    if (!j) return null;
    s.job.log = j.log || [];
    s.progress = Math.round(j.done * 1000) / 10;
    const left = j.done > 0.02 ? Math.round(j.seconds * (1 - j.done) / j.done) : 0;
    s.progressText = `${Math.floor(s.progress)} %` + (left ? ` · ${t("{time} left").replace("{time}", fmtLeft(left))}` : "");
    if (j.state !== "running") return j;
    await sleep(1000);
  }
}
function fmtLeft(sec) {
  return sec >= 90 ? `~${Math.round(sec / 60)} min` : `~${sec} s`;
}

async function runConvert() {
  const s = S(), src = quantSource(), q = quantTarget();
  if (!src) return;
  if (!S().quantFiles) return;
  unsay();
  // A full disk would stop the converter near the end: say it before the start.
  try { s.live = (await api("GET", "/api/status")).live || null; } catch { /* the converter reports its own errors */ }
  const needGB = quantOutGB(q) + 0.5, freeGB = (s.live || {}).free_disk_gb;
  if (freeGB && freeGB < needGB) {
    return say("bad", `${t("Not enough disk space for the new file")}: ${needGB.toFixed(1)} GB, ${t("free")}: ${freeGB.toFixed(1)} GB`);
  }
  s.running = true;
  s.progress = 0;
  s.progressText = "";
  s.job.log = [];
  try {
    await api("POST", "/api/quant/convert", {
      source: quantRef(src), output: s.quant.output || quantDefaultOutput(), mode: q.id,
      group: s.quant.group, exclude: (s.quant.keepFloat || "").trim(), compare_after: s.quant.compareAfter,
    });
    const j = await followQuantJob();
    if (j && j.state === "done") {
      s.quant.output = ""; // the next conversion gets its own default name
      await loadQuantFiles();
      // The new file shows up in the model pickers and is picked (also before the engine runs: beta test, 2026-12-19).
      if (S().engine.server) {
        await scanModels();
        // It takes the source's place where that was picked.
        const made = j.output;
        say("ok", `${t("Done")}: ${baseName(made)}`);
        for (const p of [PICK.dit, PICK.te, PICK.clip].filter((x) => x.folder === src.kind)) {
          const it = pickItems(p.folder).find((x) => x.file === made);
          if (it && (p.cur() || NO_PART).file === src.name) p.set(it);
        }
      }
    } else if (j && j.state === "failed") {
      sayError(t("Conversion failed"), j.error);
    }
  } catch (e) {
    sayError(t("Conversion failed"), e);
  } finally {
    s.running = false;
    s.progressText = "";
  }
}

async function runCompare() {
  const s = S(), a = quantFind(s.quant.a), b = quantFind(s.quant.b);
  if (!a || !b) return;
  if (!S().quantFiles) return;
  s.quant.report = null;
  s.running = true;
  s.progress = 0;
  s.job.log = [];
  try {
    await api("POST", "/api/quant/compare", { a: quantRef(a), b: quantRef(b) });
    const j = await followQuantJob();
    if (j && j.state === "done") s.quant.report = j.report;
    else if (j && j.state === "failed") sayError(t("Comparison failed"), j.error);
  } catch (e) {
    sayError(t("Comparison failed"), e);
  } finally {
    s.running = false;
    s.progressText = "";
  }
}

// After a page reload: show a job that is still running on the server.
async function resumeQuantJob() {
  try {
    const j = await api("GET", "/api/quant/job");
    if (!j || j.state !== "running") return;
    const s = S();
    s.mode = "quant";
    s.sub.quant = j.kind === "compare" ? "Compare" : "Convert";
    s.running = true;
    const end = await followQuantJob();
    if (end && end.kind === "compare" && end.state === "done") s.quant.report = end.report;
    if (end && end.state === "done") await loadQuantFiles();
    s.running = false;
    s.progressText = "";
  } catch (e) { /* no engine API */ }
}

