"use strict";

// ====================================================================== data
// Mock data: replaced by /api/* calls once the orchestrator exists.
// "ready": we can make the map from any picture (only Canny so far); the others need a ready map.
const CN_TYPES = [
  { id: "canny", label: "Canny", ready: true }, { id: "hed", label: "HED", ready: false },
  { id: "depth", label: "Depth", ready: false }, { id: "pose", label: "Pose", ready: false },
  { id: "mlsd", label: "MLSD", ready: false }, { id: "scribble", label: "Scribble", ready: false },
  { id: "gray", label: "Gray", ready: false },
];
// ControlNet without a ControlNet model, for models that edit from a reference picture (both klein). sd.cpp has no
// ControlNet for them; the control map goes to sd-server as the Edit reference, with an instruction per type before
// the prompt. Office test 2026-12-12 (CPU 512x512 int8): FLUX.2 klein kept edges, pose and sketch layout in 104 s.
// Canny is made here from any picture; the other types need a ready map, as for the Union model.
const CN_TYPES_EDIT = [
  { id: "canny", label: "Canny", ready: true }, { id: "pose", label: "Pose", ready: false },
  { id: "scribble", label: "Scribble", ready: false }, { id: "depth", label: "Depth", ready: false },
];
const EDIT_CONTROL_TEXT = {
  canny: "The reference image is an edge map: keep every line and the composition of it exactly. Draw: ",
  pose: "The reference image is a pose skeleton: draw the person in exactly that pose. Draw: ",
  scribble: "The reference image is a sketch: keep its layout exactly and make it real. Draw: ",
  depth: "The reference image is a depth map, near is bright: keep the same shapes and depth. Draw: ",
};
const EDIT_CONTROL = () => ({
  file: "", label: "Built in: the map guides Edit (no extra file)", have: true, builtin: true, gb: 0,
  types: CN_TYPES_EDIT,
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
      // Width and height must be multiples of "align"; "maxSide" is the largest side the model handles well.
      size: { align: 32, maxSide: 2048 },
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
      size: { align: 16, maxSide: 2048 },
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
      size: { align: 16, maxSide: 2048 },
      weakSide: 512,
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
      size: { align: 16, maxSide: 2048 },
      weakSide: 768,
    },
    {
      // FLUX.1 Kontext dev (Black Forest Labs, 12B; FLUX.1 [dev] non-commercial licence: we only link to the official
      // page). Edits by instruction, the best at big changes (a sunny day: dry street, trees, shadows, the same man).
      // Not distilled: 20 steps, CFG 1, distilled guidance 2.5. The Alimama (Alibaba) turbo LoRA FLUX.1-Turbo-Alpha
      // keeps the same picture at 4-8 steps: the Fast and Normal speeds switch it on. Office CPU, 2026-12-13
      // (doc/notes-office.md): sd-cli, 512x512, euler + simple, T5-XXL int8 + CLIP-L.
      id: "flux1-kontext-dev", name: "FLUX.1 Kontext dev", role: "editing, best at big changes, slow",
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
      size: { align: 16, maxSide: 2048 },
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
      size: { align: 16, maxSide: 1536 },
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
      size: { align: 16, maxSide: 1536 },
      weakSide: 768,
    },
    {
      // Any other architecture: neutral settings to start from.
      id: "other", name: "", generic: true, page: "", cfg: 1, sampler: "euler", scheduler: "simple", loraMode: "forward", ramLoraGB: 0.2,
      secPerStep512: { "cpu": { int8: 12 } }, slowdown: { "cpu": { controlnet: 1.6, lora: 1.2, edit: 2 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 8 }, { id: "normal", label: "Normal", steps: 20 }, { id: "quality", label: "Quality", steps: 30 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 2048 },
      weakSide: 512,
    },
  ],
  // Every sampler and scheduler sd.cpp takes (src/core/option_types.cpp); every model starts with euler + simple
  // (user, 2026-12-12). Not every pair suits every model: "karras" leaves a dot pattern on Z-Image Turbo (home, T4).
  // "llada_image" is left out: it is for LLaDA, a text-diffusion model, not for pictures.
  samplers: ["euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm",
    "ddim_trailing", "tcd", "res_multistep", "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp", "euler_ge",
    "dpm++2m_sde", "dpm++2m_sde_bt", "lms"],
  schedulers: ["discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep", "kl_optimal",
    "lcm", "bong_tangent", "ltx2", "logit_normal", "flux2", "flux", "beta"],
};

// Size ratios measured on Z-Image Turbo: bf16 12.3 GB -> int8 6.18, mixed 4.17, int4 3.10 GB.
const QUANT_TARGETS = [
  { id: "int8", ratio: 0.50, hint: "Best quality, about half of bf16. Identical to Comfy-Org int8 files." },
  { id: "mixed", ratio: 0.34, hint: "Feed-forward layers in int4, the rest in int8: a third of bf16, quality close to int8." },
  { id: "int4", ratio: 0.25, hint: "A quarter of bf16, for PCs with little RAM or VRAM; some loss of detail." },
];
const DEFAULT_EXCLUDE = "(?i)(embed|final_layer|lm_head|norm|^proj_out|^img_in|^txt_in|^time_in|^vector_in|^guidance_in|^x_embedder|^context_embedder|modulation_out)";

const MODES = [
  { id: "create", label: "Create" },
  { id: "img2img", label: "IMG2IMG" },
  { id: "edit", label: "Edit" },
  { id: "inpaint", label: "Inpaint" },
  { id: "outpaint", label: "Outpaint" },
  { id: "controlnet", label: "ControlNet" },
  { id: "quant", label: "Quantization" },
];
const MODE_TAB = { create: null, img2img: "Image", edit: "Image", inpaint: "Mask", outpaint: "Extend", controlnet: "Control", quant: null };
const QUANT_TABS = ["Convert", "Compare"];
const SHARED_TABS = ["Setup", "Styles"];
// Inpaint and outpaint must blend with the picture that is already there, so a style would pull them apart.
const STYLE_MODES = ["create", "img2img", "controlnet"];
const stylesOn = () => STYLE_MODES.includes(S().mode);
const GENERATE_LABEL = { create: "Generate", img2img: "Generate", edit: "Edit", inpaint: "Inpaint", outpaint: "Outpaint", controlnet: "Generate", quant: "Convert" };

// Saved in localStorage and shared with the separate dock window.
const PERSIST = [
  "theme", "bigger", "dock", "lang", "backend", "weights", "vaeTilingBy", "livePreview", "hwKey", "pcTest",
  "mode", "sub", "prompt", "model", "speed", "ratio", "portrait", "side", "custom", "count", "seed", "seedMode", "negative",
  "styles", "loras", "steps", "cfg", "sampler", "scheduler", "img2img", "inpaint", "outpaint", "quant", "te", "clip", "vae", "tae", "taeDecode", "cnModel", "loaderOpen",
];
// Shared with the dock window: everything except where the dock is (that belongs to each window);
// images are shared but not saved.
const SYNC = PERSIST.filter((k) => k !== "dock")
  .concat(["input", "inputW", "inputH", "mask", "controls", "selControl"]);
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

async function loadLangList() {
  const st = Alpine.store("i18n");
  try {
    st.list = await (await fetch("lang/index.json")).json();
  } catch (e) {
    console.warn("lang/index.json:", e);
  }
  const s = Alpine.store("ui");
  if (!st.list.some((l) => l.code === s.lang)) s.lang = "en";
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

// ====================================================================== store
function defaults() {
  const m = MOCK.models.find((x) => x.generic);
  return {
    theme: "dark", bigger: 0, dock: "right", lang: browserLang(), hw: null, hwKey: "", offerLater: false, pcTest: {}, live: null, driver: "", outputDir: "", version: "", sdcpp: null, sdcppBuild: null, quantFiles: null,
    threads: 0, weights: "",
    // Without tiling, GPUs with 2 GB or less run out of memory in the VAE (home: OOM at 768x512, Vulkan device lost).
    vaeTiling: !!MOCK.hardware.gpu && MOCK.hardware.vramGB <= 2, vaeTilingBy: {}, vaeTilingFixed: false, livePreview: true,
    extraDirs: [], foldersError: "",
    mode: "create",
    sub: { create: "Setup", img2img: "Image", edit: "Image", inpaint: "Mask", outpaint: "Extend", controlnet: "Control", quant: "Convert" },
    prompt: "a cozy reading nook by a rainy window, warm lamp light, film photo",
    model: m.id, speed: m.defaultSpeed, ratio: "1:1", portrait: false, side: defaultSide(m), custom: null, count: 1, seed: 42, seedMode: "random", negative: "",
    styleQuery: "", styles: [], styleCat: "all", styleList: [], loras: [], te: {}, clip: {}, vae: {}, tae: {}, taeDecode: {}, cnModel: {}, loaderOpen: true,
    steps: 20, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler,
    img2img: { strength: m.img2imgStrength ?? 0.75 },
    inpaint: { brush: 40, denoise: 0.8, erase: false },
    outpaint: { left: false, right: true, top: false, bottom: false, px: 256 },
    quant: {
      source: "", target: "int8", output: "", group: 256, exclude: DEFAULT_EXCLUDE, compareAfter: true,
      a: "", b: "", report: null,
      outside: [], // files picked from other folders: { path, kind }
      dir: "", // the folder the file browser showed last
    },
    job: { log: [] },
    browse: null, // the open file browser: the listing of one folder (GET /api/quant/browse)
    // not saved
    input: "", inputW: 0, inputH: 0, mask: "", controls: [], selControl: 0,
    engine: { status: "off", error: "", control: false, files: {} }, // from /api/status; "ready" generates for real
    learnTick: 0, // bumped when a speed was learned (learnStep)
    scanTick: 0, // bumped when the model folders were scanned: the catalog's "have" flags changed
    running: false, progress: 0, progressText: "", hasResult: false, picTotal: 0, pics: null, settingsOpen: false, getParts: [], picker: { kind: "", i: 0, dirs: {} }, maskEditor: false, showMask: true,
    dockOnly: new URLSearchParams(location.search).has("dock"),
  };
}

function loadSaved() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY)) || {};
    const out = {};
    for (const k of PERSIST) if (k in saved) out[k] = saved[k];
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
  Alpine.store("i18n", { dicts: {}, list: [{ code: "en", name: "English" }] });
  const d = defaults();
  const saved = loadSaved();
  Alpine.store("ui", Object.assign({}, d, saved, { // a copy: d keeps the defaults for the checks below
    sub: Object.assign(d.sub, saved.sub || {}),
    quant: Object.assign(d.quant, saved.quant || {}, { report: null }),
  }));
  const s = Alpine.store("ui");
  if (s.dock === "window") s.dock = "right"; // a pop-up cannot reopen without a click
  if (!["dark", "light"].includes(s.theme)) s.theme = d.theme; // the gray one is gone (user, 2026-12-24)
  s.loras.splice(3);
  s.controls.splice(MAX_CONTROLS);
  if (!MOCK.schedulers.includes(s.scheduler)) s.scheduler = d.scheduler; // a saved name sd.cpp no longer has
  if (!MOCK.samplers.includes(s.sampler)) s.sampler = d.sampler;
  loadStyles();
  watchEngine();
  resumeQuantJob();

  Alpine.effect(() => { document.documentElement.dataset.theme = s.theme; });
  Alpine.effect(() => { document.documentElement.style.setProperty("--bigger", `${s.bigger}px`); }); // text size: +0, +1, +2 px
  Alpine.effect(() => { document.documentElement.lang = s.lang; loadLang(s.lang); });
  // The file list is read when the tab opens (headers only: quick), so files added meanwhile show up.
  Alpine.effect(() => { if (s.mode === "quant") loadQuantFiles(); });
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

  // A new model brings its own speed presets and sampling defaults.
  let prevModel = s.model;
  Alpine.effect(() => {
    if (s.model === prevModel) return;
    prevModel = s.model;
    const m = model(), sp = m.speeds.find((x) => x.id === m.defaultSpeed) || m.speeds[0];
    Object.assign(s, { speed: sp.id, steps: sp.steps, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler });
    if (s.side > m.size.maxSide) s.side = m.size.maxSide;
    s.custom = null;
    s.livePreview = previewByDefault();
  });

  // A model picked on the Quantization tab gets the format this PC runs best (int4 on the GT 1030, home, beta test
  // 2026-12-19); a text encoder or VAE gets int8. The person can still change it.
  let quantFor = ""; // only a newly picked source resets the format, not a reload of the file list
  Alpine.effect(() => {
    const f = quantSource();
    if (!f || quantKey(f) === quantFor) return;
    quantFor = quantKey(f);
    const m = f.kind === "diffusion_models" && f.arch && MOCK.models.find((x) => x.arch === f.arch);
    const w = m ? bestClass(f.out || {}, HW(), false) : "";
    // Written after this flush: a write from inside an effect left the summary line on the old format while the
    // button showed the new one (home, qwen_3_4b: int8 lit, "_int4" file, 2026-12-19).
    setTimeout(() => { s.quant.target = ["int8", "mixed", "int4"].includes(w) ? w : "int8"; });
  });

  // A control image keeps a type the picked ControlNet file has (Anima: one file per type).
  Alpine.effect(() => {
    const types = cnPart().types || [];
    for (const c of s.controls)
      if (types.length && !types.some((ty) => ty.id === c.type)) c.type = types[0].id;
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
const defaultSide = (m = model(), hw = HW()) => measuredSide(m, hw) || Math.min(weakPC(hw) ? m.weakSide || 768 : 1024, m.size.maxSide);
const sides = () => SIDES.filter((x) => x <= model().size.maxSide);
const sideLabel = (x) => (x >= 1536 ? `${+(x / 1024).toFixed(1)}K` : `${x}`);
const snap = (v) => { const a = model().size.align; return Math.max(a, Math.round(v / a) * a); };
function presetSize(r = S().ratio, side = S().side, portrait = S().portrait) {
  const [a, b] = r.split(":").map(Number), area = side * side;
  let w = Math.sqrt((area * a) / b), h = area / w;
  const k = Math.min(1, model().size.maxSide / Math.max(w, h)); // keep the long side within the model's limit
  [w, h] = [w * k, h * k];
  if (portrait) [w, h] = [h, w];
  return { w: Math.min(snap(w), model().size.maxSide), h: Math.min(snap(h), model().size.maxSide) };
}
const pickedSize = () => S().custom || presetSize();
function setCustom(key, v) {
  const cur = pickedSize(), m = model().size;
  S().custom = Object.assign({}, cur, { [key]: Math.min(m.maxSide, snap(Number(v) || cur[key])) });
}
function shapeIcon(r) {
  const [a, b] = r.split(":").map(Number), [w, h] = S().portrait ? [b, a] : [a, b], k = 14 / Math.max(w, h);
  return `width:${Math.round(w * k)}px;height:${Math.round(h * k)}px`;
}
// Falls back to the first tab when a saved tab no longer exists.
const curSub = () => (subtabs().includes(S().sub[S().mode]) ? S().sub[S().mode] : subtabs()[0]);
const subtabs = () => (S().mode === "quant" ? QUANT_TABS
  : (MODE_TAB[S().mode] ? [MODE_TAB[S().mode]] : []).concat(SHARED_TABS.filter((x) => x !== "Styles" || stylesOn())));
const usesRatio = () => S().mode === "create" || S().mode === "controlnet";
const hasResult = () => S().hasResult;
const loraInfo = (file) => inFolder("loras").find((x) => x.file === file) || { file, have: false };

// The PC: what FrugalSDCPP detected (CPU, RAM) and the device sd-server reported; the mockup's PC without an engine.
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
  s.vaeTiling = s.vaeTilingFixed || (own === undefined ? !!st.vae_tiling : own);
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
  s.side = defaultSide(m);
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
  const gpu = h.gpu ? `${h.gpu}${h.vramGB ? ` ${h.vramGB} GB` : ""}` : tr("no GPU");
  return `${h.cpu} · ${h.threads} ${tr("threads")} · ${h.ramGB} GB RAM · ${gpu} · ${h.backend}`;
}

function layoutClass() {
  return { "dock-left": S().dock === "left" };
}
function dockShown() {
  return S().dockOnly || S().dock === "left" || S().dock === "right";
}
// The dock takes a fixed third of the window (never narrower than its controls need).
function dockStyle() {
  return S().dockOnly ? "" : "width:calc(100vw / 3);min-width:400px";
}

// ---------------------------------------------------------------- model bundle
// What was found in the model folders (scanModels): { file, have, gb, arch, format }, "file" with its sub-folders. The
// diffusion models are kept by profile, in m.dit.
const FOLDER = { text_encoders: [], vae: [], controlnet: [], loras: [] };
const inFolder = (kind) => (void S().scanTick, FOLDER[kind]);
for (const m of MOCK.models) m.dit = {};
const weightsOf = (m = model()) => (void S().scanTick, m.dit[S().weights] ? S().weights : "");
// The format class a file counts as in the estimates: int8 / mixed / int4 / original (any float one).
const wclass = (w = weightsOf(), m = model()) => (m.dit[w] || {}).cls || "int8";
const weightName = (w = weightsOf(), m = model()) => { const d = m.dit[w]; return !d ? "" : d.cls === "original" ? d.format || "bf16" : d.cls; };
// sd.cpp turns fp8 into fp16 in RAM. Measured peaks are the file's size plus 0.1-0.3 GB.
const ramOf = (d) => (d.gb || 0) * (/fp8/.test(d.format || "") ? 2 : 1) + 0.2;
// The files that are the same model in another format, by the name without the format: only between those the program
// may switch by itself (the test of this PC, "Faster").
const stemOf = (f) => baseName(f).replace(/\.safetensors$/i, "").replace(/[-_.](sdengine|convrot|scaled|mixed|int8|int4|b?f16|fp?16|fp32|fp8|fp4|nvfp4)(?=[-_.]|$)/gi, "").toLowerCase();
const siblings = (m = model(), cur = weightsOf(m)) => Object.keys(m.dit).filter((w) => stemOf(w) === stemOf(cur));
// The best format for this PC, from its memory; gb: the size of the file in each format there is. A graphics card: the
// best quality that fits its memory whole, with 1.5 GB left for the work buffers and the desktop (sd.cpp moves the
// encoder and the VAE out while it samples); when none fits, int4, which keeps the largest part on the card (GT 1030:
// int4 is twice as fast as int8). The original only on a card with bf16 in hardware. The processor: int8 is the fastest
// and closest to the original there, so the first whose peak stays within 60 % of the RAM; never the original (7-10
// times slower).
function bestClass(gb, hw = HW(), withOriginal = true) {
  const has = (w) => gb[w] > 0 && (w !== "original" || (withOriginal && hw.gen === "new"));
  // The PC test knows better than the generation: int4 when it was clearly faster than int8 here. An old card: int4 even
  // when int8 fits (GT 1030: the int8 kernel is the limit there, not the memory).
  const sp = pcSpeed(hw), i4 = sp.int4, i8 = sp.int8;
  if (has("int4") && (i4 && i8 ? i8 > i4 * 1.3 : hw.gpu && hw.gen === "old")) return "int4";
  const fits = hw.gpu ? (w) => hw.vramGB > 0 && gb[w] + 1.5 <= hw.vramGB : (w) => gb[w] + 0.2 <= hw.ramGB * 0.6;
  const order = (hw.gpu ? ["original", "int8", "mixed", "int4"] : ["int8", "mixed", "int4"]).filter(has);
  return order.find(fits) || order[order.length - 1] || "int8";
}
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
// Files stable-diffusion.cpp cannot load: NVFP4 layers (Comfy-Org's qwen_3_4b_fp8_mixed). The Quantization tab
// turns them into int8 (beta test, 2026-12-19). Filled by scanModels from the files' formats.
const UNREADABLE = new Set();
const needsConvert = (p) => !!p && !!p.have && UNREADABLE.has(fileName(p));
// The mark after a file in a picker: missing ✗, to be converted first ⚠.
const fileMark = (p) => (!p || !p.have ? " ✗" : needsConvert(p) ? " ⚠" : "");
const partOK = (p) => !!p && !!p.have && !needsConvert(p);
// The text encoder and the VAE are the person's choice, kept for each model (all its formats together). Nothing is put in
// by the program: a wrong file would fail again and again (user, 2026-12-24). Only the files the engine runs with
// already, from the person's own config.json, are taken over.
const partsKey = () => stemOf(ditPart().file);
function picked(field, folder, running) {
  const e = S().engine.files || {}, want = (S()[field] || {})[partsKey()] ?? (e.diffusion_model === ditPart().file ? e[running] : "");
  return inFolder(folder).find((x) => x.file === want) || NO_PART;
}
const tePart = () => { const p = picked("te", "text_encoders", "llm"); return p.have ? p : picked("te", "text_encoders", "t5xxl"); };
const vaePart = () => picked("vae", "vae", "vae");
// T5-XXL goes to sd-server as --t5xxl, with CLIP-L next to it for the models that have one; any other encoder as --llm.
const T5_ARCH = "0fa380a266"; // the hash of its layers (convert.Summary.Arch)
const usesT5 = () => { const p = tePart(); return p.have && (p.arch === T5_ARCH || /t5/i.test(baseName(p.file))); };
const clipPart = () => (usesT5() ? picked("clip", "text_encoders", "clip_l") : null);
// The live preview: "" = built in (sd.cpp's rough colours), "vae" = the picture's VAE, else a tiny autoencoder file.
const taeOf = () => { const x = (S().tae || {})[partsKey()] || ""; return x === "vae" || inFolder("vae").some((f) => f.file === x) ? x : ""; };
const setTae = (x) => { S().tae = Object.assign({}, S().tae, { [partsKey()]: x }); };
const taeFile = () => !!taeOf() && taeOf() !== "vae";
const taeDecode = () => taeFile() && !!(S().taeDecode || {})[partsKey()];
const setTaeDecode = (on) => { S().taeDecode = Object.assign({}, S().taeDecode, { [partsKey()]: on }); };
// ControlNet: the picked file, or for a model that edits pictures the map as its reference (no file).
function cnPart() {
  const p = picked("cnModel", "controlnet", "control_net");
  if (p.have) return Object.assign({ types: CN_TYPES }, p);
  // The map through Edit is offered for every model (user, 2026-12-24: Ideogram 4.6 edits, and we had not measured it).
  // It is taken unasked where the model edits or is unknown to us; for one we know not to edit the person picks it.
  const asked = (S().cnModel || {})[partsKey()] === "";
  return asked || model().edit || model().generic ? EDIT_CONTROL() : Object.assign({ types: CN_TYPES }, NO_PART);
}
// Every mode is open for every model: the program does not know what a new one can do.
const modesShown = () => MODES;
const schedulers = () => MOCK.schedulers;
function bundle() {
  const b = [
    { role: "Model", part: ditPart() },
    { role: "Text encoder", part: tePart() },
    { role: "VAE", part: vaePart() },
  ];
  // Not every model with a T5 has CLIP-L, so it may stay empty.
  if (clipPart() && clipPart().have) b.splice(2, 0, { role: "CLIP-L", part: clipPart() });
  return b;
}
const missing = () => bundle().filter((b) => !b.part.have).map((b) => b.role);
// The Model block lists only its own files; a missing ControlNet is shown once, in the CONTROLNET tab.
// The name of the model for the picture's data: the file's own.
const modelName = () => baseName(ditPart().file).replace(/\.safetensors$/i, "");
// "Where to get": we never download by ourselves; we show the official page and where to put the file.
const PICK_FIRST = "Choose the model, its text encoder and its VAE first.";
const emptyFolders = () => bundle().filter((b) => !b.part.have && !pickItems(ROLE_DIR[b.role]).length);
function downloadMissing() {
  const none = emptyFolders();
  if (!none.length) return alert(t(PICK_FIRST));
  S().getParts = none.map((b) => ({ role: b.role }));
}
const bundleOK = () => missing().length === 0;
function loaderSummary() {
  const on = S().loras.filter((l) => l.on).length;
  return `${[ditPart(), tePart(), vaePart()].map((p) => baseName(p.file) || "—").join(" · ")}` + (on ? ` · LoRA ×${on}` : "");
}
const gbText = (p) => (p && p.gb ? `${p.gb.toFixed(2)} GB` : "");
// Sub-folders of the models folder, the same names ComfyUI uses.
const ROLE_DIR = { "Model": "diffusion_models", "Text encoder": "text_encoders", "CLIP-L": "text_encoders", "VAE": "vae", "ControlNet": "controlnet" };
async function recheckFiles() {
  if (!S().engine.server) {
    alert(t("Mockup: the program will look through the model folders again."));
    return;
  }
  await scanModels();
  S().getParts = [];
  if (emptyFolders().length) downloadMissing();
}

// Reads the model folders: names and sizes (GET /api/models), format and architecture (/api/quant/files).
async function scanModels() {
  let found, described = [];
  try {
    found = await api("GET", "/api/models");
    described = await api("GET", "/api/quant/files");
  } catch (e) {
    if (!found) return;
  }
  const info = new Map((described || []).map((f) => [`${f.kind}/${f.name}`, f]));
  const read = (kind) => (found[kind] || []).map((f) => {
    const d = info.get(`${kind}/${f.name}`) || {};
    return { file: f.name, have: true, gb: f.size_gb || 0, arch: d.arch, format: d.format || "" };
  });
  for (const kind of Object.keys(FOLDER)) FOLDER[kind] = read(kind);
  UNREADABLE.clear();
  for (const f of described || []) if (/nvfp4/.test(f.format || "")) UNREADABLE.add(f.name);
  // A diffusion model gets the profile of its architecture (the server hashes the layer names: the same for any format
  // or file name), or the neutral one.
  for (const m of MOCK.models) m.dit = {};
  for (const d of read("diffusion_models")) {
    d.cls = ["int8", "mixed", "int4"].includes(d.format) ? d.format : "original";
    const same = MOCK.models.filter((m) => d.arch && m.arch === d.arch);
    // Distilled and full models of one architecture have the same layers; authors tell them apart in the name.
    const quick = /turbo|lightning|distill|hyper|schnell|\d-?steps?/i.test(d.file);
    const m = same.find((x) => same.length > 1 && !!x.distilled === quick) || same[0] || MOCK.models.find((x) => x.generic);
    m.dit[d.file] = d;
  }
  // Nothing picked yet: the file the engine runs with already, from the person's config.json.
  S().scanTick++;
  const all = modelFiles(), cur = all.find((x) => x.file === S().weights) || (!S().weights && all.find((x) => x.file === (S().engine.files || {}).diffusion_model));
  if (cur) pickModel(cur);
}

// ---- The file lists: the folder as it is, like in a file manager. Sub-folders first, a click opens one in place, then
// the files (user, 2026-12-24). One popup serves every row.
const modelFiles = () => (void S().scanTick, MOCK.models.flatMap((m) => Object.values(m.dit).map((d) => Object.assign({ model: m }, d))));
const pickItems = (folder) => (folder === "diffusion_models" ? modelFiles() : inFolder(folder));
function pickModel(it) {
  const s = S(), other = stemOf(it.file) !== stemOf(s.weights || it.file);
  s.model = it.model.id;
  s.weights = it.file;
  // A LoRA is made for one model: another model starts with them off, the person ticks what fits.
  if (other) for (const l of s.loras) l.on = false;
}
const setPart = (field) => (it) => { S()[field] = Object.assign({}, S()[field], { [partsKey()]: it ? it.file : "" }); };
const PICK = {
  dit: { folder: "diffusion_models", cur: () => ditPart(), set: pickModel },
  te: { folder: "text_encoders", cur: () => tePart(), set: setPart("te") },
  clip: { folder: "text_encoders", cur: () => clipPart(), set: setPart("clip"), none: () => "none" },
  vae: { folder: "vae", cur: () => vaePart(), set: setPart("vae") },
  cn: { folder: "controlnet", cur: () => cnPart(), set: setPart("cnModel"), none: () => EDIT_CONTROL().label },
  lora: { folder: "loras", cur: (i) => loraInfo((S().loras[i] || {}).name), set: (it, i) => { S().loras[i].name = it.file; } },
};
const curFile = (kind, i = 0) => { const p = PICK[kind].cur(i); return p && p.have ? fileName(p) : ""; };
// The text on the button of a row.
function pickText(kind, i = 0) {
  const f = curFile(kind, i), p = PICK[kind];
  if (kind === "cn" && cnPart().builtin) return t(cnPart().label);
  if (f) return baseName(f) + (needsConvert(PICK[kind].cur(i)) ? " ⚠" : "");
  return pickItems(p.folder).length ? t("Choose a file…") : `${t("No files in the folder")} ${p.folder}`;
}
// What is worth knowing about a file, under the mouse.
function pickTitle(it) {
  if (!it) return "";
  const m = it.model;
  return [fileName(it), m && !m.generic && `${t("Settings of")} ${m.name}${m.role ? ` — ${t(m.role)}` : ""}`,
    needsConvert(it) && t("Convert this file first: the engine cannot read its NVFP4 layers.")].filter(Boolean).join("\n");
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
  const items = pickItems(PICK[kind].folder), cur = curFile(kind, i), rows = [];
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
  if (PICK[kind].none) rows.push({ key: "", none: true, name: t(PICK[kind].none()), depth: 0, active: !cur });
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

// Peak RAM of the whole job. sd.cpp loads and frees the parts one after another, so the peak is the largest
// phase: text encoder; sampling = model + LoRA (forward) + ControlNet; VAE decode = its buffer at this size.
// Checked against the CPU runs: int8 6.2, int4 4.3, int4 + ControlNet 6.7, mixed + ControlNet 7.7, 1024x1024 6.8 GB.
function ramPeak() {
  const m = model(), cn = S().mode === "controlnet" ? cnPart() : null;
  const { w, h } = outputSize(), area = (w * h) / (512 * 512);
  let dit = ramOf(ditPart());
  if (S().loras.some((l) => l.on)) dit += m.ramLoraGB || 0;
  if (cn) dit += cn.gb;
  const te = ramOf(tePart()), vae = vaePart().gb + vaeCost().buf512 * area;
  // A card with little memory runs with --offload-to-cpu (sdcpp.Tuning: under 6 GB): the model, the text encoder and
  // the VAE all stay in RAM at once. Home, GT 1030, klein int4 (2.02 GB file): 5.75 GB with the int8 encoder
  // (4.42 GB), 8.28 GB with bf16 (8.04 GB), 6.18 GB at 1024x1024 instead of 512. Fitted on those three:
  // model + 0.7 x encoder + VAE + 0.3 GB, plus 0.14 GB per extra 512x512 of picture.
  const g = HW().gpu && HW().vramGB > 0 && HW().vramGB < 6;
  if (g) {
    const off = ditPart().gb + 0.7 * te + vaePart().gb + 0.3 + 0.14 * Math.max(0, area - 1) + (cn ? cn.gb : 0);
    return Math.round(off * 10) / 10;
  }
  return Math.round(Math.max(te, dit, vae) * 10) / 10;
}
function fit() {
  const need = ramPeak(), have = HW().ramGB;
  if (need > have * 0.9) return ["bad", wclass() === "int4" ? "Too big for this PC" : "Too big: use int4"];
  if (need > have * 0.6) return ["warn", "Tight: close other apps"];
  // The card's memory only decides the speed: what does not fit there stays in RAM.
  const hw = HW(), gb = ditPart().gb;
  if (hw.gpu && hw.vramGB > 0 && gb + 1.5 > hw.vramGB) return ["ok", "Works; part stays in RAM"];
  return ["ok", "Fits your PC"];
}

// A speed preset sets the whole sampling row; editing that row afterwards un-highlights the preset.
function setSpeed(sp) {
  const m = model();
  Object.assign(S(), { speed: sp.id, steps: sp.steps, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler });
}
// Any number of steps, in the counter after the presets (user, 2026-12-23).
const MAX_STEPS = 100;
const customSteps = () => !model().speeds.some((x) => x.id === S().speed && x.steps === S().steps);
// An empty or wrong entry goes back to the preset's steps.
function fixSteps() {
  const m = model(), n = Math.round(Number(S().steps)), sp = m.speeds.find((x) => x.id === S().speed) || m.speeds[0];
  S().steps = n >= 1 ? Math.min(MAX_STEPS, n) : sp.steps;
  const same = m.speeds.find((x) => x.steps === S().steps);
  if (same) S().speed = same.id; // typing 8 lights "Normal · 8"
}
function resetAdvanced() {
  const m = model();
  const sp = m.speeds.find((x) => x.id === S().speed) || m.speeds[0];
  Object.assign(S(), { steps: sp.steps, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler });
}


function outputSize() {
  const s = S();
  if (usesRatio() || !s.input) return pickedSize();
  let w = s.inputW, h = s.inputH;
  if (s.mode === "outpaint") {
    const o = s.outpaint;
    w += (o.left ? o.px : 0) + (o.right ? o.px : 0);
    h += (o.top ? o.px : 0) + (o.bottom ? o.px : 0);
  }
  return { w, h };
}

function sizeNote() {
  const { w, h } = outputSize();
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
  if (S().mode === "controlnet" && S().controls.length) mult *= slow.controlnet;
  if (S().mode === "edit") mult *= slow.edit || 2;
  if (S().loras.some((l) => l.on)) mult *= slow.lora;
  // A weight this hardware has no number for takes the CPU's (rough), never NaN.
  let perStep = (learned ?? (row[wc] ?? (hw === "cpu" ? null : row.int8) ?? (m.secPerStep512.cpu || {})[wc] ?? row.int8) * guess) * mult;
  const sec = (table, fallback) => (table || {})[hw] ?? fallback;
  const vae = vaeCost(), decode512 = sec(vae.decode512, vae.decode512.cpu);
  // The built-in preview costs nothing that can be measured; one by a file or by the VAE is a rough guess, so on the
  // PCs of the catalog, whose steps are learned without the preview, nothing is learned from such a picture.
  let preview = !S().livePreview || !taeOf() ? 0 : (taeFile() ? TINY_VAE.decode512.cpu : decode512) * area * guess;
  const previewKnown = !preview || !exact;
  // On a PC that is not in the catalog the preview's own cost is unknown, so steps are learned with it inside
  // (speedKey keeps the two apart).
  if (!exact && learned != null) preview = 0;
  perStep += preview;
  // A starting picture (or the ControlNet hint) is encoded by the VAE first.
  const picture = ["img2img", "edit", "inpaint", "outpaint"].includes(S().mode) || (S().mode === "controlnet" && S().controls.length);
  const encode = picture ? sec(vae.encode512, decode512 / 2) * area : 0;
  // Plus the prompt (~2 s on CPU through sd-server, cached when it repeats) and the first job's loading.
  // Checked on CPU int8 at 512 through sd-server: Create 125-131 s, IMG2IMG 0.75 123 s, Inpaint 0.8 118 s,
  // ControlNet 0.8 187 s, Outpaint 768x512 193 s (stage 1). Outpaint comes out ~10 % high: at 768x512 a step
  // took 19.6 s with the preview, area^1.17 (fitted at 768 and 1024 squares) gives 21.7.
  // Edit: the text encoder also reads the picture (Mage-Flow GT 1030: 9.3 s against 4).
  const prompt = S().mode === "edit" && m.promptEditSec ? sec(m.promptEditSec, sec(m.promptSec, 2.5)) : sec(m.promptSec, 2.5);
  const other = exact ? 1 : learnedOver(m) ?? guess; // the parts around the steps, scaled to this PC
  return { steps, perStep, before: (prompt + encode) * other, decode: decode512 * Math.pow(area, sec(vae.decodeExp, 1)) * other,
    mult, preview, previewKnown, rough, exact, other, speedKey: speedKey(m, wt), overKey: overKey(m), unknown: rough && (!!m.generic || (!!HW().gpu && !exact && !pcFactor())) };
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
  if (S().mode === "quant" || estimateParts().unknown) return null;
  if (!weightsOf()) return null;
  const now = estimateSeconds();
  if (now <= LONG_WAIT_SEC) return null;
  const m = model(), cur = weightsOf(m), ram = (w) => ramOf(m.dit[w]), { w, h } = outputSize();
  const weights = siblings(m, cur).filter((x) => x === cur || (partOK(m.dit[x]) && (ram(x) <= ram(cur) || ram(x) <= HW().ramGB * 0.6)));
  const smaller = usesRatio() ? sides().filter((x) => { const p = presetSize(undefined, x); return p.w * p.h < w * h; }).reverse() : [];
  let best = null;
  for (const side of [null, ...smaller]) {
    for (const x of weights) {
      const sec = estimateSeconds({ weights: x, size: side ? presetSize(undefined, side) : undefined });
      if (sec < (best ? best.sec : now * 0.7)) best = { weights: x, side, sec };
    }
    if (best && best.sec <= LONG_WAIT_SEC) break;
  }
  return best;
}
function fasterText() {
  const f = fasterChoice();
  if (!f) return "";
  const p = f.side && presetSize(undefined, f.side);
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
  if (estimateParts().unknown) return model().generic ? t("The time is known after the first picture") : t("The time on this graphics card is known after the first picture");
  const n = Number(S().count) || 1, sec = estimateSeconds();
  return `${t("Estimated on this PC")}: ~${fmtTime(sec)} ${t("per image")}` + (n > 1 ? `, ~${fmtTime(sec * n)} ${t("for")} ${n}` : "") +
    (estimateParts().rough ? ` (${t("rough until the first picture")})` : "");
}

// ---- The PC test (user, 2026-12-22): on the first start, up to 3 minutes. Two cards with the same memory can differ
// many times in speed, and no table of names keeps up, so a short real picture is made with each kind of weights that
// is in the folder. The result sets the weights, the picture size and the time estimates of every model.
// s.pcTest = { "<device key>": { speed: { int8: 1.4 }, seconds } }: speed is the time against the catalog's row
// (rateKey), so it carries over to the other models; {skipped: true}: "Later".
const PC_TEST_SEC = 180;
const pcResult = (hw = HW()) => (S() && (S().pcTest || {})[hw.key]) || null;
const pcSpeed = (hw = HW()) => (pcResult(hw) || {}).speed || {};
const pcFactor = (hw = HW(), wc = "") => { const sp = pcSpeed(hw); return sp[wc] || sp.int8 || sp.int4 || sp.mixed || sp.original || 0; };
const pcTestReady = () => (engineReady() || (S().engine.status === "off" && /^files not found/.test(S().engine.error))) && !missing().length && bundle().every((b) => partOK(b.part));
const pcTestOffer = () => !S().running && S().mode !== "quant" && S().engine.server && !sdcppNeeded() && !offerShown() && !pcResult();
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
  const speed = {};
  let toProcessor = false, next = 0;
  Object.assign(run, { skip: false, stop: false });
  s.running = true;
  s.progress = 0;
  try {
    for (const w of list) {
      const wc = wclass(w, m), known = Object.values(speed);
      // The next one is started only if it should finish in time, judged by the slowest so far.
      if (known.length && spent() + next * 1.2 > PC_TEST_SEC) break;
      s.progressText = `${t("Checking this PC")} · ${wc}`;
      await useFiles(Object.assign(engineFiles(), { diffusion_model: w }));
      const began = spent(), row = m.secPerStep512[rk] || m.secPerStep512.cpu;
      const { id } = await api("POST", "/api/generate", { mode: "create", prompt: "a lighthouse on a rocky coast at sunset, photo",
        negative: "", width: 512, height: 512, seed: 42, steps: 3, cfg: 1, sampler: "euler", scheduler: "simple", preview: false,
        loras: [], guidance: m.guidance || 0 });
      currentJob = id;
      let job, a = null, b = null, late = false, stopping = false;
      for (;;) {
        await sleep(300);
        job = await api("GET", `/api/jobs/${id}`);
        if (job.step >= 1 && !a) a = b = { step: job.step, at: job.elapsed };
        else if (a && job.step > b.step) b = { step: job.step, at: job.elapsed };
        s.progress = Math.min(99, (spent() / PC_TEST_SEC) * 100);
        s.progressText = `${t("Checking this PC")} · ${wc} · ${Math.round(spent())} s`;
        // Only the first format makes the whole picture (that proves this PC can); the others stop after their
        // second step: cancelled at step 1, the engine still finishes the one it is in.
        const enough = known.length > 0 && !!a;
        if ((run.stop || run.skip || enough || spent() > PC_TEST_SEC) && !stopping) { stopping = true; late = !enough; cancelJob(); }
        if (["completed", "failed", "cancelled"].includes(job.status)) break;
      }
      currentJob = "";
      if (run.stop || run.skip) return;
      if (job.status === "failed") {
        const failed = await jobError(job);
        if (known.length) break; // what was measured before it stays
        throw failed;
      }
      if (known.length && a && b.step === a.step && !late) b = { step: a.step + 1, at: job.elapsed };
      // Out of time before two steps were seen: at least that slow.
      const step = b && b.step > a.step ? (b.at - a.at) / (b.step - a.step) : a ? a.at : spent() - began;
      next = (a ? a.at : 0) + step; // loading, the prompt and two steps
      speed[wc] = Number((step / (row[wc] ?? row.int8 ?? row.int4)).toPrecision(3));
      if (b && b.step > a.step && (exactHW(hw) || !s.livePreview)) learnValue(speedKey(m, w), step);
      if (late) break;
    }
    s.pcTest = Object.assign({}, s.pcTest, { [hw.key]: { speed, seconds: Math.round(spent()) } });
    s.weights = bestFile(m);
    s.side = defaultSide(m);
    s.progressText = "";
  } catch (e) {
    const text = `${t("The check of this PC failed")}: ${e.message}`;
    // A graphics card that cannot make even the test picture is a result too: offer the processor.
    if (onGPU()) toProcessor = confirm(`${text}\n\n${t("The graphics card engine failed. Check the processor instead? It is slower but works on any PC.")}`);
    else alert(text);
  } finally {
    currentJob = "";
    s.running = false;
    s.progressText = "";
  }
  if (!toProcessor) return;
  try {
    await toCPU();
  } catch (e) {
    return alert(`${t("engine failed")}: ${e.message}`);
  }
  return pcTest();
}
// What would make the test (and every picture) slower than this PC can do. Free memory is judged only on the card,
// before the first picture: later the engine itself holds the weights.
function pcWarnings() {
  const l = S().live, out = [];
  if (!l) return out;
  if (l.battery) out.push(t("The laptop runs on its battery: connect the charger, it is slower without it."));
  if (l.free_ram_gb && l.free_ram_gb < ramPeak() + 1) {
    out.push(`${t("Little free memory.")} ${t("free")}: ${l.free_ram_gb.toFixed(1)} GB, ${t("needed")}: ~${ramPeak()} GB`);
  }
  return out;
}
// "int8 · 768x768": what the test chose, for the line in Settings.
const pcTestText = () => { const r = pcResult(); return r && r.speed ? `${t("Checked")}: ${Object.keys(r.speed).join(", ")} · ${r.seconds} s` : t("Not checked yet"); };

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
  if (S().loras.length >= 3) return;
  const first = inFolder("loras")[0];
  if (!first) return;
  S().loras.push({ id: Date.now() + uid++, name: first.file, weight: 1, on: true });
}
// The type buttons above the preview change the selected control image (or add one).
const curControl = () => S().controls[S().selControl];
const curControlType = () => (curControl() ? curControl().type : null);
function setControlType(id) {
  if (!S().controls.length) addControl();
  curControl().type = id;
}
// Canny edges are computed here; any other type expects the picture to be the ready map already.
function controlMap(img, w, h, type) {
  if (type === "canny") return edges(img, w, h);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  c.getContext("2d").drawImage(img, 0, 0, w, h);
  return c;
}
// One control image for now (decided 2026-12-10); raise to 4 like Fooocus when it is needed.
const MAX_CONTROLS = 1;
function addControl() {
  if (S().controls.length >= MAX_CONTROLS) return;
  const types = cnPart().types || [];
  S().controls.push({ id: Date.now() + uid++, type: (types.find((ty) => ty.id === "canny") || types[0] || { id: "canny" }).id,
    strength: model().controlStrength || 0.7, stop: 1, image: "" });
  S().selControl = S().controls.length - 1;
}
function removeControl(i) {
  S().controls.splice(i, 1);
  S().selControl = Math.max(0, Math.min(S().selControl, S().controls.length - 1));
}

// ====================================================================== dock placement
function openDockWindow() {
  if (S().dockOnly) return;
  const w = Math.max(420, Math.round(screen.availWidth / 3));
  dockWin = window.open(`${location.pathname}?dock=1`, "sdengine-dock", `popup,width=${w},height=${Math.min(screen.availHeight, 960)}`);
  if (!dockWin) {
    alert(t("The browser blocked the new window. Allow pop-ups for this page."));
    return;
  }
  S().dock = "window";
  S().settingsOpen = false;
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

// Images are kept at most 1024 px on the long side: enough for the mockup and cheap to share.
function toDataURL(img, maxSide = 1024) {
  const k = Math.min(1, maxSide / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.round(img.width * k);
  c.height = Math.round(img.height * k);
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL("image/png");
}

function readFile(file, cb) {
  if (!file || !file.type.startsWith("image/")) return;
  const url = URL.createObjectURL(file);
  loadImage(url).then((img) => {
    cb(toDataURL(img));
    URL.revokeObjectURL(url);
  });
}
function pickFile(cb) {
  const inp = document.createElement("input");
  inp.type = "file";
  inp.accept = "image/*";
  inp.onchange = () => readFile(inp.files[0], cb);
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
function useResultAsInput() {
  if (hasResult()) setInput($result().toDataURL("image/png"));
}
function setControlImage(i, dataURL) {
  if (S().controls[i]) S().controls[i].image = dataURL;
}
function useInputForControl(i) {
  const src = S().input || (hasResult() ? $result().toDataURL("image/png") : "");
  if (src) setControlImage(i, src);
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
  if (S().mode !== "controlnet") return pickFile(setInput);
  if (!S().controls.length) addControl();
  pickFile((d) => setControlImage(S().selControl, d));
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
    g.drawImage(controlMap(img, w, h, curControlType() || "canny"), 0, 0);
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

// ====================================================================== simulated generation
function rng(seed) {
  let x = seed >>> 0 || 1;
  return () => (x = (x * 1664525 + 1013904223) >>> 0) / 4294967296;
}

function pattern(w, h, seed) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d"), r = rng(seed), hue = Math.floor(r() * 360);
  const grad = g.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, `hsl(${hue},45%,22%)`);
  grad.addColorStop(1, `hsl(${(hue + 60) % 360},55%,55%)`);
  g.fillStyle = grad;
  g.fillRect(0, 0, w, h);
  for (let i = 0; i < 14; i++) {
    g.fillStyle = `hsla(${(hue + r() * 120) % 360},60%,${40 + r() * 40}%,.35)`;
    g.beginPath();
    g.arc(r() * w, r() * h, 10 + r() * w * 0.25, 0, Math.PI * 2);
    g.fill();
  }
  return c;
}

function addNoise(g, w, h, seed, amount) {
  if (amount <= 0) return;
  const img = g.getImageData(0, 0, w, h), r = rng(seed ^ 0x9e3779b9);
  for (let i = 0; i < img.data.length; i += 4) {
    const n = (r() - 0.5) * 255 * amount;
    img.data[i] += n; img.data[i + 1] += n; img.data[i + 2] += n;
  }
  g.putImageData(img, 0, 0);
}

// Draws what the mode would produce: the point is to show where the result lands, not a real picture.
async function composeResult(canvas, seed, noise) {
  const s = S();
  const full = outputSize();
  const k = Math.min(1, 512 / Math.max(full.w, full.h));
  const w = Math.round(full.w * k), h = Math.round(full.h * k);
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext("2d");
  const pat = pattern(w, h, seed);
  const input = s.input && !usesRatio() ? await loadImage(s.input) : null;

  if ((s.mode === "img2img" || s.mode === "edit") && input) {
    g.drawImage(input, 0, 0, w, h);
    g.globalAlpha = s.mode === "edit" ? 0.5 : s.img2img.strength * 0.8;
    g.drawImage(pat, 0, 0);
    g.globalAlpha = 1;
  } else if (s.mode === "inpaint" && input) {
    g.drawImage(input, 0, 0, w, h);
    if (s.mask) {
      const tmp = document.createElement("canvas");
      tmp.width = w;
      tmp.height = h;
      const tg = tmp.getContext("2d");
      tg.drawImage(pat, 0, 0);
      addNoise(tg, w, h, seed, noise);
      tg.globalCompositeOperation = "destination-in";
      tg.drawImage(await loadImage(s.mask), 0, 0, w, h);
      g.drawImage(tmp, 0, 0);
    }
    return;
  } else if (s.mode === "outpaint" && input) {
    const o = s.outpaint;
    g.drawImage(pat, 0, 0);
    addNoise(g, w, h, seed, noise);
    g.drawImage(input, (o.left ? o.px : 0) * k, (o.top ? o.px : 0) * k, s.inputW * k, s.inputH * k);
    return;
  } else {
    g.drawImage(pat, 0, 0);
    const c = s.mode === "controlnet" && (curControl() && curControl().image ? curControl() : s.controls.find((x) => x.image));
    if (c) {
      g.globalAlpha = Math.min(1, c.strength) * 0.7;
      g.globalCompositeOperation = "screen";
      g.drawImage(controlMap(await loadImage(c.image), w, h, c.type), 0, 0);
      g.globalCompositeOperation = "source-over";
      g.globalAlpha = 1;
    }
  }
  addNoise(g, w, h, seed, noise);
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const run = { skip: false, stop: false };

function checkInputs() {
  const s = S();
  if (s.mode !== "quant" && !bundleOK()) return PICK_FIRST;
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
  if (s.mode === "quant") return runConvert();
  const problem = checkInputs();
  if (problem) {
    if (problem === PICK_FIRST) return downloadMissing();
    alert(t(problem));
    return;
  }
  // With the Go server the picture is never simulated: an engine that is off because config.json names files that
  // are not there starts with the picked files; any other problem is shown (home, 2026-12-19: a fake picture).
  // A picked file the engine cannot read: say so and open the Quantization tab with it, instead of a load error.
  const bad = [[ditPart(), "diffusion_models"], [tePart(), "text_encoders"], [clipPart(), "text_encoders"], [vaePart(), "vae"]]
    .find(([p]) => needsConvert(p));
  if (s.engine.server && bad) {
    alert(`${fileName(bad[0])}: ${t("the engine cannot read this file (NVFP4 layers). Convert it to int8 on the Quantization tab; the new file is picked by itself.")}`);
    s.quant.source = `${bad[1]}/${fileName(bad[0])}`;
    s.quant.target = "int8";
    s.mode = "quant";
    return;
  }
  if (s.engine.server && !engineReady()) {
    if (s.engine.status !== "off" || sdcppNeeded()) return alert(engineText());
    try {
      s.progressText = t("loading the picked model files…");
      await useFiles();
    } catch (e) {
      return alert(`${t("engine off")}: ${e.message}`);
    }
  }
  if (s.engine.server && !engineModes().includes(s.mode)) return alert(t("Pick a ControlNet file for this mode."));
  if (engineReady() && engineModes().includes(s.mode)) return generateReal();
  Object.assign(run, { skip: false, stop: false });
  s.running = true;
  s.progress = 0;
  $("placeholder").hidden = true;
  const canvas = $result();
  canvas.hidden = false;

  const count = Number(s.count) || 1;
  const steps = estimateParts().steps;
  const perStep = estimateSeconds() / steps;

  for (let n = 0; n < count && !run.stop; n++) {
    run.skip = false;
    // Like ComfyUI: the image uses the seed shown in the field, then the field changes as "after generate" says.
    // A fixed seed with several images still gives different images (seed + image number).
    const seed = (Number(s.seed) || 0) + (s.seedMode === "fixed" ? n : 0);
    for (let st = 1; st <= steps && !run.stop && !run.skip; st++) {
      const left = (steps - st) * perStep + (count - n - 1) * steps * perStep;
      s.progress = ((n * steps + st) / (count * steps)) * 100;
      s.progressText = `${t("Image")} ${n + 1}/${count} · ${t("step")} ${st}/${steps} · ~${fmtTime(left)} ${t("left")} (${t("real time on this PC")})`;
      if (s.livePreview) await composeResult(canvas, seed, 1 - st / steps);
      await sleep(160);
    }
    if (run.stop) break;
    s.progressText = `${t("Image")} ${n + 1}/${count} · ${t("decoding…")}`;
    await sleep(200);
    await composeResult(canvas, seed, 0);
    nextSeed();
    addToGallery(canvas, {
      mode: s.mode, prompt: s.prompt, model: modelName(), weights: weightName(), seed, steps, cfg: s.cfg,
      sampler: s.sampler, scheduler: s.scheduler, size: `${canvas.width}x${canvas.height}`,
      styles: stylesOn() ? [...s.styles] : [], finalPrompt: styledPrompt().prompt, loras: s.loras.filter((l) => l.on).map((l) => `${l.name}:${l.weight}`),
    });
  }
  s.running = false;
  if (run.stop && gallery[active]) showFromGallery(active);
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
function stopRun() {
  run.stop = true;
  if (S().mode === "quant" && S().quantFiles) {
    S().progressText = t("stopping after the current layer…");
    api("POST", "/api/quant/cancel").catch(() => {});
    return;
  }
  cancelJob();
}

// ====================================================================== engine (FrugalSDCPP ui with config.json)
// The Go server starts sd-server and serves /api/. Without it (or without an "engine" in config.json)
// /api/status says "off" and everything stays simulated. Modes not listed here are still simulated.
// ControlNet needs a ControlNet file: engine.control_net in config.json or one picked in the ControlNet tab.
const engineModes = () => {
  const cn = cnPart();
  return ["create", "img2img", "inpaint", "outpaint"].concat(["edit"],
    S().engine.control || (cn && cn.have) ? ["controlnet"] : []);
};
const engineReady = () => S().engine.status === "ready";

// The engine needs sides that are multiples of the model's "align" and not above "maxSide".
// An input picture of another size is scaled to the nearest such size, keeping its shape.
function engineSize(w, h) {
  const { align, maxSide } = model().size;
  const k = Math.min(1, maxSide / Math.max(w, h));
  const snap = (v) => Math.max(align, Math.round((v * k) / align) * align);
  return { w: snap(w), h: snap(h) };
}

// The input picture drawn at exactly w x h, as a PNG data: URL.
async function inputAt(w, h) {
  const img = await loadImage(S().input);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  c.getContext("2d").drawImage(img, 0, 0, w, h);
  return c.toDataURL("image/png");
}

// The painted mask (coloured strokes on a transparent canvas) as the engine's mask at w x h:
// white where the picture is redrawn, black where it is kept; soft stroke edges stay grey.
async function maskAt(w, h) {
  const img = await loadImage(S().mask);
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
async function outpaintAt(w, h) {
  const s = S(), o = s.outpaint, img = await loadImage(s.input);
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
  const r = await fetch(path, {
    method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
  return data;
}

let watching = false, offerDone = false;
async function watchEngine() {
  if (watching) return;
  watching = true;
  try { await watchEngineLoop(); } finally { watching = false; }
}
async function watchEngineLoop() {
  for (;;) {
    const loading = offerLoading();
    try {
      const st = await api("GET", "/api/status");
      // The folders are read as soon as the server answers, also while the engine is off (files missing).
      const first = !S().scanTick;
      S().engine = { status: st.status, error: st.error || "", control: !!st.controlnet, files: st.files || {}, server: true };
      S().outputDir = st.output_dir || "";
      S().version = st.version || "";
      S().sdcpp = st.sdcpp || null;
      if (loading && S().sdcpp && !S().sdcpp.offer) offerDone = true;
      S().sdcppBuild = st.sdcpp_build || null;
      S().live = st.live || null;
      S().threads = st.threads || 0; // 0: all of them
      S().extraDirs = st.extra_model_dirs || [];
      S().driver = ((((st.hardware || {}).gpus || []).find((g) => g.driver)) || {}).driver || "";
      applyHardware(st);
      if (first) {
        restoreGallery();
        await scanModels();
      }
    } catch (e) {
      S().engine = { status: "off", error: "", server: false }; // a plain file server (no /api/): the mockup
    }
    const st = S().engine.status, b = S().sdcpp;
    const waiting = b && (!b.installed || offerLoading()); // the engine starts by itself once its download is done
    // The downloaded faster engine is used as soon as no picture is being made.
    if (offerDone && st === "ready" && !S().running) {
      offerDone = false;
      await setBackend("auto");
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
    alert(e.message);
  }
}

// Which stable-diffusion.cpp runs: shown in the top bar, sent in the problem report, quoted in the release notes.
// Our builds (processor, Vulkan) carry the FrugalSDCPP patches; the CUDA one is the official build.
function buildText(english = false) {
  const i = S().sdcppBuild;
  if (!i) return "";
  const tr = english ? (x) => x : t;
  const kind = { cpu: "CPU", vulkan: "Vulkan", cuda12: "CUDA 12" }[i.build] || i.build;
  return `sd.cpp ${i.version} · ${kind} · ${i.patches ? tr("with FrugalSDCPP patches") : tr("official build")}`;
}
function engineText() {
  const e = S().engine;
  if (e.status === "ready") {
    const cn = e.control || (cnPart() && cnPart().have); // loaded now, or loaded for the next ControlNet job
    return t(cn ? "engine ready: all modes generate for real" : "engine ready: all modes except ControlNet generate for real");
  }
  if (e.status === "starting") return t("engine starting…");
  if (e.status === "restarting") return t("engine restarting…");
  if (e.status === "failed") return `${t("engine failed")}: ${e.error}`;
  // config.json names other files than the folders have: the engine starts with the picked ones on Generate.
  if (e.server && /^files not found/.test(e.error) && !sdcppNeeded()) return t(bundleOK() ? "engine starts with the picked files on Generate" : PICK_FIRST);
  if (e.error) return `${t("engine off")}: ${t(e.error)}`; // e.g. model files missing: say which
  return t("mockup: generation is simulated");
}

// The files picked in the Model block (and the ControlNet tab). sd-server is restarted with them when they
// differ from the ones it runs with; it loads the weights only for the first job, so that takes seconds.
// The ControlNet goes only to ControlNet jobs: once it has run, sd-server keeps its weights in RAM until it
// restarts (home, stage 1: 13.7 GB idle on the GT 1030 PC), so the next job of another mode restarts it without.
function engineFiles() {
  const cn = cnPart(), clip = clipPart();
  return { diffusion_model: ditPart().file, ...(usesT5() ? { llm: "", t5xxl: tePart().file, clip_l: clip.file } : { llm: tePart().file }),
    vae: vaePart().file, control_net: S().mode === "controlnet" && cn.have && !cn.builtin ? cn.file : "",
    tae: taeOf() || "none", tae_decode: taeDecode() };
}
async function useFiles(want = engineFiles()) {
  const s = S(), cur = s.engine.files || {};
  if (Object.keys(want).every((k) => (want[k] || "") === (cur[k] || ""))) return;
  s.progressText = t("loading the picked model files…");
  const r = await api("POST", "/api/engine", want);
  let st = r.state;
  while (st.status === "starting" || st.status === "restarting") {
    await sleep(500);
    st = await api("GET", "/api/status");
  }
  s.engine = { status: st.status, error: st.error || "", control: !!st.controlnet, files: st.files || {}, server: true };
  if (st.status !== "ready") throw new Error(st.error || st.status);
}

const jobLoras = () => S().loras.filter((l) => l.on).map((l) => ({ path: l.name, multiplier: Number(l.weight) }));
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
async function setBackend(build) {
  const s = S();
  s.progressText = t("restarting the engine…");
  try {
    await restartOn(api("POST", "/api/engine/build", { build }));
    s.progressText = "";
  } catch (e) {
    s.progressText = String(e.message || e);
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
    s.progressText = String(e.message || e);
  }
}
function setTiling(on) {
  const s = S();
  s.vaeTiling = on;
  s.vaeTilingBy = Object.assign({}, s.vaeTilingBy, { [HW().key]: on });
}
// Settings → Folders: more models folders to search, one per line; the server checks them and keeps them in config.json.
async function setFolders(input) {
  const s = S();
  s.foldersError = "";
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
    s.foldersError = String(e.message || e); // the text stays in the field to be corrected
  }
}
async function restartOn(request) {
  const r = await request;
  let st = r.state;
  while (st.status === "starting" || st.status === "restarting") {
    await sleep(500);
    st = await api("GET", "/api/status");
  }
  S().engine = { status: st.status, error: st.error || "", control: !!st.controlnet, files: st.files || {}, server: true };
  S().sdcpp = st.sdcpp || null;
  applyHardware(st);
  if (st.status !== "ready") throw new Error(st.error || st.status);
}
// The error of a failed job. After a reset of the graphics driver the server restarts the engine: wait for it, and
// switch VAE tiling on, as the whole VAE in one go is what hangs the driver on Vulkan (home, 2026-12-22).
async function engineBack() {
  S().progressText = t("restarting the engine…");
  await restartOn(api("GET", "/api/status").then((state) => ({ state })));
}
async function jobError(job) {
  if (job.restarted) await engineBack();
  if (job.out_of_vram) { // CUDA on Linux, GT 1030, 1024x1024 (home, 2026-12-23)
    const { w, h } = outputSize(), small = w * h <= 512 * 512;
    const e = new Error(t("The graphics card has too little free memory for this picture.") +
      (small ? "" : " " + t("Choose a smaller size, or close other programs that use the card.")));
    e.tryAgain = !small; // at 512 there is nothing smaller: offer the processor
    return e;
  }
  if (!job.restarted) return new Error(job.error || "sd-server failed");
  if (job.crashed) return new Error(t("The engine stopped unexpectedly and has been restarted."));
  const e = new Error(t("The graphics driver stopped responding. The engine has been restarted, so you can go on."));
  if (HW().backend === "Vulkan" && !S().vaeTiling) {
    setTiling(true);
    e.message += " " + t("VAE tiling is now on, it usually prevents this. Press Generate again.");
    e.tryAgain = true; // on the card, not on the processor
  }
  return e;
}
function cancelJob() {
  if (!currentJob) return;
  S().progressText = t("stopping at the end of the step…");
  api("POST", `/api/jobs/${currentJob}/cancel`).catch(() => {});
}

function drawDataURL(canvas, url) {
  return loadImage(url).then((img) => {
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    canvas.getContext("2d").drawImage(img, 0, 0);
  });
}

// One job per picture, so the seed rule ("after generate") and Skip work the same as in the simulation.
async function generateReal() {
  const s = S();
  Object.assign(run, { skip: false, stop: false });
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
  try {
    await useFiles();
    let init = {}, blend = null;
    if (s.mode === "img2img") init = { init_image: await inputAt(w, h), strength: Number(s.img2img.strength) };
    // Edit: the picture is a reference; the model draws a new one at its size from the instruction.
    if (s.mode === "edit") init = { ref_images: [await inputAt(w, h)] };
    if (s.mode === "inpaint") {
      init = { init_image: await inputAt(w, h), mask_image: await maskAt(w, h), strength: Number(s.inpaint.denoise) };
    }
    if (s.mode === "controlnet") {
      // One control picture for now (MAX_CONTROLS); it is cropped to the picture's shape, then made into the map.
      const c = curControl() && curControl().image ? curControl() : s.controls.find((x) => x.image);
      const img = await loadImage(c.image);
      const fit = document.createElement("canvas");
      fit.width = w;
      fit.height = h;
      const k = Math.max(w / img.naturalWidth, h / img.naturalHeight);
      const dw = img.naturalWidth * k, dh = img.naturalHeight * k;
      fit.getContext("2d").drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
      const map = controlMap(fit, w, h, c.type).toDataURL("image/png");
      init = cnPart().builtin ? { ref_images: [map], editControl: c.type }
        : { control_image: map, control_strength: Number(c.strength) };
    }
    if (s.mode === "outpaint") {
      // The new part is drawn from scratch, as home tested (strength 1.0).
      const op = await outpaintAt(w, h);
      init = { init_image: op.init, mask_image: op.mask, strength: 1 };
      blend = op.blend;
    }
    const est = estimateParts(), one = estimateSeconds();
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
        mode: editControl ? "edit" : s.mode, prompt: editControl ? EDIT_CONTROL_TEXT[editControl] + prompt : prompt,
        negative, width: w, height: h, seed, steps, cfg: Number(s.cfg) || 1,
        sampler: s.sampler, scheduler: s.scheduler, preview: s.livePreview && !noPreview, vae_tiling: s.vaeTiling,
        loras: jobLoras(), guidance: model().guidance || 0,
        ...sent,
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
          if (!run.stop && !run.skip) s.progressText = `${head} · ${t("step")} ${job.step}/${job.steps} · ~${fmtTime(left(job))} ${t("left")}`;
        } else if (!run.stop && !run.skip && (!first || job.stage === "vae_decode")) {
          const stage = { conditioning: t("encoding the prompt…"), vae_encode: t("encoding the picture…"), vae_decode: t("decoding…") }[job.stage]
            || t("loading models…");
          s.progressText = `${head} · ${stage} · ${Math.round(job.elapsed || 0)} s`;
        }
        if (job.preview && job.preview !== shown && s.livePreview) {
          shown = job.preview;
          await drawDataURL(canvas, job.preview);
        }
        if (["completed", "failed", "cancelled"].includes(job.status)) break;
      }
      currentJob = "";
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
      if (job.status === "failed") throw await jobError(job);
      if (job.status !== "completed" || !job.images || !job.images.length) continue;
      await drawDataURL(canvas, job.images[0]);
      if (init.mask_image) await keepOriginal(canvas, init.init_image, init.mask_image, blend);
      nextSeed();
      const params = {
        mode: s.mode, prompt: s.prompt, model: modelName(), weights: weightName(), seed, steps, cfg: s.cfg,
        sampler: s.sampler, scheduler: s.scheduler, size: `${canvas.width}x${canvas.height}`,
        styles: stylesOn() ? [...s.styles] : [], finalPrompt: prompt, seconds: job.seconds,
        ...(fromInput ? { strength: init.strength } : {}),
        ...(s.mode === "controlnet" ? { controlStrength: init.control_strength } : {}),
        loras: jobLoras().map((l) => `${l.path}:${l.multiplier}`),
      };
      params.file = await savePicture(canvas, params, negative);
      addToGallery(canvas, params);
    }
  } catch (e) {
    // A graphics card build that crashes (Vulkan on a card nobody here tested, e.g. AMD) must not leave the person
    // without a picture: offer the processor build, which comes with FrugalSDCPP (rule 1: any hardware).
    if (!e.tryAgain && onGPU() && confirm(`${t("Generation failed")}: ${e.message}\n\n${t("The graphics card engine failed. Make this picture on the processor instead? It is slower but works on any PC.")}`)) {
      retryOnCPU = true;
    } else {
      // "cannot load component from '<path>'": name the file and say what to do, not the parser's line and column.
      const m = /cannot load component from '([^']+)'/.exec(e.message || "");
      const why = m ? `${m[1].split(/[\\/]/).pop()}: ${t("the engine cannot read this file. Convert it to int8 on the Quantization tab, then pick the new file.")}` : e.message;
      alert(`${t("Generation failed")}: ${why}`);
    }
  } finally {
    currentJob = "";
    s.running = false;
    if (gallery[active] && (run.stop || run.skip)) showFromGallery(active);
  }
  if (retryOnCPU) {
    retryOnCPU = false;
    try {
      s.progressText = t("restarting the engine on the processor…");
      await toCPU();
    } catch (e) {
      return alert(`${t("engine failed")}: ${e.message}`);
    }
    return generate();
  }
}

// ---------------------------------------------------------------- gallery
const gallery = [];
let active = -1;

// Writes the picture into the output folder (outputs/<date>/ next to config.json) with its parameters inside
// the PNG, in the A1111 text form that Fooocus, ComfyUI and image viewers read. Returns the path, or "" if not saved.
function parametersText(p, negative) {
  const fields = [["Steps", p.steps], ["Sampler", p.sampler], ["Schedule type", p.scheduler], ["CFG scale", p.cfg],
    ["Seed", p.seed], ["Size", p.size], ["Model", `${p.model} ${p.weights}`], ["Mode", p.mode],
    ["Denoising strength", p.strength], ["Control strength", p.controlStrength],
    ["Lora", p.loras && p.loras.length ? p.loras.join(" ") : null], ["Styles", p.styles && p.styles.length ? p.styles.join(" ") : null],
    ["Version", `FrugalSDCPP ${S().version || ""}`.trim()]];
  return `${p.finalPrompt || p.prompt}\n` + (negative ? `Negative prompt: ${negative}\n` : "") +
    fields.filter(([, v]) => v !== undefined && v !== null && v !== "").map(([k, v]) => `${k}: ${v}`).join(", ");
}
async function savePicture(canvas, params, negative) {
  try {
    const r = await api("POST", "/api/save", {
      image: canvas.toDataURL("image/png"), parameters: parametersText(params, negative), mode: params.mode, seed: params.seed,
    });
    if (r.path) S().picTotal++;
    return r.path || "";
  } catch (e) {
    console.warn("not saved:", e);
    return "";
  }
}

// The picture becomes the input of IMG2IMG or of the open mode.
function asInput(canvas) {
  setInput(canvas.toDataURL("image/png"));
  if (S().mode === "create" || S().mode === "quant") S().mode = "img2img";
  S().sub[S().mode] = MODE_TAB[S().mode] || "Setup";
}

// url: the picture was saved earlier and comes from the output folder (restoreGallery).
function addToGallery(canvas, params, url = "") {
  const copy = document.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  copy.getContext("2d").drawImage(canvas, 0, 0);
  gallery.push({ canvas: copy, params, url });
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
  actions.append(toInput, reuse);
  el.appendChild(actions);
  copy.onclick = () => showFromGallery(idx);
  $("gallery").prepend(el);
  if (url) return; // the stage stays empty until the person picks one
  setActive(idx);
  S().hasResult = true;
}

function showFromGallery(idx) {
  const src = gallery[idx].canvas, c = $result();
  c.width = src.width;
  c.height = src.height;
  c.getContext("2d").drawImage(src, 0, 0);
  c.hidden = false;
  setActive(idx);
  S().hasResult = true;
}

// ---- Pictures of the output folder (GET /api/pictures). A page opened again, or from another PC, starts with the last
// ones in the strip, and "Gallery" shows the rest (user, 2026-12-24: people who use the program over the network
// cannot open the folder). There are no accounts, so everybody sees all of them; nothing can be deleted here.
const STRIP = 12, PICS_PAGE = 60;
const picURL = (p, what) => `/api/pictures/${what}?name=${encodeURIComponent(p.file)}&t=${Date.parse(p.time)}`;
async function savedCanvas(p) {
  const img = new Image(), c = document.createElement("canvas");
  img.src = picURL(p, "file");
  await img.decode();
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  c.getContext("2d").drawImage(img, 0, 0);
  return c;
}
async function restoreGallery() {
  if (S().dockOnly) return;
  try {
    const { pictures, total } = await api("GET", `/api/pictures?limit=${STRIP}`);
    S().picTotal = total;
    const got = await Promise.all(pictures.map((p) => savedCanvas(p).then((c) => [c, p]).catch(() => null)));
    if (gallery.length) return; // a new picture was faster: the order would be wrong
    for (const [c, p] of got.filter(Boolean).reverse()) addToGallery(c, readParameters(p.parameters), picURL(p, "file"));
  } catch (e) {
    console.warn("no saved pictures:", e);
  }
}
// The opposite of parametersText.
function readParameters(text) {
  const lines = (text || "").trim().split("\n"), at = lines.findLastIndex((l) => /^Steps: \d/.test(l));
  if (at < 0) return { prompt: lines.join("\n") };
  const head = lines.slice(0, at), n = head.findIndex((l) => l.startsWith("Negative prompt: "));
  const get = (k) => (new RegExp(`(?:^|, )${k}: ([^,]*)`).exec(lines[at]) || [])[1];
  const num = (k) => (get(k) === undefined ? undefined : Number(get(k)));
  const p = { mode: get("Mode"), prompt: head.slice(0, n < 0 ? at : n).join("\n"),
    negative: n < 0 ? undefined : head.slice(n).join("\n").slice("Negative prompt: ".length), model: get("Model"),
    seed: num("Seed"), steps: num("Steps"), cfg: num("CFG scale"), sampler: get("Sampler"), scheduler: get("Schedule type"),
    size: get("Size"), strength: num("Denoising strength"), loras: get("Lora") };
  for (const k in p) if (p[k] === undefined) delete p[k];
  return p;
}
// Everything but the model files and LoRAs: those stay as the person picked them.
function useSettings(p) {
  const s = S(), [w, h] = (p.size || "").split("x").map(Number);
  if (p.mode && p.mode !== "quant" && MODES.some((m) => m.id === p.mode)) s.mode = p.mode;
  Object.assign(s, { prompt: p.prompt || "", negative: p.negative || "", styles: [] }); // the saved prompt has the styles in it
  if (Number.isFinite(p.seed)) Object.assign(s, { seed: p.seed, seedMode: "fixed" });
  if (p.steps >= 1) s.steps = p.steps;
  if (p.cfg >= 0) s.cfg = p.cfg;
  if (MOCK.samplers.includes(p.sampler)) s.sampler = p.sampler;
  if (MOCK.schedulers.includes(p.scheduler)) s.scheduler = p.scheduler;
  if (p.strength > 0 && s.mode === "img2img") s.img2img.strength = p.strength;
  if (p.strength > 0 && s.mode === "inpaint") s.inpaint.denoise = p.strength;
  if (!usesRatio() || !(w > 0 && h > 0)) return;
  for (const ratio of RATIOS) for (const side of sides()) for (const portrait of [false, true]) {
    const z = presetSize(ratio, side, portrait);
    if (z.w === w && z.h === h) return void Object.assign(s, { ratio, side, portrait, custom: null });
  }
  s.custom = { w, h };
}

let shown = null; // the picture open in the window: { canvas, params, url }
// The window goes year, month, day, picture (user, 2026-12-24): 12 months in 3 columns, 31 days in 7, years as buttons.
async function openPictures() {
  S().pics = { days: [], year: "", month: "", day: "", list: [], total: 0, cur: -1, busy: false, error: "" };
  try {
    const days = await api("GET", "/api/pictures/days"), v = S().pics;
    S().picTotal = days.reduce((n, d) => n + d.count, 0);
    if (!v) return; // closed meanwhile
    v.days = days;
    v.year = pictureYears().filter((y) => y !== OTHER).pop() || (days.length ? OTHER : String(new Date().getFullYear()));
  } catch (e) {
    if (S().pics) S().pics.error = String(e.message || e);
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
    v.error = String(e.message || e);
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
    ["Steps", p.steps], ["CFG", p.cfg], ["Sampler", p.sampler], ["Scheduler", p.scheduler], ["Strength", p.strength], ["Seed", p.seed],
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
    shown = { canvas: c, params: Object.assign(readParameters(p.parameters), { file: p.file }), url: picURL(p, "file") };
  } catch (e) {
    v.error = String(e.message || e);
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
  [...$("gallery").children].reverse().forEach((el, i) => el.classList.toggle("active", i === idx));
}

// ---- The picture over the whole page. It shows the gallery's picture number "viewed".
let viewed = -1;
function openViewer(idx = active) {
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
  Promise.resolve(action(menuPicture)).catch((e) => alert(e.message));
}
const pictureBlob = (idx) => new Promise((done) => picAt(idx).canvas.toBlob(done, "image/png"));
const copyPicture = (idx) => navigator.clipboard.write([new ClipboardItem({ "image/png": pictureBlob(idx) })]);
async function savePictureAs(idx) {
  const { params, url } = picAt(idx), a = document.createElement("a");
  a.href = url || URL.createObjectURL(await pictureBlob(idx)); // the saved file has its parameters inside
  a.download = params.file ? params.file.split(/[\\/]/).pop() : `${params.mode || "picture"}-${params.seed}.png`;
  a.click();
  if (!url) setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

// ====================================================================== quantization
// The Go server lists the model files (GET /api/quant/files) and runs one convert or compare job at a time in the
// background (/api/quant/*). Without it (a plain file server) the tab shows the files from MOCK and simulates.
const quantKey = (f) => (f.path ? `path:${f.path}` : `${f.kind}/${f.name}`);
const quantRef = (f) => (f.path ? { kind: f.kind, path: f.path } : { kind: f.kind, name: f.name });
const quantFiles = () => S().quantFiles || [];
const quantFind = (key) => quantFiles().find((f) => quantKey(f) === key);
// Convert lists only files it can convert: the originals (bf16, fp16, fp32, fp8, nvfp4). Converting an already
// converted file makes no sense (user, 2026-12-12); those stay in Compare, where they are needed.
const convertSources = () => quantFiles().filter((f) => f.out);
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
    S().quantFiles = (list || []).concat(outside.filter(Boolean));
  } catch (e) {
    S().quantFiles = null; // no engine API: the mockup list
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
    if (S().browse) return alert(e.message); // stay where it was
    if (dir) return browseTo(""); // the last folder is gone: start from the drives
    alert(e.message);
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
  const base = baseName(src.name).replace(/\.safetensors$/i, "").replace(/_(bf16|fp16|fp32|fp8|fp8_mixed|fp8_scaled|fp4_mixed|nvfp4)$/i, "");
  return `${base}_sdengine_${S().quant.target}.safetensors`;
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
    s.progressText = `${Math.floor(s.progress)} %` + (left ? ` · ${fmtLeft(left)} ${t("left")}` : "");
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
  // A full disk would stop the converter near the end: say it before the start.
  try { s.live = (await api("GET", "/api/status")).live || null; } catch { /* the converter reports its own errors */ }
  const needGB = quantOutGB(q) + 0.5, freeGB = (s.live || {}).free_disk_gb;
  if (freeGB && freeGB < needGB) {
    return alert(`${t("Not enough disk space for the new file")}: ${needGB.toFixed(1)} GB, ${t("free")}: ${freeGB.toFixed(1)} GB`);
  }
  s.running = true;
  s.progress = 0;
  s.progressText = "";
  s.job.log = [];
  try {
    await api("POST", "/api/quant/convert", {
      source: quantRef(src), output: s.quant.output || quantDefaultOutput(), mode: q.id,
      group: s.quant.group, exclude: s.quant.exclude, compare_after: s.quant.compareAfter,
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
        for (const p of [PICK.dit, PICK.te, PICK.clip].filter((x) => x.folder === src.kind)) {
          const it = pickItems(p.folder).find((x) => x.file === made);
          if (it && (p.cur() || NO_PART).file === src.name) p.set(it);
        }
      }
    } else if (j && j.state === "failed") {
      alert(`${t("Conversion failed")}: ${j.error}`);
    }
  } catch (e) {
    alert(e.message);
  } finally {
    s.running = false;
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
    else if (j && j.state === "failed") alert(`${t("Comparison failed")}: ${j.error}`);
  } catch (e) {
    alert(e.message);
  } finally {
    s.running = false;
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
  } catch (e) { /* no engine API */ }
}

