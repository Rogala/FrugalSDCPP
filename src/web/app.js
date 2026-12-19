"use strict";

// ====================================================================== data
// Mock data: replaced by /api/* calls once the orchestrator exists.
// "ready": we can make the map from any picture (only Canny so far); the others need a ready map.
const CN_TYPES_2602 = [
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
  file: "", label: "Built in: the map guides Edit (no extra file)", have: true, builtin: true, ramAddGB: 0, gb: 0, page: "",
  types: CN_TYPES_EDIT,
});
// "have" mirrors the office PC's work\models (2026-12-11); the orchestrator will scan the folders instead.
const MOCK = {
  // "key" picks the row of each model's speed table. Office PC; home would be "cuda-gt1030", gpu 2 GB.
  hardware: { key: "cpu", cpu: "Intel i3-12100", threads: 8, ramGB: 16, gpu: null, vramGB: 0, backend: "CPU (AVX-VNNI)" },
  // Links go only to the official page of each file (decided 2026-12-10); the user downloads from there.
  // Pages checked on 2026-12-10 (all exist, all Apache-2.0 except TAE: MIT). FLUX.1-schnell is gated:
  // the user has to accept the terms on Hugging Face. The taef1 page is the one the taesd README points to.
  // "role": what each model is for (user, 2026-12-12; doc/plan.md): shown next to its name in the model list.
  models: [
    {
      // Only Turbo: Z-Image (base) is not tested and was removed (user, 2026-12-11).
      id: "z-image-turbo", name: "Z-Image Turbo", family: "z-image", role: "pictures and photos",
      arch: "1f0b215800", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      // Official page of the original weights; our int8/mixed/int4 are made from them on the QUANTIZATION tab.
      page: "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
      dit: {
        // "alt": the same weights under another name. Comfy-Org's int8_convrot has the same codes as ours
        // (100 %, doc/sync.md); the office PC runs with it.
        int8: { file: "z_image_turbo_sdengine_int8.safetensors", alt: ["z_image_turbo_int8_convrot.safetensors"], gb: 6.18, have: true },
        mixed: { file: "z_image_turbo_sdengine_mixed.safetensors", gb: 4.17, have: true },
        int4: { file: "z_image_turbo_sdengine_int4.safetensors", gb: 3.10, have: true },
        // The official original for full quality (user, 2026-12-12): offered only when the file is in the folder.
        // Its format (bf16, fp16 or fp8: some authors ship only fp16 or fp8) is read from the file name found;
        // "alt" lists the other names it may come under. sd.cpp reads all three (fp8 as fp16 in RAM).
        original: { file: "z_image_turbo_bf16.safetensors", gb: 12.3, have: false, original: true },
      },
      // Catalog values measured on Z-Image Turbo (checklist items 1, 7-10, home and office, 2026-12-10):
      // every run used scheduler "discrete" ("simple" was never checked).
      // RAM of the sampling phase (model + activations, 512x512, CPU). The text encoder runs first and is freed,
      // so the job's peak is the larger phase (see ramPeak). int8 6.2 measured alone; mixed 4.4 and int4 3.4
      // from runs with ControlNet (7.65 / 6.66 GB minus 3.3) and LoRA (mixed 4.63 minus 0.2). Office, 2026-12-11.
      // bf16 not measured on the office PC (16 GB): file size plus the int8 activations.
      ramGB: { int8: 6.2, mixed: 4.4, int4: 3.4, original: 12.5 }, cfg: 1, sampler: "euler", scheduler: "simple",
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
        "vulkan-gt1030": { int8: 21.7 },
      },
      // How the step time grows with the pixel count. CPU int8: 768x768 31.2 s/step = x2.47, 1024x1024 66.1 = x5.24
      // (1.12 / 1.20, so 1.17). GT 1030 through sd-server (home, stage 1): 768x512 39.2 (x1.54), 768x768 59.3
      // (x2.33), so 1.05; Vulkan at 768x768 (home, T2) 49.6 (x2.29), so 1.0.
      areaExp: { "cpu": 1.17, "cuda-gt1030": 1.05, "vulkan-gt1030": 1.0 },
      // Weights picked the first time a PC is seen; the user can change them. int8 when not listed.
      defaultWeights: { "cuda-gt1030": "int4" },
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
      // Default picture size by hardware: on the GT 1030 1024x1024 takes 105 s/step with CUDA (934 s per picture)
      // and Vulkan fails with ErrorDeviceLost (home, 2026-12-10); 768x768 works on both (home, T2: CUDA 497 s,
      // Vulkan 433 s). CPU 768 too: 1024 takes ~10 min per picture.
      defaultSide: { "cpu": 768, "cuda-gt1030": 768, "vulkan-gt1030": 768 },
    },
    {
      // FLUX.2 klein 4B, the distilled one (4 steps). Apache-2.0. Measured on the office CPU, 2026-12-11
      // (doc/notes-office.md): sd-cli, 512x512, 4 steps, seed 42, scheduler flux2, our int8 Qwen3 4B, flux2-vae.
      id: "flux2-klein-4b", name: "FLUX.2 klein 4B", family: "flux2-klein", role: "editing",
      arch: "67d1fbd270", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
      dit: {
        // From the official bf16 (7.75 GB, Comfy-Org split): int8 cosine 0.99996, PSNR of the picture 33.9 dB;
        // mixed 0.9985 / 23.0 dB; int4 0.9939 / 17.7 dB (same scene, other small details).
        int8: { file: "flux-2-klein-4b_sdengine_int8.safetensors", gb: 3.93, have: false },
        mixed: { file: "flux-2-klein-4b_sdengine_mixed.safetensors", gb: 3.51, have: false },
        int4: { file: "flux-2-klein-4b_sdengine_int4.safetensors", gb: 2.02, have: false },
        original: { file: "flux-2-klein-4b.safetensors", gb: 7.75, have: false, original: true },
      },
      // Peak of the whole run (the text encoder phase is about the same): int8 4.04, mixed 3.72, int4 3.42 GB;
      // 768x768 int8 4.29.
      // bf16 peak 7.6 GB (office CPU, with the pagefile busy).
      ramGB: { int8: 4.0, mixed: 3.7, int4: 3.4, original: 7.6 }, cfg: 1, sampler: "euler", scheduler: "simple",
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
      defaultWeights: { "cuda-gt1030": "int4" },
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
      defaultSide: { "cpu": 768, "cuda-gt1030": 768 },
    },
    {
      // FLUX 3 Image Klein (Black Forest Labs, 5.6B; distilled: 16 steps, CFG 1). Edits from up to 10 reference
      // pictures. FLUX Kommunity License (non-commercial; outputs commercial only under US$5M revenue) and a gated
      // repository: we only link to the official page. BFL asks for a 9B prompt upsampler that sd.cpp does not have;
      // without it short prompts give plainer pictures. Office CPU, 2026-12-12 (doc/notes-office.md): sd-cli,
      // 512x512, 16 steps, seed 42, euler, discrete (shift 6.93 built in), our int8 Qwen3-VL 4B, flux2-vae.
      id: "flux3-klein", name: "FLUX 3 klein", family: "flux3-klein", role: "editing, newer and slower",
      arch: "2b4d821b96", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/black-forest-labs/flux-3-image-klein",
      dit: {
        // From the official bf16 (11.1 GB, BFL's Comfy repack): the picture int8 42.2 dB from bf16 (the same),
        // mixed 27.4 dB, int4 23.4 dB (the same scene). The shared stream modulations stay int8 in mixed and int4.
        int8: { file: "flux3-image-klein_sdengine_int8.safetensors", gb: 5.66, have: false },
        mixed: { file: "flux3-image-klein_sdengine_mixed.safetensors", gb: 3.83, have: false },
        int4: { file: "flux3-image-klein_sdengine_int4.safetensors", gb: 3.02, have: false },
        original: { file: "flux3-image-klein-bf16.safetensors", gb: 11.1, have: false, original: true },
      },
      // Peak of the whole run: int8 4.87, mixed 3.44, int4 2.78 GB; bf16 9.4 GB and the pagefile.
      ramGB: { int8: 4.9, mixed: 3.4, int4: 2.8, original: 9.4 }, cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU int8 9.26 s/step, mixed 10.43, int4 10.86; bf16 84.5 (nine times slower).
      // GT 1030 (home, 2026-12-12, CUDA, offload + VAE tiling): int4 9.39 (170 s, 4.2 GB RAM, 1.05 GB VRAM), mixed 12.28,
      // int8 18.74 (321 s), bf16 16.79 (291 s, 9.5 GB); int4 at 768x768 21.95 (area^1.05). UI: Create int4 with the
      // preview ~195 s, Edit ~355 s.
      secPerStep512: { "cpu": { int8: 9.26, mixed: 10.43, int4: 10.86, original: 84.5 },
        "cuda-gt1030": { int8: 18.74, mixed: 12.28, int4: 9.39, original: 16.79 } },
      areaExp: { "cpu": 1.0, "cuda-gt1030": 1.05 },
      defaultWeights: { "cuda-gt1030": "int4" },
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
      defaultSide: { "cpu": 512, "cuda-gt1030": 512 },
    },
    {
      // Mage-Flow Edit Turbo (Microsoft, MIT; 4B multimodal DiT, the Qwen3-VL 4B text encoder of FLUX 3 klein, its own
      // 128-channel VAE). Distilled for 4 steps, CFG 1. It also draws from a prompt alone. Office CPU, 2026-12-12
      // (doc/notes-office.md): sd-cli, 512x512, 4 steps, seed 42, euler, our int8 Qwen3-VL 4B (with the vision part).
      id: "mage-flow-edit-turbo", name: "Mage-Flow Edit Turbo", family: "mage-flow", role: "editing, fast",
      arch: "c94ffbdd03", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://github.com/microsoft/Mage",
      dit: {
        // From the official bf16 (8.23 GB, Comfy-Org): int8 cosine 0.99996, mixed 0.9982, int4 0.9936. Edits at int8,
        // mixed and int4 keep the same picture (a red coat on the same man and street).
        int8: { file: "mage_flow_edit_turbo_sdengine_int8.safetensors", gb: 4.16, have: false },
        mixed: { file: "mage_flow_edit_turbo_sdengine_mixed.safetensors", gb: 3.25, have: false },
        int4: { file: "mage_flow_edit_turbo_sdengine_int4.safetensors", gb: 2.12, have: false },
        original: { file: "mage_flow_edit_turbo_bf16.safetensors", gb: 8.23, have: false, original: true },
      },
      // Peak of a Create run: int8 4.23, mixed 4.45, int4 2.36, bf16 7.94 GB (Edit bf16 8.27 and the pagefile). Edit: 4.97 for any
      // weights, the text encoder reads the picture with its vision part (the te ramGB below covers it).
      ramGB: { int8: 4.2, mixed: 4.5, int4: 2.4, original: 7.9 }, cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU Create: int8 3.67 s/step, mixed 3.89, int4 3.89; bf16 28.6 (eight times slower). 768x768 int8 8.99 (x2.45 for x2.25 pixels).
      secPerStep512: { "cpu": { int8: 3.67, mixed: 3.89, int4: 3.89, original: 28.6 },
        // GT 1030 (home, 2026-12-13, our CUDA, sd-cli): int4 3.69, mixed 5.07, int8 7.14 s/step; Create int4 22.7 s.
        "cuda-gt1030": { int8: 7.14, mixed: 5.07, int4: 3.69 } },
      areaExp: { "cpu": 1.1, "cuda-gt1030": 1.07 },
      defaultWeights: { "cuda-gt1030": "int4" },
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
      defaultSide: { "cpu": 768 },
    },
    {
      // FLUX.1 Kontext dev (Black Forest Labs, 12B; FLUX.1 [dev] non-commercial licence: we only link to the official
      // page). Edits by instruction, the best at big changes (a sunny day: dry street, trees, shadows, the same man).
      // Not distilled: 20 steps, CFG 1, distilled guidance 2.5. The Alimama (Alibaba) turbo LoRA FLUX.1-Turbo-Alpha
      // keeps the same picture at 4-8 steps: the Fast and Normal speeds switch it on. Office CPU, 2026-12-13
      // (doc/notes-office.md): sd-cli, 512x512, euler + simple, T5-XXL int8 + CLIP-L.
      id: "flux1-kontext-dev", name: "FLUX.1 Kontext dev", family: "flux1", role: "editing, best at big changes, slow",
      arch: "1379528454", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev",
      dit: {
        // Ours here come from the Comfy-Org fp8_scaled repack (the bf16 one is gated): int8 cosine 0.99996, mixed
        // 0.9984, int4 0.9936 against it. Home makes them from the bf16 original.
        int8: { file: "flux1-kontext-dev_sdengine_int8.safetensors", gb: 11.98, have: false },
        mixed: { file: "flux1-kontext-dev_sdengine_mixed.safetensors", gb: 10.55, have: false },
        int4: { file: "flux1-kontext-dev_sdengine_int4.safetensors", gb: 6.06, have: false },
        original: { file: "flux1-kontext-dev.safetensors", gb: 23.8, have: false, original: true },
      },
      // Peak of an Edit run: int4 6.7 GB (7.8 with the turbo LoRA); int8 12.1 GB and the pagefile on 16 GB.
      ramGB: { int8: 12.1, mixed: 10.7, int4: 6.2, original: 23.8 }, cfg: 1, guidance: 2.5, sampler: "euler", scheduler: "simple",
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
      defaultWeights: { "cpu": "int4", "cuda-gt1030": "int4" },
      edit: true,
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      // Edit int4 512x512: 4 steps + LoRA 248 s, 8 steps + LoRA 462-472 s, 20 steps without 840 s; 4 and 8 with the LoRA
      // look like 20 without it (kx-grid.png).
      speeds: [{ id: "fast", label: "Fast", steps: 4, lora: "flux1-turbo-alpha.safetensors" },
        { id: "normal", label: "Normal", steps: 8, lora: "flux1-turbo-alpha.safetensors" }, { id: "quality", label: "Quality", steps: 20 }],
      defaultSpeed: "fast",
      size: { align: 16, maxSide: 2048 },
      defaultSide: { "cpu": 512 },
    },
    {
      // Anima Turbo v1.2 (CircleStone Labs and Comfy Org; 2B anime DiT on Cosmos-Predict2, Qwen3 0.6B text encoder,
      // Qwen-Image VAE). Non-commercial license: we only link to the official page. Distilled: CFG 1, 8-12 steps.
      // Office CPU, 2026-12-12 (doc/notes-office.md): sd-cli, 512x512, 8 steps, seed 42, euler, discrete.
      controlStrength: 1, // LLLite: 1.0 is the trained strength
      id: "anima-turbo", name: "Anima Turbo", family: "anima", role: "anime and illustrations",
      arch: "641b8eaf80", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/circlestone-labs/Anima",
      dit: {
        // From the official bf16 (4.18 GB): int8 cosine 0.99998, the picture 25.7 dB from bf16 (the same picture);
        // mixed 0.9993 / 14.5 dB, int4 0.9964 / 12.9 dB: other pose, same quality. The adaLN layers stay int8 in
        // mixed and int4: in int4 they washed the colors out (anima-grid-noadaln.png).
        int8: { file: "anima-turbo-v1.2_sdengine_int8.safetensors", gb: 2.25, have: false },
        mixed: { file: "anima-turbo-v1.2_sdengine_mixed.safetensors", gb: 1.78, have: false },
        int4: { file: "anima-turbo-v1.2_sdengine_int4.safetensors", gb: 1.37, have: false },
        original: { file: "anima-turbo-v1.2.safetensors", gb: 4.18, have: false, original: true },
      },
      // Peak of the whole run: int8 2.21, mixed and int4 2.02 GB (bf16: 4.03 GB, 34.2 s/step); 768x768 int8 4.31.
      ramGB: { int8: 2.2, mixed: 2.0, int4: 2.0, original: 4.0 }, cfg: 1, sampler: "euler", scheduler: "simple",
      loraMode: "forward", ramLoraGB: 0.2,
      // CPU int8 4.69 s/step, mixed 4.96, int4 5.32 (bf16 34.2, seven times slower).
      // GT 1030 (home, A8, sd-cli, CUDA, --offload-to-cpu): int8 7.12, mixed 5.47, int4 4.16, bf16 5.62 (int8 is the
      // slowest there, as with klein: int4 stays in VRAM).
      secPerStep512: { "cpu": { int8: 4.69, mixed: 4.96, int4: 5.32, original: 34.2 },
        "cuda-gt1030": { int8: 7.12, mixed: 5.47, int4: 4.16, original: 5.62 } },
      // 768x768 int8: 12.41 s/step = x2.65 for x2.25 pixels. GT 1030: int4 10.36 (x2.49), int8 16.18 (x2.27), so 1.07.
      areaExp: { "cpu": 1.2, "cuda-gt1030": 1.07 },
      defaultWeights: { "cuda-gt1030": "int4" },
      promptSec: { "cuda-gt1030": 0.7 },
      // No ControlNet: Anima's ControlNet-LLLite (kohya-ss) is not in sd.cpp. LoRA: Aesthetic + turbo LoRA
      // 6.16 s/step against 4.62 without (sd-cli, merge mode); GT 1030 8.64 against 7.12 (forward).
      slowdown: { "cpu": { controlnet: 1, lora: 1.33 }, "cuda-gt1030": { controlnet: 1, lora: 1.21 } },
      inpaintDenoise: 0.8, img2imgStrength: 0.75,
      speeds: [{ id: "fast", label: "Fast", steps: 6 }, { id: "normal", label: "Normal", steps: 8 }, { id: "quality", label: "Quality", steps: 12 }],
      defaultSpeed: "normal",
      size: { align: 16, maxSide: 1536 },
      defaultSide: { "cpu": 768 },
    },
    {
      // Anima Aesthetic v1.1: the fine-tuned full model, 30-50 steps at CFG 4-5 (author). With the official turbo LoRA
      // it works like Turbo at CFG 1 and 8 steps. 512x512, 30 steps, CFG 4: 9.03 s/step, 294 s (office CPU int8).
      controlStrength: 1, // LLLite: 1.0 is the trained strength
      id: "anima-aesthetic", name: "Anima Aesthetic", family: "anima", role: "anime, slower and more detailed",
      arch: "641b8eaf80", // layer hash (convert.Summary.Arch): a renamed file of this model is found by it
      page: "https://huggingface.co/circlestone-labs/Anima",
      dit: {
        int8: { file: "anima-aesthetic-v1.1_sdengine_int8.safetensors", gb: 2.25, have: false },
        original: { file: "anima-aesthetic-v1.1.safetensors", gb: 4.18, have: false, original: true },
      },
      ramGB: { int8: 2.2, original: 4.0 }, cfg: 4, sampler: "euler", scheduler: "simple",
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
      defaultSide: { "cpu": 768 },
    },
  ],
  // Parts shared by every model of a family: the model alone cannot generate anything.
  families: {
    "z-image": {
      te: [
        // "ours": made on the QUANTIZATION tab from the official weights at "page". The int8 TE is made from the
        // bf16 original (SHA-256 7dcebc37...), not from fp8_mixed (user, 2026-12-11).
        // ramGB: peak of the text encoder phase (int8 4.3 measured: int4 runs peak there; fp8 not measured: its size).
        { file: "qwen_3_4b_sdengine_int8.safetensors", label: "int8", gb: 4.42, ramGB: 4.3, have: true, ours: true, page: "https://huggingface.co/Qwen/Qwen3-4B" },
        { file: "qwen_3_4b_fp8_mixed.safetensors", label: "fp8", gb: 5.63, have: true, page: "https://huggingface.co/Comfy-Org/z_image_turbo" },
        // Comfy-Org "qwen_3_4b_fp4_mixed" (3.48 GB) is left out: sd.cpp cannot read it (nvfp4 layers with
        // weight_scale_2, see doc/notes.md), so it must not be offered (Turbo list T6, 2026-12-11).
      ],
      vae: [
        // decode512: seconds to decode a 512x512 picture by hardware (grows with the pixel count: CPU 16.1 s at 512,
        // 66 s at 1024); buf512: its working memory in GB at 512x512 (CPU 1.66, 6.66 at 1024). GT 1030 values are
        // a quarter of the 1024x1024 decode, so large pictures are right: VAE 85.6 s / 4 (19.9 s measured at 512),
        // TAE 14.3 s / 4 (1.4 s at 512; home, T5). TAE on CPU: 1.7 s at 512, 5.7 s at 1024, buffer 0.48 GB.
        // decodeExp: the decode grows with area^decodeExp. GT 1030 with tiling (home, stage 1): 15.6 s at 512,
        // 25.8 at 768x512, 43.2 at 768, 85.6 at 1024 (T5), so 1.23; TAE there 2.6 s at 512, 14.3 at 1024. CPU: 1.
        // encode512: seconds to encode a 512x512 starting picture (IMG2IMG, Inpaint, Outpaint, the ControlNet hint).
        // FLUX VAE: CPU 7.7-8.1 s (office), GT 1030 7.3-7.5 s (home), 11.1 / 11.9 s at 768x512 (stage 1). TAE not
        // measured: half its decode (the CPU ratio of the full VAE).
        // "tae": the live preview decodes every step with it. preview512: what that adds to a step at 512x512:
        // CPU 1.5 s (13.2-14.0 s/step with it, 11.9 without), GT 1030 1.2 s (26.6 / 25.4; stage 1).
        { file: "ae.safetensors", label: "FLUX VAE", gb: 0.34, have: true, page: "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
          decode512: { "cpu": 16.1, "cuda-gt1030": 15.6 }, decodeExp: { "cuda-gt1030": 1.23 },
          encode512: { "cpu": 7.7, "cuda-gt1030": 7.4 }, buf512: 1.66 },
        { file: "taef1.safetensors", label: "TAE (fast, lower quality)", gb: 0.01, have: true, page: "https://huggingface.co/madebyollin/taef1",
          decode512: { "cpu": 1.7, "cuda-gt1030": 2.6 }, decodeExp: { "cuda-gt1030": 1.23 }, buf512: 0.48, tae: true,
          preview512: { "cpu": 1.5, "cuda-gt1030": 1.2 } },
      ],
      // A Union model holds several control types; "ready" means we have its preprocessor.
      // Union 2.1 (Apache-2.0): canny, HED, depth, pose, MLSD; the 2601/2602 builds add scribble and gray.
      // It also has an inpaint mode (control image + mask + the image to repaint). "lite" is 2.02 GB instead of 6.71.
      controlnet: [
        {
          // Ours: made with "FrugalSDCPP convert -mode int8" from the full 2602 file (home, item 10):
          // the same picture as bf16 (PSNR 41.6 dB), RAM +3.3 GB instead of +6.4.
          file: "Z-Image-Turbo-Fun-Controlnet-Union-2.1_sdengine_int8.safetensors", label: "Fun Controlnet Union 2.1 int8 (ours)", gb: 3.36,
          have: true, ours: true, ramAddGB: 3.3,
          page: "https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1", types: CN_TYPES_2602,
        },
        // "lite-2602-8steps" (2.02 GB) is left out: on the CPU it gave a picture covered with grid artifacts
        // through our DGL graph, and it is bf16, so slower than our int8 (32.9 vs 22.3 s/step). Office, T7, 2026-12-11.
        {
          file: "Z-Image-Turbo-Fun-Controlnet-Union-2.1-2602-8steps.safetensors", label: "Fun Controlnet Union 2.1 (bf16)", gb: 6.71, have: false, ramAddGB: 6.4,
          page: "https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1", types: CN_TYPES_2602,
        },
      ],
    },
    "flux2-klein": {
      // The same Qwen3 4B as Z-Image: our int8 (from the bf16 original) works for klein too (office, 2026-12-11).
      te: [
        { file: "qwen_3_4b_sdengine_int8.safetensors", label: "int8", gb: 4.42, ramGB: 4.3, have: true, ours: true, page: "https://huggingface.co/Qwen/Qwen3-4B" },
      ],
      // FLUX.2 has its own VAE (32 latent channels): taef1 cannot read them, taef2 (MIT) can.
      // CPU, klein int8 512x512 (2026-12-12): VAE decode 15.9 s (35.9 s at 768x768), encode 7.4 s;
      // taef2 decode 1.8 s, the picture 28.8 dB from the VAE one; its preview costs ~3 s per step.
      // fal's FLUX.2-Tiny-AutoEncoder is another layout (tiny_vae.* + extra layers): sd.cpp cannot load it.
      // BFL's small decoder (same encoder, decoder 28M instead of 50M params): decode 9.8 s instead of 17.1 s on CPU
      // at 512x512, the picture 33.8 dB from the full one (2026-12-12). First, so it is the default when present.
      // GT 1030 (home, K5, with tiling): small decoder 10.9 s at 512, 30.0 s at 768 (so decodeExp 1.25), full 15.7 s;
      // encode 7.3 s (11.8 at 768x512); taef2 preview +1.3 s per step.
      vae: [
        { file: "full_encoder_small_decoder.safetensors", label: "FLUX.2 small decoder", gb: 0.25, have: false,
          page: "https://huggingface.co/black-forest-labs/FLUX.2-small-decoder",
          decode512: { "cpu": 9.8, "cuda-gt1030": 10.9 }, decodeExp: { "cuda-gt1030": 1.25 },
          encode512: { "cpu": 7.6, "cuda-gt1030": 7.3 }, buf512: 1.66 },
        { file: "flux2-vae.safetensors", label: "FLUX.2 VAE", gb: 0.34, have: true, page: "https://huggingface.co/Comfy-Org/flux2-klein-4B",
          decode512: { "cpu": 15.9, "cuda-gt1030": 15.7 }, decodeExp: { "cuda-gt1030": 1.25 },
          encode512: { "cpu": 7.4, "cuda-gt1030": 7.3 }, buf512: 1.66 },
        { file: "taef2.safetensors", label: "TAE (fast, lower quality)", gb: 0.01, have: true, page: "https://huggingface.co/madebyollin/taef2",
          decode512: { "cpu": 1.8 }, buf512: 0.48, tae: true, preview512: { "cpu": 3.0, "cuda-gt1030": 1.3 } },
      ],
      controlnet: [EDIT_CONTROL()],
    },
    "flux3-klein": {
      // Qwen3-VL 4B (Apache-2.0): our int8 from the bf16 in BFL's repack (8.88 GB -> 4.84 GB); the prompt ~2 s.
      te: [
        { file: "qwen3vl_4b_sdengine_int8.safetensors", label: "int8", gb: 4.84, ramGB: 4.9, have: false, ours: true,
          page: "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct" },
        // The bf16 original from BFL's repack (the source of our int8); ramGB not measured: its size.
        { file: "qwen3vl_4b_bf16.safetensors", label: "bf16", gb: 8.88, have: false,
          page: "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy" },
      ],
      // The FLUX.2 VAE (BFL's own): decode 17.2 s at 512x512 on the CPU, encode 8.3 s. BFL's small decoder works too:
      // 9.5 s, the picture 33.6 dB from the full one; first, so it is the default when present.
      // GT 1030 (home): small decoder 11.0 s, full 15.7 s, encode 7.4 s, taef2 preview +1.4 s per step.
      vae: [
        { file: "full_encoder_small_decoder.safetensors", label: "FLUX.2 small decoder", gb: 0.25, have: false,
          page: "https://huggingface.co/black-forest-labs/FLUX.2-small-decoder",
          decode512: { "cpu": 9.5, "cuda-gt1030": 11.0 }, decodeExp: { "cuda-gt1030": 1.25 },
          encode512: { "cpu": 8.3, "cuda-gt1030": 7.4 }, buf512: 1.66 },
        { file: "flux2-vae.safetensors", label: "FLUX.2 VAE", gb: 0.34, have: true, page: "https://huggingface.co/black-forest-labs/flux-3-image-klein",
          decode512: { "cpu": 17.2, "cuda-gt1030": 15.7 }, decodeExp: { "cuda-gt1030": 1.25 },
          encode512: { "cpu": 8.3, "cuda-gt1030": 7.4 }, buf512: 1.66 },
        { file: "taef2.safetensors", label: "TAE (fast, lower quality)", gb: 0.01, have: true, page: "https://huggingface.co/madebyollin/taef2",
          decode512: { "cpu": 1.8 }, buf512: 0.48, tae: true, preview512: { "cpu": 3.0, "cuda-gt1030": 1.4 } },
      ],
      controlnet: [EDIT_CONTROL()],
    },
    "flux1": {
      // FLUX.1 takes two text encoders: T5-XXL (--t5xxl) and CLIP-L (--clip_l). Our T5 int8: 5.03 GB from the fp16
      // (cosine 0.99996), the token table kept in float.
      teFlag: "t5xxl",
      controlnet: [],
      te: [
        { file: "t5xxl_sdengine_int8.safetensors", label: "T5-XXL int8", gb: 5.03, ramGB: 5.1, have: false, ours: true,
          page: "https://huggingface.co/comfyanonymous/flux_text_encoders" },
        { file: "t5xxl_fp16.safetensors", label: "T5-XXL fp16", gb: 9.79, ramGB: 9.8, have: false,
          page: "https://huggingface.co/comfyanonymous/flux_text_encoders" },
      ],
      clip: [
        { file: "clip_l.safetensors", label: "CLIP-L", gb: 0.25, have: false, page: "https://huggingface.co/comfyanonymous/flux_text_encoders" },
      ],
      // The FLUX.1 VAE: decode ~16 s at 512x512 on the CPU. taef1 (MIT) is FLUX.1's TAE, for the live preview.
      vae: [
        { file: "ae.safetensors", label: "FLUX.1 VAE", gb: 0.33, have: false, page: "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
          decode512: { "cpu": 16, "cuda-gt1030": 15.7 }, encode512: { "cpu": 9, "cuda-gt1030": 7.3 }, buf512: 1.0 },
        { file: "taef1.safetensors", label: "TAE (fast, lower quality)", gb: 0.01, have: false, page: "https://github.com/madebyollin/taesd",
          // Its preview frame through sd-server: 2.9 s (UI Edit int4 + LoRA, 4 steps: sampling 230.5 s against 218.8 in
          // sd-cli without it), under half a 55 s step, so on by default.
          // GT 1030: 1.16 s a frame (home, UI).
          decode512: { "cpu": 0.5 }, buf512: 0.2, tae: true, preview512: { "cpu": 2.9, "cuda-gt1030": 1.16 } },
      ],
    },
    "mage-flow": {
      // The text encoder of FLUX 3 klein: Qwen3-VL 4B. Edit needs its vision part (both files below have it).
      te: [
        { file: "qwen3vl_4b_sdengine_int8.safetensors", label: "int8", gb: 4.84, ramGB: 4.9, have: false, ours: true,
          page: "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct" },
        { file: "qwen3vl_4b_bf16.safetensors", label: "bf16", gb: 8.88, have: false,
          page: "https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy" },
      ],
      // Mage-VAE (128 latent channels): decode 1.6 s at 512x512 on the CPU (3.3 s at 768x768), encode 1.1 s.
      vae: [
        { file: "mage_flow_vae_bf16.safetensors", label: "Mage-VAE", gb: 0.35, have: false, page: "https://huggingface.co/Comfy-Org/Mage-Flow",
          // GT 1030: decode 2.0-2.2 s, a preview frame 0.94 s through the UI (under half an int4 step).
          decode512: { "cpu": 1.6, "cuda-gt1030": 2.2 }, encode512: { "cpu": 1.1 }, buf512: 0.26,
          preview512: { "cpu": 2.2, "cuda-gt1030": 0.94 } },
      ],
      // No TAE exists for Mage-VAE and sd.cpp has no latent-to-colour projection for it, but the VAE itself is cheap:
      // the live preview is decoded by it (sd-server preview mode "vae"), full quality. CPU int8 512x512, 4 steps:
      // sd-cli 15.0 s sampling without the preview, 20.8 s with it (1.4 s a frame); through the UI (sd-server, the frame
      // sent as PNG) 16.6 s and 25.5 s, the same seed: 2.2 s a frame. The final picture is the same.
      previewVae: true,
      controlnet: [EDIT_CONTROL()],
    },
    "anima": {
      // Qwen3 0.6B Base, bf16 (1.19 GB): small enough to keep as it is; the prompt takes ~1 s on the CPU.
      te: [
        { file: "qwen_3_06b_base.safetensors", label: "bf16", gb: 1.19, ramGB: 1.2, have: false, page: "https://huggingface.co/circlestone-labs/Anima" },
      ],
      // Qwen-Image VAE (16 channels, the Wan 2.1 one). CPU 512x512: decode 20.0 s (45.7 s at 768x768), encode 12.8 s
      // (19.0 s at 768x512). UI checks (int8, preview on, 2026-12-12): Create 512 88 s, IMG2IMG 0.75 and Inpaint 0.8
      // 92 s, Outpaint 768x512 155 s; the estimate with these numbers: 88 / 93 / 155 s.
      // taew2_1 (MIT): decode 3.5 s, the picture 27.6 dB from the VAE one. Its live preview cost 3.5 s per step (UI,
      // 512x512 int8: 8.2 s/step with it, 4.69 without); etc/patches/tae-preview-half.patch decodes the preview from
      // a 2x2-averaged latent (a 256x256 frame): 0.9 s per step (sd-cli, 4 steps 23.0 s against 19.5 without;
      // office, 2026-12-12), so the preview is on by default on the CPU.
      vae: [
        { file: "qwen_image_vae.safetensors", label: "Qwen-Image VAE", gb: 0.25, have: false, page: "https://huggingface.co/circlestone-labs/Anima",
          // GT 1030 (home, A8, with tiling): decode 17.9 s (768x768 50.3 s, so decodeExp 1.27), encode 11.0 s.
          decode512: { "cpu": 20.0, "cuda-gt1030": 17.9 }, decodeExp: { "cuda-gt1030": 1.27 },
          encode512: { "cpu": 12.8, "cuda-gt1030": 11.0 }, buf512: 1.66 },
        // GT 1030: as the VAE 6.1 s; its preview through sd-server cost 6.7 s per step before the half-size patch, more
        // than an int4 step (home to measure it again).
        { file: "taew2_1.safetensors", label: "TAE (fast, lower quality)", gb: 0.02, have: false, page: "https://github.com/madebyollin/taehv",
          decode512: { "cpu": 3.5, "cuda-gt1030": 6.1 }, buf512: 0.48, tae: true, preview512: { "cpu": 0.9, "cuda-gt1030": 0.83 } },
      ],
      // ControlNet-LLLite (kohya-ss, through our sd.cpp patch etc/patches/anima-lllite.patch; Comfy-Org repackage,
      // the same non-commercial licence as Anima). One file per control type; the files are 8-23 MB.
      // CPU int8 512x512 (office, 2026-12-12): pose (q, k, v) 6.51 s/step against 4.94 without (x1.32), lineart (q only)
      // 4.80 (no slowdown); +0.1 GB RAM. Lineart takes white lines on black, as our Canny makes them.
      controlnet: [
        { file: "anima-lllite-lineart-1.safetensors", label: "LLLite lineart", gb: 0.008, have: false, ramAddGB: 0.1, slowdown: 1.0,
          page: "https://huggingface.co/Comfy-Org/Anima-LLLite", types: [{ id: "canny", label: "Lineart", ready: true }] },
        { file: "anima-lllite-pose-1.safetensors", label: "LLLite pose", gb: 0.023, have: false, ramAddGB: 0.1, slowdown: 1.32,
          page: "https://huggingface.co/Comfy-Org/Anima-LLLite", types: [{ id: "pose", label: "Pose", ready: false }] },
        { file: "anima-lllite-depth-1.safetensors", label: "LLLite depth", gb: 0.008, have: false, ramAddGB: 0.1, slowdown: 1.0,
          page: "https://huggingface.co/Comfy-Org/Anima-LLLite", types: [{ id: "depth", label: "Depth", ready: false }] },
        { file: "anima-lllite-scribble-1.safetensors", label: "LLLite scribble", gb: 0.008, have: false, ramAddGB: 0.1, slowdown: 1.0,
          page: "https://huggingface.co/Comfy-Org/Anima-LLLite", types: [{ id: "scribble", label: "Scribble", ready: false }] },
      ],
    },
  },

  // Every sampler and scheduler sd.cpp takes (src/core/option_types.cpp); every model starts with euler + simple
  // (user, 2026-12-12). Not every pair suits every model: "karras" leaves a dot pattern on Z-Image Turbo (home, T4).
  // "llada_image" is left out: it is for LLaDA, a text-diffusion model, not for pictures.
  samplers: ["euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm",
    "ddim_trailing", "tcd", "res_multistep", "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp", "euler_ge",
    "dpm++2m_sde", "dpm++2m_sde_bt", "lms"],
  schedulers: ["discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep", "kl_optimal",
    "lcm", "bong_tangent", "ltx2", "logit_normal", "flux2", "flux", "beta"],
  // LoRAs found in the LoRA folders, with the strength their authors recommend (home, item 8).
  loras: {
    "z-image": [
      { file: "z_image_turbo_distill_patch_lora_bf16.safetensors", label: "Distill patch", strength: 1.0, have: true,
        page: "https://huggingface.co/Comfy-Org/z_image_turbo" },
      { file: "Turbo_Booster_v1-fp16.safetensors", label: "Turbo Booster v1", strength: 0.1, have: true,
        page: "https://huggingface.co/aifeifei798/Z-Image-Turbo-Booster-v1" },
    ],
    // For Anima Aesthetic and Base: CFG 1 and 8 steps instead of CFG 4 and 30 (author's recommendation).
    // Alimama (Alibaba) FLUX.1-Turbo-Alpha: the Fast and Normal speeds of Kontext switch it on by themselves.
    "flux1": [
      { file: "flux1-turbo-alpha.safetensors", label: "Turbo Alpha (Alimama)", strength: 1.0, have: false, models: ["flux1-kontext-dev"],
        page: "https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha" },
    ],
    "anima": [
      // "models": only these models use it; it is taken off when another model is picked (home, A8: it stayed on Turbo).
      { file: "anima-turbo-lora-v0.2.safetensors", label: "Turbo LoRA v0.2", strength: 1.0, have: false, models: ["anima-aesthetic"],
        page: "https://huggingface.co/circlestone-labs/Anima-Official-LoRAs" },
    ],
  },
  // Files the converter can read, found in the model folders.
  sources: [
    { path: "diffusion_models/z_image_turbo_bf16.safetensors", name: "z_image_turbo_bf16", kind: "Diffusion model", format: "bf16", sizeGB: 12.3, where: "models", layers: 240 },
    { path: "text_encoders/qwen_3_4b.safetensors", name: "qwen_3_4b", kind: "Text encoder", format: "bf16", sizeGB: 8.0, where: "models", layers: 252 },
    { path: "text_encoders/qwen_3_4b_fp8_mixed.safetensors", name: "qwen_3_4b_fp8_mixed", kind: "Text encoder", format: "fp8", sizeGB: 5.6, where: "models", layers: 252 },
  ],
  converted: [
    { path: "diffusion_models/z_image_turbo_sdengine_int8.safetensors", name: "z_image_turbo_sdengine_int8" },
    { path: "diffusion_models/z_image_turbo_int8_convrot.safetensors", name: "z_image_turbo_int8_convrot (Comfy-Org)" },
    { path: "text_encoders/qwen_3_4b_sdengine_int8.safetensors", name: "qwen_3_4b_sdengine_int8" },
  ],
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
  "theme", "dock", "lang", "backend", "threads", "weights", "weightsBy", "vaeTiling", "livePreview", "hwKey",
  "dirModels", "dirLoras", "dirExtra", "dirOutput", "format",
  "mode", "sub", "prompt", "model", "speed", "ratio", "portrait", "side", "custom", "count", "seed", "seedMode", "negative",
  "styles", "loras", "steps", "cfg", "sampler", "scheduler", "img2img", "inpaint", "outpaint", "quant", "te", "clip", "vae", "cnModel", "loaderOpen",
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
  const m = MOCK.models[0];
  return {
    theme: "dark", dock: "right", lang: browserLang(), hw: null, hwKey: "", outputDir: "", version: "", sdcpp: null, sdcppBuild: null, quantFiles: null,
    backend: "auto", threads: MOCK.hardware.threads, weights: "int8", weightsBy: {},
    // Without tiling, GPUs with 2 GB or less run out of memory in the VAE (home: OOM at 768x512, Vulkan device lost).
    vaeTiling: !!MOCK.hardware.gpu && MOCK.hardware.vramGB <= 2, livePreview: true,
    dirModels: "models", dirLoras: "models/loras", dirExtra: "", dirOutput: "outputs", format: "png",
    mode: "create",
    sub: { create: "Setup", img2img: "Image", edit: "Image", inpaint: "Mask", outpaint: "Extend", controlnet: "Control", quant: "Convert" },
    prompt: "a cozy reading nook by a rainy window, warm lamp light, film photo",
    model: m.id, speed: m.defaultSpeed, ratio: "1:1", portrait: false, side: defaultSide(m), custom: null, count: 1, seed: 42, seedMode: "random", negative: "",
    styleQuery: "", styles: [], styleCat: "all", styleList: [], loras: [], te: {}, clip: {}, vae: {}, cnModel: {}, loaderOpen: true,
    steps: 8, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler,
    img2img: { strength: m.img2imgStrength ?? 0.75 },
    inpaint: { brush: 40, denoise: 0.8, erase: false },
    outpaint: { left: false, right: true, top: false, bottom: false, px: 256 },
    quant: {
      source: "", target: "int8", output: "", group: 256, exclude: DEFAULT_EXCLUDE, compareAfter: true,
      a: "", b: "", report: null,
    },
    job: { log: [] },
    // not saved
    input: "", inputW: 0, inputH: 0, mask: "", controls: [], selControl: 0,
    engine: { status: "off", error: "", control: false, files: {} }, // from /api/status; "ready" generates for real
    learnTick: 0, // bumped when a speed was learned (learnStep)
    scanTick: 0, // bumped when the model folders were scanned: the catalog's "have" flags changed
    running: false, progress: 0, progressText: "", hasResult: false, settingsOpen: false, getParts: [], maskEditor: false, showMask: true,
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
  Alpine.store("i18n", { dicts: {}, list: [{ code: "en", name: "English" }] });
  const d = defaults();
  const saved = loadSaved();
  Alpine.store("ui", Object.assign(d, saved, {
    sub: Object.assign(d.sub, saved.sub || {}),
    quant: Object.assign(d.quant, saved.quant || {}, { report: null }),
  }));
  const s = Alpine.store("ui");
  if (s.dock === "window") s.dock = "right"; // a pop-up cannot reopen without a click
  s.loras.splice(3);
  s.controls.splice(MAX_CONTROLS);
  if (!MOCK.schedulers.includes(s.scheduler)) s.scheduler = d.scheduler; // a saved name sd.cpp no longer has
  if (!MOCK.samplers.includes(s.sampler)) s.sampler = d.sampler;
  loadStyles();
  watchEngine();
  resumeQuantJob();

  Alpine.effect(() => { document.documentElement.dataset.theme = s.theme; });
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
    // A speed whose turbo LoRA is missing is skipped (Kontext without the LoRA starts at its 20 steps).
    const m = model(), sp = [m.speeds.find((x) => x.id === m.defaultSpeed), ...m.speeds].find((x) => x && speedReady(x));
    Object.assign(s, { speed: sp.id, steps: sp.steps, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler });
    if (s.side > m.size.maxSide) s.side = m.size.maxSide;
    s.custom = null;
    if (s.mode === "controlnet" && cnPart().none) s.mode = "create"; // this model has no ControlNet
    if (s.mode === "edit" && !m.edit) s.mode = "img2img"; // nor editing
    // Each model keeps its own weights choice; one never chosen starts from its default for this PC. A choice made for
    // one model must not carry over: int8 picked on Aesthetic (it has no int4) made Turbo, Z-Image and klein twice as
    // slow on the GT 1030 (home, A8 check), and the original is a heavy choice (home, A8).
    const own = (s.weightsBy || {})[m.id];
    s.weights = own && own !== "original" && weightList(m).includes(own) ? own : defaultWeights(m);
    // LoRAs made for other models only (the Anima turbo LoRA is for Aesthetic) are taken off.
    s.loras = s.loras.filter((l) => { const i = loraInfo(l.name); return !i.models || i.models.includes(m.id); });
    s.livePreview = previewByDefault(m);
  });

  // A model picked on the Quantization tab gets the format this PC runs best (int4 on the GT 1030, home, beta test
  // 2026-12-19); a text encoder or VAE gets int8. The person can still change it.
  let quantFor = ""; // only a newly picked source resets the format, not a reload of the file list
  Alpine.effect(() => {
    const f = quantSource();
    if (!f || quantKey(f) === quantFor) return;
    quantFor = quantKey(f);
    const m = f.kind === "diffusion_models" && f.arch && MOCK.models.find((x) => x.arch === f.arch);
    const w = m ? (m.defaultWeights || {})[HW().key || "cpu"] : "";
    // Written after this flush: a write from inside an effect left the summary line on the old format while the
    // button showed the new one (home, qwen_3_4b: int8 lit, "_int4" file, 2026-12-19).
    setTimeout(() => { s.quant.target = ["int8", "mixed", "int4"].includes(w) ? w : "int8"; });
  });

  // Remember the weights picked for each model (see the model switch above).
  Alpine.effect(() => {
    const w = s.weights, id = s.model;
    if ((s.weightsBy || {})[id] !== w) s.weightsBy = Object.assign({}, s.weightsBy, { [id]: w });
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
const model = () => (void S().scanTick, MOCK.models.find((m) => m.id === S().model) || MOCK.models[0]);
// Picture size = shape (aspect ratio) x size class (pixel count of a square with that side),
// rounded to the model's alignment. Custom width/height override both.
const RATIOS = ["1:1", "5:4", "4:3", "3:2", "16:9", "21:9"];
const SIDES = [512, 768, 1024, 1536, 2048, 3072, 4096];
// The picture size a model starts with on this hardware (1024 if the catalog has no value).
const defaultSide = (m = model()) => (m.defaultSide || {})[HW().key] || 1024;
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
const loraList = () => MOCK.loras[model().family] || [];
const loraNames = () => loraList().map((x) => x.file);
const loraInfo = (file) => loraList().find((x) => x.file === file) || { file, label: file, strength: 1 };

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
    d = backend === "CPU" || !b.gpu ? { backend: "CPU" } : { backend, name: b.gpu.name, vram_mb: b.gpu.vram_mb };
  }
  const gpu = d.backend && d.backend !== "CPU" ? d.name : null;
  const short = gpu ? gpu.replace(/^(NVIDIA GeForce|NVIDIA|AMD Radeon|AMD|Intel\(R\)|Intel)\s*/i, "").replace(/\s+/g, "").toLowerCase() : "";
  return {
    key: gpu ? `${d.backend.toLowerCase()}-${short}` : "cpu",
    cpu: h.cpu || MOCK.hardware.cpu, threads: h.threads || MOCK.hardware.threads,
    ramGB: h.ram_gb ? Math.round(h.ram_gb) : MOCK.hardware.ramGB,
    gpu, vramGB: d.vram_mb ? Math.round(d.vram_mb / 102.4) / 10 : 0, backend: gpu ? d.backend : "CPU",
  };
}

// Called with each engine status: the first time a PC (or device) is seen, the settings that depend on it are
// set to its defaults (weights, picture size); later the user's own choice stays.
function applyHardware(st) {
  if (!(st.device && st.device.backend) && !(st.sdcpp && st.sdcpp.build)) return;
  const s = S(), hw = hwFromStatus(st);
  s.hw = hw;
  s.vaeTiling = !!st.vae_tiling; // config.json decides; the checkbox shows it
  if (s.hwKey === hw.key) return;
  s.hwKey = hw.key;
  const m = model();
  s.weightsBy = {}; // choices made for another device
  s.weights = defaultWeights(m);
  s.livePreview = previewByDefault(m);
  s.side = defaultSide(m);
  s.threads = hw.threads;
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
const fam = () => (void S().scanTick, MOCK.families[model().family]);
// The weights a model comes in (Anima Aesthetic: only int8); a choice the model lacks falls back to its first.
// The weights a model offers: our int8/mixed/int4, and the official bf16 original only when its file is in the
// folder (full quality for strong PCs, user 2026-12-12). scanTick makes the list follow the folder scan.
const weightList = (m = model()) => (S().scanTick, ["int8", "mixed", "int4", "original"].filter((w) => m.dit[w] && (!m.dit[w].original || m.dit[w].have))
  .concat(Object.keys(m.dit).filter((k) => k.startsWith("file:"))));
// The weights class of a choice: int8 / mixed / int4 / original; a renamed file ("file:<name>") has the class of its
// format, so the catalog's timing and RAM numbers apply to it.
const wclass = (w = weightsOf(), m = model()) => (m.dit[w] || {}).cls || w;
const weightsOf = (m = model()) => (weightList(m).includes(S().weights) ? S().weights : weightList(m)[0]);
// The original's format from the file name found: fp16 / fp8 / fp32, otherwise bf16.
// (?<![a-z]): "bf16" must not read as "f16".
const originalFormat = (d) => {
  const n = d.found || d.file;
  return /(?<![a-z])fp?16/i.test(n) ? "fp16" : /(?<![a-z])fp?8/i.test(n) ? "fp8" : /(?<![a-z])fp?32/i.test(n) ? "fp32" : "bf16";
};
// What the weights are called: int8 / mixed / int4, or the original's format; in the list with "full quality".
const weightName = (w = weightsOf(), m = model()) => (wclass(w, m) === "original" ? originalFormat(m.dit[w]) : wclass(w, m));
// The weights a model starts with on this PC: its default for the hardware, otherwise int8 or the first it has.
// A file that is in the folder wins over a missing one: with only the official bf16 there, that is picked, not a
// missing int8 with ✗ (beta test from the zip, 2026-12-19).
function defaultWeights(m = model()) {
  const w = (m.defaultWeights || {})[HW().key || "cpu"] || "int8", list = weightList(m);
  const have = [w, ...list].filter((k) => list.includes(k) && partOK(m.dit[k]));
  return have[0] || (list.includes(w) ? w : list[0]);
}
// The live preview is on by default unless a frame costs more than half a step on this PC: Anima's taew2_1 on the
// GT 1030 adds 6.7 s to a 4.2 s step (home, A8). The user can still turn it on.
function previewByDefault(m = model()) {
  const hw = HW().key || "cpu", fam = MOCK.families[m.family], tae = fam.vae.find((v) => (v.tae || fam.previewVae) && v.preview512);
  if (!tae) return !fam.noPreview;
  const row = m.secPerStep512[hw] || m.secPerStep512.cpu, step = row[defaultWeights(m)] || row.int8;
  const frame = tae.preview512[hw] ?? tae.preview512.cpu;
  return frame <= step / 2;
}
// Every list shows the file name exactly as it is in the folder (user, 2026-12-19).
const fileName = (p) => (p ? p.found || p.file : "");
const ditPart = (m = model()) => {
  const d = m.dit[weightsOf(m)];
  return Object.assign({ ours: !d.original, page: m.page, role: "Model" }, d);
};
// A text encoder or VAE list shows the catalog's missing files (with ✗) only while none of that kind is there:
// then the person needs one of them; once a working file is in the folder, the others are noise (user, 2026-12-12).
const shownParts = (list) => (list.some((x) => x.have) ? list.filter((x) => x.have) : list);
// Files stable-diffusion.cpp cannot load: NVFP4 layers (Comfy-Org's qwen_3_4b_fp8_mixed). The Quantization tab
// turns them into int8 (beta test, 2026-12-19). Filled by scanModels from the files' formats.
const UNREADABLE = new Set();
// The real size of each file that is there: a file found under another name of a catalog entry (the bf16
// qwen_3_4b, 8.04 GB) is not the entry's 4.42 GB (home, beta test 2026-12-19).
const SIZES = new Map();
const needsConvert = (p) => !!p && !!p.have && UNREADABLE.has(fileName(p));
// The mark after a file in a picker: missing ✗, to be converted first ⚠.
const fileMark = (p) => (!p || !p.have ? " ✗" : needsConvert(p) ? " ⚠" : "");
const partOK = (p) => !!p && !!p.have && !needsConvert(p);
// A part picked by default: one that is there and loads, then one that is there, then the first.
const pickPart = (list, want) => list.find((x) => x.file === want) || list.find((x) => partOK(x) && !x.other)
  || list.find((x) => x.have && !x.other) || list[0];
// Every file the model needs is there and loads: a diffusion model, a text encoder (and CLIP-L) and a full VAE.
function modelComplete(m) {
  const f = MOCK.families[m.family] || {};
  const any = (list, ok = () => true) => (list || []).some((x) => partOK(x) && ok(x));
  return any(Object.values(m.dit)) && any(f.te) && (!f.clip || any(f.clip)) && any(f.vae, (x) => !x.tae);
}
function tePart() {
  return pickPart(shownParts(fam().te), S().te[model().family]);
}
function vaePart() {
  return pickPart(shownParts(fam().vae), S().vae[model().family]);
}
// A model without a ControlNet gets an empty part, so the ControlNet tab shows that instead of breaking.
const NO_CN = { file: "", label: "No ControlNet for this model", have: false, types: [], none: true };
function cnPart() {
  const list = fam().controlnet || [], want = S().cnModel[model().family];
  // "other" files are offered, never picked on their own: an unknown file may not fit the model.
  return list.find((x) => x.file === want) || list.find((x) => x.have && !x.other) || list[0] || NO_CN;
}
// The mode tabs; ControlNet and Edit only for a model that has them.
const modesShown = () => MODES.filter((m) => (m.id !== "controlnet" || !cnPart().none) && (m.id !== "edit" || model().edit));
// Sampling choices of the model (FLUX.2 has its own scheduler).
const schedulers = () => MOCK.schedulers;
function clipPart() {
  if (!fam().clip) return null;
  return pickPart(shownParts(fam().clip), S().clip[model().family]);
}
// A speed that switches a turbo LoRA on (Kontext): the file if it is in the LoRA folder.
function speedLora(sp = model().speeds.find((x) => x.id === S().speed)) {
  if (!sp || !sp.lora) return null;
  const l = loraList().find((x) => x.file === sp.lora);
  return l && l.have ? l : null;
}
const speedReady = (sp) => !sp.lora || !!speedLora(sp);
function bundle() {
  const b = [
    { role: "Model", part: ditPart() },
    { role: "Text encoder", part: tePart() },
    { role: "VAE", part: vaePart() },
  ];
  if (clipPart()) b.splice(2, 0, { role: "CLIP-L", part: clipPart() });
  return b;
}
const missing = () => bundle().filter((b) => !b.part.have).map((b) => b.role);
// The Model block lists only its own files; a missing ControlNet is shown once, in the CONTROLNET tab.
const missingAll = missing;
// "Where to get": we never download by ourselves; we show the official page and where to put the file.
function downloadMissing() {
  S().getParts = bundle().filter((b) => !b.part.have).map((b) => Object.assign({ role: b.role }, b.part));
}
const bundleOK = () => missing().length === 0;
function loaderSummary() {
  const on = S().loras.filter((l) => l.on).length;
  return `${fileName(ditPart())} · ${fileName(tePart())} · ${fileName(vaePart())}` + (on ? ` · LoRA ×${on}` : "");
}
function bundleSummary() {
  return bundle().map((b) => `${t(b.role)} <b class="${b.part.have ? "ok" : "bad"}">${b.part.have ? "✓" : "✗"}</b>`).join(" · ");
}
const gbText = (p) => {
  const gb = (p.have && SIZES.get(fileName(p))) || p.gb;
  return gb ? `${gb.toFixed(2)} GB` : "";
};
function downloadPart(p, role = "ControlNet") {
  S().getParts = [Object.assign({ role }, p)];
}
// Sub-folders of the models folder, the same names ComfyUI uses.
const ROLE_DIR = { "Model": "diffusion_models", "Text encoder": "text_encoders", "CLIP-L": "text_encoders", "VAE": "vae", "ControlNet": "controlnet" };
function convertFromGet() {
  S().getParts = [];
  S().mode = "quant";
  S().sub.quant = "Convert";
}
async function recheckFiles() {
  if (!S().engine.server) {
    alert(t("Mockup: the program will look through the model folders again."));
    return;
  }
  await scanModels();
  downloadMissing();
}

// With the engine, the catalog's "have" flags come from the model folders (GET /api/models).
async function scanModels() {
  let found;
  try {
    found = await api("GET", "/api/models");
  } catch (e) {
    return;
  }
  const mark = (list, folder) => (list || []).forEach((x) => {
    if (x.builtin) return; // no file
    x.found = [x.file, ...(x.alt || [])].find((f) => (found[folder] || []).includes(f));
    x.have = !!x.found;
  });
  for (const m of MOCK.models) mark(Object.values(m.dit), "diffusion_models");
  for (const f of Object.values(MOCK.families)) {
    mark(f.te, "text_encoders");
    mark(f.clip, "text_encoders");
    mark(f.vae, "vae");
    mark(f.controlnet, "controlnet");
  }
  for (const list of Object.values(MOCK.loras)) mark(list, "loras");
  addOtherFiles(found);
  let described = null; // format, size and architecture of each file (/api/quant/files)
  try { described = await api("GET", "/api/quant/files"); } catch { /* an older server: no marks */ }
  UNREADABLE.clear();
  SIZES.clear();
  for (const f of described || []) {
    if (/nvfp4/.test(f.format || "")) UNREADABLE.add(f.name);
    if (f.size_gb) SIZES.set(f.name, f.size_gb);
  }
  addRenamedModels(found, described);
  // A missing file picked while another of the model is there (e.g. just converted): take the one that is there.
  if (!ditPart().have) S().weights = defaultWeights();
  S().scanTick++;
}

// A diffusion model file the catalog does not know by name (renamed, or from elsewhere) joins every model whose
// architecture it has: the server hashes its layer names (convert.Summary.Arch), the same for any format or name.
// Its format picks the catalog row for the estimate (int8 / mixed / int4, a float one counts as the original).
function addRenamedModels(found, files) {
  for (const m of MOCK.models) for (const k of Object.keys(m.dit)) if (k.startsWith("file:")) delete m.dit[k];
  const known = new Set();
  for (const m of MOCK.models) for (const d of Object.values(m.dit)) [d.file, ...(d.alt || [])].forEach((f) => known.add(f));
  const names = (found.diffusion_models || []).filter((f) => !known.has(f));
  if (!names.length) return;
  for (const f of files || []) {
    if (f.kind !== "diffusion_models" || !names.includes(f.name) || !f.arch) continue;
    const cls = ["int8", "mixed", "int4"].includes(f.format) ? f.format : "original";
    for (const m of MOCK.models) {
      if (m.arch !== f.arch) continue;
      m.dit["file:" + f.name] = { file: f.name, found: f.name, gb: f.size_gb, have: true, other: true, ours: false,
        original: cls === "original", cls };
    }
  }
}

// Files in the folders that the catalog does not know (rule 2: any safetensors in FP8 / FP16 / BF16 / INT8 / INT4)
// join every family's list as "other". They take the timing numbers of the family's first entry of the same kind,
// so the estimate stays rough for them. Known files of other families are left out: they belong to another model.
function addOtherFiles(found) {
  const known = new Set();
  const add = (list) => (list || []).forEach((x) => [x.file, ...(x.alt || [])].forEach((f) => known.add(f)));
  for (const m of MOCK.models) add(Object.values(m.dit));
  for (const f of Object.values(MOCK.families)) { add(f.te); add(f.clip); add(f.vae); add(f.controlnet); }
  for (const list of Object.values(MOCK.loras)) add(list.filter((x) => !x.other));
  const others = (folder) => (found[folder] || []).filter((f) => !known.has(f));
  const fmt = (f) => originalFormat({ file: f });
  const join = (list, folder, base) => {
    const kept = list.filter((x) => !x.other);
    for (const f of others(folder)) {
      const like = base(f, kept);
      kept.push(Object.assign({}, like, { file: f, alt: [], found: f, have: true, other: true, ours: false, page: "",
        // The list shows "label · file": a text encoder by its format (like the catalog's "int8"), the rest by name.
        label: folder === "text_encoders" ? fmt(f) : f.replace(/\.safetensors$/i, ""), fmt: fmt(f) }));
    }
    list.splice(0, list.length, ...kept);
  };
  // A VAE file named "tae..." is a tiny autoencoder: it takes the numbers of the family's TAE.
  const vaeLike = (f, list) => (/^tae/i.test(f) && list.find((v) => v.tae)) || list.find((v) => !v.tae) || {};
  for (const fam of Object.values(MOCK.families)) {
    join(fam.te, "text_encoders", (f, list) => list[0] || {});
    if (fam.clip) join(fam.clip, "text_encoders", (f, list) => list[0] || {});
    join(fam.vae, "vae", vaeLike);
    // An unknown ControlNet joins only the families whose model can take one in sd.cpp (they have a catalog entry):
    // the ControlNet tab must not appear for klein or Anima because of a stray file.
    if (fam.controlnet.some((x) => !x.other)) join(fam.controlnet, "controlnet", (f, list) => list[0] || {});
  }
  for (const [famId, list] of Object.entries(MOCK.loras)) join(list, "loras", () => ({ strength: 1 }));
  for (const famId of Object.keys(MOCK.families)) {
    if (!MOCK.loras[famId]) { MOCK.loras[famId] = []; join(MOCK.loras[famId], "loras", () => ({ strength: 1 })); }
  }
}

// Peak RAM of the whole job. sd.cpp loads and frees the parts one after another, so the peak is the largest
// phase: text encoder; sampling = model + LoRA (forward) + ControlNet; VAE decode = its buffer at this size.
// Checked against the CPU runs: int8 6.2, int4 4.3, int4 + ControlNet 6.7, mixed + ControlNet 7.7, 1024x1024 6.8 GB.
function ramPeak() {
  const m = model(), cn = S().mode === "controlnet" ? cnPart() : null;
  const { w, h } = outputSize(), area = (w * h) / (512 * 512);
  let dit = m.ramGB[wclass(weightsOf(m), m)];
  if (S().loras.some((l) => l.on)) dit += m.ramLoraGB || 0;
  if (cn) dit += cn.ramAddGB ?? cn.gb ?? 0;
  // A text encoder file bigger than the catalog's (the bf16 qwen_3_4b, 8.04 GB, in place of int8 4.42) adds its
  // extra size: home, klein on the GT 1030, sd-server peak 8.28 GB with it, the panel said 4.3 (2026-12-19).
  const tp = tePart(), teReal = tp.have && SIZES.get(fileName(tp));
  const te = (tp.ramGB ?? tp.gb) + Math.max(0, teReal ? teReal - tp.gb : 0);
  const vae = vaePart().gb + (vaePart().buf512 || 0) * area;
  // A card with little memory runs with --offload-to-cpu (sdcpp.Tuning: under 6 GB): the model, the text encoder and
  // the VAE all stay in RAM at once. Home, GT 1030, klein int4 (2.02 GB file): 5.75 GB with the int8 encoder
  // (4.42 GB), 8.28 GB with bf16 (8.04 GB), 6.18 GB at 1024x1024 instead of 512. Fitted on those three:
  // model + 0.7 x encoder + VAE + 0.3 GB, plus 0.14 GB per extra 512x512 of picture.
  const g = HW().gpu && HW().vramGB > 0 && HW().vramGB < 6;
  if (g) {
    const real = (p) => (p.have && SIZES.get(fileName(p))) || p.gb || 0;
    const off = real(ditPart()) + 0.7 * (real(tp) || te) + real(vaePart()) + 0.3 + 0.14 * Math.max(0, area - 1)
      + (cn ? cn.ramAddGB ?? cn.gb ?? 0 : 0);
    return Math.round(off * 10) / 10;
  }
  return Math.round(Math.max(te, dit, vae) * 10) / 10;
}
function fit() {
  const need = ramPeak(), have = HW().ramGB;
  if (need <= have * 0.6) return ["ok", "Fits your PC"];
  if (need <= have * 0.9) return ["warn", "Tight: close other apps"];
  return ["bad", "Too big: use int4"];
}

// A speed preset sets the whole sampling row; editing that row afterwards un-highlights the preset.
function setSpeed(sp) {
  const m = model();
  Object.assign(S(), { speed: sp.id, steps: sp.steps, cfg: m.cfg, sampler: m.sampler, scheduler: m.scheduler });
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

function estimateParts() {
  const { w, h } = outputSize();
  const area = (w * h) / (512 * 512), hw = HW().key;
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
  const wc = wclass(weightsOf(m), m), learned = learnedStep(m), catalog = (m.secPerStep512[hw] || {})[wc];
  const rough = learned == null && catalog == null;
  let mult = (points ? areaFromPoints(points, area) : Math.pow(area, exp)) * (S().cfg > 1 ? 2 : 1);
  const slow = m.slowdown[hw] || m.slowdown.cpu;
  if (S().mode === "controlnet" && S().controls.length) mult *= cnPart().slowdown ?? slow.controlnet;
  if (S().mode === "edit") mult *= slow.edit || 2;
  if (S().loras.some((l) => l.on) || speedLora()) mult *= slow.lora;
  // A weight this hardware has no number for takes the CPU's (rough), never NaN.
  let perStep = (learned ?? row[wc] ?? (m.secPerStep512.cpu || {})[wc] ?? row.int8) * mult;
  const sec = (table, fallback) => (table || {})[hw] ?? fallback;
  const vae = vaePart(), decode512 = sec(vae.decode512, (vae.decode512 || {}).cpu ?? 16);
  const tae = fam().vae.find((v) => v.tae || (fam().previewVae && v.preview512));
  const preview = S().livePreview && tae ? sec(tae.preview512, tae.preview512.cpu) * area : 0;
  // Without a preview cost for this hardware the CPU's is a guess; a step learned through it would be wrong
  // (home: 10.8 s/step with the preview on the GT 1030 minus the CPU's 3 s gave 7.73 instead of ~9.4).
  const previewKnown = !preview || (tae.preview512 || {})[hw] != null;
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
  return { steps, perStep, before: prompt + encode, decode: decode512 * Math.pow(area, sec(vae.decodeExp, 1)), mult, preview, previewKnown, rough };
}

// Speeds measured on this PC: s/step at 512x512, CFG 1, no LoRA / ControlNet / Edit and no preview, by hardware,
// model and weights. Kept in the browser.
const SPEED_KEY = "sdengine-speed-2"; // -2: steps learned before the preview fix are dropped
const speedKey = (m = model()) => `${HW().key || "cpu"}|${m.id}|${weightName(weightsOf(m), m)}`;
// Each key keeps the last 5 measures; the estimate takes their lower median, so one slow run (another program
// using the card: home, Kontext on the GT 1030, 85 s/step instead of 41) does not double the next estimates.
function learnedStep(m = model()) {
  void S().learnTick; // localStorage is not reactive: this makes the estimate and the report follow new measures
  let v;
  try { v = (JSON.parse(localStorage.getItem(SPEED_KEY)) || {})[speedKey(m)]; } catch { return null; }
  if (v == null) return null;
  const a = [].concat(v).filter((x) => x > 0).sort((x, y) => x - y);
  return a.length ? a[Math.floor((a.length - 1) / 2)] : null;
}
function learnStep(perStep, est) {
  if (!est.previewKnown) return;
  const base = (perStep - est.preview) / est.mult;
  if (!(base > 0) || !isFinite(base)) return;
  let all = {};
  try { all = JSON.parse(localStorage.getItem(SPEED_KEY)) || {}; } catch { /* a broken entry is replaced */ }
  const k = speedKey();
  all[k] = [].concat(all[k] ?? []).concat(Math.round(base * 100) / 100).slice(-5);
  localStorage.setItem(SPEED_KEY, JSON.stringify(all));
  S().learnTick++; // the estimate and the report read it again
}

function estimateSeconds() {
  const p = estimateParts();
  return p.before + p.steps * p.perStep + p.decode;
}

function fmtTime(sec) {
  sec = Math.round(sec); // round first: 299.6 s is "5 min 0 s", not "4 min 60 s" (home, A8)
  if (sec < 90) return `${sec} s`;
  return `${Math.floor(sec / 60)} min ${sec % 60} s`;
}

function estimateText() {
  const n = Number(S().count) || 1, sec = estimateSeconds();
  return `${t("Estimated on this PC")}: ~${fmtTime(sec)} ${t("per image")}` + (n > 1 ? `, ~${fmtTime(sec * n)} ${t("for")} ${n}` : "") +
    (estimateParts().rough ? ` (${t("rough until the first picture")})` : "");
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
  if (S().loras.length >= 3) return;
  const first = loraList()[0];
  S().loras.push({ id: Date.now() + uid++, name: first.file, weight: first.strength, on: true });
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
// (high 0.08, low 0.04, weak 0.5, strong 1). Home and office tested ControlNet with that map (item 10, T7),
// so the map made here is the same; the port keeps sd.cpp's quirks (direction bins, 6-neighbour check).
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
      let q = 1, p = 1;
      if ((0 >= a && a < 22.5) || (157.5 >= a && a <= 180)) { q = G[i + w]; p = G[i - w]; }
      else if (22.5 >= a && a < 67.5) { q = G[i - w + 1]; p = G[i + w - 1]; }
      else if (67.5 >= a && a < 112.5) { q = G[i + 1]; p = G[i - 1]; }
      else if (112.5 >= a && a < 157.5) { q = G[i - w - 1]; p = G[i + w + 1]; }
      r[i] = G[i] >= q && G[i] >= p ? G[i] : 0;
    }
  }
  // Hysteresis (threshold_hystersis): values below the low threshold keep their (small) value.
  let rmax = -Infinity;
  for (let i = 0; i < n; i++) rmax = Math.max(rmax, r[i]);
  const ht = rmax * high, lt = ht * low;
  for (let i = 0; i < n; i++) {
    if (r[i] >= ht) r[i] = strong;
    else if (r[i] <= ht && r[i] >= lt) r[i] = weak;
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) if (!(x >= 3 && x <= w - 3 && y >= 3 && y <= h - 3)) r[y * w + x] = 0;
  }
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (r[i] !== weak) continue;
      const near = r[i - w + 1] === strong || r[i + 1] === strong || r[i - w] === strong ||
        r[i + w] === strong || r[i - w - 1] === strong || r[i - 1] === strong;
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
    if (maskC.width !== img.width || maskC.height !== img.height) {
      maskC.width = img.width;
      maskC.height = img.height;
    }
    const mg = maskCtx();
    mg.clearRect(0, 0, maskC.width, maskC.height);
    if (s.mask) mg.drawImage(await loadImage(s.mask), 0, 0);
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
  if (s.mode !== "quant" && !bundleOK()) return `${t("Missing files")}: ${missing().map(t).join(", ")}`;
  if (s.mode === "controlnet") {
    if (!cnPart() || !cnPart().have) return "The ControlNet model is not installed.";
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
    if (missing().length) return downloadMissing();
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
      mode: s.mode, prompt: s.prompt, model: model().name, weights: weightName(), seed, steps, cfg: s.cfg,
      sampler: s.sampler, scheduler: s.scheduler, size: `${canvas.width}x${canvas.height}`,
      styles: stylesOn() ? [...s.styles] : [], finalPrompt: styledPrompt().prompt, loras: s.loras.filter((l) => l.on).map((l) => `${l.name}:${l.weight}`),
    });
  }
  s.running = false;
  if (run.stop && gallery.length) showFromGallery(active);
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
  return ["create", "img2img", "inpaint", "outpaint"].concat(model().edit ? ["edit"] : [],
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

async function watchEngine() {
  for (;;) {
    try {
      const st = await api("GET", "/api/status");
      // The folders are read as soon as the server answers, also while the engine is off (files missing).
      const first = !S().scanTick;
      S().engine = { status: st.status, error: st.error || "", control: !!st.controlnet, files: st.files || {}, server: true };
      S().outputDir = st.output_dir || "";
      S().version = st.version || "";
      S().sdcpp = st.sdcpp || null;
      S().sdcppBuild = st.sdcpp_build || null;
      applyHardware(st);
      if (first) {
        await scanModels();
        // The first look picks a model whose files are all there, not Z-Image with crosses and an error at the top
        // while klein and Anima lie complete in the folders (home, beta test 2026-12-19).
        if (!modelComplete(model())) {
          const m = MOCK.models.find(modelComplete);
          if (m) S().model = m.id;
        }
      }
    } catch (e) {
      S().engine = { status: "off", error: "", server: false }; // a plain file server (no /api/): the mockup
    }
    const st = S().engine.status, b = S().sdcpp;
    const waiting = b && !b.installed; // the engine starts by itself once its download is done
    if ((st === "off" || st === "failed") && !waiting) return;
    await sleep(st === "ready" ? 10000 : waiting && b.download.state !== "downloading" ? 3000 : 1000);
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
async function sdcppDownload() {
  try {
    await api("POST", "/api/sdcpp/download");
    S().sdcpp.download = { state: "downloading", done: 0, total: S().sdcpp.size };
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
  if (e.server && /^files not found/.test(e.error) && !sdcppNeeded() && bundleOK()) return t("engine starts with the picked files on Generate");
  if (e.error) return `${t("engine off")}: ${t(e.error)}`; // e.g. model files missing: say which
  return t("mockup: generation is simulated");
}

// The files picked in the Model block (and the ControlNet tab). sd-server is restarted with them when they
// differ from the ones it runs with; it loads the weights only for the first job, so that takes seconds.
// The ControlNet goes only to ControlNet jobs: once it has run, sd-server keeps its weights in RAM until it
// restarts (home, stage 1: 13.7 GB idle on the GT 1030 PC), so the next job of another mode restarts it without.
function engineFiles() {
  const cn = cnPart();
  const name = (p) => p.found || p.file; // the file on disk, maybe under an "alt" name
  const control = S().mode === "controlnet" && cn && cn.have && !cn.builtin ? name(cn) : "";
  // The live preview's TAE must match the model's latents: the family names it, or none (FLUX.2 has no TAE here).
  const tae = fam().vae.find((v) => v.tae && v.have);
  const te = fam().teFlag === "t5xxl" ? { llm: "", t5xxl: name(tePart()), clip_l: clipPart() ? name(clipPart()) : "" }
    : { llm: name(tePart()) };
  return { diffusion_model: name(ditPart()), ...te, vae: name(vaePart()), control_net: control,
    tae: tae ? name(tae) : fam().previewVae ? "vae" : "none" };
}
async function useFiles() {
  const s = S(), want = engineFiles(), cur = s.engine.files || {};
  if (Object.keys(want).every((k) => (want[k] || "") === (cur[k] || ""))) return;
  s.progressText = t("loading the picked model files…");
  const r = await api("POST", "/api/engine", want);
  let st = r.state;
  while (st.status === "starting" || st.status === "restarting") {
    await sleep(500);
    st = await api("GET", "/api/status");
  }
  s.engine = { status: st.status, error: st.error || "", control: !!st.controlnet, files: st.files || {} };
  if (st.status !== "ready") throw new Error(st.error || st.status);
}

// The LoRAs a job runs with: the picked ones plus the turbo LoRA of the speed (once).
function jobLoras() {
  const list = S().loras.filter((l) => l.on).map((l) => ({ path: l.name, multiplier: Number(l.weight) }));
  const sl = speedLora();
  if (sl && !list.some((l) => l.path === sl.file)) list.push({ path: sl.file, multiplier: sl.strength });
  return list;
}
let currentJob = "";
let retryOnCPU = false;
// The engine runs a graphics card build (CUDA or Vulkan), so the processor build is a way out when it fails.
const onGPU = () => !!S().sdcpp && S().sdcpp.build && S().sdcpp.build !== "cpu";
async function toCPU() {
  const r = await api("POST", "/api/engine/cpu");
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
        sampler: s.sampler, scheduler: s.scheduler, preview: s.livePreview,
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
        learnStep((last.elapsed - first.elapsed) / (last.step - first.step), est); // est: the settings of this job
      }
      if (job.status === "failed") throw new Error(job.error || "sd-server failed");
      if (job.status !== "completed" || !job.images || !job.images.length) continue;
      await drawDataURL(canvas, job.images[0]);
      if (init.mask_image) await keepOriginal(canvas, init.init_image, init.mask_image, blend);
      nextSeed();
      const params = {
        mode: s.mode, prompt: s.prompt, model: model().name, weights: weightName(), seed, steps, cfg: s.cfg,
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
    if (onGPU() && confirm(`${t("Generation failed")}: ${e.message}\n\n${t("The graphics card engine failed. Make this picture on the processor instead? It is slower but works on any PC.")}`)) {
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
    if (gallery.length && (run.stop || run.skip)) showFromGallery(active);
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
    return r.path || "";
  } catch (e) {
    console.warn("not saved:", e);
    return "";
  }
}

function addToGallery(canvas, params) {
  const copy = document.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  copy.getContext("2d").drawImage(canvas, 0, 0);
  gallery.push({ canvas: copy, params });
  const idx = gallery.length - 1;

  const el = document.createElement("div");
  el.className = "thumb";
  el.title = Object.entries(params).map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`).join("\n");
  el.appendChild(copy);
  const actions = document.createElement("div");
  actions.className = "thumb-actions";
  const toInput = document.createElement("button");
  toInput.textContent = t("To input");
  toInput.onclick = () => {
    setInput(copy.toDataURL("image/png"));
    if (S().mode === "create") S().mode = "img2img";
    S().sub[S().mode] = MODE_TAB[S().mode] || "Setup";
  };
  const reuse = document.createElement("button");
  reuse.textContent = t("Reuse");
  reuse.onclick = () => Object.assign(S(), { prompt: params.prompt, seedMode: "fixed", seed: params.seed });
  actions.append(toInput, reuse);
  el.appendChild(actions);
  copy.onclick = () => showFromGallery(idx);
  $("gallery").prepend(el);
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
}

function setActive(idx) {
  active = idx;
  [...$("gallery").children].reverse().forEach((el, i) => el.classList.toggle("active", i === idx));
}

// ====================================================================== quantization
// The Go server lists the model files (GET /api/quant/files) and runs one convert or compare job at a time in the
// background (/api/quant/*). Without it (a plain file server) the tab shows the files from MOCK and simulates.
const quantKey = (f) => `${f.kind}/${f.name}`;
const quantFiles = () => S().quantFiles || MOCK.sources.map((f) => ({
  kind: f.path.split("/")[0], name: f.path.split("/")[1], size_gb: f.sizeGB, format: f.format, layers: f.layers, ours: false,
}));
const quantFind = (key) => quantFiles().find((f) => quantKey(f) === key);
// Convert lists only files it can convert: the originals (bf16, fp16, fp32, fp8, nvfp4). Converting an already
// converted file makes no sense (user, 2026-12-12); those stay in Compare, where they are needed.
const convertSources = () => quantFiles().filter((f) => (S().quantFiles ? f.out : !/^(int8|int4|mixed)$/.test(f.format)));
const quantSource = () => quantFind(S().quant.source);
const quantTarget = () => QUANT_TARGETS.find((q) => q.id === S().quant.target);
const quantReady = () => !!quantSource() && !S().running;
const KIND_LABEL = { diffusion_models: "Diffusion model", text_encoders: "Text encoder", controlnet: "ControlNet" };
// Bytes per weight of a source format; the targets' ratios are to bf16.
const FORMAT_BYTES = { bf16: 2, fp16: 2, fp32: 4, fp8: 1, nvfp4: 0.56, int8: 1.0, mixed: 0.7, int4: 0.5 };

async function loadQuantFiles() {
  try {
    const list = await api("GET", "/api/quant/files");
    S().quantFiles = list || [];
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
  const base = src.name.replace(/\.safetensors$/i, "").replace(/_(bf16|fp16|fp32|fp8|fp8_mixed|fp8_scaled|fp4_mixed|nvfp4)$/i, "");
  return `${base}_sdengine_${S().quant.target}.safetensors`;
}

function quantSummary() {
  const src = quantSource();
  if (!src) return `<span class="dim">${t("Choose a source model in the dock.")}</span>`;
  const q = quantTarget(), out = S().quant.output || quantDefaultOutput();
  const esc = (x) => String(x).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  return `<div><b>${esc(src.name)}</b> (${esc(src.format)}, ${src.size_gb} GB) → <b>${q.id}</b>, ${quantSizeText(q)}</div>` +
    `<div class="dim">${esc(src.kind)}/${esc(out)}</div>`;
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
  if (!S().quantFiles) return runConvertMock();
  s.running = true;
  s.progress = 0;
  s.progressText = "";
  s.job.log = [];
  try {
    await api("POST", "/api/quant/convert", {
      source: { kind: src.kind, name: src.name }, output: s.quant.output || quantDefaultOutput(), mode: q.id,
      group: s.quant.group, exclude: s.quant.exclude, compare_after: s.quant.compareAfter,
    });
    const j = await followQuantJob();
    if (j && j.state === "done") {
      s.quant.output = ""; // the next conversion gets its own default name
      await loadQuantFiles();
      // The new file shows up in the model pickers and is picked (also before the engine runs: beta test, 2026-12-19).
      if (S().engine.server) {
        await scanModels();
        const m = model(), w = weightList(m).find((k) => fileName(m.dit[k]) === j.output);
        if (w) S().weights = w;
        const f = m.family, has = (list) => (list || []).some((x) => fileName(x) === j.output);
        if (src.kind === "text_encoders" && has(fam().te)) S().te = Object.assign({}, S().te, { [f]: j.output });
        else if (src.kind === "text_encoders" && has(fam().clip)) S().clip = Object.assign({}, S().clip, { [f]: j.output });
        else if (src.kind === "vae" && has(fam().vae)) S().vae = Object.assign({}, S().vae, { [f]: j.output });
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
  if (!S().quantFiles) return runCompareMock();
  s.quant.report = null;
  s.running = true;
  s.progress = 0;
  s.job.log = [];
  try {
    await api("POST", "/api/quant/compare", { a: { kind: a.kind, name: a.name }, b: { kind: b.kind, name: b.name } });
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

// The simulated runs, for the mockup without the Go server.
async function runConvertMock() {
  const s = S(), src = quantSource(), q = quantTarget();
  const sizeGB = src.size_gb;
  if (!src) return;
  Object.assign(run, { skip: false, stop: false });
  s.running = true;
  s.progress = 0;
  s.job.log = [];
  const out = s.quant.output || quantDefaultOutput();
  jobLog(`${t("Converting")} ${src.name} → ${out}`);
  jobLog(`mode ${q.id}, group ${s.quant.group}`);
  const n = src.layers || 240;
  let kept = 0, i8 = 0, i4 = 0;
  for (let i = 1; i <= n && !run.stop; i++) {
    const ffn = i % 3 === 0;
    if (i % 17 === 0) kept++;
    else if (q.id === "int4" || (q.id === "mixed" && ffn)) i4++;
    else i8++;
    s.progress = (i / n) * 100;
    s.progressText = `${t("Layer")} ${i}/${n}`;
    if (i % 24 === 0 || i === n) jobLog(`  ${t("layer")} ${i}/${n}`);
    await sleep(12);
  }
  if (run.stop) {
    jobLog(t("Stopped; the unfinished file was removed."));
  } else {
    jobLog(`${t("done")}: ${i8} int8, ${i4} int4, ${kept} ${t("kept in float")}; ${sizeGB} GB → ${(sizeGB * q.ratio).toFixed(2)} GB`);
    if (s.quant.compareAfter) {
      jobLog(`${t("Check against the source")}: ${t("mean cosine")} 0.99991, ${t("worst layer")} 0.99902 (${t("mock numbers")})`);
    }
  }
  s.running = false;
}

async function runCompareMock() {
  const s = S();
  s.quant.report = null;
  s.running = true;
  await sleep(600);
  s.running = false;
  const same = s.quant.a.includes("z_image_turbo_sdengine_int8") && s.quant.b.includes("int8_convrot");
  s.quant.report = [
    ["Layers compared", "240"],
    ["Mean relative error", same ? "0.00000" : "0.01180"],
    ["Mean cosine", same ? "1.000000" : "0.999912"],
    ["Identical int8 codes", same ? "100.00 %" : "—"],
    ["Note", same ? t("Measured: our int8 file equals Comfy-Org int8.") : t("mock numbers")],
  ];
}
