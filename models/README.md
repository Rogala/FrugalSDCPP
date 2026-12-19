# Models

Put each file into its folder. FrugalSDCPP finds them there; press **Look in the folders again** in the interface after adding files.
The file names below are only examples: any name works, FrugalSDCPP recognises a model file by its contents.

| Folder | What | Z-Image Turbo files | FLUX.2 klein 4B files | Anima files |
|---|---|---|---|---|
| `diffusion_models/` | the model itself | `z_image_turbo_sdengine_int8.safetensors` (or `_mixed`, `_int4`) | `flux-2-klein-4b_sdengine_int8.safetensors` (or `_mixed`, `_int4`) | `anima-turbo-v1.2_sdengine_int8.safetensors` (or `_mixed`, `_int4`), `anima-aesthetic-v1.1_sdengine_int8.safetensors` |
| `text_encoders/` | the text encoder of the model | `qwen_3_4b_sdengine_int8.safetensors` (convert `qwen_3_4b_fp8_mixed.safetensors` or `qwen_3_4b.safetensors` to int8 first) | the same `qwen_3_4b_sdengine_int8.safetensors` | `qwen_3_06b_base.safetensors` (as it is) |
| `vae/` | turns the result into a picture | `ae.safetensors`, and `taef1.safetensors` for the live preview | `full_encoder_small_decoder.safetensors` (faster) or `flux2-vae.safetensors`, and `taef2.safetensors` for the live preview | `qwen_image_vae.safetensors`, and `taew2_1.safetensors` for the live preview |
| `loras/` | optional LoRAs | any LoRA made for the model | any LoRA made for the model | `anima-turbo-lora-v0.2.safetensors` (Aesthetic at CFG 1 and 8 steps), any LoRA made for Anima |
| `controlnet/` | optional ControlNet | `Z-Image-Turbo-Fun-Controlnet-Union-2.1_sdengine_int8.safetensors` | none needed: the map guides Edit | `anima-lllite-lineart-1`, `-pose-1`, `-depth-1`, `-scribble-1` `.safetensors` (one file per control type, 8–23 MB) |

Official pages:

- Z-Image Turbo: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- Qwen3-4B (text encoder): https://huggingface.co/Comfy-Org/z_image_turbo (`split_files/text_encoders`). Its
  `qwen_3_4b_fp8_mixed` has NVFP4 layers the engine cannot read: convert it to int8 on the **Quantization** tab first.
- FLUX VAE (`ae.safetensors`): https://huggingface.co/black-forest-labs/FLUX.1-schnell
- TAE (`taef1.safetensors`): https://huggingface.co/madebyollin/taef1
- ControlNet Union 2.1: https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1
- FLUX.2 klein 4B: https://huggingface.co/black-forest-labs/FLUX.2-klein-4B (the bf16 file to convert:
  https://huggingface.co/Comfy-Org/flux2-klein-4B, which also has `flux2-vae.safetensors`)
- FLUX.2 small decoder (`full_encoder_small_decoder.safetensors`, same picture, faster decoding):
  https://huggingface.co/black-forest-labs/FLUX.2-small-decoder
- TAE for FLUX.2 (`taef2.safetensors`): https://huggingface.co/madebyollin/taef2
- Anima (Turbo, Aesthetic, the text encoder and the VAE): https://huggingface.co/circlestone-labs/Anima.
  Its license allows **non-commercial use only**; read it there before you use the pictures.
- Anima turbo LoRA: https://huggingface.co/circlestone-labs/Anima-Official-LoRAs
- Anima ControlNet-LLLite (in its `model_patches` folder; non-commercial, as Anima): https://huggingface.co/Comfy-Org/Anima-LLLite
- TAE for Anima (`taew2_1.safetensors`, in its `safetensors` folder): https://github.com/madebyollin/taehv

### Editing models

| Folder | FLUX 3 klein | Mage-Flow Edit Turbo | FLUX.1 Kontext dev |
|---|---|---|---|
| `diffusion_models/` | `flux3-image-klein-bf16.safetensors` → convert to int8 / mixed / int4 | `mage_flow_edit_turbo_bf16.safetensors` → convert | `flux1-kontext-dev.safetensors` (bf16) → convert |
| `text_encoders/` | `qwen3vl_4b_bf16.safetensors` (or convert it to int8) | the same Qwen3-VL 4B | `t5xxl_fp16.safetensors` (or convert it to int8) and `clip_l.safetensors` |
| `vae/` | `full_encoder_small_decoder.safetensors` or `flux2-vae.safetensors`, `taef2.safetensors` for the preview | `mage_flow_vae_bf16.safetensors` | `ae.safetensors`, `taef1.safetensors` for the preview |
| `loras/` | — | — | `flux1-turbo-alpha.safetensors` for the Fast and Normal speeds (4–8 steps) |

- FLUX 3 klein: https://huggingface.co/black-forest-labs/flux-3-image-klein (the files: https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
- Mage-Flow (MIT): https://github.com/microsoft/Mage, the files: https://huggingface.co/Comfy-Org/Mage-Flow
- FLUX.1 Kontext dev (**non-commercial**, FLUX.1 [dev] licence): https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev
- T5-XXL and CLIP-L: https://huggingface.co/comfyanonymous/flux_text_encoders
- Turbo LoRA (Alimama): https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha
- TAE for FLUX.1 (`taef1.safetensors`): https://github.com/madebyollin/taesd

Files named `_sdengine_int8`, `_mixed` and `_int4` are our smaller formats, made from the official weights on the
**Quantization** tab (it works before the engine has its files). `FrugalSDCPP convert -mode int8 <in> <out>` in a
command window does the same.
