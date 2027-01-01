# Models

Put each file into its folder. FrugalSDCPP finds them there; press **Look in the folders again** in the interface after adding files.
The file names below are only examples: any name works, FrugalSDCPP recognises a model file by its contents. Only keep the words `turbo`, `edit`
and `tile` if the official name has them: such files look the same inside as the ones without the word, and the program would set the wrong number of steps.

| Folder | What | Z-Image Turbo files | FLUX.2 klein 4B files | Anima files |
|---|---|---|---|---|
| `diffusion_models/` | the model itself | `z_image_turbo_fsdcpp_int8.safetensors` (or `_mixed`, `_int4`) | `flux-2-klein-4b_fsdcpp_int8.safetensors` (or `_mixed`, `_int4`) | `anima-turbo-v1.2_fsdcpp_int8.safetensors` (or `_mixed`, `_int4`), `anima-aesthetic-v1.1_fsdcpp_int8.safetensors` |
| `text_encoders/` | the text encoder of the model | `qwen_3_4b_fsdcpp_int8.safetensors` (convert `qwen_3_4b_fp8_mixed.safetensors` or `qwen_3_4b.safetensors` to int8 first) | the same `qwen_3_4b_fsdcpp_int8.safetensors` | `qwen_3_06b_base.safetensors` (as it is) |
| `vae/` | turns the result into a picture | `ae.safetensors`, and `taef1.safetensors` for the live preview | `full_encoder_small_decoder.safetensors` (faster) or `flux2-vae.safetensors`, and `taef2.safetensors` for the live preview | `qwen_image_vae.safetensors`, and `taew2_1.safetensors` for the live preview |
| `loras/` | optional LoRAs | any LoRA made for the model | any LoRA made for the model | `anima-turbo-lora-v0.2.safetensors` (Aesthetic at CFG 1 and 8 steps), any LoRA made for Anima |
| `controlnet/` | optional ControlNet | `Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2602-8steps_fsdcpp_int8.safetensors` (1 GB, for 16 GB of RAM) or `…-Union-2.1-2602-8steps_fsdcpp_int8` (3.4 GB, holds the map stronger); `…-Tile-2.1-lite-2601-8steps` for Tile | none needed: the map guides Edit | `anima-lllite-any-test-like-v2.safetensors` (Canny, line art, scribble, gray; 16 MB), `anima-lllite-pose-1`, `-depth-1` `.safetensors` (8–23 MB) |
| `preprocessors/` | optional: depth and pose maps from any picture | `depth_anything_v2_small.onnx`, `yolox_s.onnx`, `dw-ll_ucoco_384.onnx` | the same | the same |
| `upscale_models/` | optional: makes pictures larger (Upscale) | `RealESRGAN_x4plus.pth` or `RealESRGAN_x4plus_anime_6B.pth`: any ESRGAN or MoSR net, `.pth` or `.safetensors` | the same | the same |

`latent_upscale_models/` holds the upscalers of video models: `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` (faster) and `ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors` (starts from a larger video, slower; LTX-2.3, https://huggingface.co/Lightricks/LTX-2.3) for sharp 720p videos in Image/Video.

SeedVR2 enlarges pictures too: `seedvr2_3b_fsdcpp_int8.safetensors` goes into `diffusion_models/`, `seedvr2_ema_vae_fp16.safetensors` into `vae/`.
So does RelayVSR ×2: `relayvsr_x2_lightx2v_fsdcpp_int8.safetensors` into `diffusion_models/`, `relayvsr_flash_vae_x2_fp32.safetensors` into `vae/`.
For these two, for LoRAs and for the files of `latent_upscale_models/`, put the files themselves here: a symbolic link to a file outside the model folders does not work (other models can be links). A folder on another disk can be added in **Settings**.

Official pages:

- Depth maps: https://huggingface.co/onnx-community/depth-anything-v2-small (`onnx/model.onnx`, rename it to `depth_anything_v2_small.onnx`)
- Pose maps: https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 (`yolox_s.onnx`) and https://huggingface.co/yzd-v/DWPose (`dw-ll_ucoco_384.onnx`)
- Already in `upscale_models/` of the downloaded archive: `RealESRGAN_x4plus.pth`, `RealESRGAN_x4plus_anime_6B.pth` and `4xNomos2_hq_mosr.pth`. Their pages are the next two.
- Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN/releases (`RealESRGAN_x4plus.pth` in v0.1.0, `RealESRGAN_x4plus_anime_6B.pth` in v0.2.2.4)
- MoSR: https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_mosr (`4xNomos2_hq_mosr.pth`)
- SeedVR2 3B and its VAE: https://huggingface.co/Comfy-Org/SeedVR2
- RelayVSR ×2 and its VAE: https://huggingface.co/lightx2v/RelayVSR_X2 (`wan_x2.safetensors`, `flash_x2.safetensors`; rename them as above)
- Z-Image Turbo: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo
- Qwen3-4B (text encoder): https://huggingface.co/Comfy-Org/z_image_turbo (`split_files/text_encoders`). Its
  `qwen_3_4b_fp8_mixed` has NVFP4 layers the engine cannot read: convert it to int8 with **Quantization** first.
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
- Anima ControlNet-LLLite (in its `model_patches` folder; non-commercial, as Anima): https://huggingface.co/Comfy-Org/Anima-LLLite; `any-test-like-v2` on the author's page: https://huggingface.co/kohya-ss/Anima-LLLite
- TAE for Anima (`taew2_1.safetensors`, in its `safetensors` folder): https://github.com/madebyollin/taehv

### Editing models

| Folder | FLUX 3 klein | FLUX.1 Kontext dev |
|---|---|---|
| `diffusion_models/` | `flux3-image-klein-bf16.safetensors` → convert to int8 / mixed / int4 | `flux1-kontext-dev.safetensors` (bf16) → convert |
| `text_encoders/` | `qwen3vl_4b_bf16.safetensors` (or convert it to int8) | `t5xxl_fp16.safetensors` (or convert it to int8) and `clip_l.safetensors` |
| `vae/` | `full_encoder_small_decoder.safetensors` or `flux2-vae.safetensors`, `taef2.safetensors` for the preview | `ae.safetensors`, `taef1.safetensors` for the preview |
| `loras/` | — | `flux1-turbo-alpha.safetensors` for the Fast and Normal speeds (4–8 steps) |

- FLUX 3 klein: https://huggingface.co/black-forest-labs/flux-3-image-klein (the files: https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy)
- FLUX.1 Kontext dev (**non-commercial**, FLUX.1 [dev] licence): https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev
- T5-XXL and CLIP-L: https://huggingface.co/comfyanonymous/flux_text_encoders
- Turbo LoRA (Alimama): https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha
- TAE for FLUX.1 (`taef1.safetensors`): https://github.com/madebyollin/taesd

### More models

| Folder | Ideogram 4.6 dev | Krea 2 Turbo | Qwen-Image 2.1 Turbo | LTX-2.3 Distilled (video) |
|---|---|---|---|---|
| `diffusion_models/` | the model → convert | the model → convert | the model → convert | `ltx-2.3-22b-distilled-1.1` (transformer only) → int4 |
| `text_encoders/` | Qwen3-VL 8B | Qwen3-VL 4B | Qwen3-VL 8B | Gemma 3 12B and `ltx-2.3_text_projection_bf16.safetensors` |
| `vae/` | `flux2-vae.safetensors` | `qwen_image_vae.safetensors` | `qwen_image_2.1_vae_bf16.safetensors` | `LTX23_video_vae_bf16.safetensors`, `LTX23_audio_vae_bf16.safetensors` |

- Ideogram 4.6 dev (**non-commercial**; commercial use under US$1M revenue): https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy
- Krea 2 Turbo (Krea 2 Community License): https://huggingface.co/krea/Krea-2-Turbo
- Qwen-Image 2.1 Turbo (**non-commercial**, Qwen Research License): https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo
- LTX-2.3 (LTX-2 Community License): https://huggingface.co/Lightricks/LTX-2.3; its VAEs: https://huggingface.co/Kijai/LTX2.3_comfy/tree/main/vae
- Qwen3-VL 4B and 8B: https://huggingface.co/Comfy-Org/Qwen3-VL
- Gemma 3 12B: https://huggingface.co/Comfy-Org/ltx-2/tree/main/split_files/text_encoders; the text projection: https://huggingface.co/Kijai/LTX2.3_comfy/tree/main/text_encoders
- FLUX.2 VAE: https://huggingface.co/Comfy-Org/Flux-2-Dev, Qwen-Image VAE: https://huggingface.co/Comfy-Org/Qwen-Image/tree/main/split_files/vae,
  Qwen-Image 2.1 VAE: https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/main/vae

### Videos

Ready int8 and int4 files of LTX and Wan 2.2 5B are on [our Hugging Face page](https://huggingface.co/FrugalSDCPP).

| Folder | LTX 2.5 Distilled | Wan 2.2 14B (from text or from a picture) | Wan 2.2 5B |
|---|---|---|---|
| `diffusion_models/` | the distilled model → int8 or int4 | two files, `…_high_noise_…` and `…_low_noise_…` (fp16) → int8 | `wan2.2_ti2v_5B_fp16.safetensors` → int8 or int4 |
| `text_encoders/` | Gemma 4 12B for LTX 2.5 | `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | the same UMT5-XXL |
| `vae/` | the video VAE and the audio VAE; those of LTX-2.3 fit too | the Wan **2.1** VAE | the Wan **2.2** VAE |
| `loras/` | — | a pair of speed LoRAs, high noise and low noise, of the same kind (`t2v` or `i2v`) | the Turbo LoRA (4 steps) |
| `latent_upscale_models/` | the ×2 upscaler; that of LTX-2.3 fits too | — | — |

- LTX 2.5 (LTX-2.x Community License): https://huggingface.co/Lightricks/LTX-2.5
- Wan 2.2 (Apache-2.0), the models, the speed LoRAs and the VAE files: https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged
- UMT5-XXL: https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged
- Turbo LoRA of Wan 2.2 5B: https://huggingface.co/Kijai/WanVideo_comfy (`LoRAs/Wan22-Turbo`)

Files named `_fsdcpp_int8`, `_mixed` and `_int4` are our smaller formats, made from the official weights on the
**Quantization** tab (it works before the engine has its files). `FrugalSDCPP convert -mode int8 <in> <out>` in a
command window does the same.
