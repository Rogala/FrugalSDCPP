package upscale

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// Job is one picture to enlarge. The script of the engine takes the picture as the input "img".
type Job struct {
	Kind          string // ESRGAN, MoSR, SeedVR2, RelayX2 or RelayX4
	Model, VAE    string // full paths; the VAE for SeedVR2 and RelayVSR
	Factor        int    // of the net itself (Read)
	From          int    // the width of the picture
	Width, Height int    // of the result
	Seed          int64  // SeedVR2, RelayVSR
	Tile          int    // SeedVR2: the VAE works in parts of at most so many pixels
}

// quote writes s as a string of the engine's script language, which takes JSON strings.
func quote(s string) string {
	var b bytes.Buffer
	e := json.NewEncoder(&b)
	e.SetEscapeHTML(false)
	_ = e.Encode(s)
	return strings.TrimSpace(b.String())
}

// part is the size of the VAE's parts along a side: as few parts as most allows, overlapping by a quarter, and none larger
// than needed (parts of 640 for a side of 800 did almost twice the work of 464).
func part(side, most int) int {
	if most <= 0 || side <= most {
		return (side + 15) / 16 * 16
	}
	for n := 2; ; n++ {
		if t := ((side*4+3*n)/(3*n+1) + 15) / 16 * 16; t <= most {
			return t
		}
	}
}

// Script is the DGL program for j. The paths stand in it as they are: the engine takes no path from the inputs.
func (j Job) Script() string {
	r := strings.NewReplacer("@MODEL@", quote(j.Model), "@VAE@", quote(j.VAE), "@W@", fmt.Sprint(j.Width), "@H@", fmt.Sprint(j.Height),
		"@SEED@", fmt.Sprint(j.Seed), "@TW@", fmt.Sprint(part(j.Width, j.Tile)), "@TH@", fmt.Sprint(part(j.Height, j.Tile)))
	if j.Kind == SeedVR2 {
		return r.Replace(seedvr2Script)
	}
	if j.Kind == RelayX2 || j.Kind == RelayX4 {
		return r.Replace(relayScript)
	}
	// The net enlarges by its own factor, once more when that is not enough, and the result is brought to the size asked for.
	// Which steps are needed is decided here: a condition of the script cannot depend on a picture.
	var steps string
	big, at := "source", j.From
	for i := 1; i <= 2 && at < j.Width; i++ {
		steps += fmt.Sprintf("    big%d = upscale(net, %s)\n", i, big)
		big, at = fmt.Sprintf("big%d", i), at*j.Factor
	}
	if at != j.Width {
		steps += fmt.Sprintf("    sized = tensor::interpolate(%s, size = [%d, %d], axes = [1, 2], mode = \"bicubic\", antialias = true)\n", big, j.Width, j.Height)
		big = "sized"
	}
	return "fn main(img) {\n    net = load_upscaler(" + quote(j.Model) + ")\n    source = image::decode(img, channels = 3)\n" +
		steps + "    return image::encode(" + big + ", format = \"png\")\n}\n"
}

// After dgl-templates/relay_vsr/relayvsr-x2-image-upscale.dgl of stable-diffusion.cpp (MIT): a picture is a video of one frame.
const relayScript = `fn main(img) {
    dit = load_dit(@MODEL@)
    flash = load_vae(@VAE@)
    rng = make_rng("cuda", seed = @SEED@)
    frames = tensor::unsqueeze(image::decode(img, channels = 3), axis = 3)
    condition = { crossattn = relayvsr::positive_embedding(dit), lq_frames = frames }
    noise = tensor::randn_like(tensor::zeros(relayvsr::latent_shape(dit, frames)), rng = rng)
    latent = sample(noise, tensor::vector([1.0, 0.0]), predict = predictor(dit, condition), method = "euler", rng = rng)
    pixels = relayvsr::decode(flash, latent, frames, keyframe_indices = tensor::vector([0], dtype = "i64"))
    return image::encode(pixels[:, :, :, 0], format = "png")
}
`

// After dgl-templates/seedvr2/seedvr2-3b-image-upscale.dgl of stable-diffusion.cpp (MIT), for one picture.
// The model makes colours 10 to 20 % stronger, so the slow changes of colour (1/32 of the size) are taken from the source
// (mean error 5.6 -> 1.2 of 255 on the CPU, 4.4 -> 0.8 on the RTX 5060, 2026-12-30).
const seedvr2Script = `fn main(img) {
    dit = load_dit(@MODEL@)
    vae = load_vae(@VAE@)
    parts = tiling(tile_size_w = @TW@, tile_size_h = @TH@, target_overlap = 0.25)
    rng = make_rng("cuda", seed = @SEED@)
    aligned_width = math::ceil_div(@W@, 16) * 16
    aligned_height = math::ceil_div(@H@, 16) * 16
    source = tensor::unsqueeze(image::decode(img, channels = 3), axis = 3)
    planar = tensor::permute(tensor::cast(source, "f32"), axes = [1, 2, 3, 0])
    scaled = tensor::clamp(tensor::interpolate(tensor::div(planar, 255.0), [@W@, @H@], mode = "bicubic"), min = 0, max = 1)
    padded = tensor::pad(scaled, [0, aligned_width - @W@, 0, aligned_height - @H@])
    pixels = tensor::reshape(padded, [aligned_width, aligned_height, 1, 3, 1])
    encoded = vae_encode(vae, pixels, rng = rng, posterior = "mode", tiling = parts)
    condition_latent = vae_to_dit_latents(vae, encoded)
    shape = tensor::shape(encoded)
    mask = tensor::full([shape[0], shape[1], shape[2], 1, shape[4]], 1)
    condition = { crossattn = seedvr2::positive_embedding(dit), concat = tensor::concat([condition_latent, mask], axis = 3) }
    noise = tensor::randn_like(condition_latent, rng = rng)
    latent = sample(noise, tensor::vector([1.0, 0.0]), predict = predictor(dit, condition), method = "euler", rng = rng)
    decoded = vae_decode(vae, dit_to_vae_latents(vae, latent), dtype = "f32", tiling = parts)
    cropped = tensor::crop(decoded, axes = [0, 1, 2], start = [0, 0, 0], size = [@W@, @H@, 1])
    drawn = tensor::reshape(cropped, [@W@, @H@, 1, 3])
    small = [math::ceil_div(@W@, 32), math::ceil_div(@H@, 32)]
    drift = tensor::add(tensor::interpolate(tensor::reshape(scaled, [@W@, @H@, 1, 3]), small, mode = "bilinear", antialias = true), tensor::mul(tensor::interpolate(drawn, small, mode = "bilinear", antialias = true), -1.0))
    fixed = tensor::clamp(tensor::add(drawn, tensor::interpolate(drift, [@W@, @H@], mode = "bicubic")), min = 0, max = 1)
    frames = tensor::permute(fixed, axes = [3, 0, 1, 2])
    output = tensor::cast(tensor::mul(frames, 255.0), "u8")
    return image::encode(output[:, :, :, 0], format = "png")
}
`

// VideoScript is the program for n frames of a video with RelayVSR: the frames are the inputs "f0", "f1"..., the larger
// ones come back as "o0", "o1"... After dgl-templates/relay_vsr/relayvsr-x2-video-upscale.dgl of stable-diffusion.cpp (MIT).
func (j Job) VideoScript(n int) string {
	var in, list, out []string
	for i := range n {
		in = append(in, fmt.Sprintf("f%d", i))
		list = append(list, fmt.Sprintf("tensor::unsqueeze(image::decode(f%d, channels = 3), axis = 3)", i))
		out = append(out, fmt.Sprintf(`        o%d = image::encode(pixels[:, :, :, %d], format = "jpeg", quality = 98)`, i, i))
	}
	keys := "0"
	if n > 1 {
		keys = fmt.Sprintf("0, %d", n-1) // the first and the last frame
	}
	return strings.NewReplacer("@IN@", strings.Join(in, ", "), "@FRAMES@", strings.Join(list, ", "), "@OUT@", strings.Join(out, ",\n"), "@KEYS@", keys,
		"@MODEL@", quote(j.Model), "@VAE@", quote(j.VAE), "@SEED@", fmt.Sprint(j.Seed)).Replace(videoScript)
}

const videoScript = `fn main(@IN@) {
    dit = load_dit(@MODEL@)
    flash = load_vae(@VAE@)
    rng = make_rng("cuda", seed = @SEED@)
    frames = tensor::concat([@FRAMES@], axis = 3)
    keys = tensor::vector([@KEYS@], dtype = "i64")
    keyframes = tensor::index_select(frames, axis = 3, indices = keys)
    condition = { crossattn = relayvsr::positive_embedding(dit), lq_frames = keyframes }
    noise = tensor::randn_like(tensor::zeros(relayvsr::latent_shape(dit, keyframes)), rng = rng)
    latent = sample(noise, tensor::vector([1.0, 0.0]), predict = predictor(dit, condition), method = "euler", rng = rng)
    pixels = relayvsr::decode(flash, latent, frames, keyframe_indices = keys)
    return {
@OUT@
    }
}
`
