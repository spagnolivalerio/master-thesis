"""Genera un PNG RGB per ogni immagine di EuroSAT-MS usando i best EMA SD1.5."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from PIL import Image
import tifffile
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm.auto import tqdm


# Collega a Kaggle gli output del notebook finetunato con i checkpoint SD e VAE.
INPUT_ROOT = Path("/kaggle/input")
CLASS_TO_GENERATE = "River"  # Cambia questa riga per scegliere la classe.
OUTPUT_DIR = Path(f"/kaggle/working/fid_samples_{CLASS_TO_GENERATE}")
BATCH_SIZE = 8
INFERENCE_STEPS = 50
SEED = 4242


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_match(paths, description):
    paths = sorted(paths)
    if len(paths) != 1:
        raise FileNotFoundError(
            f"Atteso un solo {description}, trovati {len(paths)}: {paths}"
        )
    return paths[0]


def find_checkpoints():
    sd_path = unique_match(
        INPUT_ROOT.rglob("sd_checkpoints/*/best.pt"), "checkpoint SD best.pt"
    )
    sd = torch.load(sd_path, map_location="cpu", weights_only=False)
    if sd.get("weights") != "ema":
        raise ValueError("Il checkpoint SD deve contenere i pesi best EMA.")

    expected_hash = sd["source_vae"]["sha256"]
    vae_paths = list(INPUT_ROOT.rglob("vae_checkpoints/*/best.pt"))
    matches = [path for path in vae_paths if sha256(path) == expected_hash]
    vae_path = unique_match(matches, "checkpoint VAE best associato allo SD")
    vae = torch.load(vae_path, map_location="cpu", weights_only=False)
    return sd_path, sd, vae_path, vae


@torch.inference_mode()
def main():
    sd_path, sd, vae_path, vae_checkpoint = find_checkpoints()
    config = sd["config"]
    manifest = sd["split_manifest"]
    classes = manifest["classes"]
    prompts = config["sd_model"]["prompts"]
    if set(classes) != set(prompts):
        raise ValueError("Le classi del manifest non corrispondono ai prompt del checkpoint.")
    class_counts = dict.fromkeys(classes, 0)
    for filename in manifest["files"]:
        class_counts[Path(filename).parts[0]] += 1
    if CLASS_TO_GENERATE not in class_counts:
        raise ValueError(
            f"Classe {CLASS_TO_GENERATE!r} assente dal manifest. Classi disponibili: {classes}"
        )
    total = class_counts[CLASS_TO_GENERATE]
    if total == 0:
        raise ValueError("Il manifest del checkpoint non contiene immagini.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(f"La cartella di output non è vuota: {OUTPUT_DIR}")
    rgb_dir = OUTPUT_DIR / "RGB"
    ms_dir = OUTPUT_DIR / "MS"
    rgb_dir.mkdir()
    ms_dir.mkdir()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = config["vae_model"]
    vae = AutoencoderKL.from_config(vae_checkpoint["model_config"]).to(device).eval()
    vae.load_state_dict(vae_checkpoint["model"])

    unet = UNet2DConditionModel.from_pretrained(
        base["model_id"], subfolder="unet", revision=base["revision"],
        torch_dtype=torch.float32, low_cpu_mem_usage=False,
    )
    unet.requires_grad_(False)
    rank = config["sd_model"]["lora_rank"]
    unet.add_adapter(LoraConfig(
        r=rank, lora_alpha=rank,
        target_modules=config["sd_model"]["target_modules"],
        init_lora_weights="gaussian",
    ))
    expected = {
        name for name, parameter in unet.named_parameters() if parameter.requires_grad
    }
    if set(sd["model"]) != expected:
        raise ValueError("Gli adapter LoRA del checkpoint non corrispondono al modello base.")
    unet.load_state_dict(sd["model"], strict=False)
    unet.to(device).eval()

    tokenizer = CLIPTokenizer.from_pretrained(
        base["model_id"], subfolder="tokenizer", revision=base["revision"]
    )
    text_encoder = CLIPTextModel.from_pretrained(
        base["model_id"], subfolder="text_encoder", revision=base["revision"]
    ).to(device).eval()
    text_encoder.requires_grad_(False)
    tokens = tokenizer(
        [prompts[name] for name in classes] + [""], padding="max_length",
        truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt",
    )
    embeddings = text_encoder(tokens.input_ids.to(device)).last_hidden_state
    class_embeddings, null_embedding = embeddings[:-1], embeddings[-1:]
    del text_encoder, tokenizer

    noise_scheduler = DDPMScheduler.from_config(sd["noise_scheduler_config"])
    scheduler = DDIMScheduler.from_config(noise_scheduler.config)
    scheduler.set_timesteps(INFERENCE_STEPS, device=device)
    factor = 2 ** (len(vae.config.block_out_channels) - 1)
    latent_size = config["data"]["image_size"] // factor
    amp = device.type == "cuda" and config["sd_training"]["mixed_precision"] == "fp16"
    band_names = config["data"]["band_names"]
    rgb_indices = [band_names.index(name) for name in ("B4", "B3", "B2")]
    display_max = config["data"]["rgb_display_max"]

    print(f"SD best: {sd_path} (epoca {sd['epoch']}, EMA)")
    print(f"VAE best: {vae_path} (epoca {vae_checkpoint['epoch']})")
    print(f"Classe {CLASS_TO_GENERATE}: {total} immagini; output: {OUTPUT_DIR}")

    for label, name in enumerate(classes):
        if name != CLASS_TO_GENERATE:
            continue
        count = class_counts[name]
        (ms_dir / name).mkdir()
        for start in tqdm(range(0, count, BATCH_SIZE), desc=name):
            batch = min(BATCH_SIZE, count - start)
            generator = torch.Generator(device=device).manual_seed(
                SEED + label * 1_000_000 + start
            )
            latents = torch.randn(
                (batch, vae.config.latent_channels, latent_size, latent_size),
                device=device, generator=generator,
            ) * scheduler.init_noise_sigma
            context = torch.cat((
                null_embedding.expand(batch, -1, -1),
                class_embeddings[label:label + 1].expand(batch, -1, -1),
            ))
            for timestep in scheduler.timesteps:
                model_input = scheduler.scale_model_input(
                    torch.cat((latents, latents)), timestep
                )
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    prediction = unet(
                        model_input, timestep, encoder_hidden_states=context
                    ).sample.float()
                unconditional, conditional = prediction.chunk(2)
                guided = unconditional + config["cfg"]["guidance_scale"] * (
                    conditional - unconditional
                )
                latents = scheduler.step(
                    guided, timestep, latents, eta=0.0, generator=generator
                ).prev_sample

            reflectance = ((vae.decode(
                latents / float(vae.config.scaling_factor)
            ).sample.float() + 1.0) / 2.0).cpu()
            multispectral = reflectance.permute(0, 2, 3, 1).numpy().astype(np.float32)
            rgb = (reflectance[:, rgb_indices].permute(0, 2, 3, 1) / display_max)
            rgb = (rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8)
            for offset, (ms_image, rgb_image) in enumerate(zip(multispectral, rgb)):
                stem = f"{name}_{start + offset:05d}"
                tifffile.imwrite(
                    ms_dir / name / f"{stem}.tif", ms_image,
                    photometric="minisblack", planarconfig="contig",
                    metadata={"axes": "YXC", "band_names": band_names},
                )
                Image.fromarray(rgb_image).save(rgb_dir / f"{stem}.png")

    saved = sum(1 for path in rgb_dir.glob("*.png"))
    saved_ms = sum(1 for path in ms_dir.rglob("*.tif"))
    if saved != total or saved_ms != total:
        raise RuntimeError(
            f"Conteggi errati: attesi {total}, salvati {saved} PNG e {saved_ms} TIFF."
        )
    print(f"Completato: {saved} PNG in {rgb_dir} e {saved_ms} TIFF in {ms_dir}")


if __name__ == "__main__":
    main()
