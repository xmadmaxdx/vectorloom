"""Optional SDXL style LoRA training on flat icon data, sized for a free T4."""

import gc
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .generation import BASE_MODEL, STYLE_SUFFIX

DATASET_NAME = "xingxm/SVGX-Core-250k"
PARQUET_FALLBACK = "https://huggingface.co/datasets/xingxm/SVGX-Core-250k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
TARGET_MODULES = ["to_k", "to_q", "to_v", "to_out.0"]


def _pad_square_white(img, resolution):
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        base.alpha_composite(rgba)
        img = base.convert("RGB")
    else:
        img = img.convert("RGB")
    side = max(img.size)
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    sq.paste(img, ((side - img.size[0]) // 2, (side - img.size[1]) // 2))
    if sq.size != (resolution, resolution):
        sq = sq.resize((resolution, resolution), Image.Resampling.LANCZOS)
    return sq


def _image_from_value(value):
    import io

    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict) and value.get("bytes"):
        return Image.open(io.BytesIO(value["bytes"]))
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value))
    return None


def _collect_from_stream(stream, icons_dir, num_samples, resolution, seed, style_suffix):
    if hasattr(stream, "shuffle"):
        stream = stream.shuffle(seed=seed, buffer_size=max(500, num_samples * 2))
    rows = []
    for row in stream.take(num_samples):
        img = _image_from_value(row.get("image"))
        if img is None:
            continue
        img.load()
        if min(img.size) < 64:
            continue
        caption = (row.get("name") or row.get("qwen_caption") or row.get("blip_caption") or "game icon").strip()
        caption = " ".join(str(caption).split())[:160]
        prompt = f"{caption}, {style_suffix}"
        fname = f"icon_{len(rows):04d}.png"
        _pad_square_white(img, resolution).save(icons_dir / fname)
        rows.append(
            {
                "file": fname,
                "caption": caption,
                "prompt": prompt,
                "source": str(row.get("source") or ""),
                "svg_path": str(row.get("svg_path") or ""),
            }
        )
        if len(rows) % 50 == 0:
            print(f"collected {len(rows)}/{num_samples} icons")
    return rows


def collect_icon_dataset(
    out_dir,
    dataset_name=DATASET_NAME,
    num_samples=320,
    resolution=512,
    seed=42,
    style_suffix=STYLE_SUFFIX,
):
    from datasets import load_dataset

    out = Path(out_dir)
    icons_dir = out / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    for old in icons_dir.glob("icon_*.png"):
        old.unlink()
    sources = [("hub", None)]
    if dataset_name == DATASET_NAME:
        sources.append(("parquet", [PARQUET_FALLBACK]))
    last_error = None
    rows = []
    for kind, files in sources:
        try:
            if kind == "parquet":
                stream = load_dataset("parquet", data_files=files, split="train", streaming=True)
            else:
                stream = load_dataset(dataset_name, split="train", streaming=True)
            rows = _collect_from_stream(stream, icons_dir, num_samples, resolution, seed, style_suffix)
            if rows:
                break
        except Exception as exc:
            last_error = exc
            print(f"dataset source '{kind}' failed: {type(exc).__name__}: {str(exc)[:160]}")
            rows = []
    if not rows:
        raise RuntimeError(f"Dataset returned no usable images. Last error: {last_error}")
    (out / "prompts.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def _load_img_tensor(path, resolution, device):
    import torch

    img = Image.open(path).convert("RGB")
    if img.size != (resolution, resolution):
        img = img.resize((resolution, resolution), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _encode_prompts_batch(tokenizers, encoders, prompts, device):
    import torch

    embeds = []
    pooled = None
    with torch.no_grad():
        for idx, (tok, enc) in enumerate(zip(tokenizers, encoders)):
            enc = enc.to(device)
            inputs = tok(
                prompts,
                padding="max_length",
                max_length=tok.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            out = enc(inputs.input_ids.to(device), output_hidden_states=True)
            embeds.append(out.hidden_states[-2].to("cpu", dtype=torch.float16))
            if idx == 1:
                pooled = out[0].to("cpu", dtype=torch.float16)
    return torch.cat(embeds, dim=-1), pooled


def _clear_cache():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def train_style_lora(
    output_dir="outputs/lora_flat_icons",
    dataset_name=DATASET_NAME,
    num_samples=320,
    resolution=512,
    rank=8,
    lora_alpha=16,
    lora_dropout=0.0,
    learning_rate=1e-4,
    max_steps=400,
    seed=42,
    warmup_steps=20,
    grad_clip=1.0,
    log_every=10,
    base_model=BASE_MODEL,
    style_suffix=STYLE_SUFFIX,
):
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from peft import LoraConfig
    from transformers import CLIPTextModel, CLIPTextModelWithProjection

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU found. Switch the Colab runtime to T4 GPU first.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda"
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"[1/4] collecting {num_samples} icons from {dataset_name} ({resolution}px)")
    rows = collect_icon_dataset(out / "training_data", dataset_name, num_samples, resolution, seed, style_suffix)
    n = len(rows)
    print(f"      got {n} icons, saving with prompts under {out / 'training_data'}")

    print("[2/4] caching VAE latents and CLIP prompt embeddings")
    vae = AutoencoderKL.from_pretrained(
        base_model, subfolder="vae", variant="fp16", torch_dtype=torch.float32
    ).to(device)
    vae.eval()
    from transformers import AutoTokenizer

    tok1 = AutoTokenizer.from_pretrained(base_model, subfolder="tokenizer", use_fast=False)
    tok2 = AutoTokenizer.from_pretrained(base_model, subfolder="tokenizer_2", use_fast=False)
    te1 = CLIPTextModel.from_pretrained(
        base_model, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16
    ).to(device)
    te2 = CLIPTextModelWithProjection.from_pretrained(
        base_model, subfolder="text_encoder_2", variant="fp16", torch_dtype=torch.float16
    ).to(device)
    te1.eval()
    te2.eval()
    latents_cache = []
    embeds_cache = []
    pooled_cache = []
    batch_size = 4
    encoder_batch = 8
    scale = float(vae.config.scaling_factor)
    with torch.no_grad():
        for start in range(0, n, encoder_batch):
            prompts = [r["prompt"] for r in rows[start : start + encoder_batch]]
            pe, pp = _encode_prompts_batch([tok1, tok2], [te1, te2], prompts, device)
            embeds_cache.append(pe)
            pooled_cache.append(pp)
            if start % 80 == 0:
                print(f"      prompts {min(start + encoder_batch, n)}/{n}")
        for start in range(0, n, batch_size):
            batch_files = [out / "training_data" / "icons" / r["file"] for r in rows[start : start + batch_size]]
            x = torch.cat([_load_img_tensor(p, resolution, device) for p in batch_files], dim=0)
            g = torch.Generator(device=device).manual_seed(seed + start)
            lat = vae.encode(x).latent_dist.sample(generator=g) * scale
            latents_cache.append(lat.to("cpu", dtype=torch.float16))
            if start % 80 == 0:
                print(f"      latents {min(start + batch_size, n)}/{n}")
    latents = torch.cat(latents_cache, dim=0)
    prompt_embeds = torch.cat(embeds_cache, dim=0)
    pooled_embeds = torch.cat(pooled_cache, dim=0)
    del vae, te1, te2, tok1, tok2, latents_cache, embeds_cache, pooled_cache
    _clear_cache()
    print(f"      cached latents {tuple(latents.shape)}, embeds {tuple(prompt_embeds.shape)}")

    print("[3/4] training UNet LoRA")
    unet = UNet2DConditionModel.from_pretrained(
        base_model,
        subfolder="unet",
        variant="fp16",
        torch_dtype=torch.float32,
        device_map="cuda",
    )
    unet.enable_gradient_checkpointing()
    unet.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=int(rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        init_lora_weights="gaussian",
        target_modules=TARGET_MODULES,
    )
    unet.add_adapter(lora_cfg)
    trainable = [p for p in unet.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"      trainable params: {n_train:,}  ({100.0 * n_train / sum(p.numel() for p in unet.parameters()):.2f}% of UNet)")
    try:
        from bitsandbytes.optim import AdamW8bit

        optimizer = AdamW8bit(trainable, lr=learning_rate, weight_decay=0.01)
        print("      optimizer: AdamW8bit")
    except Exception:
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.01)
        print("      optimizer: torch AdamW")

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
    )
    time_ids = torch.tensor([[resolution, resolution, 0, 0, resolution, resolution]], dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    losses = []
    t0 = time.perf_counter()
    log_every = max(1, int(log_every))
    for step in range(int(max_steps)):
        idx = rng.integers(0, n, size=1)
        i = int(idx[0])
        lat = latents[i : i + 1].to(device, dtype=torch.float32)
        pe = prompt_embeds[i : i + 1].to(device, dtype=torch.float32)
        pp = pooled_embeds[i : i + 1].to(device, dtype=torch.float32)
        noise = torch.randn_like(lat)
        t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device, dtype=torch.long)
        noisy = noise_scheduler.add_noise(lat, noise, t)
        added = {"text_embeds": pp, "time_ids": time_ids}
        pred = unet(noisy, t, encoder_hidden_states=pe, added_cond_kwargs=added).sample
        loss = F.mse_loss(pred.float(), noise.float())
        if not torch.isfinite(loss):
            print(f"      step {step}: non-finite loss, skipped")
            optimizer.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        losses.append(float(loss.detach().cpu()))
        if step % log_every == 0 or step == max_steps - 1:
            avg = float(np.mean(losses[-log_every:]))
            elapsed = time.perf_counter() - t0
            eta = elapsed / (step + 1) * (max_steps - step - 1)
            print(f"      step {step + 1:4d}/{max_steps}  loss {avg:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m")

    print("[4/4] saving LoRA weights")
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    unet_lora = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    unet_lora = {k: v.detach().cpu() for k, v in unet_lora.items()}
    StableDiffusionXLPipeline.save_lora_weights(str(out), unet_lora_layers=unet_lora)
    del unet, optimizer, scheduler, trainable, unet_lora
    _clear_cache()
    total_min = (time.perf_counter() - t_start) / 60.0
    meta = {
        "base_model": base_model,
        "dataset": dataset_name,
        "dataset_license": "CC BY-NC 4.0 (educational / non-commercial use; see dataset card)",
        "num_samples": int(n),
        "resolution": int(resolution),
        "rank": int(rank),
        "lora_alpha": int(lora_alpha),
        "learning_rate": float(learning_rate),
        "max_steps": int(max_steps),
        "seed": int(seed),
        "trainable_params": int(n_train),
        "final_loss": float(np.mean(losses[-20:])) if losses else None,
        "losses": losses,
        "elapsed_minutes": round(total_min, 1),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights_file": "pytorch_lora_weights.safetensors",
    }
    (out / "training_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {total_min:.1f} min, weights: {out / 'pytorch_lora_weights.safetensors'}")
    return meta
