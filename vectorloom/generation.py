"""Diffusion backend for Colab: SDXL + LCM-LoRA, optional scribble ControlNet and style LoRA."""

import gc
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
LCM_LORA = "latent-consistency/lcm-lora-sdxl"
SCRIBBLE_CONTROLNET = "xinsir/controlnet-scribble-sdxl-1.0"

STYLE_SUFFIX = (
    "flat vector game icon, bold clean shapes, limited flat color palette, crisp edges, "
    "centered, isolated on plain solid white background, no text, no watermark, no drop shadow"
)


def expand_prompt(prompt, style_suffix=STYLE_SUFFIX):
    p = str(prompt).strip().rstrip(",")
    s = str(style_suffix or "").strip().lstrip(",")
    return f"{p}, {s}" if s else p


def prepare_sketch(sketch, size=768, invert_dark=True, thicken=0):
    if isinstance(sketch, (str, Path)):
        img = Image.open(sketch)
    elif isinstance(sketch, Image.Image):
        img = sketch
    else:
        arr = np.asarray(sketch)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        base.alpha_composite(rgba)
        img = base.convert("RGB")
    gray = img.convert("L")
    g = np.asarray(gray, dtype=np.float32) / 255.0
    border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
    if invert_dark and float(np.median(border)) < 0.5:
        g = 1.0 - g
    lo, hi = np.percentile(g, 2), np.percentile(g, 98)
    g = np.clip((g - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    ink = np.clip((0.93 - g) / 0.72, 0.0, 1.0)
    ink[ink < 0.06] = 0.0
    clean = Image.fromarray(np.clip((1.0 - ink) * 255.0, 0, 255).astype(np.uint8))
    side = max(clean.size)
    sq = Image.new("L", (side, side), 255)
    sq.paste(clean, ((side - clean.size[0]) // 2, (side - clean.size[1]) // 2))
    sq = sq.resize((size, size), Image.Resampling.LANCZOS)
    if thicken and thicken > 0:
        sq = sq.filter(ImageFilter.MinFilter(int(thicken) * 2 + 1))
    return sq.convert("RGB")


@dataclass
class GenerationResult:
    image: Image.Image
    meta: dict = field(default_factory=dict)


class AssetGenerator:
    def __init__(
        self,
        base_model=BASE_MODEL,
        lcm_lora=LCM_LORA,
        controlnet_model=SCRIBBLE_CONTROLNET,
        style_lora=None,
        style_scale=0.8,
        lcm_scale=1.0,
        low_vram=True,
        attention_slicing=True,
        verbose=True,
    ):
        self.base_model = base_model
        self.lcm_lora = lcm_lora
        self.controlnet_model = controlnet_model
        self.style_lora = style_lora
        self.style_scale = float(style_scale)
        self.lcm_scale = float(lcm_scale)
        self.low_vram = bool(low_vram)
        self.attention_slicing = bool(attention_slicing)
        self.verbose = bool(verbose)
        self.pipe = None
        self.mode = None

    def _require_torch(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "No CUDA GPU found. In Colab use Runtime > Change runtime type > T4 GPU, then run again."
            )
        return torch

    def _apply_loras(self, pipe):
        pipe.load_lora_weights(self.lcm_lora, adapter_name="lcm")
        adapters = ["lcm"]
        weights = [self.lcm_scale]
        if self.style_lora:
            pipe.load_lora_weights(str(self.style_lora), adapter_name="style")
            adapters.append("style")
            weights.append(self.style_scale)
        pipe.set_adapters(adapters, adapter_weights=weights)

    def _ensure_pipeline(self, use_controlnet):
        torch = self._require_torch()
        from diffusers import (
            ControlNetModel,
            LCMScheduler,
            StableDiffusionXLControlNetPipeline,
            StableDiffusionXLPipeline,
        )

        wanted = "controlnet" if use_controlnet else "text"
        if self.pipe is not None and self.mode == wanted:
            return self.pipe
        self.unload()
        torch.cuda.empty_cache()
        dtype = torch.float16
        kwargs = {"torch_dtype": dtype, "variant": "fp16", "use_safetensors": True}
        if use_controlnet:
            controlnet = ControlNetModel.from_pretrained(self.controlnet_model, torch_dtype=dtype)
            pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
                self.base_model, controlnet=controlnet, **kwargs
            )
        else:
            pipe = StableDiffusionXLPipeline.from_pretrained(self.base_model, **kwargs)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        for name in ("unet", "controlnet", "text_encoder", "text_encoder_2"):
            module = getattr(pipe, name, None)
            if module is not None:
                try:
                    current = next(module.parameters()).dtype
                except StopIteration:
                    current = None
                if current is not None and current != dtype:
                    module.to(dtype)
        self._apply_loras(pipe)
        pipe.vae.to(dtype=torch.float32)
        try:
            pipe.vae.enable_slicing()
        except AttributeError:
            pass
        if self.attention_slicing:
            pipe.enable_attention_slicing()
        if self.low_vram:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        torch.cuda.empty_cache()
        pipe.set_progress_bar_config(disable=not self.verbose)
        self.pipe = pipe
        self.mode = wanted
        return pipe

    def set_style_lora(self, path, scale=None):
        self.style_lora = str(path) if path else None
        if scale is not None:
            self.style_scale = float(scale)
        self.unload()

    def generate(
        self,
        prompt,
        sketch=None,
        seed=None,
        steps=4,
        guidance_scale=1.0,
        size=768,
        controlnet_scale=0.75,
        style_suffix=STYLE_SUFFIX,
    ):
        torch = self._require_torch()
        if seed is None:
            seed = random.randint(0, 2**31 - 1)
        seed = int(seed)
        size = int(size)
        if size % 8 != 0:
            raise ValueError("size must be divisible by 8")
        control_image = prepare_sketch(sketch, size=size) if sketch is not None else None
        pipe = self._ensure_pipeline(control_image is not None)
        full_prompt = expand_prompt(prompt, style_suffix)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        call = {
            "prompt": full_prompt,
            "num_inference_steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "generator": gen,
            "width": size,
            "height": size,
        }
        if control_image is not None:
            call["image"] = control_image
            call["controlnet_conditioning_scale"] = float(controlnet_scale)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = pipe(**call)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / (1024**3)
        meta = {
            "prompt": str(prompt),
            "full_prompt": full_prompt,
            "seed": seed,
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "size": size,
            "used_controlnet": control_image is not None,
            "controlnet_scale": float(controlnet_scale) if control_image is not None else None,
            "pipeline_mode": self.mode,
            "base_model": self.base_model,
            "lcm_lora": self.lcm_lora,
            "controlnet_model": self.controlnet_model if control_image is not None else None,
            "style_lora": self.style_lora,
            "style_scale": self.style_scale if self.style_lora else None,
            "elapsed_s": round(elapsed, 2),
            "peak_vram_gb": round(peak, 2),
            "gpu": torch.cuda.get_device_name(0),
        }
        return GenerationResult(image=out.images[0], meta=meta)

    def unload(self):
        self.pipe = None
        self.mode = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
