"""Run the example prompt gallery with the base model or the trained style LoRA."""

import csv
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from .export import save_asset
from .vectorize import vectorize_array

EXAMPLE_PROMPTS = [
    ("potion", "a single round red potion bottle with a cork stopper, simple silhouette"),
    ("apple", "a single red apple with one small green leaf, simple silhouette"),
    ("shield", "a simple round wooden shield with a metal rim, front view"),
    ("key", "a single golden key with a round bow, simple shape"),
    ("mushroom", "a single red mushroom with white spots and a short white stem"),
    ("gem", "a single blue crystal gem with simple flat facets"),
    ("chest", "a closed wooden treasure chest, simple box shape, front view"),
    ("sword", "a simple short sword with a silver blade and brown grip, diagonal"),
    ("coin", "a single round gold coin with a star mark, front view"),
    ("lantern", "a single hanging lantern with warm yellow glass, simple shape"),
]


def _make_grid(previews, labels, tile=256, cols=5):
    rows = max(1, (len(previews) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 24)), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(zip(previews, labels)):
        col, row = i % cols, i // cols
        x, y = col * tile, row * (tile + 24)
        thumb = img.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.text((x + 8, y + tile + 4), str(label), fill=(20, 20, 20))
    return sheet


def run_gallery(
    generator,
    prompts=None,
    seed=7,
    out_dir="outputs/gallery",
    max_colors=6,
    simplify_tolerance=1.5,
    size=768,
    steps=4,
    guidance_scale=1.0,
    work_size=512,
    sketch=None,
    log=print,
):
    items = list(EXAMPLE_PROMPTS if prompts is None else prompts)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    previews = []
    labels = []
    total = len(items)
    for idx, item in enumerate(items, 1):
        if isinstance(item, (tuple, list)):
            name, prompt = str(item[0]), str(item[1])
        else:
            prompt = str(item)
            name = f"icon_{idx:02d}"
        log(f"[{idx}/{total}] {name}: {prompt}")
        gen_res = generator.generate(
            prompt=prompt,
            sketch=sketch,
            seed=int(seed),
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            size=int(size),
        )
        t0 = time.perf_counter()
        vec = vectorize_array(
            gen_res.image,
            max_colors=max_colors,
            simplify_tolerance=simplify_tolerance,
            work_size=work_size,
            asset_name=name,
            seed=int(seed),
        )
        vec_time = time.perf_counter() - t0
        saved = save_asset(vec, out / name, name=name, extra_meta=gen_res.meta)
        gen_res.image.save(out / name / "generated.png")
        h = saved["hitbox_data"]
        st, me = h["svg_stats"], h["metrics"]
        meta = gen_res.meta or {}
        row = {
            "asset": name,
            "prompt": prompt,
            "seed": int(seed),
            "style_lora": meta.get("style_lora"),
            "style_scale": meta.get("style_scale"),
            "used_controlnet": bool(meta.get("used_controlnet", False)),
            "generation_s": meta.get("elapsed_s"),
            "vectorize_s": round(vec_time, 2),
            "peak_vram_gb": meta.get("peak_vram_gb"),
            "layers": st["layers"],
            "paths": st["paths"],
            "nodes": st["anchor_nodes"],
            "dense_nodes": st["raw_dense_nodes"],
            "node_reduction_pct": me["node_reduction_pct"],
            "svg_kb": st["file_size_kb"],
            "file_size_reduction_pct": me["file_size_reduction_pct"],
            "quantized_ssim": me["quantized_ssim"],
            "input_ssim": me["input_ssim"],
            "silhouette_iou": me["silhouette_iou"],
            "renderer": me["renderer"],
        }
        rows.append(row)
        previews.append(vec["preview"])
        labels.append(name)
        log(
            f"   gen {row['generation_s']}s | vec {row['vectorize_s']}s | layers {row['layers']} | "
            f"nodes -{row['node_reduction_pct']}% | size -{row['file_size_reduction_pct']}% | "
            f"SSIM {row['quantized_ssim']} | IoU {row['silhouette_iou']}"
        )
        del vec, gen_res
    (out / "gallery_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        with open(out / "gallery_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    preview_path = out / "gallery_preview.png"
    _make_grid(previews, labels).save(preview_path)
    summary = {
        "assets": len(rows),
        "style_lora": rows[0]["style_lora"] if rows else None,
        "mean_generation_s": round(sum(r["generation_s"] or 0 for r in rows) / max(1, len(rows)), 2),
        "mean_layers": round(sum(r["layers"] for r in rows) / max(1, len(rows)), 1),
        "mean_quantized_ssim": round(sum(r["quantized_ssim"] for r in rows) / max(1, len(rows)), 4),
        "mean_silhouette_iou": round(sum(r["silhouette_iou"] for r in rows) / max(1, len(rows)), 4),
        "preview_path": str(preview_path),
        "config": {
            "seed": int(seed),
            "max_colors": max_colors,
            "simplify_tolerance": simplify_tolerance,
            "size": size,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "work_size": work_size,
        },
    }
    (out / "gallery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("gallery summary: " + json.dumps(summary))
    return {"rows": rows, "summary": summary, "preview_path": preview_path, "out_dir": out}
