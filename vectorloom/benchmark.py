"""Small benchmark runner: generate, vectorize and collect comparable numbers."""

import csv
import json
import re
import time
from pathlib import Path

import numpy as np

from .export import save_asset
from .vectorize import vectorize_array

BENCH_PROMPTS = [
    "2D fantasy health potion bottle, glowing red liquid, cork stopper, flat vector game icon, crisp edges",
    "sci-fi plasma blaster pistol, chunky silhouette, blue energy core, side view, flat vector game icon",
    "round wooden shield with iron rim and red emblem, front view, flat vector game icon",
    "stack of shiny gold coins with a star embossed, flat vector game icon",
    "cute slime creature, bright green, simple face, flat vector game icon",
    "medieval iron sword with leather grip, diagonal, flat vector game icon",
]


def slugify(text, max_len=32):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", str(text).lower()).strip("_")
    return s[:max_len] or "asset"


def run_benchmark(
    generator,
    prompts=None,
    seeds=(7,),
    out_dir="outputs/benchmark",
    max_colors=6,
    simplify_tolerance=1.5,
    size=768,
    steps=4,
    guidance_scale=1.0,
    work_size=512,
    sketch=None,
    log=print,
):
    prompts = list(prompts or BENCH_PROMPTS)
    seeds = list(seeds)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    total = len(prompts) * len(seeds)
    idx = 0
    for prompt in prompts:
        for seed in seeds:
            idx += 1
            name = f"{slugify(prompt)}_{seed}"
            log(f"[{idx}/{total}] {name}")
            gen_res = generator.generate(
                prompt=prompt,
                sketch=sketch,
                seed=seed,
                steps=steps,
                guidance_scale=guidance_scale,
                size=size,
            )
            t0 = time.perf_counter()
            vec = vectorize_array(
                gen_res.image,
                max_colors=max_colors,
                simplify_tolerance=simplify_tolerance,
                work_size=work_size,
                asset_name=name,
                seed=seed,
            )
            vec_time = time.perf_counter() - t0
            saved = save_asset(vec, out / name, name=name, extra_meta=gen_res.meta)
            h = saved["hitbox_data"]
            st, me = h["svg_stats"], h["metrics"]
            row = {
                "asset": name,
                "prompt": prompt,
                "seed": int(seed),
                "used_controlnet": bool(gen_res.meta["used_controlnet"]),
                "generation_s": gen_res.meta["elapsed_s"],
                "vectorize_s": round(vec_time, 2),
                "peak_vram_gb": gen_res.meta["peak_vram_gb"],
                "layers": st["layers"],
                "paths": st["paths"],
                "nodes": st["anchor_nodes"],
                "dense_nodes": st["raw_dense_nodes"],
                "node_reduction_pct": me["node_reduction_pct"],
                "svg_kb": st["file_size_kb"],
                "dense_kb": st["raw_dense_file_size_kb"],
                "file_size_reduction_pct": me["file_size_reduction_pct"],
                "quantized_ssim": me["quantized_ssim"],
                "input_ssim": me["input_ssim"],
                "silhouette_iou": me["silhouette_iou"],
                "collider_points": len(h["collider_polygon"]),
                "renderer": me["renderer"],
            }
            rows.append(row)
            log(
                f"   gen {row['generation_s']}s | vec {row['vectorize_s']}s | layers {row['layers']} | "
                f"nodes -{row['node_reduction_pct']}% | size -{row['file_size_reduction_pct']}% | "
                f"SSIM {row['quantized_ssim']} | IoU {row['silhouette_iou']}"
            )
            del vec, gen_res
    (out / "benchmark_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        keys = list(rows[0].keys())
        with open(out / "benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    if rows:
        summary = {
            "assets": len(rows),
            "mean_generation_s": round(float(np.mean([r["generation_s"] for r in rows])), 2),
            "mean_vectorize_s": round(float(np.mean([r["vectorize_s"] for r in rows])), 2),
            "mean_peak_vram_gb": round(float(np.mean([r["peak_vram_gb"] for r in rows])), 2),
            "mean_node_reduction_pct": round(float(np.mean([r["node_reduction_pct"] for r in rows])), 1),
            "mean_file_size_reduction_pct": round(float(np.mean([r["file_size_reduction_pct"] for r in rows])), 1),
            "mean_quantized_ssim": round(float(np.mean([r["quantized_ssim"] for r in rows])), 4),
            "mean_input_ssim": round(float(np.mean([r["input_ssim"] for r in rows])), 4),
            "mean_silhouette_iou": round(float(np.mean([r["silhouette_iou"] for r in rows])), 4),
            "renderer": rows[0]["renderer"],
            "config": {
                "max_colors": max_colors,
                "simplify_tolerance": simplify_tolerance,
                "size": size,
                "steps": steps,
                "guidance_scale": guidance_scale,
                "work_size": work_size,
            },
        }
        (out / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log("benchmark summary: " + json.dumps(summary))
    return rows
