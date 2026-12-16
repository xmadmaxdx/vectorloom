# VectorLoom

**Text or sketch -> layered SVG game icon + hitbox JSON, in one free Google Colab T4 notebook.**

Public repo: **https://github.com/xmadmaxdx/vectorloom**

No website, no server, no paid API. The whole project runs inside Colab, cell by cell. The start-to-finish run book is [commands.md](commands.md); `vectorloom.ipynb` contains the same cells if you prefer a notebook.

![sample vectorized potion](examples/sample_output/preview.png)

*Bundled example output. Input: `examples/sample_potion.png` (a simple procedural potion sketch, not a diffusion result). Files: `examples/sample_output/`.*

---

## What it actually does

```text
text prompt (+ optional rough sketch)
        |
        v
[1] SDXL base 1.0 + LCM-LoRA (4 steps, fp16)          <- GPU, free T4
    optional: scribble ControlNet, optional style LoRA
        |
        v  flat raster PNG
[2] clean flat-art extraction                          <- CPU
    border flood-fill background removal -> crop/center
    CIELAB k-means palette -> merge similar colors
    connected components -> absorb tiny regions into neighbours
    role labels: outline / shadow / base / detail / highlight
        |
        v  colour region masks
[3] vector geometry                                    <- CPU
    marching-squares contours (with holes)
    Douglas-Peucker simplification
    corner-aware centripetal Catmull-Rom -> cubic Bezier (`C`) curves
    layered SVG (`<g id="layer-...">`) + same-colour seam stroke
    collider polygon + convex hull -> hitbox JSON
    metrics: SSIM, silhouette IoU, node/size reduction vs dense trace
        |
        v
asset.svg + hitbox.json + preview.png + quantized.png
```

Everything is implemented in this repo. It is not a wrapper around one API call:

| Part | File | What is inside |
|---|---|---|
| Vector geometry | `vectorloom/geometry.py` | contour extraction, RDP simplify, corner detection, centripetal Catmull-Rom cubic Bezier fitting, hole handling, adaptive collider polygon + convex hull |
| Flat art + layers | `vectorloom/palette.py` | border flood-fill background removal, alpha handling, deterministic Lab k-means++, palette merging, tiny-region cleanup, role heuristics |
| Pipeline + metrics | `vectorloom/vectorize.py` | raster -> SVG, dense-trace baseline, SSIM, silhouette IoU, size/node reduction, hitbox JSON |
| Generation (GPU) | `vectorloom/generation.py` | SDXL + LCM-LoRA, optional scribble ControlNet, sketch preprocessing, style LoRA loading, VRAM/timing logs |
| LoRA training (GPU) | `vectorloom/lora.py` | streaming icon dataset, cached VAE latents + cached CLIP embeddings, fp32 SDXL UNet LoRA training with gradient checkpointing and AdamW, diffusers-format LoRA save |
| Colab UI | `vectorloom/dashboard.py` | ipywidgets sliders (colors, smoothness, background cut, seam), collider toggle, new-seed button, save button |
| Benchmark | `vectorloom/benchmark.py` | runs 6 prompts on your own T4, writes CSV/JSON summary and per-asset folders |
| Prompt gallery | `vectorloom/gallery.py` | runs 10 simple example prompts, uses the trained LoRA if present, writes SVG/JSON/preview per icon plus a contact sheet |
| Run book | `commands.md` | one Colab cell per step, from git clone to download, plus troubleshooting |

---

## Quick start

1. Open a new Colab notebook and set **Runtime -> Change runtime type -> T4 GPU**.
2. Open [commands.md](commands.md) and run the cells one by one. Step 0 clones `https://github.com/xmadmaxdx/vectorloom.git` into `/content/vectorloom`.
3. No zip upload is needed. If git clone fails, use the optional zip-download cell in `commands.md`.

`vectorloom.ipynb` is the same sequence as a notebook. The first GPU run downloads about 8-10 GB of model weights, so allow a few minutes.

Project zip download (same files as the repo): https://github.com/xmadmaxdx/vectorloom/archive/refs/heads/main.zip

### Local CPU only (no GPU)

```bash
git clone https://github.com/xmadmaxdx/vectorloom.git
cd vectorloom
python -m pip install -r requirements.txt
python -m pytest -q
python -m vectorloom.cli demo --out outputs/demo_potion --colors 6 --tolerance 1.5
python -m vectorloom.cli vectorize --input examples/sample_potion.png --out outputs/my_icon --colors 6 --tolerance 1.5
```

Diffusion generation (`vectorloom.generation.AssetGenerator`) and LoRA training (`vectorloom.lora.train_style_lora`) are Colab/GPU-only; they are imported lazily so the CPU pipeline works without PyTorch.

---

## Output format

For `OUT_NAME = "health_potion"` the pipeline writes:

```text
outputs/health_potion/
  asset.svg            layered vector asset (viewBox 0 0 512 512 by default)
  hitbox.json          layers, palette, collider polygons, bounds, metrics, generation context
  preview.png          SVG rendered back to PNG
  quantized.png        flat-colour raster before tracing
  input_512.png        cleaned, centered input used for vectorization
  dense_baseline.svg   unsimplified trace used for the reduction numbers
  generated.png        raw SDXL raster (written by the generation cell)
```

SVG shape (shortened from `examples/sample_output/asset.svg`):

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <title>health_potion</title>
  <g id="layer-shadow-1" data-role="shadow" data-color="#DE5048" fill="#DE5048" stroke="#DE5048" stroke-width="0.6" stroke-linejoin="round">
    <path d="M 153.5 396 C 156.2 394 160 392.7 ... Z" fill-rule="evenodd"/>
  </g>
  ...
  <g id="layer-outline" data-role="outline" data-color="#1E1A2E" fill="#1E1A2E" ...>
    <path d="M ... C ... Z" fill-rule="evenodd"/>
  </g>
</svg>
```

- `fill` and `stroke` live on each `<g>`, so recoloring a layer is one attribute change.
- `data-role` and `data-color` make the groups easy to target from JS, Godot, or Unity tools.
- Every closed region uses `fill-rule="evenodd"` so holes are real holes (rings, glass highlights, letters).
- The thin same-colour stroke hides anti-aliasing seams between adjacent flat regions. Set `seam_stroke=0` in `vectorize_array` for pure fills.

`hitbox.json` contains:

```json
{
  "asset_name": "health_potion",
  "viewBox": [0, 0, 512, 512],
  "svg_stats": {
    "layers": 6, "paths": 9, "anchor_nodes": 232, "control_points": 444,
    "file_size_kb": 9.24, "raw_dense_nodes": 7782, "raw_dense_file_size_kb": 91.92
  },
  "palette": [{"hex": "#DE5048", "role": "shadow", "area_share": 0.2925}],
  "layers": [{"id": "layer-shadow-1", "role": "shadow", "color": "#DE5048", "paths": 1, "anchor_nodes": 32}],
  "collider_polygon": [[x, y], "..."],
  "convex_hull": [[x, y], "..."],
  "normalized_collider_polygon": [[0.15, 0.77], "..."],
  "bounds": [80, 30, 352, 451],
  "center": [256.0, 255.5],
  "metrics": {
    "quantized_ssim": 0.9533, "input_ssim": 0.9546, "silhouette_iou": 0.9893,
    "node_reduction_pct": 97.0, "file_size_reduction_pct": 90.0, "renderer": "polygon_fallback"
  }
}
```

`normalized_*` coordinates are divided by the viewBox size, ready for engines that work in 0-1 space.

`outputs/gallery/` (Step 16) keeps one folder per example prompt, plus `gallery_preview.png`, `gallery_results.csv`, `gallery_results.json`, and `gallery_summary.json`.

---

## Measured on the bundled sample

Environment: Windows laptop, CPU only, Python 3.14. CairoSVG was not available there, so preview/metrics used the internal polygon fallback (`renderer: polygon_fallback`). On Colab, CairoSVG is used when its system library loads.

| Metric | Value |
|---|---|
| Layers / paths | 6 / 9 |
| Anchor nodes (dense trace -> fitted) | 7782 -> 232 (**97.0% fewer**) |
| SVG size (dense baseline -> final) | 91.92 KB -> 9.24 KB (**90.0% smaller**) |
| Cropped raster PNG -> SVG | 42.64 KB -> 9.24 KB (**78.3% smaller**) |
| SSIM vs flat quantized raster | 0.9533 |
| SSIM vs cropped input | 0.9546 |
| Silhouette IoU | 0.9893 |
| Collider points | 16 polygon, 8 convex hull |

Metric definitions:

- **Dense baseline**: the same cleaned, colour-quantized regions traced at pixel resolution with straight segments, no simplification. Node/file reductions are relative to that trace, not to a commercial tracer like Potrace.
- **`quantized_ssim`**: rendered SVG compared with the flat quantized raster. It measures geometry/tracing fit.
- **`input_ssim`**: rendered SVG compared with the cropped, resized original raster. It also includes flattening and palette loss.
- **`silhouette_iou`**: IoU between the foreground mask and the alpha silhouette of the rendered SVG.
- **`node_reduction_pct`**: `1 - fitted_nodes / dense_nodes`.

These numbers are for the procedural sample icon, not for an SDXL image. Your diffusion outputs will produce different values; Step 14 of `commands.md` measures your own run and writes `outputs/benchmark/benchmark_results.csv` and `benchmark_summary.json`.

---

## Verification status (read this before a demo)

Tested in this build environment:

- Public repo pushed with full commit history: https://github.com/xmadmaxdx/vectorloom (branch `main`).
- `python -m pytest -q` -> **14 passed** (geometry, Bezier fit, collider limits, background removal, alpha icons, speckle merging, full sample pipeline, SVG XML checks, export, sketch preprocessing, LoRA image padding, prompt gallery).
- CPU pipeline on `examples/sample_potion.png` end to end; committed outputs in `examples/sample_output/`.
- Model IDs, files and dataset fields checked against the Hugging Face API on 2026-12-16:
  - `stabilityai/stable-diffusion-xl-base-1.0` (OpenRAIL++, public, fp16 variant files exist)
  - `latent-consistency/lcm-lora-sdxl` (OpenRAIL++, public, ~394 MB)
  - `xinsir/controlnet-scribble-sdxl-1.0` (Apache-2.0, public, ~2.5 GB)
  - `xingxm/SVGX-Core-250k` (CC BY-NC 4.0, public, has `image` + `name` fields)

Not run in this build environment (no working CUDA PyTorch here):

- Actual T4 generation (Step 5), ControlNet sketch mode, LoRA training (Step 11), and CairoSVG rendering in Colab. The code follows current `diffusers` / `peft` APIs, but you must run the Colab cells and check the outputs. Step 3 catches CPU-side problems before any model download; Step 5 prints timing and peak VRAM; Step 11 prints loss every 10 steps.

If a GPU step fails on Colab, use the **If something goes wrong** section at the end of `commands.md`.

---

## Models, data and licenses

| Item | Use | License |
|---|---|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | base text-to-image model | CreativeML OpenRAIL++-M |
| `latent-consistency/lcm-lora-sdxl` | 4-step LCM adapter | OpenRAIL++-M |
| `xinsir/controlnet-scribble-sdxl-1.0` | optional sketch conditioning | Apache-2.0 |
| `xingxm/SVGX-Core-250k` | optional LoRA training icons + captions | CC BY-NC 4.0 (non-commercial, attribution) |
| This repo's code | everything else | MIT (see `LICENSE`) |

The LoRA trained on `xingxm/SVGX-Core-250k` is for educational/non-commercial use. If you publish a model trained on it, credit the dataset and keep the non-commercial terms. Base model use is also subject to the Stability AI license terms. Check licenses again before commercial use or public deployment.

---

## Honest limitations and design choices

- **Layers are role-grouped colour regions, not semantic part segmentation.** There is no SAM 2 or object detector here. A cork may become `layer-base-2` and the liquid `layer-shadow-1`. This still gives editable, recolourable, toggleable layers (one per palette colour), but it does not know "cork" vs "liquid". True part layers are listed under future work.
- **LoRA training recipe.** Style LoRA is trained on the SDXL base UNet at 512 px with standard DDPM epsilon loss, random timesteps, rank 8, cached latents/embeddings and frozen base weights. At inference it is combined with LCM-LoRA for 4-step sampling. It is a real training loop, but 400 steps on 320 icons is small; style strength varies. Compare with the benchmark instead of assuming it helps.
- **Training time is an estimate.** About 20-45 minutes on a free T4 depends on Colab load. Free Colab can disconnect or crash. Step 11A backs up the trained LoRA to Google Drive (`MyDrive/vectorloom_backup/lora_flat_icons`), and Step 11B restores it after a runtime reset. Run Step 11A right after Step 11.
- **T4 memory.** Default generation is 768 px, guidance 1.0, 4 steps, fp16 weights, attention slicing, and `low_vram=True` (model CPU offload). The pipeline auto-upcasts the VAE to float32 for decode. CPU offload is slower but fits a free T4. Set `low_vram=False` only if you have more VRAM. If it still runs out of memory, use 640 px. LoRA training uses the UNet in float32 with gradient checkpointing and loads directly to CUDA; `commands.md` has fallback settings if it runs out of memory.
- **Background removal is flood-fill from the image border.** It works on plain or slightly noisy backgrounds and transparent PNGs. Busy backgrounds need `keep_background=True` or a different cutout step; the prompt asks for a plain white background to make this easy.
- **Curve fitting can overshoot slightly on very spiky shapes.** Centripetal Catmull-Rom keeps overshoot low, and corners are split at 60 degrees by default (`corner_deg`). SSIM/IoU expose the result per asset.
- **Metrics are not a substitute for looking at the output.** Check `preview.png` and the SVG in a browser. SSIM around 0.95 still allows a visible flaw in a small highlight.
- **The run book is the source of truth for Colab.** `vectorloom.ipynb` is generated from the same code blocks as `commands.md`.

---

## Repository layout

```text
vectorloom/
  commands.md                 Colab run book (run cells one by one)
  vectorloom.ipynb            same cells as a Colab notebook
  README.md
  LICENSE
  requirements.txt            CPU pipeline deps
  requirements-colab.txt      + diffusers, transformers, accelerate, peft, safetensors, datasets
  vectorloom/
    geometry.py
    palette.py
    vectorize.py
    export.py
    cli.py
    generation.py
    lora.py
    dashboard.py
    benchmark.py
    gallery.py
  examples/
    make_sample.py            procedural potion drawing
    sample_potion.png
    sample_output/            asset.svg, hitbox.json, preview.png, quantized.png, dense_baseline.svg
  tests/
    test_pipeline.py
    test_generation_helpers.py
```

---

## Demo script for an ECA / portfolio presentation

1. Run Step 3 (CPU sanity check): show the pipeline does not depend on the diffusion model.
2. Run Step 5: generate a potion (or your own prompt) on the T4 and show timing / peak VRAM.
3. Run Step 6: show the inline SVG and layer IDs; open `asset.svg` in a browser and zoom in to show it stays sharp.
4. Run Step 7: show the four-panel view and the numbers (node reduction, size reduction, SSIM, IoU).
5. Run Step 9: move the **Smooth** slider down and up, toggle the collider overlay, hit **New seed**.
6. Optional Part B: show the LoRA loss curve and the same prompt/seed before vs after.
7. Run Step 14: show the benchmark table from your own T4 run and explain what each metric means.
8. Run Step 16: show the full prompt gallery contact sheet made with your trained LoRA.
9. Be ready to explain the two honest limitations: heuristic role layers (not semantic parts) and small LoRA training budget.

Future work that would fit the same pipeline: semantic part layers (SAM 2 or part-aware segmentation), multi-object prompt layout, direct SVG editors, and Unity/Godot importers for `hitbox.json`.
