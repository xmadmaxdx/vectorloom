# VectorLoom run book (Google Colab, free T4)

Everything runs inside one Colab notebook. No website, no server, no API keys, no paid service.

Public repo: **https://github.com/xmadmaxdx/vectorloom**

**How to use this file:** each `python` block below is one Colab cell. Run the cells one by one, top to bottom. Do not skip the sanity check in Step 3.

---

## In Colab

1. Open [colab.research.google.com](https://colab.research.google.com) and create a new notebook.
2. Click **Runtime -> Change runtime type -> T4 GPU -> Save**.
3. Copy one cell at a time from below, paste it into Colab, and press Shift+Enter. Wait for it to finish before the next one.
4. Step 0 clones the public repo into `/content/vectorloom`. No zip upload is needed.

If Colab disconnects or crashes, the `/content` disk resets. Rerun Step 0 (it clones or pulls the latest code), then Step 1, Step 2 (if packages are gone), and Step 4. If you trained the LoRA, run **Step 11B** to restore it from Google Drive, then continue with Step 12 or later. Hugging Face model downloads cache again, so the first model load repeats.

---

## Part A - text or sketch to SVG

### Step 0 - clone the project and enter the folder

```python
%cd /content
import os, shutil, subprocess
REPO_URL = "https://github.com/xmadmaxdx/vectorloom.git"
if os.path.isdir("/content/vectorloom") and not os.path.isdir("/content/vectorloom/.git"):
    shutil.rmtree("/content/vectorloom")
if not os.path.isdir("/content/vectorloom/.git"):
    subprocess.run(["git", "clone", "-q", REPO_URL, "/content/vectorloom"], check=True)
else:
    subprocess.run(["git", "-C", "/content/vectorloom", "pull", "-q", "--ff-only"], check=True)
%cd /content/vectorloom
import sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
print("cwd:", os.getcwd())
print("files:", sorted(os.listdir(".")))
print("commit:", subprocess.run(["git", "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip())
```

Expected: `cwd: /content/vectorloom`, files include `vectorloom`, `requirements.txt`, `examples`, and the latest commit line.

### Optional - download the project as a zip instead of git clone

Use this only if Step 0 fails. After this cell, skip Step 0 and continue with Step 1.

```python
%cd /content
import os, shutil, subprocess, urllib.request
zip_path = "/content/vectorloom.zip"
urllib.request.urlretrieve("https://github.com/xmadmaxdx/vectorloom/archive/refs/heads/main.zip", zip_path)
if os.path.isdir("/content/vectorloom"):
    shutil.rmtree("/content/vectorloom")
subprocess.run(["unzip", "-q", "-o", zip_path, "-d", "/content"], check=True)
os.rename("/content/vectorloom-main", "/content/vectorloom")
%cd /content/vectorloom
import sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
print("zip unpacked to:", os.getcwd())
print("files:", sorted(os.listdir(".")))
```

### Step 1 - check the GPU

```python
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
print("torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE -> change runtime to T4 GPU")
```

Expected: `Tesla T4, 15360 MiB` and `cuda available: True`. If it says no GPU, do the Runtime change again and rerun this cell.

### Step 2 - install dependencies (2-4 minutes, one time per session)

```python
%cd /content/vectorloom
%pip install -q -r requirements-colab.txt
print("deps installed")
```

If Colab shows a **Restart runtime** button or message, click it, then run Step 0 again and continue with Step 3.

### Step 3 - CPU sanity check (no model download, ~10 seconds)

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import diffusers, transformers, peft, accelerate, datasets
print("libs:", diffusers.__version__, "|", transformers.__version__, "|", peft.__version__)
from vectorloom.vectorize import vectorize_file
from vectorloom.export import save_asset, summary_lines
sanity = vectorize_file("examples/sample_potion.png", asset_name="sanity_potion", max_colors=6, simplify_tolerance=1.5)
sanity_saved = save_asset(sanity, "outputs/sanity_potion", save_baseline=True)
print(summary_lines(sanity_saved["hitbox_data"]))
from IPython.display import display
display(sanity["preview"])
```

Expected: imported library versions, about 6 layers, node reduction above 90%, `SSIM(flat)` above 0.9, and a clean potion preview image. This proves the vectorizer works before touching the GPU. (Locally `renderer` in the metrics is `cairosvg` or `polygon_fallback`; both are valid.)

### Step 4 - set your prompt and parameters

```python
PROMPT = "2D fantasy health potion bottle, glowing red liquid, cork stopper, flat vector game icon, crisp edges"
SKETCH_PATH = None          # e.g. "/content/sketch.png" after you upload a rough black-on-white sketch
MAX_COLORS = 6              # flat palette size, 4-10 works well
SIMPLIFY_TOLERANCE = 1.5    # 0.8 = keep more detail, 2.5 = simpler curves
GUIDANCE = 1.0              # 1.0 is the safe T4 value. 1.3-1.5 can help prompt fit but uses more VRAM
STEPS = 4                   # LCM-LoRA is trained for 4 steps
IMAGE_SIZE = 768            # use 640 if you still get out-of-memory
SEED = 7
STYLE_LORA = None           # after Part B use "outputs/lora_flat_icons"
OUT_NAME = "health_potion"
```

Using a sketch? Upload a rough black-line drawing on a white/transparent background through the Files panel (for example `/content/sketch.png`), then set `SKETCH_PATH = "/content/sketch.png"` and rerun only this cell. The sketch switches Step 5 to the ControlNet pipeline.

### Step 5 - generate the flat raster (first run downloads ~8-10 GB, 3-6 minutes)

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from pathlib import Path
from vectorloom.generation import AssetGenerator
gen = AssetGenerator(style_lora=STYLE_LORA, low_vram=True, attention_slicing=True, verbose=True)
gen_result = gen.generate(prompt=PROMPT, sketch=SKETCH_PATH, seed=SEED, steps=STEPS, guidance_scale=GUIDANCE, size=IMAGE_SIZE)
meta_view = {k: gen_result.meta[k] for k in ("pipeline_mode", "elapsed_s", "peak_vram_gb", "seed", "size", "used_controlnet")}
print(meta_view)
Path("outputs", OUT_NAME).mkdir(parents=True, exist_ok=True)
gen_result.image.save(Path("outputs", OUT_NAME, "generated.png"))
gen_result.image
```

Expected: a flat, icon-style image on a plain background, plus timing and peak VRAM. Later runs are much faster (model is cached and already loaded).

### Step 6 - convert to layered SVG + hitbox JSON

```python
%cd /content/vectorloom
import os, sys, json
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from vectorloom.vectorize import vectorize_array
from vectorloom.export import save_asset, summary_lines
vec_result = vectorize_array(
    gen_result.image,
    max_colors=MAX_COLORS,
    simplify_tolerance=SIMPLIFY_TOLERANCE,
    asset_name=OUT_NAME,
    seed=SEED,
)
saved = save_asset(vec_result, f"outputs/{OUT_NAME}", name=OUT_NAME, extra_meta=gen_result.meta, save_baseline=True)
print(summary_lines(saved["hitbox_data"]))
from IPython.display import SVG, display
display(SVG(vec_result["svg"].split("?>", 1)[-1].strip()))
```

Expected: inline clean SVG (not a pixelated image), 5-8 color layers such as `layer-outline`, `layer-base-1`, `layer-highlight-1`, and metrics. Files are in `outputs/health_potion/`: `asset.svg`, `hitbox.json`, `preview.png`, `quantized.png`, `input_512.png`, `dense_baseline.svg`.

### Step 7 - inspect side by side + raw metric values

```python
%cd /content/vectorloom
import json
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 4, figsize=(19, 5))
axes[0].imshow(gen_result.image); axes[0].set_title("Generated raster")
axes[1].imshow(vec_result["quantized"]); axes[1].set_title("Flat palette")
axes[2].imshow(vec_result["preview"]); axes[2].set_title("SVG render")
axes[3].imshow(vec_result["preview"]); axes[3].set_title("SVG + collider")
h = vec_result["hitbox"]
poly = h["collider_polygon"] + [h["collider_polygon"][0]]
axes[3].plot([p[0] for p in poly], [p[1] for p in poly], color="#00E5FF", lw=2)
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
print(json.dumps(h["svg_stats"], indent=2))
print(json.dumps(h["metrics"], indent=2))
```

### Step 8 - download your asset files

```python
%cd /content/vectorloom
from google.colab import files
files.download(f"outputs/{OUT_NAME}/asset.svg")
files.download(f"outputs/{OUT_NAME}/hitbox.json")
files.download(f"outputs/{OUT_NAME}/preview.png")
```

If Chrome asks to allow multiple downloads, click Allow.

### Step 9 - interactive dashboard (sliders + collider toggle + new seed)

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from vectorloom.dashboard import launch_dashboard
dash = launch_dashboard(
    gen_result.image,
    asset_name=OUT_NAME,
    generator=gen,
    prompt=PROMPT,
    sketch=SKETCH_PATH,
    seed=gen_result.meta["seed"],
    max_colors=MAX_COLORS,
    simplify_tolerance=SIMPLIFY_TOLERANCE,
    work_size=512,
    generation_meta=gen_result.meta,
    size=IMAGE_SIZE,
    steps=STEPS,
    guidance_scale=GUIDANCE,
)
```

Drag **Colors / Smooth / BG cut / Seam** to re-vectorize live. Toggle **Collider overlay**. **New seed** regenerates the raster with the same prompt. **Save output** writes the current SVG and JSON into `outputs/health_potion/`. If the widget area looks blank, run this cell again.

---

## Part B - optional LoRA fine-tune on flat icon data

This trains a small style LoRA on `xingxm/SVGX-Core-250k` (CC BY-NC 4.0, educational/non-commercial). It caches latents and prompt embeddings first, then trains only LoRA layers on the UNet. Expect roughly 20-45 minutes on a free T4; time depends on Colab load. Keep the tab open.

If you only want the base pipeline, skip Part B and go to Part C. The benchmark in Part C works with either the base `gen` or the LoRA `gen`.

### Step 10 - free GPU memory from the generator

```python
%cd /content/vectorloom
try:
    gen.unload()
except Exception:
    pass
for _name in ("gen", "dash", "vec_result", "gen_result"):
    globals().pop(_name, None)
import gc, torch
gc.collect()
torch.cuda.empty_cache()
free_gb, total_gb = torch.cuda.mem_get_info()
print("free VRAM GB:", round(free_gb / 1024**3, 2), "of", round(total_gb / 1024**3, 2))
```

### Step 11 - train the style LoRA

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from vectorloom.lora import train_style_lora
lora_meta = train_style_lora(
    output_dir="outputs/lora_flat_icons",
    num_samples=320,
    resolution=512,
    rank=8,
    lora_alpha=16,
    learning_rate=1e-4,
    max_steps=400,
    seed=42,
)
print("final loss:", lora_meta["final_loss"], "| minutes:", lora_meta["elapsed_minutes"])
```

Expected: step logs with falling loss, then `pytorch_lora_weights.safetensors` and `training_meta.json` in `outputs/lora_flat_icons/`.

### Step 11A - backup the trained LoRA to Google Drive

Run this right after Step 11. It copies the LoRA folder to `/content/drive/MyDrive/vectorloom_backup/lora_flat_icons`. Allow the Drive permission popup if Colab asks.

```python
%cd /content/vectorloom
import shutil
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
src = Path("outputs/lora_flat_icons")
assert (src / "pytorch_lora_weights.safetensors").is_file(), "Train Step 11 first."
dst = Path("/content/drive/MyDrive/vectorloom_backup/lora_flat_icons")
if dst.exists():
    shutil.rmtree(dst)
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(src, dst)
print("lora backup saved to:", dst)
print("weights bytes:", (dst / "pytorch_lora_weights.safetensors").stat().st_size)
```

Expected: `lora backup saved to: /content/drive/MyDrive/vectorloom_backup/lora_flat_icons` and the weight file size in bytes.

### Step 11B - restore the trained LoRA from Google Drive after a crash

Use this after a Colab crash or runtime reset. Run Step 0, Step 1, Step 2 (if packages are gone), and Step 4 first. Then run this cell to copy the model back to `outputs/lora_flat_icons`. It also sets `STYLE_LORA` for later cells.

```python
%cd /content/vectorloom
import os, sys, shutil
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
src = Path("/content/drive/MyDrive/vectorloom_backup/lora_flat_icons")
assert (src / "pytorch_lora_weights.safetensors").is_file(), "No Drive backup found. Train Step 11 and run Step 11A first."
dst = Path("outputs/lora_flat_icons")
if dst.exists():
    shutil.rmtree(dst)
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(src, dst)
STYLE_LORA = "outputs/lora_flat_icons"
print("lora restored to:", dst)
print("weights bytes:", (dst / "pytorch_lora_weights.safetensors").stat().st_size)
```

Expected: `lora restored to: outputs/lora_flat_icons` and the weight file size in bytes. Then continue with Step 12, Step 14, or Step 16.

### Step 12 - generate again with your LoRA (same prompt + seed as Part A)

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from vectorloom.generation import AssetGenerator
STYLE_LORA = "outputs/lora_flat_icons"
gen = AssetGenerator(style_lora=STYLE_LORA, style_scale=0.8, low_vram=True, attention_slicing=True, verbose=True)
gen_result = gen.generate(prompt=PROMPT, sketch=SKETCH_PATH, seed=SEED, steps=STEPS, guidance_scale=GUIDANCE, size=IMAGE_SIZE)
print(gen_result.meta["style_lora"], "|", gen_result.meta["elapsed_s"], "s | peak VRAM", gen_result.meta["peak_vram_gb"], "GB")
gen_result.image
```

Compare it with `outputs/health_potion/generated.png` from Step 5.

### Step 13 - vectorize the LoRA result and save it

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from vectorloom.vectorize import vectorize_array
from vectorloom.export import save_asset, summary_lines
lora_vec = vectorize_array(
    gen_result.image,
    max_colors=MAX_COLORS,
    simplify_tolerance=SIMPLIFY_TOLERANCE,
    asset_name=OUT_NAME + "_lora",
    seed=SEED,
)
lora_saved = save_asset(lora_vec, f"outputs/{OUT_NAME}_lora", name=OUT_NAME + "_lora", extra_meta=gen_result.meta, save_baseline=True)
print(summary_lines(lora_saved["hitbox_data"]))
from IPython.display import SVG, display
display(SVG(lora_vec["svg"].split("?>", 1)[-1].strip()))
```

---

## Part C - benchmark, prompt gallery + final download

### Step 14 - run the mini benchmark (6 prompts, about 1-2 minutes)

After a Colab crash, run Step 0, Step 1, Step 2, Step 4, and Step 11B (restore LoRA) before this cell.

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
if "gen" not in globals():
    from vectorloom.generation import AssetGenerator
    _lora = STYLE_LORA if "STYLE_LORA" in globals() else None
    gen = AssetGenerator(style_lora=_lora, low_vram=True, attention_slicing=True, verbose=True)
from vectorloom.benchmark import run_benchmark
rows = run_benchmark(
    gen,
    seeds=(7,),
    out_dir="outputs/benchmark",
    max_colors=MAX_COLORS,
    simplify_tolerance=SIMPLIFY_TOLERANCE,
    size=IMAGE_SIZE,
    steps=STEPS,
    guidance_scale=GUIDANCE,
)
import pandas as pd
from IPython.display import display
cols = ["asset", "generation_s", "vectorize_s", "layers", "nodes", "dense_nodes", "node_reduction_pct", "file_size_reduction_pct", "quantized_ssim", "silhouette_iou"]
display(pd.DataFrame(rows)[cols])
```

Results are saved to `outputs/benchmark/benchmark_results.csv`, `benchmark_results.json`, and `benchmark_summary.json`. These numbers are measured on your own Colab run; use them in your report, do not copy numbers from somewhere else.

### Step 15 - zip and download everything

If you want the Step 16 gallery in the zip, run Step 16 first and then run this zip cell again.

```python
%cd /content/vectorloom
import os, shutil
zip_path = shutil.make_archive("/content/vectorloom_outputs", "zip", root_dir="/content/vectorloom/outputs")
print("zip:", zip_path, "|", round(os.path.getsize(zip_path) / 1024**2, 2), "MB")
from google.colab import files
files.download(zip_path)
```

Optional backup to Google Drive if you want the folder to survive a Colab disconnect:

```python
from google.colab import drive
drive.mount("/content/drive")
import os, shutil
dst = "/content/drive/MyDrive/vectorloom_outputs"
os.makedirs(dst, exist_ok=True)
shutil.copytree("/content/vectorloom/outputs", dst, dirs_exist_ok=True)
print("copied outputs to", dst)
```

### Step 16 - all prompt examples with the trained model (gallery)

Runs all 10 simple example prompts in `vectorloom/gallery.py`. If `outputs/lora_flat_icons/pytorch_lora_weights.safetensors` exists, it uses that trained style LoRA. If not, it uses the base model + LCM-LoRA. Each icon is saved to `outputs/gallery/<name>/` with SVG, hitbox JSON, preview and generated PNG. The preview grid is `outputs/gallery/gallery_preview.png`.

```python
%cd /content/vectorloom
import os, sys
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
from pathlib import Path
from vectorloom.generation import AssetGenerator
from vectorloom.gallery import EXAMPLE_PROMPTS, run_gallery
lora_dir = Path("outputs/lora_flat_icons")
style_lora = None
if (lora_dir / "pytorch_lora_weights.safetensors").is_file():
    style_lora = str(lora_dir)
elif globals().get("STYLE_LORA") and Path(STYLE_LORA).exists():
    style_lora = STYLE_LORA
print("trained lora:", style_lora or "NONE (base model + LCM-LoRA)")
gen = AssetGenerator(style_lora=style_lora, style_scale=0.8, low_vram=True, attention_slicing=True, verbose=True)
gallery = run_gallery(
    gen,
    out_dir="outputs/gallery",
    seed=globals().get("SEED", 7),
    max_colors=globals().get("MAX_COLORS", 6),
    simplify_tolerance=globals().get("SIMPLIFY_TOLERANCE", 1.5),
    size=globals().get("IMAGE_SIZE", 768),
    steps=globals().get("STEPS", 4),
    guidance_scale=globals().get("GUIDANCE", 1.0),
)
print("gallery folder:", gallery["out_dir"])
from IPython.display import Image, display
display(Image(filename=str(gallery["preview_path"])))
```

Expected: 10 prompt examples run one by one, `outputs/gallery/gallery_preview.png` shows the full grid, and `gallery_results.csv`, `gallery_results.json`, `gallery_summary.json` are written. Use `EXAMPLE_PROMPTS` in `vectorloom/gallery.py` to edit or add prompts. Run Step 15 again to zip and download the gallery too.

---

## If something goes wrong

- **No GPU / `cuda: False`**: Runtime -> Change runtime type -> T4 GPU -> Save. Free Colab gives a T4 only when one is available; try again later if it is busy.
- **CUDA out of memory in Step 5 or Step 12**: rerun Step 0 to get the latest code (it casts weights to fp16 and uses CPU offload + attention slicing by default). Keep `GUIDANCE = 1.0`, `STEPS = 4`. If it still fails, set `IMAGE_SIZE = 640` (must be divisible by 8) and rerun Steps 4-5. With a sketch, keep `low_vram=True`; LoRA + sketch + SDXL is the heaviest combination. If the runtime already has a broken pipeline loaded, restart the runtime, rerun Step 0, then run Steps 1-5.
- **CUDA out of memory in Step 11 (LoRA training)**: restart the runtime, run Steps 0-3 only, then run Steps 10-11 before generating any image. Lower `resolution=448` (or `384`) and `max_steps=250`, `rank=4`.
- **Colab crashes or disconnects after training**: the LoRA is saved in Google Drive by Step 11A. After restart, run Step 0, Step 1, Step 2, Step 4, then **Step 11B** to restore it. Continue with Step 12, Step 14, or Step 16.
- **`git clone` fails or repo not found**: check the Colab internet connection and open https://github.com/xmadmaxdx/vectorloom in a browser. If git is blocked, run the **Optional - download the project as a zip** cell, skip Step 0, and continue with Step 1.
- **Pip asks for a runtime restart**: click Restart, rerun Step 0 (it clones or pulls the latest code), then continue with Step 3.
- **Colab disconnected**: rerun Step 0. It clones the repo again or pulls the latest commits. Files in `/content/vectorloom/outputs` are lost unless you downloaded the zip or copied them to Drive.
- **`renderer: polygon_fallback` in metrics**: CairoSVG did not load in this session; the internal polygon renderer is used for preview and SSIM. The SVG output is unchanged. You can try `%pip install -q cairosvg` and rerun the vectorize cell.
- **SVG opens in a browser but some editor complains**: the file is standard SVG 1.1 with `fill-rule="evenodd"` paths and no external references.
