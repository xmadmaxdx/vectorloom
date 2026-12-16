import json
from types import SimpleNamespace

from PIL import Image

from vectorloom.gallery import EXAMPLE_PROMPTS, run_gallery


class FakeGenerator:
    def generate(self, prompt, sketch=None, seed=7, steps=4, guidance_scale=1.0, size=768):
        img = Image.open("examples/sample_potion.png")
        meta = {
            "prompt": prompt,
            "seed": seed,
            "used_controlnet": False,
            "style_lora": "outputs/lora_flat_icons",
            "style_scale": 0.8,
            "elapsed_s": 1.23,
            "peak_vram_gb": 4.5,
        }
        return SimpleNamespace(image=img, meta=meta)


def test_gallery_has_all_example_prompts():
    names = [name for name, _ in EXAMPLE_PROMPTS]
    assert len(names) == len(set(names))
    assert len(names) >= 8
    assert "potion" in names and "chest" in names


def test_gallery_writes_assets_and_grid(tmp_path):
    out = tmp_path / "gallery"
    res = run_gallery(FakeGenerator(), prompts=[("potion", "a potion")], seed=7, out_dir=out)
    assert len(res["rows"]) == 1
    assert (out / "potion" / "asset.svg").is_file()
    assert (out / "potion" / "generated.png").is_file()
    assert (out / "gallery_preview.png").is_file()
    summary = json.loads((out / "gallery_summary.json").read_text(encoding="utf-8"))
    assert summary["style_lora"] == "outputs/lora_flat_icons"
    assert summary["assets"] == 1
