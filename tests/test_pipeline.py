import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vectorloom import geometry
from vectorloom.export import save_asset
from vectorloom.palette import remove_background
from vectorloom.vectorize import vectorize_array, vectorize_file

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "examples" / "sample_potion.png"


def test_trace_mask_square_with_hole():
    mask = np.zeros((128, 128), dtype=bool)
    mask[20:108, 20:108] = True
    mask[48:80, 48:80] = False
    tr = geometry.trace_mask(mask, tolerance=1.5)
    assert len(tr["components"]) == 1
    comp = tr["components"][0]
    assert len(comp["holes"]) == 1
    assert comp["d"].count("M ") == 2
    assert comp["d"].endswith("Z")
    assert tr["nodes"] < tr["raw_nodes"] * 0.2
    assert comp["area"] > 5000


def test_fit_ring_emits_cubic_beziers():
    y, x = np.ogrid[:256, :256]
    mask = (x - 128) ** 2 + (y - 128) ** 2 <= 90**2
    tr = geometry.trace_mask(mask, tolerance=1.5)
    comp = tr["components"][0]
    assert " C " in comp["d"]
    assert comp["control_points"] > 0
    assert tr["raw_nodes"] > tr["nodes"] * 5


def test_collider_point_limits():
    y, x = np.ogrid[:256, :256]
    mask = (x - 128) ** 2 + (y - 128) ** 2 <= 100**2
    c = geometry.contour_polygon(mask, tolerance=2.5, max_points=16)
    assert 3 <= len(c["polygon"]) <= 16
    assert 3 <= len(c["convex_hull"]) <= 8
    for px, py in c["polygon"]:
        assert 0 <= px <= 256 and 0 <= py <= 256


def test_background_flood_fill_keeps_inner_white():
    img = np.ones((160, 160, 3), dtype=np.float32)
    img[20:140, 20:140] = (0.1, 0.1, 0.15)
    img[45:115, 45:115] = (0.95, 0.95, 0.95)
    img[70:90, 70:90] = (0.9, 0.2, 0.2)
    fg, info = remove_background(img, bg_tol=0.085, min_component=10)
    assert info["mode"] == "opaque"
    assert fg.sum() >= 120 * 120
    assert not fg[0, 0]
    assert fg[80, 80]
    assert fg[50, 50]
    assert info["foreground_share"] > 0.5


def test_alpha_background_and_tiny_icon():
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([48, 48, 208, 208], fill=(210, 50, 60, 255))
    d.ellipse([88, 88, 148, 148], fill=(245, 200, 90, 255))
    r = vectorize_array(img, max_colors=4, simplify_tolerance=1.2, work_size=256, asset_name="orb", min_region_pct=0.0008)
    h = r["hitbox"]
    assert h["processing"]["background"]["mode"] == "alpha"
    assert h["svg_stats"]["layers"] >= 2
    assert h["metrics"]["quantized_ssim"] > 0.9
    assert h["metrics"]["silhouette_iou"] > 0.94
    assert h["metrics"]["node_reduction_pct"] > 50


def test_full_sample_pipeline(tmp_path):
    r = vectorize_file(SAMPLE, asset_name="health_potion", max_colors=6, simplify_tolerance=1.5, work_size=384)
    h = r["hitbox"]
    assert h["viewBox"] == [0, 0, 384, 384]
    assert h["svg_stats"]["layers"] >= 4
    assert any(l["role"] == "outline" for l in h["layers"])
    assert h["svg_stats"]["anchor_nodes"] < h["svg_stats"]["raw_dense_nodes"]
    assert h["metrics"]["node_reduction_pct"] > 80
    assert h["metrics"]["quantized_ssim"] > 0.9
    assert h["metrics"]["silhouette_iou"] > 0.95
    assert len(h["collider_polygon"]) <= 16
    assert len(h["convex_hull"]) <= 8
    norm = h["normalized_collider_polygon"]
    assert all(0.0 <= v <= 1.0 for pt in norm for v in pt)
    root = ET.fromstring(r["svg"])
    ns = "{http://www.w3.org/2000/svg}"
    groups = root.findall(ns + "g")
    assert len(groups) == h["svg_stats"]["layers"]
    ids = [g.attrib["id"] for g in groups]
    assert len(ids) == len(set(ids))
    for g in groups:
        assert g.attrib["fill"].startswith("#")
        for path in g.findall(ns + "path"):
            assert path.attrib["d"].startswith("M ")
            assert path.attrib["d"].endswith("Z")
            assert path.attrib["fill-rule"] == "evenodd"
    json.dumps(h)
    saved = save_asset(r, tmp_path / "out", save_baseline=True)
    for key in ("svg", "hitbox", "preview"):
        assert Path(saved[key]).exists()
    assert (tmp_path / "out" / "dense_baseline.svg").exists()
    assert r["svg_bytes"] < r["raw_svg_bytes"]


def test_tiny_speckle_is_merged_into_neighbour():
    from vectorloom.palette import quantize_foreground

    rgb = np.ones((128, 128, 3), dtype=np.float32)
    fg = np.zeros((128, 128), dtype=bool)
    rgb[30:100, 30:100] = (0.82, 0.18, 0.2)
    fg[30:100, 30:100] = True
    rgb[60:63, 60:63] = (0.15, 0.3, 0.9)
    palette, labels, info = quantize_foreground(rgb, fg, max_colors=4, min_region_pct=0.01, seed=0)
    assert len(palette) == 1
    assert palette[0]["rgb"][0] > 150
    assert np.all(labels[fg] == 0)
    assert info["min_region_px"] > 9
