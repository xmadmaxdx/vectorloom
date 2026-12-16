"""Write SVG, hitbox JSON and preview images to an output folder."""

import json
from pathlib import Path


def summary_lines(hitbox):
    st = hitbox["svg_stats"]
    me = hitbox["metrics"]
    lines = [
        f"asset      : {hitbox['asset_name']}  (viewBox {hitbox['viewBox'][2]}x{hitbox['viewBox'][3]})",
        f"layers     : {st['layers']}   paths: {st['paths']}   anchors: {st['anchor_nodes']} (dense trace: {st['raw_dense_nodes']})",
        f"svg size   : {st['file_size_kb']} KB   dense baseline: {st['raw_dense_file_size_kb']} KB",
        f"fidelity   : SSIM(flat) {me['quantized_ssim']}   SSIM(input) {me['input_ssim']}   silhouette IoU {me['silhouette_iou']}",
        f"reduction  : nodes {me['node_reduction_pct']}%   size {me['file_size_reduction_pct']}%   renderer: {me['renderer']}",
        f"collider   : {len(hitbox['collider_polygon'])} pts, hull {len(hitbox['convex_hull'])} pts, bounds {hitbox['bounds']}",
    ]
    for layer in hitbox["layers"]:
        lines.append(
            f"  {layer['id']:<18} {layer['color']}  {layer['role']:<9} paths={layer['paths']} anchors={layer['anchor_nodes']}"
        )
    return "\n".join(lines)


def save_asset(result, out_dir, name=None, extra_meta=None, save_baseline=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hitbox = json.loads(json.dumps(result["hitbox"]))
    if name:
        hitbox["asset_name"] = name
    if extra_meta:
        hitbox["context"] = extra_meta
    svg_name = "asset.svg"
    (out / svg_name).write_text(result["svg"], encoding="utf-8")
    (out / "hitbox.json").write_text(json.dumps(hitbox, indent=2), encoding="utf-8")
    (out / "preview.png").write_bytes(_png_bytes(result["preview"]))
    if result.get("quantized") is not None:
        (out / "quantized.png").write_bytes(_png_bytes(result["quantized"]))
    if result.get("input_raster") is not None:
        (out / "input_512.png").write_bytes(_png_bytes(result["input_raster"]))
    if save_baseline and result.get("raw_svg"):
        (out / "dense_baseline.svg").write_text(result["raw_svg"], encoding="utf-8")
    return {
        "dir": str(out),
        "svg": str(out / svg_name),
        "hitbox": str(out / "hitbox.json"),
        "preview": str(out / "preview.png"),
        "hitbox_data": hitbox,
    }


def _png_bytes(img):
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
