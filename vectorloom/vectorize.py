"""Raster to layered SVG, hitbox JSON and quality metrics."""

import io
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter

from .geometry import (
    contour_polygon,
    raw_path_from_loops,
    sample_ring,
    trace_mask,
)
from .palette import assign_roles, crop_and_center, quantize_foreground, remove_background


def _to_rgb_alpha(image):
    if isinstance(image, Image.Image):
        im = ImageOps.exif_transpose(image).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return arr[..., :3].copy(), arr[..., 3].copy()
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[2] == 4:
        return arr[..., :3].copy(), arr[..., 3].copy()
    return arr[..., :3].copy(), None


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _group_open(layer, seam_stroke):
    stroke = ""
    if seam_stroke and seam_stroke > 0:
        w = f"{float(seam_stroke):g}"
        stroke = f' stroke="{layer["hex"]}" stroke-width="{w}" stroke-linejoin="round"'
    return (
        f'  <g id="{layer["layer_id"]}" data-role="{layer["role"]}" '
        f'data-color="{layer["hex"]}" fill="{layer["hex"]}"{stroke}>'
    )


def build_svg(layer_traces, size, title, seam_stroke=0.6):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">',
        f"  <title>{escape(str(title))}</title>",
    ]
    for layer, tr in layer_traces:
        lines.append(_group_open(layer, seam_stroke))
        for comp in tr["components"]:
            lines.append(f'    <path d="{comp["d"]}" fill-rule="evenodd"/>')
        lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def build_raw_svg(layer_traces, size, title, seam_stroke=0.6):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">',
        f"  <title>{escape(str(title))}</title>",
    ]
    for layer, tr in layer_traces:
        raw_d = raw_path_from_loops(tr["raw_contours"])
        if not raw_d:
            continue
        lines.append(_group_open(layer, seam_stroke))
        lines.append(f'    <path d="{raw_d}" fill-rule="evenodd"/>')
        lines.append("  </g>")
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _sample_closed(start, segs, steps=8):
    pts = sample_ring(start, segs, steps=steps)
    if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    return pts


def rasterize_layers(shapes, size, bg_rgb=(255, 255, 255), ss=2):
    canvas = Image.new("RGB", (size * ss, size * ss), tuple(bg_rgb))
    for layer in shapes:
        color = tuple(layer["rgb"])
        for comp in layer["components"]:
            outer = _sample_closed(comp["start"], comp["segs"])
            if len(outer) < 3:
                continue
            mask = Image.new("L", (size * ss, size * ss), 0)
            draw = ImageDraw.Draw(mask)
            draw.polygon([(x * ss, y * ss) for x, y in outer], fill=255)
            for hole in comp["holes"]:
                hp = _sample_closed(hole["start"], hole["segs"])
                if len(hp) >= 3:
                    draw.polygon([(x * ss, y * ss) for x, y in hp], fill=0)
            canvas.paste(Image.new("RGB", mask.size, color), (0, 0), mask)
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


_CAIRO_AVAILABLE = None


def rasterize_svg(svg_text, size, shapes=None, bg_rgb=(255, 255, 255)):
    global _CAIRO_AVAILABLE
    if _CAIRO_AVAILABLE is None:
        try:
            import cairosvg

            _CAIRO_AVAILABLE = True
        except Exception:
            _CAIRO_AVAILABLE = False
    if _CAIRO_AVAILABLE:
        try:
            import cairosvg

            bg = None
            if bg_rgb is not None:
                bg = "#{:02x}{:02x}{:02x}".format(*[int(c) for c in bg_rgb])
            png = cairosvg.svg2png(
                bytestring=svg_text.encode("utf-8"),
                output_width=size,
                output_height=size,
                background_color=bg,
            )
            mode = "RGB" if bg_rgb is not None else "RGBA"
            return Image.open(io.BytesIO(png)).convert(mode), "cairosvg"
        except Exception:
            pass
    if shapes is None:
        raise RuntimeError("SVG renderer unavailable and no shapes passed for fallback")
    return rasterize_layers(shapes, size, bg_rgb=bg_rgb or (255, 255, 255)), "polygon_fallback"


def ssim_rgb(a, b, sigma=1.5):
    x = np.asarray(a, dtype=np.float64) / 255.0
    y = np.asarray(b, dtype=np.float64) / 255.0
    if x.ndim == 2:
        x = x[..., None]
        y = y[..., None]
    c1, c2 = 0.01**2, 0.03**2
    vals = []
    for ch in range(x.shape[2]):
        xc, yc = x[..., ch], y[..., ch]
        mu_x = gaussian_filter(xc, sigma=sigma)
        mu_y = gaussian_filter(yc, sigma=sigma)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sig_x = gaussian_filter(xc * xc, sigma=sigma) - mu_x2
        sig_y = gaussian_filter(yc * yc, sigma=sigma) - mu_y2
        sig_xy = gaussian_filter(xc * yc, sigma=sigma) - mu_xy
        smap = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / (
            (mu_x2 + mu_y2 + c1) * (sig_x + sig_y + c2)
        )
        vals.append(float(np.mean(smap)))
    return float(np.clip(np.mean(vals), 0.0, 1.0))


def _quantized_raster(layers, labels, size, bg_rgb=(255, 255, 255)):
    arr = np.empty((size, size, 3), dtype=np.uint8)
    arr[:] = np.asarray(bg_rgb, dtype=np.uint8)
    for layer in layers:
        arr[labels == layer["index"]] = np.asarray(layer["rgb"], dtype=np.uint8)
    return Image.fromarray(arr)


def vectorize_array(
    image,
    max_colors=6,
    simplify_tolerance=1.5,
    work_size=512,
    background_tolerance=0.085,
    keep_background=False,
    min_region_pct=0.00014,
    merge_delta_e=6.0,
    corner_deg=60.0,
    seam_stroke=0.6,
    collider_tolerance=2.5,
    max_collider_points=16,
    asset_name="asset",
    seed=0,
):
    rgb, alpha = _to_rgb_alpha(image)
    if keep_background:
        if alpha is not None and float(np.mean(alpha < 0.5)) > 0.01:
            fg = alpha >= 0.5
            bg_info = {"mode": "alpha", "bg_tol": None, "bg_color": None, "foreground_share": float(fg.mean())}
        else:
            fg = np.ones(rgb.shape[:2], dtype=bool)
            bg_info = {"mode": "kept", "bg_tol": None, "bg_color": None, "foreground_share": 1.0}
    else:
        fg, bg_info = remove_background(rgb, alpha=alpha, bg_tol=background_tolerance)
    rgb_c, fg_c = crop_and_center(rgb, fg, size=work_size, bg_rgb=(255, 255, 255))
    palette, labels, qinfo = quantize_foreground(
        rgb_c,
        fg_c,
        max_colors=max_colors,
        min_region_pct=min_region_pct,
        merge_delta_e=merge_delta_e,
        seed=seed,
    )
    fg_c = labels >= 0
    layers = assign_roles(palette, labels, fg_c)
    if not layers:
        raise ValueError("No foreground pixels found. Lower background_tolerance or set keep_background=True.")
    scale = work_size / 512.0
    tol = max(0.05, float(simplify_tolerance) * scale)
    layer_traces = []
    shapes = []
    for layer in layers:
        mask = labels == layer["index"]
        tr = trace_mask(
            mask,
            tolerance=tol,
            corner_deg=corner_deg,
            min_component_area=2.0,
            min_hole_area=2.0,
        )
        if not tr["components"]:
            continue
        layer["paths"] = len(tr["components"])
        layer["anchor_nodes"] = int(tr["nodes"])
        layer["control_points"] = int(tr["control_points"])
        layer_traces.append((layer, tr))
        shapes.append({"id": layer["layer_id"], "rgb": layer["rgb"], "components": tr["components"]})
    if not layer_traces:
        raise ValueError("Tracing produced no shapes. Try a lower simplify_tolerance.")
    svg = build_svg(layer_traces, work_size, asset_name, seam_stroke=seam_stroke)
    raw_svg = build_raw_svg(layer_traces, work_size, asset_name, seam_stroke=seam_stroke)
    svg_bytes = len(svg.encode("utf-8"))
    raw_svg_bytes = len(raw_svg.encode("utf-8"))
    fitted_nodes = int(sum(layer["anchor_nodes"] for layer, _ in layer_traces))
    control_points = int(sum(layer["control_points"] for layer, _ in layer_traces))
    raw_nodes = int(sum(tr["raw_nodes"] for _, tr in layer_traces))
    path_count = int(sum(layer["paths"] for layer, _ in layer_traces))
    preview, renderer = rasterize_svg(svg, work_size, shapes=shapes, bg_rgb=(255, 255, 255))
    quantized = _quantized_raster(layers, labels, work_size).convert("RGB")
    quant_ssim = ssim_rgb(preview, quantized)
    input_img = Image.fromarray(np.clip(rgb_c * 255.0, 0, 255).astype(np.uint8))
    input_ssim = ssim_rgb(preview, input_img)
    if renderer == "cairosvg":
        rgba, _ = rasterize_svg(svg, work_size, shapes=shapes, bg_rgb=None)
        vec_fg = np.asarray(rgba)[..., 3] >= 128
    else:
        vec_fg = np.zeros((work_size, work_size), dtype=bool)
        for shape in shapes:
            for comp in shape["components"]:
                mask_img = Image.new("L", (work_size, work_size), 0)
                outer = _sample_closed(comp["start"], comp["segs"], steps=10)
                if len(outer) >= 3:
                    ImageDraw.Draw(mask_img).polygon(outer, fill=255)
                vec_fg |= np.asarray(mask_img) >= 128
    inter = int(np.logical_and(vec_fg, fg_c).sum())
    union = int(np.logical_or(vec_fg, fg_c).sum())
    silhouette_iou = float(inter / max(1, union))
    buf = io.BytesIO()
    input_img.save(buf, format="PNG", optimize=True)
    raster_png_bytes = len(buf.getvalue())
    node_red = 100.0 * (1.0 - fitted_nodes / max(1, raw_nodes))
    size_red = 100.0 * (1.0 - svg_bytes / max(1, raw_svg_bytes))
    raster_red = 100.0 * (1.0 - svg_bytes / max(1, raster_png_bytes))
    collider = contour_polygon(
        fg_c,
        tolerance=max(0.5, collider_tolerance * scale),
        max_points=max_collider_points,
    )
    ys, xs = np.nonzero(fg_c)
    if len(xs):
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bounds = [x0, y0, x1 - x0, y1 - y0]
        center = [round((x0 + x1) / 2.0, 1), round((y0 + y1) / 2.0, 1)]
    else:
        bounds, center = [0, 0, work_size, work_size], [work_size / 2.0, work_size / 2.0]
    layer_meta = []
    for layer in layers:
        layer_meta.append(
            {
                "id": layer["layer_id"],
                "role": layer["role"],
                "color": layer["hex"],
                "rgb": layer["rgb"],
                "area_share": round(layer["area_share"], 4),
                "paths": int(layer.get("paths", 0)),
                "anchor_nodes": int(layer.get("anchor_nodes", 0)),
                "control_points": int(layer.get("control_points", 0)),
            }
        )
    palette_meta = [
        {
            "hex": l["hex"],
            "rgb": l["rgb"],
            "role": l["role"],
            "area_share": round(l["area_share"], 4),
            "boundary_share": round(l["boundary_share"], 4),
        }
        for l in layers
    ]
    hitbox = {
        "asset_name": asset_name,
        "viewBox": [0, 0, work_size, work_size],
        "svg_stats": {
            "layers": len(layer_traces),
            "paths": path_count,
            "anchor_nodes": fitted_nodes,
            "control_points": control_points,
            "file_size_kb": round(svg_bytes / 1024.0, 2),
            "file_size_bytes": svg_bytes,
            "raw_dense_nodes": raw_nodes,
            "raw_dense_file_size_kb": round(raw_svg_bytes / 1024.0, 2),
        },
        "palette": palette_meta,
        "layers": layer_meta,
        "collider_polygon": collider["polygon"],
        "convex_hull": collider["convex_hull"],
        "normalized_collider_polygon": [
            [round(x / work_size, 4), round(y / work_size, 4)] for x, y in collider["polygon"]
        ],
        "normalized_convex_hull": [
            [round(x / work_size, 4), round(y / work_size, 4)] for x, y in collider["convex_hull"]
        ],
        "bounds": bounds,
        "center": center,
        "metrics": {
            "quantized_ssim": round(quant_ssim, 4),
            "input_ssim": round(input_ssim, 4),
            "silhouette_iou": round(silhouette_iou, 4),
            "node_reduction_pct": round(node_red, 1),
            "file_size_reduction_pct": round(size_red, 1),
            "cropped_raster_png_kb": round(raster_png_bytes / 1024.0, 2),
            "size_vs_raster_reduction_pct": round(raster_red, 1),
            "renderer": renderer,
            "nodes_before": raw_nodes,
            "nodes_after": fitted_nodes,
        },
        "processing": {
            "max_colors": int(max_colors),
            "actual_colors": int(len(layers)),
            "color_merge_delta_e": float(merge_delta_e),
            "simplify_tolerance": float(simplify_tolerance),
            "work_size": int(work_size),
            "background": bg_info,
            "min_region_px": int(qinfo.get("min_region_px", 0)),
        },
    }
    return {
        "svg": svg,
        "raw_svg": raw_svg,
        "hitbox": hitbox,
        "preview": preview,
        "quantized": quantized,
        "input_raster": input_img,
        "labels": labels,
        "layers": layers,
        "shapes": shapes,
        "svg_bytes": svg_bytes,
        "raw_svg_bytes": raw_svg_bytes,
    }


def vectorize_file(path, **kwargs):
    with open(path, "rb") as f:
        data = f.read()
    img = Image.open(io.BytesIO(data))
    img.load()
    if "asset_name" not in kwargs:
        import os

        kwargs["asset_name"] = os.path.splitext(os.path.basename(str(path)))[0]
    return vectorize_array(img, **kwargs)
