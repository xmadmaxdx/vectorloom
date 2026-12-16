"""Background cleanup, palette quantization, region merging and layer roles."""

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab

FOUR = ndimage.generate_binary_structure(2, 1)
EIGHT = ndimage.generate_binary_structure(2, 2)


def _fill_small_holes(mask, max_hole):
    holes = ndimage.binary_fill_holes(mask) & ~mask
    lab, n = ndimage.label(holes, structure=FOUR)
    if n == 0:
        return mask
    sizes = ndimage.sum(holes, lab, index=np.arange(1, n + 1))
    small = np.isin(lab, np.nonzero(sizes <= max_hole)[0] + 1)
    return mask | small


def clean_mask(mask, min_component=12, max_hole=10):
    lab, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.isin(lab, np.nonzero(sizes >= min_component)[0] + 1)
    return _fill_small_holes(keep, max_hole)


def remove_background(rgb, alpha=None, bg_tol=0.085, min_component=24):
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    h, w = rgb.shape[:2]
    info = {"mode": "opaque", "bg_tol": float(bg_tol)}
    if alpha is not None:
        a = np.asarray(alpha, dtype=np.float32)
        if a.max() > 1.5:
            a = a / 255.0
        transparent_share = float(np.mean(a < 0.5))
        info["transparent_share"] = transparent_share
        if transparent_share > 0.01:
            fg = a >= 0.5
            info["mode"] = "alpha"
            info["bg_color"] = None
        else:
            alpha = None
    if alpha is None:
        border = np.concatenate(
            [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
        )
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(rgb - bg[None, None, :], axis=2)
        near_bg = dist <= bg_tol
        seed = np.zeros((h, w), dtype=bool)
        seed[0, :] = near_bg[0, :]
        seed[-1, :] = near_bg[-1, :]
        seed[:, 0] = near_bg[:, 0]
        seed[:, -1] = near_bg[:, -1]
        bg_mask = ndimage.binary_propagation(seed, mask=near_bg, structure=FOUR)
        fg = ~bg_mask
        info["bg_color"] = [int(round(float(v) * 255)) for v in bg]
    fg = clean_mask(fg, min_component=min_component, max_hole=max(6, min_component // 4))
    info["foreground_share"] = float(fg.mean())
    return fg, info


def crop_and_center(rgb, fg, size=512, margin=0.055, bg_rgb=(255, 255, 255)):
    rgb_u8 = np.clip(np.asarray(rgb) * 255.0, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(fg)
    if len(xs) == 0:
        canvas = np.empty((size, size, 3), dtype=np.uint8)
        canvas[:] = np.asarray(bg_rgb, dtype=np.uint8)
        return canvas.astype(np.float32) / 255.0, np.zeros((size, size), dtype=bool)
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    pad = 2
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(rgb_u8.shape[1], x1 + pad), min(rgb_u8.shape[0], y1 + pad)
    crop_rgb = Image.fromarray(rgb_u8[y0:y1, x0:x1])
    crop_mask = Image.fromarray((fg[y0:y1, x0:x1].astype(np.uint8) * 255))
    bw, bh = crop_rgb.size
    target = max(8, int(size * (1.0 - 2.0 * margin)))
    scale = target / max(bw, bh)
    nw, nh = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
    resized_rgb = crop_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    resized_mask = crop_mask.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), tuple(int(c) for c in bg_rgb))
    canvas_mask = Image.new("L", (size, size), 0)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized_rgb, (ox, oy))
    canvas_mask.paste(resized_mask, (ox, oy))
    out_rgb = np.asarray(canvas, dtype=np.float32) / 255.0
    out_fg = clean_mask(np.asarray(canvas_mask) >= 128, min_component=12, max_hole=8)
    bg_vec = np.asarray(bg_rgb, dtype=np.float32) / 255.0
    out_rgb[~out_fg] = bg_vec
    return out_rgb, out_fg


def kmeans_lab(samples, k, seed=0, iters=30):
    samples = np.asarray(samples, dtype=np.float64)
    n = len(samples)
    rng = np.random.default_rng(seed)
    if n <= k:
        return samples.copy()
    centers = [samples[rng.integers(n)]]
    d2 = np.full(n, np.inf)
    for _ in range(1, k):
        last = centers[-1]
        d2 = np.minimum(d2, np.sum((samples - last) ** 2, axis=1))
        total = d2.sum()
        if total <= 0:
            break
        centers.append(samples[rng.choice(n, p=d2 / total)])
    centers = np.asarray(centers)
    for _ in range(iters):
        dist = ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dist.argmin(axis=1)
        new_centers = centers.copy()
        for j in range(len(centers)):
            members = samples[labels == j]
            if len(members):
                new_centers[j] = members.mean(axis=0)
        if np.allclose(new_centers, centers, atol=1e-4):
            centers = new_centers
            break
        centers = new_centers
    return centers


def _nearest_labels(lab_pixels, centers, chunk=200000):
    out = np.empty(len(lab_pixels), dtype=np.int32)
    for s in range(0, len(lab_pixels), chunk):
        block = lab_pixels[s : s + chunk]
        d = ((block[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        out[s : s + chunk] = d.argmin(axis=1)
    return out


def _merge_close_palette(palette_rgb, palette_lab, counts, delta_e):
    rgb = [np.asarray(c, dtype=np.float64) for c in palette_rgb]
    lab = [np.asarray(c, dtype=np.float64) for c in palette_lab]
    cnt = [float(c) for c in counts]
    while len(rgb) > 1:
        best = None
        for i in range(len(rgb)):
            for j in range(i + 1, len(rgb)):
                d = float(np.linalg.norm(lab[i] - lab[j]))
                if d < delta_e and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        keep, drop = (i, j) if cnt[i] >= cnt[j] else (j, i)
        total = cnt[keep] + cnt[drop]
        rgb[keep] = (rgb[keep] * cnt[keep] + rgb[drop] * cnt[drop]) / total
        lab[keep] = np.asarray(rgb2lab(rgb[keep][None, None, :] / 255.0))[0, 0]
        cnt[keep] = total
        rgb.pop(drop)
        lab.pop(drop)
        cnt.pop(drop)
    return rgb, lab, cnt


def quantize_foreground(
    rgb,
    fg,
    max_colors=6,
    min_region_pct=0.00014,
    merge_delta_e=6.0,
    seed=0,
    max_sample=24000,
):
    rgb_u8 = np.clip(np.asarray(rgb) * 255.0, 0, 255).astype(np.uint8)
    h, w = fg.shape
    ys, xs = np.nonzero(fg)
    info = {"requested_colors": int(max_colors)}
    if len(xs) == 0:
        return [], np.full((h, w), -1, dtype=np.int16), info
    pixels = rgb_u8[ys, xs].astype(np.float64)
    lab_all = rgb2lab(pixels[None, :, :] / 255.0)[0]
    rng = np.random.default_rng(seed + 17)
    if len(pixels) > max_sample:
        idx = rng.choice(len(pixels), size=max_sample, replace=False)
        fit_lab = lab_all[idx]
    else:
        fit_lab = lab_all
    k = max(1, min(int(max_colors), len(np.unique(pixels, axis=0))))
    centers = kmeans_lab(fit_lab, k, seed=seed)
    assign = _nearest_labels(lab_all, centers)
    palette_rgb, counts = [], []
    for j in range(len(centers)):
        members = pixels[assign == j]
        if len(members) == 0:
            continue
        med = np.median(members, axis=0)
        palette_rgb.append(med)
        counts.append(len(members))
    palette_lab = [np.asarray(rgb2lab((c / 255.0)[None, None, :]))[0, 0] for c in palette_rgb]
    palette_rgb, palette_lab, counts = _merge_close_palette(palette_rgb, palette_lab, counts, merge_delta_e)
    centers = np.asarray(palette_lab)
    assign = _nearest_labels(lab_all, centers)
    labels = np.full((h, w), -1, dtype=np.int16)
    labels[ys, xs] = assign
    min_area = max(4, int(round(min_region_pct * h * w)))
    for _ in range(4):
        changed = False
        for c in range(len(centers)):
            comp, n = ndimage.label(labels == c, structure=FOUR)
            if n == 0:
                continue
            sizes = ndimage.sum(labels == c, comp, index=np.arange(1, n + 1))
            small_ids = np.nonzero(sizes < min_area)[0] + 1
            if len(small_ids) == 0:
                continue
            boxes = ndimage.find_objects(comp)
            for cid in small_ids:
                sl = boxes[cid - 1]
                if sl is None:
                    continue
                y0, y1 = max(0, sl[0].start - 1), min(h, sl[0].stop + 1)
                x0, x1 = max(0, sl[1].start - 1), min(w, sl[1].stop + 1)
                region = comp[y0:y1, x0:x1] == cid
                local_labels = labels[y0:y1, x0:x1]
                dil = ndimage.binary_dilation(region, structure=EIGHT)
                edge_labels = local_labels[dil & ~region]
                edge_labels = edge_labels[edge_labels != c]
                if len(edge_labels) == 0:
                    local_labels[region] = -1
                    changed = True
                    continue
                vals, cnts = np.unique(edge_labels, return_counts=True)
                target = int(vals[np.argmax(cnts)])
                local_labels[region] = target
                changed = True
        if not changed:
            break
    used = sorted(int(v) for v in np.unique(labels[labels >= 0]))
    remap = {old: new for new, old in enumerate(used)}
    new_labels = np.full_like(labels, -1)
    for old, new in remap.items():
        new_labels[labels == old] = new
    labels = new_labels
    remaining = int(np.sum(labels >= 0))
    palette = []
    for new in range(len(used)):
        members = pixels[labels[ys, xs] == new]
        if len(members) == 0:
            continue
        med = np.median(members, axis=0)
        rgb_i = [int(round(float(v))) for v in med]
        lab = rgb2lab((np.asarray(rgb_i, dtype=np.float64) / 255.0)[None, None, :])[0, 0]
        palette.append(
            {
                "rgb": rgb_i,
                "hex": "#{:02X}{:02X}{:02X}".format(*rgb_i),
                "lab": [float(v) for v in lab],
                "area_px": int(len(members)),
                "area_share": float(len(members) / max(1, remaining)),
            }
        )
    info["actual_colors"] = len(palette)
    info["min_region_px"] = min_area
    return palette, labels, info


def assign_roles(palette, labels, fg):
    n = len(palette)
    if n == 0:
        return []
    lightness = [p["lab"][0] / 100.0 for p in palette]
    boundary = fg & ~ndimage.binary_erosion(fg, structure=EIGHT)
    total_boundary = max(1, int(boundary.sum()))
    bcount = [int(np.sum(labels[boundary] == i)) for i in range(n)]
    boundary_share = [c / total_boundary for c in bcount]
    by_light = sorted(range(n), key=lambda i: lightness[i])
    light_sorted = [lightness[i] for i in by_light]
    median_l = float(np.median(light_sorted))
    roles = {}
    remaining = set(range(n))
    dark = [i for i in remaining if lightness[i] <= median_l and boundary_share[i] >= 0.15]
    if dark:
        pick = max(dark, key=lambda i: boundary_share[i])
        roles[pick] = "outline"
        remaining.remove(pick)
    else:
        d = min(remaining, key=lambda i: lightness[i])
        if lightness[d] < 0.28 and boundary_share[d] > 0.05:
            roles[d] = "outline"
            remaining.remove(d)
    for i in sorted(remaining, key=lambda i: lightness[i], reverse=True):
        if i not in remaining:
            continue
        if (lightness[i] >= 0.84 or (lightness[i] >= 0.72 and palette[i]["area_share"] < 0.06)) and palette[i]["area_share"] <= 0.22:
            roles[i] = "highlight"
            remaining.remove(i)
    rem_light = sorted(lightness[i] for i in remaining)
    rem_median = float(np.median(rem_light)) if rem_light else 0.0
    for i in sorted(remaining, key=lambda i: lightness[i]):
        if lightness[i] < rem_median - 0.02:
            roles[i] = "shadow"
        elif palette[i]["area_share"] < 0.035:
            roles[i] = "detail"
        else:
            roles[i] = "base"
    priority = {"shadow": 0, "base": 1, "detail": 2, "highlight": 3, "outline": 4}
    order = sorted(
        range(n),
        key=lambda i: (priority[roles[i]], -palette[i]["area_share"], lightness[i]),
    )
    counters = {}
    out = []
    for i in order:
        role = roles[i]
        counters[role] = counters.get(role, 0) + 1
        layer_id = f"layer-{role}" if role == "outline" else f"layer-{role}-{counters[role]}"
        item = dict(palette[i])
        item.update(
            {
                "index": i,
                "role": role,
                "layer_id": layer_id,
                "lightness": float(lightness[i]),
                "boundary_share": float(boundary_share[i]),
            }
        )
        out.append(item)
    return out
