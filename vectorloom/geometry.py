"""Contour tracing, simplification and cubic Bezier fitting."""

import math

import numpy as np
from shapely.geometry import Polygon
from skimage import measure


def signed_area(points):
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def point_in_polygon(point, polygon):
    x, y = point[0], point[1]
    inside = False
    p = np.asarray(polygon, dtype=np.float64)
    n = len(p)
    j = n - 1
    for i in range(n):
        xi, yi = p[i]
        xj, yj = p[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def dense_contours(mask):
    padded = np.pad(mask.astype(np.float32), 1, mode="constant")
    loops = []
    for c in measure.find_contours(padded, 0.5):
        xy = np.column_stack([c[:, 1] - 1.0, c[:, 0] - 1.0]).astype(np.float64)
        if len(xy) > 1 and np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]
        if len(xy) >= 3:
            loops.append(xy)
    return loops


def simplify_ring(points, tolerance):
    if tolerance <= 0 or len(points) < 4:
        return np.asarray(points, dtype=np.float64)
    poly = Polygon(points)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return np.zeros((0, 2), dtype=np.float64)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    simple = poly.simplify(float(tolerance), preserve_topology=True)
    if simple.is_empty or simple.geom_type != "Polygon":
        return np.zeros((0, 2), dtype=np.float64)
    coords = np.asarray(simple.exterior.coords, dtype=np.float64)[:-1]
    return _dedupe(coords)


def _dedupe(points, eps=1e-4):
    if len(points) == 0:
        return points
    keep = [points[0]]
    for p in points[1:]:
        if np.linalg.norm(p - keep[-1]) > eps:
            keep.append(p)
    if len(keep) > 1 and np.linalg.norm(keep[0] - keep[-1]) <= eps:
        keep.pop()
    return np.asarray(keep, dtype=np.float64)


def _turn_angles(points):
    p = np.asarray(points, dtype=np.float64)
    prev = np.roll(p, 1, axis=0)
    nxt = np.roll(p, -1, axis=0)
    a = p - prev
    b = nxt - p
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    cosang = np.sum(a * b, axis=1) / np.maximum(na * nb, 1e-12)
    return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))


def _cr_tangent(prev, curr, nxt):
    d1 = max(float(np.linalg.norm(curr - prev)), 1e-6) ** 0.5
    d2 = max(float(np.linalg.norm(nxt - curr)), 1e-6) ** 0.5
    t0, t1, t2 = 0.0, d1, d1 + d2
    return (t2 - t1) * (
        (curr - prev) / (t1 - t0)
        - (nxt - prev) / (t2 - t0)
        + (nxt - curr) / (t2 - t1)
    )


def _line(p):
    return ("L", float(p[0]), float(p[1]))


def _curve(p0, p1, p2, p3):
    m1 = _cr_tangent(p0, p1, p2)
    m2 = _cr_tangent(p1, p2, p3)
    c1 = p1 + m1 / 3.0
    c2 = p2 - m2 / 3.0
    return ("C", float(c1[0]), float(c1[1]), float(c2[0]), float(c2[1]), float(p2[0]), float(p2[1]))


def _run_segments(run):
    m = len(run)
    if m == 2:
        return [_line(run[1])]
    segs = []
    for k in range(m - 1):
        q0, q1, q2 = run[k], run[k + 1], run[k + 2] if k + 2 < m else None
        if k == 0:
            c1 = q0 + (q1 - q0) / 3.0
        else:
            c1 = q0 + _cr_tangent(run[k - 1], q0, q1) / 3.0
        if q2 is None:
            c2 = q1 - (q1 - q0) / 3.0
        else:
            c2 = q1 - _cr_tangent(q0, q1, q2) / 3.0
        segs.append(("C", float(c1[0]), float(c1[1]), float(c2[0]), float(c2[1]), float(q1[0]), float(q1[1])))
    return segs


def fit_ring(points, corner_deg=60.0):
    pts = _dedupe(np.asarray(points, dtype=np.float64))
    n = len(pts)
    if n < 2:
        return (0.0, 0.0), []
    if n == 2:
        return (float(pts[0, 0]), float(pts[0, 1])), [_line(pts[1]), _line(pts[0])]
    angles = _turn_angles(pts)
    corners = [i for i in range(n) if angles[i] >= corner_deg]
    if not corners:
        segs = []
        for i in range(n):
            segs.append(_curve(pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]))
        return (float(pts[0, 0]), float(pts[0, 1])), segs
    start_idx = corners[0]
    ordered = np.roll(pts, -start_idx, axis=0)
    corner_set = sorted(((c - start_idx) % n) for c in corners)
    segs = []
    for a, b in zip(corner_set, corner_set[1:] + [n]):
        run = ordered[a : b + 1] if b < n else np.vstack([ordered[a:], ordered[:1]])
        segs.extend(_run_segments(run))
    return (float(ordered[0, 0]), float(ordered[0, 1])), segs


def _fmt(v):
    s = f"{float(v):.1f}"
    if s.endswith(".0"):
        s = s[:-2]
    if s == "-0":
        s = "0"
    return s


def ring_to_d(start, segs):
    if not segs:
        return ""
    parts = [f"M {_fmt(start[0])} {_fmt(start[1])}"]
    for s in segs:
        if s[0] == "L":
            parts.append(f"L {_fmt(s[1])} {_fmt(s[2])}")
        else:
            parts.append(
                "C " + " ".join(_fmt(v) for v in s[1:])
            )
    parts.append("Z")
    return " ".join(parts)


def sample_ring(start, segs, steps=10):
    pts = [(float(start[0]), float(start[1]))]
    cur = np.array(start, dtype=np.float64)
    for s in segs:
        if s[0] == "L":
            cur = np.array([s[1], s[2]], dtype=np.float64)
            pts.append((float(cur[0]), float(cur[1])))
        else:
            c1 = np.array([s[1], s[2]], dtype=np.float64)
            c2 = np.array([s[3], s[4]], dtype=np.float64)
            end = np.array([s[5], s[6]], dtype=np.float64)
            for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
                mt = 1.0 - t
                p = mt**3 * cur + 3 * mt**2 * t * c1 + 3 * mt * t**2 * c2 + t**3 * end
                pts.append((float(p[0]), float(p[1])))
            cur = end
    return pts


def _bbox(points):
    p = np.asarray(points, dtype=np.float64)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def trace_mask(mask, tolerance=1.5, corner_deg=60.0, min_component_area=4.0, min_hole_area=3.0):
    loops = dense_contours(mask)
    raw_nodes = int(sum(len(l) for l in loops))
    result = {
        "components": [],
        "nodes": 0,
        "raw_nodes": raw_nodes,
        "control_points": 0,
        "raw_contours": loops,
    }
    if not loops:
        return result
    areas = [signed_area(l) for l in loops]
    outer_sign = 1.0 if signed_area(loops[int(np.argmax(np.abs(areas)))]) >= 0 else -1.0
    outers, holes = [], []
    for loop, area in zip(loops, areas):
        if abs(area) < 1e-6:
            continue
        (outers if area * outer_sign > 0 else holes).append((loop, abs(area)))
    outer_items = []
    for loop, area in outers:
        simple = simplify_ring(loop, tolerance)
        if len(simple) < 3:
            continue
        s_area = abs(signed_area(simple))
        if s_area < min_component_area:
            continue
        outer_items.append({"raw": loop, "ring": simple, "area": s_area, "holes": []})
    outer_items.sort(key=lambda d: d["area"])
    for loop, area in holes:
        if area < min_hole_area:
            continue
        centroid = loop.mean(axis=0)
        parent = None
        for item in outer_items:
            if item["area"] > area and point_in_polygon(centroid, item["raw"]):
                parent = item
                break
        if parent is None:
            continue
        simple = simplify_ring(loop, tolerance)
        if len(simple) >= 3 and abs(signed_area(simple)) >= 1e-3:
            parent["holes"].append(simple)
    for item in outer_items:
        start, segs = fit_ring(item["ring"], corner_deg)
        d = ring_to_d(start, segs)
        hole_data = []
        for hole in item["holes"]:
            hs, hsegs = fit_ring(hole, corner_deg)
            hd = ring_to_d(hs, hsegs)
            if hd:
                d = d + " " + hd
                hole_data.append({"start": hs, "segs": hsegs, "d": hd})
        comp_nodes = len(item["ring"]) + sum(len(h) for h in item["holes"])
        comp_ctrl = sum(1 for s in segs if s[0] == "C") * 2 + sum(
            1 for hd in hole_data for s in hd["segs"] if s[0] == "C"
        ) * 2
        result["components"].append(
            {
                "d": d,
                "start": start,
                "segs": segs,
                "holes": hole_data,
                "area": float(item["area"]),
                "bbox": _bbox(item["ring"]),
                "nodes": comp_nodes,
                "control_points": comp_ctrl,
            }
        )
        result["nodes"] += comp_nodes
        result["control_points"] += comp_ctrl
    result["components"].sort(key=lambda c: c["area"], reverse=True)
    return result


def raw_path_from_loops(loops):
    parts = []
    for loop in loops:
        if len(loop) < 3:
            continue
        coords = " L ".join(f"{_fmt(x)} {_fmt(y)}" for x, y in loop)
        parts.append(f"M {coords} Z")
    return " ".join(parts)


def contour_polygon(mask, tolerance=2.5, max_points=16):
    loops = dense_contours(mask)
    if not loops:
        return {"polygon": [], "convex_hull": []}
    outer = max(loops, key=lambda l: abs(signed_area(l)))
    poly = Polygon(outer)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return {"polygon": [], "convex_hull": []}
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    tol = float(tolerance)
    simple = poly.simplify(tol, preserve_topology=True)
    guard = 0
    while len(simple.exterior.coords) - 1 > max_points and guard < 12:
        tol *= 1.35
        simple = poly.simplify(tol, preserve_topology=True)
        guard += 1
    hull = poly.convex_hull
    htol = tol
    guard = 0
    while len(hull.exterior.coords) - 1 > max(4, max_points // 2) and guard < 12:
        htol *= 1.4
        hull = hull.simplify(htol, preserve_topology=True)
        guard += 1
    if hull.geom_type != "Polygon" or hull.is_empty:
        hull = poly.convex_hull
    poly_pts = [[round(float(x), 1), round(float(y), 1)] for x, y in simple.exterior.coords[:-1]]
    hull_pts = [[round(float(x), 1), round(float(y), 1)] for x, y in hull.exterior.coords[:-1]]
    return {"polygon": poly_pts, "convex_hull": hull_pts}
