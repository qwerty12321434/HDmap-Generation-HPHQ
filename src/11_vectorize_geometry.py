"""Phase 2 (Step 1) — Geometry Vectorization for KITTI-360 2013_05_28_drive_0003_sync.

Extracts structured 3D vector map geometry from:
  - Official data_3d_semantics/train/<seq>/static/*.ply (dense fused 3D RGB + semantic + instance IDs)
  - data_poses/<seq>/poses.txt (ego reference trajectory)
  - data_poses/<seq>/oxts/data/*.txt (WGS84 Mercator rigid fit for GeoJSON/Lanelet2 lat/lon export)

Extracted geometric layers (purely geometric; full semantics & topology belong to subsequent stages):
  1. road_boundary       : outer road edges + inner traffic-island holes (3D polylines & polygons)
  2. parking_area        : parking region polygons (semantic id=9)
  3. lane_marking_line   : elongated white road markings (dashes, solid lines, stop-line bars)
  4. lane_divider_chain  : collinearly chained lane_marking_line candidates (geometric heuristic)
  5. lane_marking_poly   : compact painted markings (arrows, crosswalk bars, short dashes)
  6. ego_trajectory_ref  : resampled ego vehicle pose path (drives only ego-traversed lane)
  7. landmarks_3d        : deduplicated 3D static instances (pole, smallpole, lamp, traffic_sign,
                           traffic_light, guard_rail)

Outputs saved to evidence/vector_map_0003/ and verification figures to evidence/.
Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/11_vectorize_geometry.py
"""
from collections import defaultdict
import gc
import json
from pathlib import Path
import resource
import time
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
VEC_DIR = OUT_DIR / "vector_map_0003"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VEC_DIR.mkdir(parents=True, exist_ok=True)

SEM_VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])

LANDMARK_NAMES = {
    14: "guard_rail",
    17: "pole",
    19: "traffic_light",
    20: "traffic_sign",
    37: "smallpole",
    38: "lamp",
}
POINT_LANDMARK_IDS = {17, 19, 20, 37, 38}
LINEAR_LANDMARK_IDS = {14}


def read_ply_vertices(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n_verts = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
            elif line == "end_header":
                break
        return np.fromfile(f, dtype=SEM_VERTEX_DTYPE, count=n_verts)


def load_poses(path: Path) -> dict[int, np.ndarray]:
    poses = {}
    for line in path.read_text().splitlines():
        vals = line.split()
        if len(vals) < 13:
            continue
        M = np.eye(4, dtype=np.float64)
        M[:3, :] = np.array([float(x) for x in vals[1:13]], dtype=np.float64).reshape(3, 4)
        poses[int(vals[0])] = M
    return poses


class WorldToWGS84:
    """Rigid 2D fit between KITTI-360 world XY (poses.txt) and OXTS Mercator XY."""
    def __init__(self, poses: dict[int, np.ndarray], oxts_dir: Path):
        self.er = 6378137.0
        ox_files = sorted(oxts_dir.glob("*.txt"))
        ox = np.array([np.loadtxt(p) for p in ox_files], dtype=np.float64)
        self.lat0 = float(ox[0, 0])
        self.scale = float(np.cos(np.deg2rad(self.lat0)))
        mx = self.scale * self.er * np.deg2rad(ox[:, 1])
        my = self.scale * self.er * np.log(np.tan(np.deg2rad(90.0 + ox[:, 0]) / 2.0))
        mz = ox[:, 2]

        fids = sorted(poses.keys())
        P = np.array([poses[f][:2, 3] for f in fids], dtype=np.float64)
        Q = np.column_stack([mx[fids], my[fids]])
        pc = P.mean(axis=0)
        qc = Q.mean(axis=0)
        U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = qc - R @ pc
        self.R = R
        self.t = t
        Q_hat = (R @ P.T).T + t
        err = np.linalg.norm(Q_hat - Q, axis=1)
        self.rmse_xy = float(np.sqrt((err ** 2).mean()))
        self.max_err_xy = float(err.max())
        self.angle_deg = float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))
        dz = np.array([poses[f][2, 3] for f in fids]) - mz[fids]
        self.z_offset = float(dz.mean())
        self.z_std = float(dz.std())

    def to_latlon(self, world_xy: np.ndarray) -> np.ndarray:
        """Convert (..., 2) KITTI-360 world XY -> (..., 2) [lat, lon] degrees."""
        arr = np.asarray(world_xy, dtype=np.float64)
        orig_shape = arr.shape
        pts = arr.reshape(-1, 2)
        mxy = (self.R @ pts.T).T + self.t
        lon = np.rad2deg(mxy[:, 0] / (self.scale * self.er))
        lat = np.rad2deg(2.0 * np.arctan(np.exp(mxy[:, 1] / (self.scale * self.er))) - np.pi / 2.0)
        return np.column_stack([lat, lon]).reshape(orig_shape)


def polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())


def sample_elevation(xy_local: np.ndarray, z_grid: np.ndarray, x0: float, y0: float, z_res: float, default_z: float) -> np.ndarray:
    H, W = z_grid.shape
    gx = np.clip(np.floor((xy_local[:, 0] - x0) / z_res).astype(np.int32), 0, W - 1)
    gy = np.clip(np.floor((xy_local[:, 1] - y0) / z_res).astype(np.int32), 0, H - 1)
    zs = z_grid[gy, gx].copy()
    bad = ~np.isfinite(zs)
    if bad.any():
        # Search small 5x5 neighborhood fallback for boundary vertices just outside filled cell
        for idx in np.flatnonzero(bad):
            cx, cy = int(gx[idx]), int(gy[idx])
            patch = z_grid[max(0, cy - 3):min(H, cy + 4), max(0, cx - 3):min(W, cx + 4)]
            vals = patch[np.isfinite(patch)]
            zs[idx] = float(np.median(vals)) if len(vals) else default_z
    return zs


def extract_mask_polygons(
    mask: np.ndarray,
    x0: float,
    y0: float,
    res: float,
    min_area_m2: float,
    eps_m: float,
    z_grid: np.ndarray,
    z_x0: float,
    z_y0: float,
    z_res: float,
    default_z: float,
    extract_holes: bool = True,
):
    """Extract outer rings and optional inner hole rings (traffic islands) as 3D polylines."""
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None or len(contours) == 0:
        return [], []
    hier = hier[0]
    outer_polys = []
    hole_rings = []
    min_area_px = min_area_m2 / (res * res)
    eps_px = eps_m / res

    for i, cnt in enumerate(contours):
        parent = int(hier[i][3])
        area_px = cv2.contourArea(cnt)
        if parent == -1:
            if area_px < min_area_px:
                continue
            approx = cv2.approxPolyDP(cnt, eps_px, True).reshape(-1, 2).astype(np.float64)
            if len(approx) < 3:
                continue
            xy = np.column_stack([x0 + (approx[:, 0] + 0.5) * res, y0 + (approx[:, 1] + 0.5) * res])
            zs = sample_elevation(xy, z_grid, z_x0, z_y0, z_res, default_z)
            outer_polys.append({
                "pts": np.column_stack([xy, zs]),
                "area_m2": float(area_px * res * res),
                "is_hole": False,
            })
        elif extract_holes:
            # Skip tiny LiDAR dropout pinholes; keep genuine traffic islands / medians (>= 4 m^2)
            if area_px < max(4.0 / (res * res), 16.0):
                continue
            approx = cv2.approxPolyDP(cnt, eps_px, True).reshape(-1, 2).astype(np.float64)
            if len(approx) < 3:
                continue
            xy = np.column_stack([x0 + (approx[:, 0] + 0.5) * res, y0 + (approx[:, 1] + 0.5) * res])
            zs = sample_elevation(xy, z_grid, z_x0, z_y0, z_res, default_z)
            hole_rings.append({
                "pts": np.column_stack([xy, zs]),
                "area_m2": float(area_px * res * res),
                "is_hole": True,
            })
    return outer_polys, hole_rings


def fit_component_polyline(pts_xy: np.ndarray, bin_len: float = 0.65) -> tuple[np.ndarray, float, float]:
    """Trace an elongated pixel cloud along its PCA major axis into an ordered polyline."""
    center = pts_xy.mean(axis=0)
    centered = pts_xy - center
    cov = np.cov(centered.T)
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, 1]
    minor = evecs[:, 0]
    proj_u = centered @ major
    proj_v = centered @ minor
    u_min, u_max = float(proj_u.min()), float(proj_u.max())
    length = u_max - u_min
    width = float(np.percentile(proj_v, 97) - np.percentile(proj_v, 3))
    if length < 1e-3:
        return np.vstack([center, center]), 0.0, 0.0

    n_bins = max(2, min(40, int(np.ceil(length / bin_len))))
    edges = np.linspace(u_min, u_max, n_bins + 1)
    poly = []
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (proj_u >= edges[b]) & (proj_u <= edges[b + 1])
        else:
            m = (proj_u >= edges[b]) & (proj_u < edges[b + 1])
        if np.any(m):
            poly.append(pts_xy[m].mean(axis=0))
    if len(poly) < 2:
        p0 = center + major * u_min
        p1 = center + major * u_max
        poly = [p0, p1]
    else:
        # Extend first and last point to exact projected endpoints so dashed segments keep true length
        p_start = center + major * u_min + minor * float(np.median(proj_v[proj_u <= u_min + 0.35]))
        p_end = center + major * u_max + minor * float(np.median(proj_v[proj_u >= u_max - 0.35]))
        poly[0] = p_start
        poly[-1] = p_end
    return np.array(poly, dtype=np.float64), length, width


def detect_markings_in_tile(
    road_xyz: np.ndarray,
    road_rgb: np.ndarray,
    core_x0: float,
    core_y0: float,
    core_x1: float,
    core_y1: float,
    z_grid: np.ndarray,
    z_x0: float,
    z_y0: float,
    z_res: float,
    default_z: float,
    res: float = 0.10,
    pad: float = 10.0,
    save_debug: bool = False,
):
    """Detect bright painted road markings in a padded 2D BEV tile using shadow-invariant local contrast."""
    tx0, ty0 = core_x0 - pad, core_y0 - pad
    tx1, ty1 = core_x1 + pad, core_y1 + pad
    W = int(np.ceil((tx1 - tx0) / res))
    H = int(np.ceil((ty1 - ty0) / res))

    m_in = (road_xyz[:, 0] >= tx0) & (road_xyz[:, 0] < tx1) & (road_xyz[:, 1] >= ty0) & (road_xyz[:, 1] < ty1)
    if not np.any(m_in):
        return [], [], None

    xyz = road_xyz[m_in]
    rgb = road_rgb[m_in].astype(np.float32)
    gx = np.clip(((xyz[:, 0] - tx0) / res).astype(np.int32), 0, W - 1)
    gy = np.clip(((xyz[:, 1] - ty0) / res).astype(np.int32), 0, H - 1)

    rgb_sum = np.zeros((H, W, 3), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    np.add.at(rgb_sum, (gy, gx), rgb)
    np.add.at(cnt, (gy, gx), 1.0)

    valid = (cnt > 0).astype(np.float32)
    rgb_mean = np.where(cnt[..., None] > 0, rgb_sum / np.maximum(cnt[..., None], 1.0), 0.0)
    luma = 0.299 * rgb_mean[..., 0] + 0.587 * rgb_mean[..., 1] + 0.114 * rgb_mean[..., 2]
    cmax = rgb_mean.max(axis=2)
    cmin = rgb_mean.min(axis=2)
    sat = (cmax - cmin) / (cmax + 1.0)

    # Close tiny 1-2 px gaps only to define an eroded interior road mask (excludes bright curbs/borders)
    valid_u8 = (valid > 0).astype(np.uint8)
    k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    valid_closed = cv2.morphologyEx(valid_u8, cv2.MORPH_CLOSE, k_fill)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # ~0.45 m inward margin
    core_road = cv2.erode(valid_closed, k_erode) > 0

    # Masked Gaussian local background (~0.7 m sigma) -> invariant to tree shadows & sunlight changes
    sigma_px = 7.0
    bg_num = gaussian_filter(luma * valid, sigma=sigma_px)
    bg_den = gaussian_filter(valid, sigma=sigma_px)
    local_bg = np.where(bg_den > 0.05, bg_num / np.maximum(bg_den, 1e-4), 0.0)
    diff = luma - local_bg
    ratio = luma / (local_bg + 12.0)

    # Bright, low-chroma markings relative to surrounding asphalt (recovers dashes inside tree shadows)
    raw_mask = (
        (valid > 0)
        & core_road
        & (luma > 28.0)
        & (diff > 26.0)
        & (ratio > 1.32)
        & (sat < 0.34)
    ).astype(np.uint8)

    # Lightly connect 1-px LiDAR stripe breaks inside a dash and drop tiny speckles
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)

    lines = []
    polys = []
    for cid in range(1, n_cc):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        area_m2 = area_px * res * res
        if area_m2 < 0.09 or area_m2 > 22.0:
            continue

        # Only emit component whose centroid falls in this tile's non-overlapping core region
        cx_w = tx0 + (centroids[cid, 0] + 0.5) * res
        cy_w = ty0 + (centroids[cid, 1] + 0.5) * res
        if not (core_x0 <= cx_w < core_x1 and core_y0 <= cy_w < core_y1):
            continue

        x_b = int(stats[cid, cv2.CC_STAT_LEFT])
        y_b = int(stats[cid, cv2.CC_STAT_TOP])
        w_b = int(stats[cid, cv2.CC_STAT_WIDTH])
        h_b = int(stats[cid, cv2.CC_STAT_HEIGHT])
        sub = (labels[y_b:y_b + h_b, x_b:x_b + w_b] == cid).astype(np.uint8)
        pys, pxs = np.nonzero(sub)
        pts_xy = np.column_stack([
            tx0 + (x_b + pxs + 0.5) * res,
            ty0 + (y_b + pys + 0.5) * res,
        ])

        rect = cv2.minAreaRect(np.column_stack([pxs, pys]).astype(np.float32))
        dim1, dim2 = rect[1]
        length_m = max(dim1, dim2) * res
        width_m = min(dim1, dim2) * res
        aspect = length_m / max(width_m, 0.05)

        if length_m >= 0.85 and width_m <= 0.72 and aspect >= 2.5:
            poly_xy, true_len, true_w = fit_component_polyline(pts_xy, bin_len=0.75)
            # Simplify slightly if long
            if len(poly_xy) > 2:
                arr_c = poly_xy.astype(np.float32).reshape(-1, 1, 2)
                poly_xy = cv2.approxPolyDP(arr_c, 0.06, False).reshape(-1, 2).astype(np.float64)
            zs = sample_elevation(poly_xy, z_grid, z_x0, z_y0, z_res, default_z)
            # Mean contrast confidence proxy normalized to [0, 1]
            mean_diff = float(diff[y_b:y_b + h_b, x_b:x_b + w_b][sub > 0].mean())
            conf = float(np.clip(mean_diff / 80.0, 0.0, 1.0))
            dvec = poly_xy[-1] - poly_xy[0]
            angle = float(np.arctan2(dvec[1], dvec[0]))
            lines.append({
                "pts": np.column_stack([poly_xy, zs]),
                "length_m": float(polyline_length(poly_xy)),
                "width_m": float(max(width_m, true_w)),
                "area_m2": float(area_m2),
                "angle": angle,
                "contrast": round(mean_diff, 1),
                "confidence": round(conf, 3),
            })
        elif area_m2 >= 0.25 and float(diff[y_b:y_b + h_b, x_b:x_b + w_b][sub > 0].mean()) >= 34.0:
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            approx = cv2.approxPolyDP(c, 0.08 / res, True).reshape(-1, 2).astype(np.float64)
            if len(approx) < 3:
                continue
            poly_xy = np.column_stack([
                tx0 + (x_b + approx[:, 0] + 0.5) * res,
                ty0 + (y_b + approx[:, 1] + 0.5) * res,
            ])
            zs = sample_elevation(poly_xy, z_grid, z_x0, z_y0, z_res, default_z)
            mean_diff = float(diff[y_b:y_b + h_b, x_b:x_b + w_b][sub > 0].mean())
            polys.append({
                "pts": np.column_stack([poly_xy, zs]),
                "area_m2": float(area_m2),
                "length_m": float(length_m),
                "width_m": float(width_m),
                "aspect": float(round(aspect, 2)),
                "contrast": round(mean_diff, 1),
            })

    debug = None
    if save_debug:
        debug = {
            "tx0": tx0, "ty0": ty0, "res": res,
            "rgb": np.clip(rgb_mean, 0, 255).astype(np.uint8),
            "diff": diff,
            "mask": clean,
        }
    return lines, polys, debug


def chain_collinear_lines(lines: list[dict], max_gap: float = 9.0, max_angle_deg: float = 14.0, max_lat_m: float = 0.40):
    """Chain collinear dashed/solid lane marking segments into longer candidate divider polylines."""
    n = len(lines)
    if n == 0:
        return []

    def unit_vec(p0, p1):
        d = p1[:2] - p0[:2]
        ln = np.linalg.norm(d)
        return d / ln if ln > 1e-6 else np.array([1.0, 0.0]), ln

    # Normalize each segment endpoints + direction
    segs = []
    for idx, ln in enumerate(lines):
        pts = ln["pts"]
        u, _ = unit_vec(pts[0], pts[-1])
        segs.append((pts[0, :2], pts[-1, :2], u, idx))

    cos_thr = np.cos(np.deg2rad(max_angle_deg))
    adj = defaultdict(list)  # directed links: (i, end_i) -> (j, start_j, gap, score)
    best_next = {}
    best_prev = {}

    # Build candidate directional successors for each segment
    candidates = []
    for i in range(n):
        p0_i, p1_i, u_i, _ = segs[i]
        # Consider both forward (+u_i) from p1_i and backward (-u_i) from p0_i symmetrically via oriented checks
        for j in range(i + 1, n):
            p0_j, p1_j, u_j, _ = segs[j]
            dot = float(np.dot(u_i, u_j))
            if abs(dot) < cos_thr:
                continue
            # Align j direction with i
            if dot < 0:
                sj, ej, uj = p1_j, p0_j, -u_j
                rev_j = True
            else:
                sj, ej, uj = p0_j, p1_j, u_j
                rev_j = False

            # Check two orders: i -> j and j -> i
            for (src_i, src_end, src_u, dst_j, dst_start, dst_rev) in [
                (i, p1_i, u_i, j, sj, rev_j),
                (j, ej, uj, i, p0_i, False),
            ]:
                delta = dst_start - src_end
                along = float(np.dot(delta, src_u))
                if along < -0.5 or along > max_gap:
                    continue
                lat = abs(float(delta[0] * (-src_u[1]) + delta[1] * src_u[0]))
                if lat > max_lat_m:
                    continue
                # Also check lateral offset of destination endpoint along source line
                score = abs(along) + 6.0 * lat + 4.0 * (1.0 - abs(dot))
                candidates.append((score, src_i, dst_j, src_u, abs(along), lat))

    candidates.sort(key=lambda t: t[0])
    # Greedy 1-to-1 chaining without cycles using Union-Find + degree<=1
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    succ = {}
    pred = {}
    for score, a, b, _, gap, lat in candidates:
        if a in succ or b in pred:
            continue
        if find(a) == find(b):
            continue
        # Ensure we don't join two long perpendicular-shifted segments
        succ[a] = b
        pred[b] = a
        parent[find(a)] = find(b)

    chains = []
    visited = set()
    for i in range(n):
        if i in pred:
            continue
        # Walk forward from chain head
        cur = i
        chain_ids = []
        while cur is not None and cur not in visited:
            visited.add(cur)
            chain_ids.append(cur)
            cur = succ.get(cur)
        if len(chain_ids) < 2:
            continue
        # Assemble ordered 3D polyline
        pts_list = []
        total_mark_len = 0.0
        for idx_pos, sid in enumerate(chain_ids):
            pts = lines[sid]["pts"]
            total_mark_len += lines[sid]["length_m"]
            if idx_pos == 0:
                # Orient first segment toward second segment
                nxt = lines[chain_ids[1]]["pts"].mean(axis=0)[:2]
                if np.linalg.norm(pts[0, :2] - nxt) < np.linalg.norm(pts[-1, :2] - nxt):
                    pts = pts[::-1]
            else:
                prev_end = pts_list[-1][-1, :2]
                if np.linalg.norm(pts[-1, :2] - prev_end) < np.linalg.norm(pts[0, :2] - prev_end):
                    pts = pts[::-1]
            pts_list.append(pts)
        merged = np.vstack(pts_list)
        total_len = polyline_length(merged)
        if total_len < 4.0:
            continue
        fill_ratio = float(np.clip(total_mark_len / max(total_len, 1e-6), 0.0, 1.0))
        chains.append({
            "pts": merged,
            "n_segments": len(chain_ids),
            "segment_ids": chain_ids,
            "length_m": round(total_len, 2),
            "marked_length_m": round(total_mark_len, 2),
            "fill_ratio": round(fill_ratio, 3),
            "line_style_hint": "solid" if fill_ratio >= 0.72 else "dashed",
        })
    return chains


def resample_polyline_3d(pts: np.ndarray, spacing: float = 2.0) -> np.ndarray:
    d = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total < spacing:
        return pts
    s_new = np.arange(0.0, total, spacing)
    if s_new[-1] < total - 0.1:
        s_new = np.append(s_new, total)
    out = np.column_stack([np.interp(s_new, s, pts[:, k]) for k in range(3)])
    return out


def export_geojson(path: Path, features: list[dict], crs_note: str) -> None:
    obj = {
        "type": "FeatureCollection",
        "name": f"kitti360_{SEQ}_vector_map",
        "metadata": {
            "sequence": SEQ,
            "stage": "Phase 2 - Step 1: Geometry Vectorization",
            "crs_note": crs_note,
        },
        "features": features,
    }
    path.write_text(json.dumps(obj, separators=(",", ":")))


def build_lanelet2_osm(
    path: Path,
    origin_world: np.ndarray,
    converter: WorldToWGS84,
    road_outer: list[dict],
    road_holes: list[dict],
    divider_chains: list[dict],
    raw_lines_unchained: list[dict],
    guard_rails: list[dict],
    point_landmarks: list[dict],
    ego_ref: np.ndarray,
) -> dict[str, int]:
    """Write a Lanelet2-compatible .osm XML file (geometry + basic tags; topology is a later stage)."""
    osm = ET.Element("osm", version="0.6", generator="kitti360_vectorize_geometry.py")
    node_id = 1
    way_id = 1

    def add_node(pt_local: np.ndarray, extra_tags: dict | None = None) -> str:
        nonlocal node_id
        w_xy = pt_local[:2] + origin_world[:2]
        ll = converter.to_latlon(w_xy)
        nid = str(node_id)
        node_id += 1
        nd = ET.SubElement(
            osm, "node", id=nid,
            lat=f"{ll[0]:.8f}", lon=f"{ll[1]:.8f}",
            visible="true", version="1",
        )
        ET.SubElement(nd, "tag", k="local_x", v=f"{pt_local[0]:.3f}")
        ET.SubElement(nd, "tag", k="local_y", v=f"{pt_local[1]:.3f}")
        ET.SubElement(nd, "tag", k="ele", v=f"{pt_local[2]:.3f}")
        if extra_tags:
            for k, v in extra_tags.items():
                ET.SubElement(nd, "tag", k=str(k), v=str(v))
        return nid

    def add_way(pts_local: np.ndarray, tags: dict, closed: bool = False) -> str:
        nonlocal way_id
        nids = [add_node(p) for p in pts_local]
        if closed and len(nids) >= 3:
            nids.append(nids[0])
        wid = str(way_id)
        way_id += 1
        w = ET.SubElement(osm, "way", id=wid, visible="true", version="1")
        for nid in nids:
            ET.SubElement(w, "nd", ref=nid)
        for k, v in tags.items():
            ET.SubElement(w, "tag", k=str(k), v=str(v))
        return wid

    for b in road_outer:
        add_way(b["pts"], {"type": "curbstone", "subtype": "road_border", "layer": "road_boundary"}, closed=True)
    for b in road_holes:
        add_way(b["pts"], {"type": "curbstone", "subtype": "traffic_island", "layer": "road_boundary"}, closed=True)
    for ch in divider_chains:
        sub = "solid" if ch["line_style_hint"] == "solid" else "dashed"
        add_way(ch["pts"], {
            "type": "line_thin",
            "subtype": sub,
            "layer": "lane_divider_chain",
            "fill_ratio": f"{ch['fill_ratio']:.3f}",
            "n_segments": str(ch["n_segments"]),
        })
    for ln in raw_lines_unchained:
        add_way(ln["pts"], {
            "type": "line_thin",
            "subtype": "dashed_or_marking",
            "layer": "lane_marking_line",
            "width_m": f"{ln['width_m']:.2f}",
        })
    for gr in guard_rails:
        add_way(gr["pts"], {"type": "guard_rail", "layer": "landmarks_3d"})
    for lm in point_landmarks:
        add_node(
            np.array(lm["center_local"], dtype=np.float64),
            {
                "type": lm["category"],
                "height_m": f"{lm['height_m']:.2f}",
                "mean_conf": f"{lm['mean_conf']:.3f}",
                "instance_id": str(lm["instance_id"]),
            },
        )
    add_way(ego_ref, {"type": "virtual", "subtype": "ego_trajectory_ref", "layer": "ego_trajectory_ref"})

    ET.indent(osm, space="  ")
    ET.ElementTree(osm).write(path, encoding="utf-8", xml_declaration=True)
    return {"nodes": node_id - 1, "ways": way_id - 1}


def render_zoom_figure(debug: dict, origin_x: float, origin_y: float, road_polys: list[dict],
                       lines: list[dict], chains: list[dict], polys: list[dict], landmarks: list[dict],
                       ego_ref: np.ndarray, title: str, out_path: Path) -> None:
    tx0, ty0, res = debug["tx0"], debug["ty0"], debug["res"]
    H, W = debug["rgb"].shape[:2]
    extent = [tx0, tx0 + W * res, ty0, ty0 + H * res]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), dpi=130)
    axes[0].imshow(np.flipud(debug["rgb"]), extent=extent)
    axes[0].set_title(f"{title}\n(1) Official 3D Road RGB ({res:.2f} m/px)")

    axes[1].imshow(np.flipud(debug["mask"]), extent=extent, cmap="gray")
    axes[1].set_title("(2) Shadow-Invariant Marking Mask")

    axes[2].imshow(np.flipud(debug["rgb"]), extent=extent, alpha=0.72)
    # Road boundaries
    for rb in road_polys:
        p = rb["pts"]
        m = (p[:, 0] >= extent[0] - 5) & (p[:, 0] <= extent[1] + 5) & (p[:, 1] >= extent[2] - 5) & (p[:, 1] <= extent[3] + 5)
        if np.any(m):
            pc = np.vstack([p, p[0]])
            axes[2].plot(pc[:, 0], pc[:, 1], color="#00e5ff", lw=1.6, alpha=0.95)
    # Raw line markings
    segs = [ln["pts"][:, :2] for ln in lines]
    if segs:
        axes[2].add_collection(LineCollection(segs, colors="#ffe600", linewidths=1.3, alpha=0.9))
    # Chained dividers
    c_segs = [ch["pts"][:, :2] for ch in chains]
    if c_segs:
        axes[2].add_collection(LineCollection(c_segs, colors="#ff5252", linewidths=1.6, linestyles="--", alpha=0.85))
    # Compact marking polygons (arrows/bars)
    for mp in polys:
        p = mp["pts"]
        if extent[0] <= p[:, 0].mean() <= extent[1] and extent[2] <= p[:, 1].mean() <= extent[3]:
            pc = np.vstack([p, p[0]])
            axes[2].plot(pc[:, 0], pc[:, 1], color="#f472b6", lw=1.0, alpha=0.9)
    # Ego reference path
    axes[2].plot(ego_ref[:, 0], ego_ref[:, 1], color="#34d399", lw=1.5, ls=":", label="ego_ref")
    # Static landmarks
    lm_colors = {"traffic_sign": "#ef4444", "traffic_light": "#22c55e", "pole": "#fb923c", "smallpole": "#fcd34d", "lamp": "#eab308"}
    for lm in landmarks:
        cx, cy = lm["center_local"][:2]
        if extent[0] <= cx <= extent[1] and extent[2] <= cy <= extent[3]:
            axes[2].scatter([cx], [cy], s=28, c=lm_colors.get(lm["category"], "#ffffff"), edgecolors="black", linewidths=0.4, zorder=6)

    axes[2].set_xlim(extent[0], extent[1])
    axes[2].set_ylim(extent[2], extent[3])
    axes[2].set_title("(3) Overlay: cyan=border | yellow=line | red=chain | green=ego", fontsize=10.5)
    for ax in axes:
        ax.set_xlabel("local X (m)")
        ax.set_ylabel("local Y (m)")
        ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    fids = sorted(poses.keys())
    origin = poses[fids[0]][:3, 3].copy()
    wgs = WorldToWGS84(poses, ROOT / "data_poses" / SEQ / "oxts" / "data")
    print(f"Loaded {len(poses)} poses | OXTS↔pose RMSE={wgs.rmse_xy:.3f} m (angle={wgs.angle_deg:.4f}°)", flush=True)

    st_dir = ROOT / "data_3d_semantics" / "train" / SEQ / "static"
    ply_files = sorted(st_dir.glob("*.ply"))

    # Pass 1: compute global XY bounds and collect compact road RGB + static landmarks
    print(f"Pass 1: scanning {len(ply_files)} static semantic PLYs...", flush=True)
    xmin, ymin = 1e18, 1e18
    xmax, ymax = -1e18, -1e18
    road_xyz_chunks, road_rgb_chunks = [], []
    lm_buckets: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)

    for pf in ply_files:
        d = read_ply_vertices(pf)
        m_road = d["semantic"] == 7
        if np.any(m_road):
            rx = d["x"][m_road] - origin[0]
            ry = d["y"][m_road] - origin[1]
            rz = d["z"][m_road] - origin[2]
            xmin = min(xmin, float(rx.min()))
            xmax = max(xmax, float(rx.max()))
            ymin = min(ymin, float(ry.min()))
            ymax = max(ymax, float(ry.max()))
            # Keep visible road points for RGB lane-marking extraction (~48 MB total)
            vis = d["visible"][m_road] > 0
            if np.any(vis):
                road_xyz_chunks.append(np.column_stack([rx[vis], ry[vis], rz[vis]]).astype(np.float32))
                road_rgb_chunks.append(np.column_stack([d["r"][m_road][vis], d["g"][m_road][vis], d["b"][m_road][vis]]).astype(np.uint8))

        # Collect static landmark instances
        m_lm = np.isin(d["semantic"], list(LANDMARK_NAMES.keys()))
        if np.any(m_lm):
            sids = d["semantic"][m_lm]
            iids = d["instance"][m_lm]
            xs = d["x"][m_lm] - origin[0]
            ys = d["y"][m_lm] - origin[1]
            zs = d["z"][m_lm] - origin[2]
            cf = d["confidence"][m_lm]
            for sid in np.unique(sids):
                ms = sids == sid
                for iid in np.unique(iids[ms]):
                    if iid < 0:
                        continue
                    mi = ms & (iids == iid)
                    lm_buckets[(int(sid), int(iid))].append(
                        np.column_stack([xs[mi], ys[mi], zs[mi], cf[mi]]).astype(np.float32)
                    )
        del d
        gc.collect()

    pad_g = 4.0
    gx0, gy0 = np.floor(xmin - pad_g), np.floor(ymin - pad_g)
    gx1, gy1 = np.ceil(xmax + pad_g), np.ceil(ymax + pad_g)

    # Raster grids for road boundary (0.20 m), parking (0.25 m), and elevation (0.50 m)
    b_res, p_res, z_res = 0.20, 0.25, 0.50
    bW, bH = int(np.ceil((gx1 - gx0) / b_res)), int(np.ceil((gy1 - gy0) / b_res))
    pW, pH = int(np.ceil((gx1 - gx0) / p_res)), int(np.ceil((gy1 - gy0) / p_res))
    zW, zH = int(np.ceil((gx1 - gx0) / z_res)), int(np.ceil((gy1 - gy0) / z_res))

    road_mask = np.zeros((bH, bW), dtype=np.uint8)
    parking_mask = np.zeros((pH, pW), dtype=np.uint8)
    z_sum = np.zeros((zH, zW), dtype=np.float32)
    z_cnt = np.zeros((zH, zW), dtype=np.float32)

    print("Pass 2: building road/parking occupancy & elevation grids...", flush=True)
    for pf in ply_files:
        d = read_ply_vertices(pf)
        m_r = d["semantic"] == 7
        if np.any(m_r):
            rx = d["x"][m_r] - origin[0]
            ry = d["y"][m_r] - origin[1]
            rz = d["z"][m_r] - origin[2]
            bx = np.clip(((rx - gx0) / b_res).astype(np.int32), 0, bW - 1)
            by = np.clip(((ry - gy0) / b_res).astype(np.int32), 0, bH - 1)
            road_mask[by, bx] = 1
            zx = np.clip(((rx - gx0) / z_res).astype(np.int32), 0, zW - 1)
            zy = np.clip(((ry - gy0) / z_res).astype(np.int32), 0, zH - 1)
            np.add.at(z_sum, (zy, zx), rz.astype(np.float32))
            np.add.at(z_cnt, (zy, zx), 1.0)
        m_p = d["semantic"] == 9
        if np.any(m_p):
            px = np.clip(((d["x"][m_p] - origin[0] - gx0) / p_res).astype(np.int32), 0, pW - 1)
            py = np.clip(((d["y"][m_p] - origin[1] - gy0) / p_res).astype(np.int32), 0, pH - 1)
            parking_mask[py, px] = 1
        del d
        gc.collect()

    z_grid = np.where(z_cnt > 0, z_sum / np.maximum(z_cnt, 1.0), np.nan)
    default_z = float(np.nanmedian(z_grid))
    del z_sum, z_cnt

    # Morphological closing on road mask to bridge tiny LiDAR scanline gaps without merging islands
    k_road = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # ~0.5m radius
    road_clean = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, k_road)
    road_outer, road_holes = extract_mask_polygons(
        road_clean, gx0, gy0, b_res, min_area_m2=20.0, eps_m=0.30,
        z_grid=z_grid, z_x0=gx0, z_y0=gy0, z_res=z_res, default_z=default_z, extract_holes=True,
    )
    k_park = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    park_clean = cv2.morphologyEx(parking_mask, cv2.MORPH_CLOSE, k_park)
    parking_polys, _ = extract_mask_polygons(
        park_clean, gx0, gy0, p_res, min_area_m2=10.0, eps_m=0.35,
        z_grid=z_grid, z_x0=gx0, z_y0=gy0, z_res=z_res, default_z=default_z, extract_holes=False,
    )
    print(f"Road boundaries: {len(road_outer)} outer polygons, {len(road_holes)} islands | Parking: {len(parking_polys)}", flush=True)

    # Concatenate compact visible road RGB cloud for tiled 0.10 m/px lane marking detection
    road_xyz = np.vstack(road_xyz_chunks)
    road_rgb = np.vstack(road_rgb_chunks)
    del road_xyz_chunks, road_rgb_chunks
    gc.collect()
    print(f"Visible road RGB points cached in RAM: {len(road_xyz):,} (~{road_xyz.nbytes / 1e6 + road_rgb.nbytes / 1e6:.1f} MB)", flush=True)

    # Tile-based lane marking extraction (100m core + 10m pad)
    tile_sz = 100.0
    all_lines, all_polys = [], []
    tx_vals = np.arange(gx0, gx1, tile_sz)
    ty_vals = np.arange(gy0, gy1, tile_sz)
    for tx in tx_vals:
        for ty in ty_vals:
            lns, pls, _ = detect_markings_in_tile(
                road_xyz, road_rgb, float(tx), float(ty), float(tx + tile_sz), float(ty + tile_sz),
                z_grid, gx0, gy0, z_res, default_z, res=0.10, pad=10.0, save_debug=False,
            )
            all_lines.extend(lns)
            all_polys.extend(pls)

    chains = chain_collinear_lines(all_lines, max_gap=9.0, max_angle_deg=14.0, max_lat_m=0.40)
    chained_ids = {sid for ch in chains for sid in ch["segment_ids"]}
    unchained_lines = [ln for idx, ln in enumerate(all_lines) if idx not in chained_ids]
    print(f"Markings: {len(all_lines)} line segments -> {len(chains)} chained dividers ({len(chained_lines := chained_ids)} segs), {len(unchained_lines)} standalone | {len(all_polys)} compact polygons", flush=True)

    # Process deduplicated 3D static landmarks
    point_landmarks = []
    guard_rails = []
    for (sid, iid), parts in sorted(lm_buckets.items()):
        arr = np.vstack(parts)
        if len(arr) < 15:
            continue
        cat = LANDMARK_NAMES[sid]
        xyz_lm = arr[:, :3]
        cf_mean = float(arr[:, 3].mean())
        if sid in POINT_LANDMARK_IDS:
            cx, cy = float(np.median(xyz_lm[:, 0])), float(np.median(xyz_lm[:, 1]))
            cz = float(np.median(xyz_lm[:, 2]))
            z_min, z_max = float(np.percentile(xyz_lm[:, 2], 2)), float(np.percentile(xyz_lm[:, 2], 98))
            dx = float(np.percentile(xyz_lm[:, 0], 98) - np.percentile(xyz_lm[:, 0], 2))
            dy = float(np.percentile(xyz_lm[:, 1], 98) - np.percentile(xyz_lm[:, 1], 2))
            point_landmarks.append({
                "category": cat,
                "semantic_id": sid,
                "instance_id": iid,
                "center_local": [round(cx, 3), round(cy, 3), round(cz, 3)],
                "z_min": round(z_min, 3),
                "z_max": round(z_max, 3),
                "height_m": round(max(0.0, z_max - z_min), 3),
                "footprint_xy_m": [round(dx, 3), round(dy, 3)],
                "n_pts": int(len(arr)),
                "mean_conf": round(cf_mean, 3),
            })
        elif sid in LINEAR_LANDMARK_IDS:
            poly_xy, length_m, width_m = fit_component_polyline(xyz_lm[:, :2], bin_len=1.0)
            zs = np.full(len(poly_xy), float(np.median(xyz_lm[:, 2])))
            guard_rails.append({
                "category": cat,
                "semantic_id": sid,
                "instance_id": iid,
                "pts": np.column_stack([poly_xy, zs]),
                "length_m": round(length_m, 2),
                "n_pts": int(len(arr)),
                "mean_conf": round(cf_mean, 3),
            })

    # Ego reference centerline (smoothed/resampled every 2.0m)
    ego_raw = np.array([poses[f][:3, 3] - origin for f in fids], dtype=np.float64)
    ego_ref = resample_polyline_3d(ego_raw, spacing=2.0)

    # ---- Export GeoJSON (local metric & WGS84) ----
    feats_local, feats_wgs = [], []

    def add_geom(layer: str, geom_type: str, coords_local: np.ndarray, props: dict, is_polygon: bool = False):
        p = dict(props)
        p["layer"] = layer
        if geom_type == "Point":
            c_loc = [round(float(coords_local[0]), 3), round(float(coords_local[1]), 3), round(float(coords_local[2]), 3)]
            ll = wgs.to_latlon(coords_local[:2] + origin[:2])
            c_wgs = [round(float(ll[1]), 8), round(float(ll[0]), 8), round(float(coords_local[2] + origin[2]), 2)]
        elif geom_type == "LineString":
            c_loc = [[round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)] for v in coords_local]
            lls = wgs.to_latlon(coords_local[:, :2] + origin[:2])
            c_wgs = [[round(float(ll[1]), 8), round(float(ll[0]), 8), round(float(coords_local[k, 2] + origin[2]), 2)] for k, ll in enumerate(lls)]
        else:  # Polygon (single ring)
            pts_c = np.vstack([coords_local, coords_local[0]]) if not np.allclose(coords_local[0, :2], coords_local[-1, :2]) else coords_local
            c_loc = [[[round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)] for v in pts_c]]
            lls = wgs.to_latlon(pts_c[:, :2] + origin[:2])
            c_wgs = [[[round(float(ll[1]), 8), round(float(ll[0]), 8), round(float(pts_c[k, 2] + origin[2]), 2)] for k, ll in enumerate(lls)]]
        feats_local.append({"type": "Feature", "geometry": {"type": geom_type, "coordinates": c_loc}, "properties": p})
        feats_wgs.append({"type": "Feature", "geometry": {"type": geom_type, "coordinates": c_wgs}, "properties": p})

    for idx, rb in enumerate(road_outer):
        add_geom("road_boundary", "Polygon", rb["pts"], {"id": f"road_outer_{idx}", "ring": "outer", "area_m2": round(rb["area_m2"], 1)})
    for idx, rh in enumerate(road_holes):
        add_geom("road_boundary", "Polygon", rh["pts"], {"id": f"road_island_{idx}", "ring": "hole_island", "area_m2": round(rh["area_m2"], 1)})
    for idx, pk in enumerate(parking_polys):
        add_geom("parking_area", "Polygon", pk["pts"], {"id": f"parking_{idx}", "area_m2": round(pk["area_m2"], 1)})
    for idx, ln in enumerate(all_lines):
        add_geom("lane_marking_line", "LineString", ln["pts"], {
            "id": f"mark_line_{idx}", "length_m": round(ln["length_m"], 2),
            "width_m": round(ln["width_m"], 2), "contrast": ln["contrast"], "confidence": ln["confidence"],
        })
    for idx, ch in enumerate(chains):
        add_geom("lane_divider_chain", "LineString", ch["pts"], {
            "id": f"divider_chain_{idx}", "n_segments": ch["n_segments"],
            "length_m": ch["length_m"], "fill_ratio": ch["fill_ratio"], "line_style_hint": ch["line_style_hint"],
        })
    for idx, mp in enumerate(all_polys):
        add_geom("lane_marking_poly", "Polygon", mp["pts"], {
            "id": f"mark_poly_{idx}", "area_m2": round(mp["area_m2"], 2),
            "length_m": round(mp["length_m"], 2), "width_m": round(mp["width_m"], 2), "aspect": mp["aspect"],
        })
    for idx, gr in enumerate(guard_rails):
        add_geom("landmarks_3d", "LineString", gr["pts"], {
            "id": f"guard_rail_{gr['instance_id']}", "category": "guard_rail",
            "length_m": gr["length_m"], "n_pts": gr["n_pts"], "mean_conf": gr["mean_conf"],
        })
    for lm in point_landmarks:
        add_geom("landmarks_3d", "Point", np.array(lm["center_local"]), lm)
    add_geom("ego_trajectory_ref", "LineString", ego_ref, {
        "id": "ego_ref_0", "length_m": round(polyline_length(ego_ref), 1), "n_pts": len(ego_ref),
    })

    gj_local = VEC_DIR / "vector_map_0003_local.geojson"
    gj_wgs = VEC_DIR / "vector_map_0003_wgs84.geojson"
    osm_path = VEC_DIR / "vector_map_0003_lanelet2.osm"
    export_geojson(gj_local, feats_local, "Local metric ENU relative to poses[min_frame] origin")
    export_geojson(gj_wgs, feats_wgs, f"WGS84 EPSG:4326 fitted via OXTS rigid transform (RMSE={wgs.rmse_xy:.3f} m)")
    osm_stats = build_lanelet2_osm(
        osm_path, origin, wgs, road_outer, road_holes, chains, unchained_lines, guard_rails, point_landmarks, ego_ref
    )

    # ---- Verification figures ----
    # 1) Full 1.38 km overview
    fig, ax = plt.subplots(figsize=(11, 13), dpi=130)
    ax.set_facecolor("#0b1017")
    for rb in road_outer:
        pc = np.vstack([rb["pts"], rb["pts"][0]])
        ax.fill(pc[:, 0], pc[:, 1], color="#1e293b", alpha=0.85, zorder=1)
        ax.plot(pc[:, 0], pc[:, 1], color="#00e5ff", lw=1.0, zorder=3, label="road_boundary" if rb is road_outer[0] else None)
    for rh in road_holes:
        pc = np.vstack([rh["pts"], rh["pts"][0]])
        ax.fill(pc[:, 0], pc[:, 1], color="#0b1017", zorder=2)
        ax.plot(pc[:, 0], pc[:, 1], color="#38bdf8", lw=0.9, zorder=3)
    for pk in parking_polys:
        pc = np.vstack([pk["pts"], pk["pts"][0]])
        ax.fill(pc[:, 0], pc[:, 1], color="#64748b", alpha=0.35, zorder=1, label="parking_area" if pk is parking_polys[0] else None)
    if all_lines:
        ax.add_collection(LineCollection([ln["pts"][:, :2] for ln in all_lines], colors="#fde047", linewidths=0.7, zorder=4, label="lane_marking_line"))
    if chains:
        ax.add_collection(LineCollection([ch["pts"][:, :2] for ch in chains], colors="#f87171", linewidths=1.0, linestyles="--", zorder=5, label="lane_divider_chain"))
    for gr in guard_rails:
        ax.plot(gr["pts"][:, 0], gr["pts"][:, 1], color="#c084fc", lw=2.0, zorder=5, label="guard_rail")
    ax.plot(ego_ref[:, 0], ego_ref[:, 1], color="#34d399", lw=1.1, ls=":", zorder=6, label="ego_trajectory_ref")
    lm_cols = {"traffic_sign": "#ef4444", "traffic_light": "#22c55e", "pole": "#fb923c", "smallpole": "#fcd34d", "lamp": "#eab308"}
    for cat, col in lm_cols.items():
        pts_c = np.array([lm["center_local"][:2] for lm in point_landmarks if lm["category"] == cat])
        if len(pts_c):
            ax.scatter(pts_c[:, 0], pts_c[:, 1], s=14, c=col, alpha=0.9, zorder=7, label=f"{cat} ({len(pts_c)})")
    ax.set_aspect("equal")
    ax.set_xlabel("local X (m)")
    ax.set_ylabel("local Y (m)")
    ax.set_title(f"KITTI-360 ({SEQ}) — Vectorized Geometry Map (Phase 2 Step 1)")
    ax.legend(loc="upper left", fontsize=8.5, facecolor="#111827", edgecolor="#334155", labelcolor="#f1f5f9")
    fig.patch.set_facecolor("#0b1017")
    ax.tick_params(colors="#cbd5e1")
    ax.xaxis.label.set_color("#cbd5e1"); ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f8fafc")
    plt.tight_layout()
    overview_png = OUT_DIR / "11_vector_overview_0003.png"
    plt.savefig(overview_png)
    plt.close(fig)

    # 2) Zoom figures on Straight 2-lane road (frame ~325) & Big Intersection (frame ~785)
    p_straight = poses[325][:2, 3] - origin[:2]
    p_jct = poses[785][:2, 3] - origin[:2]
    for ftag, center, half, title, out_name in [
        ("straight", p_straight, 35.0, "Straight 2-Lane Road (around frame 325)", "11_vector_zoom_straight_274_380.png"),
        ("junction", p_jct, 40.0, "Big Intersection (around frame 785)", "11_vector_zoom_junction_731_840.png"),
    ]:
        cx0, cy0 = float(center[0] - half), float(center[1] - half)
        cx1, cy1 = float(center[0] + half), float(center[1] + half)
        _, _, dbg = detect_markings_in_tile(
            road_xyz, road_rgb, cx0, cy0, cx1, cy1,
            z_grid, gx0, gy0, z_res, default_z, res=0.10, pad=0.0, save_debug=True,
        )
        if dbg is not None:
            render_zoom_figure(
                dbg, origin[0], origin[1], road_outer + road_holes,
                all_lines, chains, all_polys, point_landmarks, ego_ref,
                title, OUT_DIR / out_name,
            )

    # ---- Quantitative summary report ----
    elapsed = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    cat_counts = defaultdict(int)
    for lm in point_landmarks:
        cat_counts[lm["category"]] += 1
    total_boundary_m = sum(polyline_length(rb["pts"]) for rb in road_outer + road_holes)
    total_line_m = sum(ln["length_m"] for ln in all_lines)
    total_chain_m = sum(ch["length_m"] for ch in chains)
    total_ego_m = polyline_length(ego_ref)

    report = "\n".join([
        f"=== PHASE 2 STEP 1: GEOMETRY VECTORIZATION REPORT ({SEQ}) ===",
        f"Runtime           : {elapsed:.2f} s",
        f"Peak RSS RAM      : {peak_mb:.1f} MB",
        f"Local Origin XYZ  : {np.round(origin, 3).tolist()}",
        f"OXTS<->Pose fit   : angle={wgs.angle_deg:.4f} deg | rmse={wgs.rmse_xy:.3f} m | max={wgs.max_err_xy:.3f} m | z_std={wgs.z_std:.3f} m",
        "",
        "--- Extracted Vector Layers ---",
        f"road_boundary     : {len(road_outer)} outer polygons + {len(road_holes)} traffic islands | perimeter = {total_boundary_m:.1f} m",
        f"parking_area      : {len(parking_polys)} polygons",
        f"lane_marking_line : {len(all_lines)} segments | total marked length = {total_line_m:.1f} m",
        f"lane_divider_chain: {len(chains)} grouped divider polylines ({len(chained_ids)} segs) | total length = {total_chain_m:.1f} m",
        f"  - solid hint    : {sum(1 for c in chains if c['line_style_hint'] == 'solid')}",
        f"  - dashed hint   : {sum(1 for c in chains if c['line_style_hint'] == 'dashed')}",
        f"lane_marking_poly : {len(all_polys)} compact polygons (arrows, stop-bars, crosswalk fragments)",
        f"ego_trajectory_ref: {len(ego_ref)} pts (2.0 m spacing) | length = {total_ego_m:.1f} m",
        f"landmarks_3d      : {len(point_landmarks)} point instances + {len(guard_rails)} guard_rail polylines",
        *[f"  - {k:14s}: {v}" for k, v in sorted(cat_counts.items())],
        "",
        "--- Exported Files ---",
        f"Local GeoJSON     : {gj_local.name} ({gj_local.stat().st_size / 1024:.1f} KB, {len(feats_local)} features)",
        f"WGS84 GeoJSON     : {gj_wgs.name} ({gj_wgs.stat().st_size / 1024:.1f} KB, {len(feats_wgs)} features)",
        f"Lanelet2 OSM      : {osm_path.name} ({osm_path.stat().st_size / 1024:.1f} KB, {osm_stats['nodes']} nodes, {osm_stats['ways']} ways)",
        "",
        "--- Explicit Assumptions & Limitations (Geometry Stage) ---",
        "1. Road RGB markings depend on camera visibility (image_00/360 texture); shadowed/occluded asphalt reduces recall.",
        "2. 0.45 m inward road erosion excludes bright curbs from lane_marking detection, so curb-hugging edge lines may be missed.",
        "3. lane_divider_chain uses a purely geometric collinear chaining heuristic (gap<=9m, angle<=14deg, lat<=0.40m); not yet validated against groundtruth.",
        "4. lane_marking_poly groups arrows, crosswalk bars, and short paint fragments without fine semantic classification.",
        "5. ego_trajectory_ref covers only the lane driven by the survey vehicle, not opposing or turning lanes.",
        "6. No lane-to-lane connectivity or traffic-light-to-lane topology is encoded yet (deferred to Stage 2/3).",
        "7. Official data_3d_semantics covers frames 0002..1009; ego_trajectory_ref extends to frame 1030 (~20 frames beyond map end).",
        "",
    ])
    rpt_path = OUT_DIR / "11_vector_map_0003_report.txt"
    rpt_path.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
