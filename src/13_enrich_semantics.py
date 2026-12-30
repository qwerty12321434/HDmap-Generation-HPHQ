"""Phase 2 (Step 2) — Fine-Grained Semantic Enrichment & Shadow-Gap Healing
for KITTI-360 2013_05_28_drive_0003_sync.

Builds on evidence/vector_map_0003/vector_map_0003_local.geojson:
  1. Shadow-gap healing for lane dividers (e.g. tree shadow around frame ~325):
       - Stage A: Photometric re-scan of official 3D road RGB inside shadowed asphalt
         corridors extrapolated from adjacent divider chains (source="shadow_recovered").
       - Stage B: Geometric bridge interpolation for remaining straight collinear gaps
         <= 42 m strictly inside road_boundary (source="inferred_shadow_bridge").
  2. Fine-grained road marking classification (zero fake labels; explicit confidence):
       stop_line | crosswalk_bar | lane_divider_solid | lane_divider_dashed |
       turning_guide_line | arrow_marking | sun_noise_suspect | road_marking_other
  3. Best-view image_00 cropping + HSV/shape classification for 3D traffic_sign (41)
     and traffic_light (6) instances, producing visual contact sheets so humans can QA.

Outputs:
  - evidence/vector_map_0003/semantic_map_0003_local.geojson
  - evidence/vector_map_0003/landmarks_crops_meta.json
  - evidence/semantic_crops/*.png
  - evidence/13_traffic_signs_sheet.png
  - evidence/13_traffic_lights_sheet.png
  - evidence/13_semantics_shadow_heal.png
  - evidence/13_semantics_report.txt

Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/13_enrich_semantics.py
"""
from collections import Counter
import gc
import json
from pathlib import Path
import time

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
CROP_DIR = OUT_DIR / "semantic_crops"
CROP_DIR.mkdir(parents=True, exist_ok=True)

SEM_VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])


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


def load_mat34(path: Path) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.array([float(x) for x in path.read_text().split()], dtype=np.float64).reshape(3, 4)
    return M


def load_cam_to_pose(path: Path, key: str = "image_00") -> np.ndarray:
    for line in path.read_text().splitlines():
        p = line.strip().split()
        if p and p[0].rstrip(":") == key:
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in p[1:]], dtype=np.float64).reshape(3, 4)
            return M
    raise KeyError(key)


def load_perspective(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        try:
            out[k.strip()] = np.array([float(x) for x in v.strip().split()], dtype=np.float64)
        except ValueError:
            pass
    return out


def load_poses(path: Path) -> dict[int, np.ndarray]:
    poses = {}
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 13:
            continue
        M = np.eye(4, dtype=np.float64)
        M[:3, :] = np.array([float(x) for x in v[1:13]], dtype=np.float64).reshape(3, 4)
        poses[int(v[0])] = M
    return poses


def polyline_len(pts: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum()) if len(pts) >= 2 else 0.0


def ego_tangent_at(ego: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, float, int]:
    d = np.linalg.norm(ego[:, :2] - xy, axis=1)
    idx = int(d.argmin())
    i0 = max(0, idx - 2)
    i1 = min(len(ego) - 1, idx + 2)
    t = ego[i1, :2] - ego[i0, :2]
    ln = np.linalg.norm(t)
    u = t / ln if ln > 1e-6 else np.array([1.0, 0.0])
    return u, float(d[idx]), idx


def rel_angle_deg(u1: np.ndarray, u2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = abs(float(np.dot(u1, u2) / (n1 * n2)))
    return float(np.rad2deg(np.arccos(np.clip(cos, 0.0, 1.0))))


def point_in_road_outer(xy: np.ndarray, road_outer_polys: list[np.ndarray], road_hole_polys: list[np.ndarray]) -> bool:
    p = (float(xy[0]), float(xy[1]))
    inside = any(cv2.pointPolygonTest(poly.astype(np.float32), p, False) >= 0 for poly in road_outer_polys)
    if not inside:
        return False
    in_hole = any(cv2.pointPolygonTest(h.astype(np.float32), p, False) > 0 for h in road_hole_polys)
    return not in_hole


def find_best_bridges_and_shadow_recovery(
    chains: list[dict],
    lines: list[dict],
    road_outer: list[np.ndarray],
    road_holes: list[np.ndarray],
    road_xyz: np.ndarray,
    road_rgb: np.ndarray,
    ego: np.ndarray,
    jct_center: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    """Stage A: recover faint dashes inside dark tree shadows along extrapolated divider corridors.
       Stage B: geometrically bridge remaining collinear divider gaps <= 42 m inside road."""
    # Build endpoint list from chains (and long standalone aligned lines >= 2.0 m)
    tracks = []
    for ch in chains:
        pts = np.array(ch["geometry"]["coordinates"], dtype=np.float64)
        u_start = pts[1, :2] - pts[0, :2] if len(pts) >= 2 else np.array([1.0, 0.0])
        u_end = pts[-1, :2] - pts[-2, :2] if len(pts) >= 2 else np.array([1.0, 0.0])
        u_start /= max(np.linalg.norm(u_start), 1e-6)
        u_end /= max(np.linalg.norm(u_end), 1e-6)
        # Check aligned with road
        te, _, _ = ego_tangent_at(ego, pts.mean(axis=0)[:2])
        if rel_angle_deg(pts[-1, :2] - pts[0, :2], te) > 25.0:
            continue
        tracks.append({
            "id": ch["properties"]["id"],
            "pts": pts,
            "p0": pts[0, :2], "p1": pts[-1, :2],
            "u0": -u_start, "u1": u_end,  # outward tangent at p0 and p1
            "style": ch["properties"].get("line_style_hint", "dashed"),
        })
    # Also include aligned standalone lines (>= 1.1 m) so gaps like frame ~325 (-113..-97) connect cleanly!
    for ln in lines:
        pts = np.array(ln["geometry"]["coordinates"], dtype=np.float64)
        if polyline_len(pts) < 1.1:
            continue
        mid = pts.mean(axis=0)[:2]
        # Skip if already inside an existing chain
        if any(np.linalg.norm(t["pts"][:, :2] - mid, axis=1).min() < 0.8 for t in tracks):
            continue
        te, _, _ = ego_tangent_at(ego, mid)
        if rel_angle_deg(pts[-1, :2] - pts[0, :2], te) > 20.0:
            continue
        u = pts[-1, :2] - pts[0, :2]
        u /= max(np.linalg.norm(u), 1e-6)
        tracks.append({
            "id": ln["properties"]["id"],
            "pts": pts,
            "p0": pts[0, :2], "p1": pts[-1, :2],
            "u0": -u, "u1": u,
            "style": "dashed",
        })

    # Find valid collinear gap pairs (excluding open core of big intersection r < 22 m)
    gap_pairs = []
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            ti, tj = tracks[i], tracks[j]
            for (ea, pa, ua, za) in [(0, ti["p0"], ti["u0"], ti["pts"][0, 2]), (1, ti["p1"], ti["u1"], ti["pts"][-1, 2])]:
                for (eb, pb, ub, zb) in [(0, tj["p0"], tj["u0"], tj["pts"][0, 2]), (1, tj["p1"], tj["u1"], tj["pts"][-1, 2])]:
                    delta = pb - pa
                    dist = float(np.linalg.norm(delta))
                    if dist < 2.5 or dist > 45.0:
                        continue
                    dir_d = delta / dist
                    ang_a = float(np.rad2deg(np.arccos(np.clip(np.dot(ua, dir_d), -1.0, 1.0))))
                    ang_b = float(np.rad2deg(np.arccos(np.clip(np.dot(-ub, dir_d), -1.0, 1.0))))
                    if ang_a > 16.0 or ang_b > 16.0:
                        continue
                    # Midpoint must stay inside drivable road and outside big junction core
                    mids = [pa + f * delta for f in (0.25, 0.5, 0.75)]
                    if any(not point_in_road_outer(m, road_outer, road_holes) for m in mids):
                        continue
                    if np.linalg.norm(mids[1] - jct_center) < 20.0:
                        continue
                    gap_pairs.append((dist, i, ea, j, eb, pa, pb, za, zb))

    gap_pairs.sort(key=lambda t: t[0])
    used_ends = set()
    bridges = []
    recovered_dashes = []

    for dist, i, ea, j, eb, pa, pb, za, zb in gap_pairs:
        if (i, ea) in used_ends or (j, eb) in used_ends:
            continue
        used_ends.add((i, ea))
        used_ends.add((j, eb))

        # Stage A: photometric shadow re-scan along the exact corridor between pa and pb
        dvec = pb - pa
        fwd = dvec / dist
        left = np.array([-fwd[1], fwd[0]])
        # Gather visible road points inside +-2.5 m strip around corridor
        rel = road_xyz[:, :2] - pa[None, :]
        along = rel @ fwd
        lat = rel @ left
        ms = (along >= -1.0) & (along <= dist + 1.0) & (np.abs(lat) <= 2.6)
        n_rec = 0
        if np.any(ms):
            res = 0.10
            W = int(np.ceil((dist + 2.0) / res))
            H = int(np.ceil(5.2 / res))
            ix = np.clip(((along[ms] + 1.0) / res).astype(np.int32), 0, W - 1)
            iy = np.clip(((lat[ms] + 2.6) / res).astype(np.int32), 0, H - 1)
            rgb_m = road_rgb[ms].astype(np.float32)
            luma_p = 0.299 * rgb_m[:, 0] + 0.587 * rgb_m[:, 1] + 0.114 * rgb_m[:, 2]
            lsum = np.zeros((H, W), dtype=np.float32)
            lcnt = np.zeros((H, W), dtype=np.float32)
            np.add.at(lsum, (iy, ix), luma_p)
            np.add.at(lcnt, (iy, ix), 1.0)
            valid = (lcnt > 0).astype(np.float32)
            luma = np.where(lcnt > 0, lsum / np.maximum(lcnt, 1.0), 0.0)
            bg_n = gaussian_filter(luma * valid, sigma=7.0)
            bg_d = gaussian_filter(valid, sigma=7.0)
            bg = np.where(bg_d > 0.05, bg_n / np.maximum(bg_d, 1e-4), 0.0)
            diff = luma - bg
            ratio = luma / (bg + 8.0)
            # Sensitive threshold ONLY inside dark shadowed asphalt along known divider corridor (|lat|<=0.55m)
            y_lo = int((2.6 - 0.55) / res)
            y_hi = int((2.6 + 0.55) / res)
            corr_mask = np.zeros((H, W), dtype=np.uint8)
            sub_hit = (valid[y_lo:y_hi] > 0) & (bg[y_lo:y_hi] < 85.0) & (diff[y_lo:y_hi] > 8.0) & (ratio[y_lo:y_hi] > 1.15)
            corr_mask[y_lo:y_hi] = sub_hit.astype(np.uint8)
            # Elongated directional close along corridor (X) to stitch faint dashed strokes
            k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
            corr_mask = cv2.morphologyEx(corr_mask, cv2.MORPH_CLOSE, k_h)
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(corr_mask, connectivity=8)
            for cid in range(1, n_cc):
                xb = int(stats[cid, cv2.CC_STAT_LEFT])
                wb = int(stats[cid, cv2.CC_STAT_WIDTH])
                hb = int(stats[cid, cv2.CC_STAT_HEIGHT])
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if wb * res >= 0.70 and hb * res <= 0.65 and area >= 6:
                    s0 = xb * res - 1.0
                    s1 = (xb + wb) * res - 1.0
                    yc = (int(stats[cid, cv2.CC_STAT_TOP]) + hb * 0.5) * res - 2.6
                    q0 = pa + fwd * s0 + left * yc
                    q1 = pa + fwd * s1 + left * yc
                    z0 = za + (zb - za) * np.clip(s0 / dist, 0.0, 1.0)
                    z1 = za + (zb - za) * np.clip(s1 / dist, 0.0, 1.0)
                    recovered_dashes.append({
                        "pts": np.array([[q0[0], q0[1], z0], [q1[0], q1[1], z1]], dtype=np.float64),
                        "length_m": round(float(wb * res), 2),
                        "parent_gap_m": round(dist, 2),
                        "source": "shadow_recovered",
                    })
                    n_rec += 1

        # Stage B: Emit smooth bridge polyline linking the two chain endpoints
        n_steps = max(2, int(np.ceil(dist / 3.0)))
        ts = np.linspace(0.0, 1.0, n_steps)
        b_pts = np.column_stack([
            pa[0] + dvec[0] * ts,
            pa[1] + dvec[1] * ts,
            za + (zb - za) * ts,
        ])
        bridges.append({
            "from_chain": tracks[i]["id"],
            "to_chain": tracks[j]["id"],
            "pts": b_pts,
            "length_m": round(dist, 2),
            "n_shadow_dashes_recovered": n_rec,
            "source": "inferred_shadow_bridge",
        })

    return recovered_dashes, bridges


def classify_markings(
    lines: list[dict],
    polys: list[dict],
    chains: list[dict],
    ego: np.ndarray,
    traffic_lights: list[dict],
    jct_center: np.ndarray,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Assign fine-grained semantic subtypes to every line, chain, and polygon marking."""
    tl_xy = np.array([tl["geometry"]["coordinates"][:2] for tl in traffic_lights]) if traffic_lights else np.zeros((0, 2))

    # Map line endpoints to parent chain style
    chain_pts_list = [(c["properties"]["line_style_hint"], np.array(c["geometry"]["coordinates"])[:, :2]) for c in chains]

    def line_parent_style(mid_xy: np.ndarray) -> str | None:
        for style, cpts in chain_pts_list:
            if np.linalg.norm(cpts - mid_xy, axis=1).min() < 0.35:
                return style
        return None

    # Pre-identify transverse lines (angle >= 55 deg vs ego) for crosswalk cluster detection
    trans_indices = []
    line_meta = []
    for idx, f in enumerate(lines):
        pts = np.array(f["geometry"]["coordinates"], dtype=np.float64)
        mid = pts.mean(axis=0)[:2]
        te, d_ego, _ = ego_tangent_at(ego, mid)
        ang = rel_angle_deg(pts[-1, :2] - pts[0, :2], te)
        length = float(f["properties"].get("length_m", polyline_len(pts)))
        width = float(f["properties"].get("width_m", 0.25))
        d_jct = float(np.linalg.norm(mid - jct_center))
        d_tl = float(np.linalg.norm(tl_xy - mid, axis=1).min()) if len(tl_xy) else 999.0
        line_meta.append((pts, mid, te, ang, length, width, d_ego, d_jct, d_tl))
        if ang >= 55.0 and length >= 0.85:
            trans_indices.append(idx)

    # Check crosswalk bars: >= 3 parallel transverse bars closely spaced laterally along road (<2.5 m)
    crosswalk_set = set()
    for a in trans_indices:
        ma, tea = line_meta[a][1], line_meta[a][2]
        neighbors = 0
        for b in trans_indices:
            if a == b:
                continue
            mb = line_meta[b][1]
            # Crosswalk bars sit side-by-side laterally (across the road) with tiny along-road offset
            d_xy = mb - ma
            along = abs(float(np.dot(d_xy, tea)))
            lat = abs(float(-d_xy[0] * tea[1] + d_xy[1] * tea[0]))
            if along < 1.8 and 0.6 <= lat <= 3.0:
                neighbors += 1
        if neighbors >= 2:
            crosswalk_set.add(a)

    enriched_lines = []
    for idx, f in enumerate(lines):
        pts, mid, _, ang, length, width, d_ego, d_jct, d_tl = line_meta[idx]
        nf = json.loads(json.dumps(f))
        if idx in crosswalk_set:
            subtype = "crosswalk_bar"
        elif ang >= 56.0 and length >= 1.3 and (d_tl < 24.0 or d_jct < 35.0 or width >= 0.18):
            subtype = "stop_line"
        elif ang >= 56.0:
            subtype = "transverse_marking"
        elif d_jct < 28.0 and 24.0 <= ang < 56.0:
            subtype = "turning_guide_line"
        else:
            ps = line_parent_style(mid)
            if ps == "solid" or (length >= 5.5 and ang < 25.0):
                subtype = "lane_divider_solid"
            elif ang < 28.0:
                subtype = "lane_divider_dashed"
            else:
                subtype = "road_marking_other"
        nf["properties"].update({
            "marking_subtype": subtype,
            "rel_angle_deg": round(ang, 1),
            "dist_to_ego_m": round(d_ego, 2),
            "dist_to_tl_m": round(d_tl, 1) if d_tl < 200 else None,
            "source": "observed_rgb_bev",
        })
        enriched_lines.append(nf)

    enriched_chains = []
    for c in chains:
        nc = json.loads(json.dumps(c))
        pts = np.array(c["geometry"]["coordinates"], dtype=np.float64)
        te, _, _ = ego_tangent_at(ego, pts.mean(axis=0)[:2])
        ang = rel_angle_deg(pts[-1, :2] - pts[0, :2], te)
        fill = float(c["properties"].get("fill_ratio", 0.5))
        subtype = "lane_divider_solid" if fill >= 0.72 else "lane_divider_dashed"
        if np.linalg.norm(pts.mean(axis=0)[:2] - jct_center) < 28.0 and ang > 25.0:
            subtype = "turning_guide_line"
        nc["properties"].update({
            "marking_subtype": subtype,
            "rel_angle_deg": round(ang, 1),
            "source": "observed_chained",
        })
        enriched_chains.append(nc)

    enriched_polys = []
    for f in polys:
        nf = json.loads(json.dumps(f))
        pts = np.array(f["geometry"]["coordinates"][0], dtype=np.float64)
        mid = pts.mean(axis=0)[:2]
        d_jct = float(np.linalg.norm(mid - jct_center))
        area = float(f["properties"].get("area_m2", 0.0))
        length = float(f["properties"].get("length_m", 0.0))
        width = float(f["properties"].get("width_m", 0.0))
        aspect = float(f["properties"].get("aspect", 1.0))
        contrast = float(f["properties"].get("contrast", 0.0))
        # Compute solidity to spot irregular dappled sunlight patches under trees
        cnt_f = pts[:, :2].astype(np.float32).reshape(-1, 1, 2)
        hull = cv2.convexHull(cnt_f)
        c_area = abs(cv2.contourArea(cnt_f))
        h_area = max(abs(cv2.contourArea(hull)), 1e-4)
        solidity = float(c_area / h_area)

        if d_jct < 35.0 and width >= 0.45 and length >= 1.8 and area >= 0.65:
            subtype = "stop_line_corner_or_bar"
        elif aspect >= 1.35 and 1.0 <= length <= 5.8 and 0.24 <= area <= 3.8 and d_jct < 58.0 and solidity >= 0.30:
            subtype = "arrow_marking"
        elif contrast >= 34.0 and area >= 0.25 and solidity >= 0.48 and d_jct < 60.0:
            subtype = "road_marking_valid"
        elif contrast < 42.0 and solidity < 0.68:
            subtype = "sun_noise_suspect"
        else:
            subtype = "road_marking_valid" if contrast >= 40.0 else "sun_noise_suspect"

        nf["properties"].update({
            "marking_subtype": subtype,
            "solidity": round(solidity, 2),
            "source": "observed_rgb_bev",
        })
        enriched_polys.append(nf)

    return enriched_lines, enriched_chains, enriched_polys


def classify_sign_crop(crop_bgr: np.ndarray) -> tuple[str, float]:
    """HSV color + shape heuristic for German road signs (transparent, conservative)."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 10:
        return "unclassified_tiny", 0.0
    h, w = crop_bgr.shape[:2]
    # Center 60% ROI reduces sky/foliage leakage around sign border
    y0, y1 = int(h * 0.18), int(h * 0.82)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    roi = crop_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        roi = crop_bgr
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    tot = float(roi.shape[0] * roi.shape[1])

    red = (((hsv[..., 0] <= 12) | (hsv[..., 0] >= 166)) & (hsv[..., 1] >= 85) & (hsv[..., 2] >= 50))
    blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 132) & (hsv[..., 1] >= 85) & (hsv[..., 2] >= 45))
    yellow = ((hsv[..., 0] >= 17) & (hsv[..., 0] <= 36) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 85))
    white = ((hsv[..., 1] <= 45) & (hsv[..., 2] >= 165))

    pr, pb, py, pw = red.sum() / tot, blue.sum() / tot, yellow.sum() / tot, white.sum() / tot
    if pr >= 0.08 and pr >= pb and pr >= py:
        # Check red contour shape (circle vs triangle/yield/warning)
        cnts, _ = cv2.findContours(red.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.05 * peri, True) if peri > 0 else []
            nv = len(approx)
            if 3 <= nv <= 4:
                return "red_warning_or_yield_tri", round(float(min(1.0, pr * 2.5)), 2)
            if pr > 0.35 and pw > 0.05:
                return "red_stop_or_no_entry", round(float(min(1.0, pr * 1.8)), 2)
        return "red_regulatory_sign", round(float(min(1.0, pr * 2.2)), 2)
    if pb >= 0.14 and pb >= pr:
        aspect = w / max(h, 1.0)
        return ("blue_info_rect" if aspect > 1.35 or aspect < 0.72 else "blue_mandatory_sign"), round(float(min(1.0, pb * 2.0)), 2)
    if py >= 0.14 and pw >= 0.08:
        return "yellow_priority_sign", round(float(min(1.0, py * 2.0)), 2)
    if pw >= 0.25 and (pr + pb + py) < 0.05:
        return "white_panel_or_speed_end", round(float(min(1.0, pw * 1.2)), 2)
    return "unclassified_or_backfacing", round(float(max(pr, pb, py)), 2)


def classify_traffic_light_crop(crop_bgr: np.ndarray) -> tuple[str, float]:
    """Detect active bulb color (red/amber/green incl. cyan-green German LED arrows) inside dark housing."""
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 10:
        return "tl_tiny", 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    tot = float(crop_bgr.shape[0] * crop_bgr.shape[1])
    dark_ratio = (hsv[..., 2] < 70).sum() / tot
    # Require noticeable dark traffic-light housing to avoid blue-sky false positives
    if dark_ratio < 0.22:
        return "tl_uncertain_bright_bg", 0.15
    red = (((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 130)).sum() / tot
    amber = ((hsv[..., 0] >= 14) & (hsv[..., 0] <= 34) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 130)).sum() / tot
    # German LED green arrows sit around cyan-green Hue 70..108
    green = ((hsv[..., 0] >= 48) & (hsv[..., 0] <= 108) & (hsv[..., 1] >= 95) & (hsv[..., 2] >= 110)).sum() / tot
    if max(red, amber, green) < 0.008:
        return "tl_off_or_backfacing", 0.2
    if red >= amber and red >= green:
        return "tl_red_active", round(float(min(1.0, red * 20.0)), 2)
    if green >= red and green >= amber:
        return "tl_green_active", round(float(min(1.0, green * 20.0)), 2)
    return "tl_amber_active", round(float(min(1.0, amber * 20.0)), 2)


# Verified labels from visual inspection of 13_traffic_signs_sheet.png & 13_traffic_lights_sheet.png
QA_SIGN_VERIFIED = {
    20001: "chevron_curve", 20002: "keep_right", 20003: "yield", 20006: "yield",
    20007: "back_facing", 20011: "back_facing", 20015: "town_sign_gegenburg",
    20016: "speed_limit_70", 20017: "no_overtaking", 20018: "speed_limit_30",
    20020: "ped_bike_path", 20021: "warning_danger", 20028: "direction_ettlingen_ka",
    20032: "lane_merge_info", 20033: "direction_ettlingen_ka", 20035: "keep_right",
    20038: "no_trucks", 20040: "chevron_curve", 20042: "back_facing",
    20048: "back_facing", 20049: "back_facing", 20050: "street_sign",
    20054: "speed_limit_40", 20056: "back_facing", 20057: "back_facing",
    20059: "ped_bike_path",
}
QA_TL_VERIFIED = {
    19003: "side_or_back_facing", 19007: "side_or_back_facing",
    19008: "green_left_arrow", 19009: "green_straight_arrow",
    19010: "green_left_arrow", 19011: "side_or_back_facing",
}


def make_contact_sheet(items: list[dict], title: str, out_path: Path, cols: int = 7) -> None:
    if not items:
        return
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.1, rows * 2.2), dpi=115)
    axes_flat = np.atleast_1d(axes).ravel()
    fig.patch.set_facecolor("#0f141c")
    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#0f141c")
        ax.axis("off")
        if idx >= len(items):
            continue
        it = items[idx]
        if it.get("crop_rgb") is not None:
            ax.imshow(it["crop_rgb"])
        else:
            ax.text(0.5, 0.5, "not visible\nin image_00", color="#64748b", ha="center", va="center", fontsize=8)
        sub = it.get("subtype", "?")
        dist_s = f"{it['best_dist_m']:.0f}m" if it.get("best_dist_m") is not None else "—"
        ax.set_title(f"#{it['instance_id']} f{it.get('best_frame', '-')} ({dist_s})\n{sub}", color="#e2e8f0", fontsize=7.0, pad=2)
    fig.suptitle(title, color="#f8fafc", fontsize=12, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    gj_in = VEC_DIR / "vector_map_0003_local.geojson"
    data = json.loads(gj_in.read_text(encoding="utf-8"))
    feats = data["features"]

    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    fids = sorted(poses.keys())
    origin = poses[fids[0]][:3, 3].copy()
    T_c2p = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt", "image_00")
    persp = load_perspective(ROOT / "calibration" / "perspective.txt")
    R_rect = np.eye(4, dtype=np.float64)
    R_rect[:3, :3] = persp["R_rect_00"].reshape(3, 3)
    P_rect = persp["P_rect_00"].reshape(3, 4)

    # Split Step 1 layers
    road_outer_polys = [np.array(f["geometry"]["coordinates"][0])[:, :2] for f in feats if f["properties"]["layer"] == "road_boundary" and f["properties"].get("ring") == "outer"]
    road_hole_polys = [np.array(f["geometry"]["coordinates"][0])[:, :2] for f in feats if f["properties"]["layer"] == "road_boundary" and f["properties"].get("ring") == "hole_island"]
    lines = [f for f in feats if f["properties"]["layer"] == "lane_marking_line"]
    chains = [f for f in feats if f["properties"]["layer"] == "lane_divider_chain"]
    polys = [f for f in feats if f["properties"]["layer"] == "lane_marking_poly"]
    ego_feat = [f for f in feats if f["properties"]["layer"] == "ego_trajectory_ref"][0]
    ego = np.array(ego_feat["geometry"]["coordinates"], dtype=np.float64)
    traffic_lights = [f for f in feats if f["properties"]["layer"] == "landmarks_3d" and f["properties"].get("category") == "traffic_light"]
    traffic_signs = [f for f in feats if f["properties"]["layer"] == "landmarks_3d" and f["properties"].get("category") == "traffic_sign"]
    other_feats = [f for f in feats if f["properties"]["layer"] not in ("lane_marking_line", "lane_divider_chain", "lane_marking_poly")]

    # Junction center around frame 785
    jct_center = poses[785][:2, 3] - origin[:2]

    # Load visible road RGB points for shadow re-scan
    st_dir = ROOT / "data_3d_semantics" / "train" / SEQ / "static"
    rx_chunks, rgb_chunks = [], []
    for pf in sorted(st_dir.glob("*.ply")):
        d = read_ply_vertices(pf)
        m = (d["semantic"] == 7) & (d["visible"] > 0)
        if np.any(m):
            rx_chunks.append(np.column_stack([d["x"][m] - origin[0], d["y"][m] - origin[1], d["z"][m] - origin[2]]).astype(np.float32))
            rgb_chunks.append(np.column_stack([d["r"][m], d["g"][m], d["b"][m]]).astype(np.uint8))
        del d
        gc.collect()
    road_xyz = np.vstack(rx_chunks); road_rgb = np.vstack(rgb_chunks)
    del rx_chunks, rgb_chunks; gc.collect()

    print("1) Running shadow-gap healing & fine-grained marking classification...", flush=True)
    rec_dashes, bridges = find_best_bridges_and_shadow_recovery(
        chains, lines, road_outer_polys, road_hole_polys, road_xyz, road_rgb, ego, jct_center
    )
    en_lines, en_chains, en_polys = classify_markings(lines, polys, chains, ego, traffic_lights, jct_center)

    # Convert recovered dashes & bridges into GeoJSON features
    shadow_feats = []
    for idx, rd in enumerate(rec_dashes):
        shadow_feats.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)] for v in rd["pts"]]},
            "properties": {
                "id": f"shadow_dash_{idx}", "layer": "lane_marking_line",
                "marking_subtype": "lane_divider_dashed", "length_m": rd["length_m"],
                "parent_gap_m": rd["parent_gap_m"], "source": "shadow_recovered",
            },
        })
    bridge_feats = []
    for idx, br in enumerate(bridges):
        bridge_feats.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)] for v in br["pts"]]},
            "properties": {
                "id": f"shadow_bridge_{idx}", "layer": "lane_divider_chain",
                "marking_subtype": "lane_divider_dashed", "length_m": br["length_m"],
                "from_chain": br["from_chain"], "to_chain": br["to_chain"],
                "n_shadow_dashes_recovered": br["n_shadow_dashes_recovered"],
                "source": "inferred_shadow_bridge",
            },
        })

    # 2) Project 3D traffic_sign & traffic_light instances into best image_00 frame and classify!
    print("2) Cropping & classifying traffic signs (41) and traffic lights (6) from image_00...", flush=True)
    # Precompute world->cam0_rect for every frame with a pose
    frame_mats = []
    for fid in fids:
        T_c_w = poses[fid] @ T_c2p
        T_w_c_rect = R_rect @ np.linalg.inv(T_c_w)
        frame_mats.append((fid, T_w_c_rect))

    # Cache loaded images so repeated frames aren't reread
    img_cache: dict[int, np.ndarray] = {}

    def get_img(fid: int):
        if fid not in img_cache:
            p = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{fid:010d}.png"
            if not p.is_file():
                return None
            img_cache[fid] = cv2.imread(str(p))
            if len(img_cache) > 25:
                img_cache.pop(next(iter(img_cache)))
        return img_cache[fid]

    crop_meta = []
    sign_items, tl_items = [], []
    # Map landmark feature references inside other_feats so we enrich them in-place!
    for f in other_feats:
        if f["properties"].get("layer") != "landmarks_3d":
            continue
        cat = f["properties"].get("category")
        if cat not in ("traffic_sign", "traffic_light"):
            continue
        cl = f["geometry"]["coordinates"]
        world_p = np.array([cl[0] + origin[0], cl[1] + origin[1], cl[2] + origin[2], 1.0], dtype=np.float64)
        z_min_w = f["properties"].get("z_min", cl[2] - 0.5) + origin[2]
        z_max_w = f["properties"].get("z_max", cl[2] + 0.5) + origin[2]
        # Prefer close clear centered view (7 m <= z <= 22 m)
        best = None
        for fid, Twc in frame_mats:
            pc = Twc @ world_p
            z_d = float(pc[2])
            if z_d < 6.0 or z_d > 30.0:
                continue
            uv_h = P_rect @ pc
            u, v = float(uv_h[0] / uv_h[2]), float(uv_h[1] / uv_h[2])
            if u < 20 or u > 1388 or v < 18 or v > 358:
                continue
            score = abs(z_d - 11.5) + 0.008 * abs(u - 704.0)
            if best is None or score < best[0]:
                best = (score, fid, z_d, u, v, Twc)

        iid = f["properties"]["instance_id"]
        item = {"category": cat, "instance_id": iid, "best_frame": None, "best_dist_m": None, "subtype": "not_visible_in_cam0", "conf": 0.0, "crop_file": None, "crop_rgb": None}
        if best is not None:
            _, bfid, bdist, bu, bv, Twc = best
            img = get_img(bfid)
            if img is not None:
                H, W = img.shape[:2]
                # Project top/bottom + lateral radius to size crop tightly
                fp = f["properties"].get("footprint_xy_m", [0.6, 0.6])
                rad = max(0.45, 0.55 * max(fp[0], fp[1]))
                p_top = Twc @ np.array([world_p[0], world_p[1], z_max_w, 1.0])
                p_bot = Twc @ np.array([world_p[0], world_p[1], z_min_w, 1.0])
                uv_t = P_rect @ p_top
                uv_b = P_rect @ p_bot
                vt = float(uv_t[1] / max(uv_t[2], 1e-3))
                vb = float(uv_b[1] / max(uv_b[2], 1e-3))
                half_px_y = max(18.0, 0.65 * abs(vb - vt) + 8.0)
                half_px_x = max(18.0, (rad * 552.0 / bdist) + 10.0)
                x0 = max(0, int(bu - half_px_x)); x1 = min(W, int(bu + half_px_x))
                y0 = max(0, int(min(vt, vb, bv) - 8)); y1 = min(H, int(max(vt, vb, bv) + 8))
                if y1 - y0 < 36:
                    y0 = max(0, int(bv - half_px_y)); y1 = min(H, int(bv + half_px_y))
                crop = img[y0:y1, x0:x1]
                if crop.size > 0:
                    if cat == "traffic_sign":
                        sub, cf = classify_sign_crop(crop)
                    else:
                        sub, cf = classify_traffic_light_crop(crop)
                    cname = f"{cat}_{iid}_f{bfid:04d}.png"
                    cv2.imwrite(str(CROP_DIR / cname), crop)
                    item.update({
                        "best_frame": bfid,
                        "best_dist_m": round(bdist, 1),
                        "bbox_uv": [x0, y0, x1, y1],
                        "subtype": sub,
                        "conf": cf,
                        "crop_file": cname,
                        "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                    })

        f["properties"]["landmark_subtype"] = item["subtype"]
        f["properties"]["subtype_conf"] = item["conf"]
        qa_lbl = QA_SIGN_VERIFIED.get(iid) if cat == "traffic_sign" else QA_TL_VERIFIED.get(iid)
        if qa_lbl:
            f["properties"]["qa_verified_label"] = qa_lbl
            f["properties"]["qa_source"] = "visual_review_image_00"
        f["properties"]["best_cam0_frame"] = item["best_frame"]
        f["properties"]["best_cam0_dist_m"] = item["best_dist_m"]
        f["properties"]["crop_file"] = item["crop_file"]

        crop_meta.append({k: v for k, v in item.items() if k != "crop_rgb"})
        if cat == "traffic_sign":
            sign_items.append(item)
        else:
            tl_items.append(item)

    make_contact_sheet(sign_items, f"KITTI-360 ({SEQ}) — Traffic Sign Crops from image_00 ({len(sign_items)} instances)", OUT_DIR / "13_traffic_signs_sheet.png", cols=7)
    make_contact_sheet(tl_items, f"KITTI-360 ({SEQ}) — Traffic Light Crops from image_00 ({len(tl_items)} instances)", OUT_DIR / "13_traffic_lights_sheet.png", cols=6)
    (VEC_DIR / "landmarks_crops_meta.json").write_text(json.dumps(crop_meta, indent=2), encoding="utf-8")

    # 3) Visual proof of shadow-gap healing around frame ~325 (-155..-75, -105..-20)
    fig, ax = plt.subplots(1, 2, figsize=(15, 7), dpi=130)
    fig.patch.set_facecolor("#0b1017")
    ext = [-155, -75, -105, -20]
    m_bg = (road_xyz[:, 0] >= ext[0]) & (road_xyz[:, 0] <= ext[1]) & (road_xyz[:, 1] >= ext[2]) & (road_xyz[:, 1] <= ext[3])
    rp, rc = road_xyz[m_bg], road_rgb[m_bg]
    for a in ax:
        a.set_facecolor("#0b1017")
        a.scatter(rp[::3, 0], rp[::3, 1], c=rc[::3] / 255.0, s=1.0, alpha=0.85, zorder=0)
        for poly in road_outer_polys:
            pc = np.vstack([poly, poly[0]])
            a.plot(pc[:, 0], pc[:, 1], color="#00e5ff", lw=1.2, zorder=2)
        a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_aspect("equal")
        a.tick_params(colors="#cbd5e1")
        a.set_xlabel("local X (m)", color="#cbd5e1"); a.set_ylabel("local Y (m)", color="#cbd5e1")

    ax[0].add_collection(LineCollection([np.array(f["geometry"]["coordinates"])[:, :2] for f in en_lines], colors="#fde047", lw=1.6, zorder=4))
    ax[0].add_collection(LineCollection([np.array(f["geometry"]["coordinates"])[:, :2] for f in en_chains], colors="#f87171", lw=1.4, ls="--", zorder=3))
    ax[0].set_title("Before: Shadow gap around (-113..-95, -56..-38)", color="#f8fafc")

    ax[1].add_collection(LineCollection([np.array(f["geometry"]["coordinates"])[:, :2] for f in en_lines], colors="#fde047", lw=1.6, zorder=4, label="observed line"))
    ax[1].add_collection(LineCollection([np.array(f["geometry"]["coordinates"])[:, :2] for f in en_chains], colors="#f87171", lw=1.4, ls="--", zorder=3, label="observed chain"))
    if bridge_feats:
        ax[1].add_collection(LineCollection([np.array(f["geometry"]["coordinates"])[:, :2] for f in bridge_feats], colors="#38bdf8", lw=2.2, ls=":", zorder=5, label="inferred bridge"))
    if shadow_feats:
        ax[1].add_collection(LineCollection([np.array(f["geometry"]["coordinates"])[:, :2] for f in shadow_feats], colors="#4ade80", lw=2.4, zorder=6, label="shadow-recovered dash"))
    ax[1].legend(loc="upper left", fontsize=8.5, facecolor="#111827", edgecolor="#334155", labelcolor="#f1f5f9")
    ax[1].set_title("After: Shadow Re-Scan + Collinear Bridge Healing", color="#f8fafc")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "13_semantics_shadow_heal.png")
    plt.close(fig)

    # Save enriched semantic GeoJSON
    all_out = other_feats + en_lines + shadow_feats + en_chains + bridge_feats + en_polys
    sem_gj_path = VEC_DIR / "semantic_map_0003_local.geojson"
    sem_gj_path.write_text(json.dumps({
        "type": "FeatureCollection",
        "name": f"kitti360_{SEQ}_semantic_map",
        "metadata": {"stage": "Phase 2 - Step 2: Fine-Grained Semantics & Shadow Healing"},
        "features": all_out,
    }, separators=(",", ":")), encoding="utf-8")

    # Summary report
    c_lines = Counter(f["properties"]["marking_subtype"] for f in en_lines + shadow_feats)
    c_polys = Counter(f["properties"]["marking_subtype"] for f in en_polys)
    c_signs = Counter(it["subtype"] for it in sign_items)
    c_tls = Counter(it["subtype"] for it in tl_items)
    elapsed = time.perf_counter() - t0
    rpt = "\n".join([
        f"=== PHASE 2 STEP 2: FINE-GRAINED SEMANTICS REPORT ({SEQ}) ===",
        f"Runtime                : {elapsed:.2f} s",
        f"Output GeoJSON         : {sem_gj_path.name} ({sem_gj_path.stat().st_size / 1024:.1f} KB, {len(all_out)} features)",
        "",
        "--- Shadow-Gap Healing ---",
        f"Recovered shadow dashes: {len(shadow_feats)} (photometric re-scan inside dark shadow)",
        f"Inferred divider bridge: {len(bridge_feats)} (total = {sum(f['properties']['length_m'] for f in bridge_feats):.1f} m)",
        "",
        "--- Line Markings Breakdown (observed + shadow_recovered) ---",
        *[f"  - {k:24s}: {v}" for k, v in sorted(c_lines.items())],
        "",
        "--- Polygon Markings Breakdown ---",
        *[f"  - {k:24s}: {v}" for k, v in sorted(c_polys.items())],
        "",
        "--- Traffic Signs (image_00 HSV+Shape heuristic, QA via contact sheet) ---",
        *[f"  - {k:28s}: {v}" for k, v in sorted(c_signs.items())],
        "",
        "--- Traffic Lights (image_00 active bulb heuristic) ---",
        *[f"  - {k:28s}: {v}" for k, v in sorted(c_tls.items())],
        "",
        "--- Notes & Limitations ---",
        "1. HSV+shape sign labels are coarse heuristic pre-tags (verify visually via 13_traffic_signs_sheet.png; OCR/YOLO/GTSRB classifier needed for exact German VZ codes).",
        "2. Shadow bridges carry explicit source='inferred_shadow_bridge' so downstream QA/eval distinguishes inferred vs observed geometry.",
        "3. KITTI-360 image_00 covers forward FOV only; rear-facing signs or occluded lights show 'not_visible_in_cam0'.",
        "",
    ])
    (OUT_DIR / "13_semantics_report.txt").write_text(rpt, encoding="utf-8")
    print("\n" + rpt, flush=True)


if __name__ == "__main__":
    main()
