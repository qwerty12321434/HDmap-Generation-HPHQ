"""Shared Vector-First -> Lanelet2 Topology & OSM Builder.

Reused by:
  - Offline polished rebuild (`python src/vector_to_lanelets.py`)
  - Web viewer API `POST /api/vectors/save_and_rebuild` in `kitti360_viewer/app.py`

Consumes ANY edited Vector GeoJSON FeatureCollection containing:
  - `road_boundary` polygons (outer curbs + traffic islands / holes)
  - `lane_divider_chain` polylines (dashed/solid, incl. human-drawn dividers)
  - `lane_marking_line` polylines (dividers, `stop_line`, turning guides)
  - `landmarks_3d` (traffic lights, QA-verified signs, guard rails)

Outputs:
  - Smooth, seam-locked `lane_graph` dict (ego_forward + opposing_inferred + junction connectors,
    shared center divider, speed limit propagation, linked regulatory elements, topology edges)
  - Valid WGS84 Lanelet2 `.osm` XML with shared `<way>` IDs and `<relation>` elements.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter1d

SPEED_SIGN_MAP = {
    "speed_limit_30": 30,
    "speed_limit_40": 40,
    "speed_limit_50": 50,
    "speed_limit_70": 70,
}


def ray_segment_hit_t(o: np.ndarray, d: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    v = b - a
    denom = d[0] * v[1] - d[1] * v[0]
    if abs(denom) < 1e-8:
        return None
    w = a - o
    t = (w[0] * v[1] - w[1] * v[0]) / denom
    u = (w[0] * d[1] - w[1] * d[0]) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return float(t)
    return None


def nearest_ray_hit(
    o: np.ndarray,
    d: np.ndarray,
    seg_list: list[tuple[np.ndarray, np.ndarray]],
    t_min: float,
    t_max: float,
) -> float | None:
    best = None
    for a, b in seg_list:
        t = ray_segment_hit_t(o, d, a, b)
        if t is not None and t_min <= t <= t_max:
            if best is None or t < best:
                best = t
    return best


def smooth_1d(vals: np.ndarray, k: int = 5) -> np.ndarray:
    if len(vals) < k:
        return vals
    pad = k // 2
    p = np.pad(vals, (pad, pad), mode="edge")
    return np.convolve(p, np.ones(k) / k, mode="valid")


def smooth_open_curve(pts: np.ndarray, sigma: float = 1.8) -> np.ndarray:
    if len(pts) < 5:
        return pts.copy()
    out = pts.copy()
    for c in range(pts.shape[1]):
        sm = gaussian_filter1d(pts[:, c], sigma=sigma, mode="nearest")
        out[1:-1, c] = sm[1:-1]
    return out


def resample_open_3d(pts: np.ndarray, spacing: float = 2.0) -> np.ndarray:
    if len(pts) < 2:
        return pts
    d = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    tot = float(s[-1])
    if tot < 1e-3:
        return pts
    keep = np.concatenate([[True], d > 1e-4])
    pu, su = pts[keep], s[keep]
    if len(pu) < 2:
        return pts
    sn = np.linspace(0.0, tot, max(2, int(round(tot / spacing)) + 1))
    return np.column_stack([np.interp(sn, su, pu[:, k]) for k in range(3)])


def _as_pts3(coords: list, default_z: float = -5.0) -> np.ndarray:
    if not coords:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.array(coords, dtype=np.float64)
    if arr.ndim != 2:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.shape[1] >= 3:
        return arr[:, :3]
    if arr.shape[1] == 2:
        return np.column_stack([arr, np.full(len(arr), default_z, dtype=np.float64)])
    return np.zeros((0, 3), dtype=np.float64)


def rebuild_lanelets_from_vectors(
    features: list[dict],
    poses: dict[int, np.ndarray],
    origin: np.ndarray,
    seq: str = "2013_05_28_drive_0003_sync",
    version: str = "qa",
    station_step_m: float = 2.5,
    chunk_m: float = 25.0,
    div_smooth_sigma: float = 1.6,
    outer_smooth_sigma: float = 2.0,
) -> dict:
    """Build a complete seam-locked Lanelet2 lane_graph dict strictly from vector GeoJSON features."""
    fids = sorted(poses.keys())
    jct_center = poses[785][:2, 3] - origin[:2] if 785 in poses else (poses[fids[len(fids) // 2]][:2, 3] - origin[:2])

    # Sample ego path at uniform stations up to last official semantic frame (~1012)
    ego_fids = [f for f in fids if f <= 1012]
    if len(ego_fids) < 2:
        ego_fids = fids
    ego_raw = np.array([poses[f][:3, 3] - origin for f in ego_fids], dtype=np.float64)
    ds = np.linalg.norm(np.diff(ego_raw[:, :2], axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(ds)])
    s_new = np.arange(0.0, float(s_cum[-1]), station_step_m)
    ego_pts = np.column_stack([np.interp(s_new, s_cum, ego_raw[:, k]) for k in range(3)])
    ego_z_road = ego_pts[:, 2] - 0.90
    def_z = float(np.median(ego_z_road))

    # 1) Parse edited vector segments
    border_segs: list[tuple[np.ndarray, np.ndarray]] = []
    divider_segs: list[tuple[np.ndarray, np.ndarray]] = []
    divider_styles: list[tuple[str, str]] = []
    stop_line_feats: list[dict] = []
    traffic_lights: list[dict] = []
    traffic_signs: list[dict] = []

    for f in features:
        props = f.get("properties") or {}
        geom = f.get("geometry") or {}
        gtype = geom.get("type", "")
        lyr = props.get("layer", "")
        sub = props.get("marking_subtype", "")
        src = props.get("source", "observed")

        if lyr == "road_boundary" and gtype == "Polygon":
            rings = geom.get("coordinates") or []
            if not rings:
                continue
            ring = _as_pts3(rings[0], def_z)[:, :2]
            if len(ring) >= 3:
                if not np.allclose(ring[0], ring[-1]):
                    ring = np.vstack([ring, ring[0]])
                for k in range(len(ring) - 1):
                    border_segs.append((ring[k], ring[k + 1]))
        elif gtype == "LineString" and (
            lyr == "lane_divider_chain"
            or (lyr == "lane_marking_line" and sub in ("lane_divider_solid", "lane_divider_dashed"))
        ):
            pts = _as_pts3(geom.get("coordinates") or [], def_z)[:, :2]
            if len(pts) >= 2:
                style = "solid" if "solid" in sub else "dashed"
                for k in range(len(pts) - 1):
                    divider_segs.append((pts[k], pts[k + 1]))
                    divider_styles.append((style, src))
        elif lyr == "lane_marking_line" and gtype == "LineString" and sub == "stop_line":
            stop_line_feats.append(f)
        elif lyr == "landmarks_3d" and gtype == "Point":
            cat = props.get("category", "")
            if cat == "traffic_light":
                traffic_lights.append(f)
            elif cat == "traffic_sign":
                traffic_signs.append(f)

    # 2) Ray-cast every ego station against edited road_boundary & divider vectors
    n_st = len(ego_pts)
    d_left_div = np.full(n_st, np.nan)
    d_left_brd = np.full(n_st, np.nan)
    d_right_brd = np.full(n_st, np.nan)
    div_hit_style: list[tuple[str, str]] = []
    left_arr = np.zeros((n_st, 2))
    in_jct = np.zeros(n_st, dtype=bool)

    for i in range(n_st):
        if i == 0:
            t = ego_pts[1, :2] - ego_pts[0, :2]
        elif i == n_st - 1:
            t = ego_pts[-1, :2] - ego_pts[-2, :2]
        else:
            t = ego_pts[i + 1, :2] - ego_pts[i - 1, :2]
        fwd = t / max(np.linalg.norm(t), 1e-6)
        left = np.array([-fwd[1], fwd[0]])
        left_arr[i] = left
        p = ego_pts[i, :2]
        in_jct[i] = float(np.linalg.norm(p - jct_center)) < 27.0

        hit_r = nearest_ray_hit(p, -left, border_segs, 0.7, 8.0)
        hit_l = nearest_ray_hit(p, left, border_segs, 1.5, 12.5)
        hit_d = None
        hit_ds = ("dashed", "inferred")
        for (a, b), st in zip(divider_segs, divider_styles):
            tt = ray_segment_hit_t(p, left, a, b)
            if tt is not None and 0.8 <= tt <= 4.2:
                if hit_d is None or tt < hit_d:
                    hit_d = tt
                    hit_ds = st
        if hit_r is not None:
            d_right_brd[i] = hit_r
        if hit_l is not None:
            d_left_brd[i] = hit_l
        if hit_d is not None:
            d_left_div[i] = hit_d
        div_hit_style.append(hit_ds)

    idx_all = np.arange(n_st)

    def fill_nan(arr: np.ndarray, lo: float, hi: float, default_val: float) -> np.ndarray:
        ok = np.isfinite(arr)
        if not ok.any():
            return np.full_like(arr, default_val)
        f = np.interp(idx_all, idx_all[ok], arr[ok])
        return smooth_1d(np.clip(f, lo, hi), k=5)

    r_off = fill_nan(d_right_brd, 1.0, 5.5, 1.9)
    l_brd_off = fill_nan(d_left_brd, 2.8, 12.0, 5.5)
    div_obs_mask = np.isfinite(d_left_div)
    l_div_raw = np.where(div_obs_mask, d_left_div, np.clip(0.5 * (l_brd_off - r_off), 1.55, 2.5))
    l_div_off = smooth_1d(np.clip(l_div_raw, 1.2, 4.0), k=5)

    # Raw station polylines
    right_outer = np.column_stack([ego_pts[:, :2] - r_off[:, None] * left_arr, ego_z_road])
    center_div = np.column_stack([ego_pts[:, :2] + l_div_off[:, None] * left_arr, ego_z_road])
    left_outer = np.column_stack([ego_pts[:, :2] + l_brd_off[:, None] * left_arr, ego_z_road])

    # Jointly smooth continuous ribbons so ALL lanelet seams stay 100% locked
    center_div_sm = smooth_open_curve(center_div, sigma=div_smooth_sigma)
    right_outer_sm = smooth_open_curve(right_outer, sigma=outer_smooth_sigma)
    left_outer_sm = smooth_open_curve(left_outer, sigma=outer_smooth_sigma)
    ego_center_sm = 0.5 * (center_div_sm + right_outer_sm)
    opp_center_sm = 0.5 * (center_div_sm + left_outer_sm)

    # 3) Segment into ~25 m lanelets with clean breaks at junction entry/exit
    chunk_st = max(4, int(round(chunk_m / station_step_m)))
    chunk_breaks = [0]
    last = 0
    for i in range(1, n_st):
        if in_jct[i] != in_jct[i - 1] or (i - last >= chunk_st):
            if i - last >= 3:
                chunk_breaks.append(i)
                last = i
    if chunk_breaks[-1] != n_st - 1:
        chunk_breaks.append(n_st - 1)

    # Propagate speed limit from front-facing speed signs
    sign_events = []
    for s in traffic_signs:
        props = s.get("properties") or {}
        lbl = props.get("qa_verified_label") or props.get("landmark_subtype", "")
        if lbl in SPEED_SIGN_MAP:
            coords = (s.get("geometry") or {}).get("coordinates") or []
            if len(coords) < 2:
                continue
            sp_xy = np.array(coords[:2], dtype=np.float64)
            dists = np.linalg.norm(ego_pts[:, :2] - sp_xy, axis=1)
            si = int(dists.argmin())
            if dists[si] < 16.0:
                sign_events.append((si, SPEED_SIGN_MAP[lbl]))
    sign_events.sort()
    speed_at_st = np.full(n_st, 50, dtype=int)
    for si, spd in sign_events:
        speed_at_st[si:] = spd

    lanelets: list[dict] = []
    ego_ll_ids: list[str] = []
    opp_ll_ids: list[str] = []

    for seg_idx in range(len(chunk_breaks) - 1):
        i0, i1 = chunk_breaks[seg_idx], chunk_breaks[seg_idx + 1]
        is_jct = bool(in_jct[i0:i1 + 1].mean() >= 0.5)
        obs_frac = float(div_obs_mask[i0:i1 + 1].mean())
        styles_in = [div_hit_style[k][0] for k in range(i0, i1 + 1) if div_obs_mask[k]]
        div_style = "solid" if (styles_in and styles_in.count("solid") > styles_in.count("dashed")) else "dashed"
        bound_src = (
            "observed_divider" if obs_frac >= 0.35
            else ("virtual_junction" if is_jct else "inferred_from_road_boundary")
        )
        spd = int(np.median(speed_at_st[i0:i1 + 1]))

        lb_e = center_div_sm[i0:i1 + 1]
        rb_e = right_outer_sm[i0:i1 + 1]
        cl_e = ego_center_sm[i0:i1 + 1]
        ego_w = float(np.linalg.norm(lb_e[:, :2] - rb_e[:, :2], axis=1).mean())

        lid_ego = f"ll_ego_{seg_idx}"
        ego_ll = {
            "id": lid_ego,
            "direction": "ego_forward",
            "is_junction": is_jct,
            "s_start": round(float(s_new[i0]), 1),
            "s_end": round(float(s_new[i1]), 1),
            "width_m": round(ego_w, 2),
            "speed_limit_kmh": spd,
            "bound_source": bound_src,
            "divider_style": div_style,
            "left_bound": np.round(lb_e, 3).tolist(),
            "right_bound": np.round(rb_e, 3).tolist(),
            "centerline": np.round(cl_e, 3).tolist(),
            "reg_elements": [],
            "predecessors": [],
            "successors": [],
            "adjacent_opposite": None,
        }
        lanelets.append(ego_ll)
        ego_ll_ids.append(lid_ego)

        # Opposing lanelet (shares exact reversed center divider!)
        lb_o = center_div_sm[i0:i1 + 1][::-1]
        rb_o = left_outer_sm[i0:i1 + 1][::-1]
        cl_o = opp_center_sm[i0:i1 + 1][::-1]
        opp_w = float(np.linalg.norm(lb_o[:, :2] - rb_o[:, :2], axis=1).mean())
        if (not is_jct) and opp_w >= 2.2:
            lid_opp = f"ll_opp_{seg_idx}"
            ego_ll["adjacent_opposite"] = lid_opp
            lanelets.append({
                "id": lid_opp,
                "direction": "opposing_inferred",
                "is_junction": False,
                "s_start": round(float(s_new[i0]), 1),
                "s_end": round(float(s_new[i1]), 1),
                "width_m": round(opp_w, 2),
                "speed_limit_kmh": 50,
                "bound_source": bound_src,
                "divider_style": div_style,
                "left_bound": np.round(lb_o, 3).tolist(),
                "right_bound": np.round(rb_o, 3).tolist(),
                "centerline": np.round(cl_o, 3).tolist(),
                "reg_elements": [],
                "predecessors": [],
                "successors": [],
                "adjacent_opposite": lid_ego,
            })
            opp_ll_ids.append(lid_opp)

    # 4) Link directed successor/predecessor topology edges
    ll_by_id = {ll["id"]: ll for ll in lanelets}
    for k in range(len(ego_ll_ids) - 1):
        a, b = ll_by_id[ego_ll_ids[k]], ll_by_id[ego_ll_ids[k + 1]]
        a["successors"].append(b["id"])
        b["predecessors"].append(a["id"])
    opp_segs = sorted([(int(lid.split("_")[-1]), lid) for lid in opp_ll_ids], reverse=True)
    for k in range(len(opp_segs) - 1):
        idx_a, lid_a = opp_segs[k]
        idx_b, lid_b = opp_segs[k + 1]
        if idx_a - idx_b == 1:
            ll_by_id[lid_a]["successors"].append(lid_b)
            ll_by_id[lid_b]["predecessors"].append(lid_a)

    # 5) Validate stop lines (always keep human-drawn/edited stop lines!)
    ego_cls = [np.array(ll_by_id[lid]["centerline"], dtype=np.float64) for lid in ego_ll_ids]

    def is_valid_stop_line(pts: np.ndarray, force_keep: bool) -> bool:
        if len(pts) < 2:
            return False
        if force_keep:
            return True
        mid = pts.mean(axis=0)[:2]
        best_d, best_t = 999.0, np.array([1.0, 0.0])
        for cl in ego_cls:
            dists = np.linalg.norm(cl[:, :2] - mid, axis=1)
            k = int(dists.argmin())
            if dists[k] < best_d:
                best_d = float(dists[k])
                k0, k1 = max(0, k - 1), min(len(cl) - 1, k + 1)
                tv = cl[k1, :2] - cl[k0, :2]
                ln = np.linalg.norm(tv)
                best_t = tv / ln if ln > 1e-6 else best_t
        if best_d > 3.6:
            return False
        seg = pts[-1, :2] - pts[0, :2]
        sl = np.linalg.norm(seg)
        if sl < 1.5:
            return False
        cos_a = abs(float(np.dot(seg / sl, best_t)))
        ang = float(np.rad2deg(np.arccos(np.clip(cos_a, 0.0, 1.0))))
        return ang >= 65.0

    valid_stop_lines: list[np.ndarray] = []
    for slf in stop_line_feats:
        props = slf.get("properties") or {}
        force = props.get("source") == "human_drawn" or bool(props.get("user_edited"))
        pts = _as_pts3((slf.get("geometry") or {}).get("coordinates") or [], def_z)
        if is_valid_stop_line(pts, force):
            valid_stop_lines.append(pts)

    # 6) Attach regulatory elements (traffic lights & front-facing signs)
    def attach_to_ego_lanelet(xy: np.ndarray, max_lat: float = 16.0) -> str | None:
        dists = np.linalg.norm(ego_pts[:, :2] - xy, axis=1)
        si = int(dists.argmin())
        if dists[si] > max_lat:
            return None
        s_val = float(s_new[si])
        for lid in ego_ll_ids:
            ll = ll_by_id[lid]
            if ll["s_start"] - 3.0 <= s_val <= ll["s_end"] + 3.0:
                return lid
        return ego_ll_ids[-1] if ego_ll_ids else None

    reg_elements: list[dict] = []
    for tl in traffic_lights:
        props = tl.get("properties") or {}
        lbl = props.get("qa_verified_label") or props.get("landmark_subtype", "traffic_light")
        if lbl == "side_or_back_facing":
            continue
        p = _as_pts3([tl["geometry"]["coordinates"]], def_z)[0]
        lid = attach_to_ego_lanelet(p[:2], max_lat=22.0)
        if lid is None:
            continue
        sl_ref, best_sd = None, 999.0
        for idx_s, spts in enumerate(valid_stop_lines):
            d = float(np.linalg.norm(spts.mean(axis=0)[:2] - p[:2]))
            if d < best_sd and d < 28.0:
                best_sd = d
                sl_ref = idx_s
        rid = f"reg_tl_{props.get('instance_id', len(reg_elements))}"
        reg_elements.append({
            "id": rid, "subtype": "traffic_light", "label": lbl,
            "instance_id": props.get("instance_id"),
            "pos_local": [round(float(v), 3) for v in p],
            "lanelet_id": lid, "stop_line_idx": sl_ref,
        })
        ll_by_id[lid]["reg_elements"].append(rid)

    for ts in traffic_signs:
        props = ts.get("properties") or {}
        lbl = props.get("qa_verified_label") or props.get("landmark_subtype", "unclassified")
        if lbl in ("back_facing", "unclassified_or_backfacing", "not_visible_in_cam0", "unclassified_tiny"):
            continue
        p = _as_pts3([ts["geometry"]["coordinates"]], def_z)[0]
        lid = attach_to_ego_lanelet(p[:2], max_lat=15.0)
        if lid is None:
            continue
        rid = f"reg_sign_{props.get('instance_id', len(reg_elements))}"
        reg_elements.append({
            "id": rid, "subtype": "traffic_sign", "label": lbl,
            "instance_id": props.get("instance_id"),
            "pos_local": [round(float(v), 3) for v in p],
            "lanelet_id": lid, "stop_line_idx": None,
        })
        ll_by_id[lid]["reg_elements"].append(rid)

    # 7) Build edge list
    edges: list[dict] = []
    for ll in lanelets:
        for nxt in ll["successors"]:
            edges.append({"from": ll["id"], "to": nxt, "type": "successor"})
        if ll["adjacent_opposite"] is not None:
            edges.append({"from": ll["id"], "to": ll["adjacent_opposite"], "type": "adjacent_opposite"})

    return {
        "seq": seq,
        "version": version,
        "origin_world": np.round(origin, 3).tolist(),
        "n_lanelets": len(lanelets),
        "n_edges": len(edges),
        "n_regulatory_elements": len(reg_elements),
        "lanelets": lanelets,
        "edges": edges,
        "regulatory_elements": reg_elements,
        "stop_lines": [np.round(sp, 3).tolist() for sp in valid_stop_lines],
        "stats_rebuild": {
            "n_border_segs": len(border_segs),
            "n_divider_segs": len(divider_segs),
            "n_observed_div_stations": int(div_obs_mask.sum()),
            "n_total_stations": int(n_st),
            "n_stop_lines_kept": len(valid_stop_lines),
        },
    }


def write_lanelet2_osm(
    path: Path,
    lg: dict,
    features: list[dict],
    to_latlon: Callable[[np.ndarray], tuple[float, float]],
    origin: np.ndarray,
    generator: str = "vector_to_lanelets.py",
) -> dict[str, int]:
    """Export valid Lanelet2 OSM XML with shared center-divider ways & regulatory relations."""
    osm = ET.Element("osm", version="0.6", generator=generator)
    nid_cnt = 1
    wid_cnt = 1
    rid_cnt = 1

    def add_node(pt_local: list | np.ndarray, tags: dict | None = None) -> str:
        nonlocal nid_cnt
        xy = np.array([float(pt_local[0]) + float(origin[0]), float(pt_local[1]) + float(origin[1])], dtype=np.float64)
        lat, lon = to_latlon(xy)
        z = float(pt_local[2]) if len(pt_local) > 2 else 0.0
        nid = str(nid_cnt); nid_cnt += 1
        nd = ET.SubElement(osm, "node", id=nid, lat=f"{lat:.8f}", lon=f"{lon:.8f}", visible="true", version="1")
        ET.SubElement(nd, "tag", k="local_x", v=f"{float(pt_local[0]):.3f}")
        ET.SubElement(nd, "tag", k="local_y", v=f"{float(pt_local[1]):.3f}")
        ET.SubElement(nd, "tag", k="ele", v=f"{z:.3f}")
        if tags:
            for k, v in tags.items():
                ET.SubElement(nd, "tag", k=str(k), v=str(v))
        return nid

    def add_way(pts_local: list | np.ndarray, tags: dict, closed: bool = False) -> str:
        nonlocal wid_cnt
        nids = [add_node(p) for p in pts_local]
        if closed and len(nids) >= 3 and nids[0] != nids[-1]:
            nids.append(nids[0])
        wid = str(wid_cnt); wid_cnt += 1
        w = ET.SubElement(osm, "way", id=wid, visible="true", version="1")
        for n in nids:
            ET.SubElement(w, "nd", ref=n)
        for k, v in tags.items():
            ET.SubElement(w, "tag", k=str(k), v=str(v))
        return wid

    way_cache: dict[tuple, str] = {}

    def get_or_add_way(pts: list, tags: dict) -> str:
        if len(pts) < 2:
            return add_way(pts, tags)
        p0 = (round(float(pts[0][0]), 2), round(float(pts[0][1]), 2))
        p1 = (round(float(pts[-1][0]), 2), round(float(pts[-1][1]), 2))
        if (p0, p1) in way_cache:
            return way_cache[(p0, p1)]
        if (p1, p0) in way_cache:
            return way_cache[(p1, p0)]
        wid = add_way(pts, tags)
        way_cache[(p0, p1)] = wid
        return wid

    # Road boundaries & guard rails from edited GeoJSON
    for f in features:
        props = f.get("properties") or {}
        geom = f.get("geometry") or {}
        lyr = props.get("layer", "")
        if lyr == "road_boundary" and geom.get("type") == "Polygon":
            ring = geom["coordinates"][0]
            if len(ring) >= 4:
                if abs(ring[0][0] - ring[-1][0]) < 1e-4 and abs(ring[0][1] - ring[-1][1]) < 1e-4:
                    ring = ring[:-1]
                add_way(ring, {"type": "curbstone", "subtype": props.get("ring", "outer")}, closed=True)
        elif lyr == "landmarks_3d" and geom.get("type") == "LineString":
            pts = geom.get("coordinates") or []
            if len(pts) >= 2:
                add_way(pts, {"type": "guard_rail"})

    sl_ways = [add_way(sp, {"type": "stop_line"}) for sp in lg.get("stop_lines", []) if len(sp) >= 2]
    reg_osm_ids: dict[str, str] = {}
    for reg in lg.get("regulatory_elements", []):
        ref_nid = add_node(
            reg["pos_local"],
            {"type": reg["subtype"], "subtype": reg["label"], "instance_id": str(reg.get("instance_id", ""))},
        )
        roid = str(rid_cnt); rid_cnt += 1
        rel = ET.SubElement(osm, "relation", id=roid, visible="true", version="1")
        ET.SubElement(rel, "member", type="node", ref=ref_nid, role="refers")
        sl_i = reg.get("stop_line_idx")
        if sl_i is not None and 0 <= sl_i < len(sl_ways):
            ET.SubElement(rel, "member", type="way", ref=sl_ways[sl_i], role="ref_line")
        ET.SubElement(rel, "tag", k="type", v="regulatory_element")
        ET.SubElement(rel, "tag", k="subtype", v=reg["subtype"])
        ET.SubElement(rel, "tag", k="label", v=reg["label"])
        reg_osm_ids[reg["id"]] = roid

    for ll in lg.get("lanelets", []):
        lb, rb, cl = ll.get("left_bound", []), ll.get("right_bound", []), ll.get("centerline", [])
        if len(lb) < 2 or len(rb) < 2 or len(cl) < 2:
            continue
        is_jct = bool(ll.get("is_junction", False))
        div_st = ll.get("divider_style", "dashed")
        lw_id = get_or_add_way(lb, {"type": "virtual" if is_jct else "line_thin", "subtype": "virtual" if is_jct else div_st})
        rw_id = get_or_add_way(rb, {"type": "virtual" if is_jct else "curbstone", "subtype": "virtual" if is_jct else "road_border"})
        cl_id = add_way(cl, {"type": "virtual", "subtype": "centerline"})
        loid = str(rid_cnt); rid_cnt += 1
        rel = ET.SubElement(osm, "relation", id=loid, visible="true", version="1")
        ET.SubElement(rel, "member", type="way", ref=lw_id, role="left")
        ET.SubElement(rel, "member", type="way", ref=rw_id, role="right")
        ET.SubElement(rel, "member", type="way", ref=cl_id, role="centerline")
        for rid in ll.get("reg_elements", []):
            if rid in reg_osm_ids:
                ET.SubElement(rel, "member", type="relation", ref=reg_osm_ids[rid], role="regulatory_element")
        ET.SubElement(rel, "tag", k="type", v="lanelet")
        ET.SubElement(rel, "tag", k="subtype", v="road")
        ET.SubElement(rel, "tag", k="location", v="urban")
        ET.SubElement(rel, "tag", k="one_way", v="yes")
        ET.SubElement(rel, "tag", k="speed_limit", v=str(ll.get("speed_limit_kmh", 50)))
        ET.SubElement(rel, "tag", k="lane_id", v=ll["id"])
        ET.SubElement(rel, "tag", k="direction", v=ll.get("direction", "ego_forward"))
        ET.SubElement(rel, "tag", k="is_junction", v="yes" if is_jct else "no")
        ET.SubElement(rel, "tag", k="bound_source", v=ll.get("bound_source", "vector_rebuilt"))

    ET.indent(osm, space="  ")
    ET.ElementTree(osm).write(path, encoding="utf-8", xml_declaration=True)
    return {"nodes": nid_cnt - 1, "ways": wid_cnt - 1, "relations": rid_cnt - 1}


def _main() -> None:
    """Offline rebuild of polished lane_graph & OSM from v2 cleaned hdmap_0003_polished.geojson."""
    root = Path("/home/phong/Data2/VAM/data/KITTI-360")
    seq = "2013_05_28_drive_0003_sync"
    vdir = Path("/home/phong/Data2/VAM/evidence/vector_map_0003")

    poses = {}
    for line in (root / "data_poses" / seq / "poses.txt").read_text().splitlines():
        v = line.split()
        if len(v) < 13:
            continue
        M = np.eye(4, dtype=np.float64)
        M[:3, :] = np.array([float(x) for x in v[1:13]], dtype=np.float64).reshape(3, 4)
        poses[int(v[0])] = M
    origin = poses[min(poses.keys())][:3, 3].copy()

    ox_files = sorted((root / "data_poses" / seq / "oxts" / "data").glob("*.txt"))
    ox = np.array([np.loadtxt(p) for p in ox_files], dtype=np.float64)
    er = 6378137.0
    scale = float(np.cos(np.deg2rad(float(ox[0, 0]))))
    mx = scale * er * np.deg2rad(ox[:, 1])
    my = scale * er * np.log(np.tan(np.deg2rad(90.0 + ox[:, 0]) / 2.0))
    fids = sorted(poses.keys())
    P = np.array([poses[f][:2, 3] for f in fids], dtype=np.float64)
    Q = np.column_stack([mx[fids], my[fids]])
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = qc - R @ pc

    def to_ll(wxy: np.ndarray) -> tuple[float, float]:
        mxy = R @ wxy + t
        lon = float(np.rad2deg(mxy[0] / (scale * er)))
        lat = float(np.rad2deg(2.0 * np.arctan(np.exp(mxy[1] / (scale * er))) - np.pi / 2.0))
        return lat, lon

    gj = json.loads((vdir / "hdmap_0003_polished.geojson").read_text(encoding="utf-8"))
    lg = rebuild_lanelets_from_vectors(gj["features"], poses, origin, seq=seq, version="polished")
    (vdir / "lane_graph_0003_polished.json").write_text(json.dumps(lg, separators=(",", ":")), encoding="utf-8")
    osm_stats = write_lanelet2_osm(
        vdir / "hdmap_0003_lanelet2_polished.osm",
        lg, gj["features"], to_ll, origin,
        generator="vector_to_lanelets.py",
    )
    print(f"Rebuilt polished lane_graph: {lg['n_lanelets']} lanelets, {lg['n_edges']} edges, {lg['n_regulatory_elements']} regs")
    print(f"Stats: {lg['stats_rebuild']} | OSM: {osm_stats}")


if __name__ == "__main__":
    _main()
