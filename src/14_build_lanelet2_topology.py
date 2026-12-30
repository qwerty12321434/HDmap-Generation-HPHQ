"""Phase 2 (Step 3) — Lanelet2 Topology, Regulatory Elements & Lane Graph Builder
for KITTI-360 2013_05_28_drive_0003_sync.

Consumes evidence/vector_map_0003/semantic_map_0003_local.geojson (Step 2 output)
plus poses.txt / oxts for accurate WGS84 projection (RMSE=0.107 m).

Builds:
  1. Segmented Ego Lanelets (~25 m stations, marked junction_connector inside frame ~725..825):
       - Shared left_bound snapped to observed/shadow-healed lane_divider_chain when available,
         otherwise inferred from road_boundary midpoint.
       - right_bound snapped via lateral cross-section ray intersection with road_boundary.
  2. Opposing Lanelets (one_way=yes in reverse direction, Germany right-hand traffic):
       - Shares the EXACT same center divider way (reversed) as left_bound (true Lanelet2 topology!).
       - right_bound derived from the opposite outer road_boundary (only where road width >= 5.2 m).
  3. Regulatory Elements (<relation type="regulatory_element">):
       - Links traffic_light, front-facing traffic_sign (speed_limit_70/40/30, yield, warning...),
         and nearest stop_line to the approaching lanelet(s).
  4. Directed Lane Graph (lane_graph_0003.json):
       - Nodes = lanelets (centerline, bounds, width, speed_limit, bound_source, reg_elements)
       - Edges = successor / adjacent_opposite (left-shared)

Exports:
  - evidence/vector_map_0003/hdmap_0003_lanelet2_full.osm   (valid Lanelet2 XML with relations!)
  - evidence/vector_map_0003/lane_graph_0003.json           (graph for Planning / Phase 3 eval)
  - evidence/14_lanelet2_topology_overview.png
  - evidence/14_lanelet2_topology_junction.png
  - evidence/14_topology_report.txt

Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/14_build_lanelet2_topology.py
"""
from collections import Counter
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
VEC_DIR = OUT_DIR / "vector_map_0003"

SPEED_SIGN_MAP = {
    "speed_limit_30": 30,
    "speed_limit_40": 40,
    "speed_limit_70": 70,
}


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


class WorldToWGS84:
    def __init__(self, poses: dict[int, np.ndarray], oxts_dir: Path):
        self.er = 6378137.0
        ox_files = sorted(oxts_dir.glob("*.txt"))
        ox = np.array([np.loadtxt(p) for p in ox_files], dtype=np.float64)
        self.lat0 = float(ox[0, 0])
        self.scale = float(np.cos(np.deg2rad(self.lat0)))
        mx = self.scale * self.er * np.deg2rad(ox[:, 1])
        my = self.scale * self.er * np.log(np.tan(np.deg2rad(90.0 + ox[:, 0]) / 2.0))
        fids = sorted(poses.keys())
        P = np.array([poses[f][:2, 3] for f in fids], dtype=np.float64)
        Q = np.column_stack([mx[fids], my[fids]])
        pc, qc = P.mean(axis=0), Q.mean(axis=0)
        U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        self.R = R
        self.t = qc - R @ pc

    def to_latlon(self, world_xy: np.ndarray) -> tuple[float, float]:
        mxy = self.R @ world_xy + self.t
        lon = float(np.rad2deg(mxy[0] / (self.scale * self.er)))
        lat = float(np.rad2deg(2.0 * np.arctan(np.exp(mxy[1] / (self.scale * self.er))) - np.pi / 2.0))
        return lat, lon


def ray_segment_hit_t(o: np.ndarray, d: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    """Return distance t > 0 along ray (o + t*d) where it intersects segment (a, b)."""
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


def nearest_ray_hit(o: np.ndarray, d: np.ndarray, seg_list: list[tuple[np.ndarray, np.ndarray]], t_min: float, t_max: float) -> float | None:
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


def main() -> None:
    t0 = time.perf_counter()
    sem_path = VEC_DIR / "semantic_map_0003_local.geojson"
    data = json.loads(sem_path.read_text(encoding="utf-8"))
    feats = data["features"]

    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    fids = sorted(poses.keys())
    origin = poses[fids[0]][:3, 3].copy()
    wgs = WorldToWGS84(poses, ROOT / "data_poses" / SEQ / "oxts" / "data")
    jct_center = poses[785][:2, 3] - origin[:2]

    # Gather road boundary segments, divider segments, stop lines, landmarks, ego path
    border_segs = []
    for f in feats:
        if f["properties"]["layer"] == "road_boundary":
            ring = np.array(f["geometry"]["coordinates"][0], dtype=np.float64)[:, :2]
            for k in range(len(ring) - 1):
                border_segs.append((ring[k], ring[k + 1]))

    divider_segs = []
    divider_styles = []
    for f in feats:
        lyr = f["properties"]["layer"]
        sub = f["properties"].get("marking_subtype", "")
        if lyr == "lane_divider_chain" or (lyr == "lane_marking_line" and sub in ("lane_divider_solid", "lane_divider_dashed")):
            pts = np.array(f["geometry"]["coordinates"], dtype=np.float64)[:, :2]
            src = f["properties"].get("source", "observed")
            style = "solid" if "solid" in sub else "dashed"
            for k in range(len(pts) - 1):
                divider_segs.append((pts[k], pts[k + 1]))
                divider_styles.append((style, src))

    stop_lines = [f for f in feats if f["properties"].get("marking_subtype") == "stop_line"]
    traffic_lights = [f for f in feats if f["properties"]["layer"] == "landmarks_3d" and f["properties"].get("category") == "traffic_light"]
    traffic_signs = [f for f in feats if f["properties"]["layer"] == "landmarks_3d" and f["properties"].get("category") == "traffic_sign"]
    guard_rails = [f for f in feats if f["properties"]["layer"] == "landmarks_3d" and f["properties"].get("category") == "guard_rail"]

    # Sample ego path at 2.5 m arc-length stations (cover up to last valid semantic map frame ~1009)
    ego_raw = np.array([poses[f][:3, 3] - origin for f in fids if f <= 1012], dtype=np.float64)
    ds = np.linalg.norm(np.diff(ego_raw[:, :2], axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(ds)])
    s_new = np.arange(0.0, float(s_cum[-1]), 2.5)
    ego_pts = np.column_stack([np.interp(s_new, s_cum, ego_raw[:, k]) for k in range(3)])
    ego_z_road = ego_pts[:, 2] - 0.90  # ground/asphalt surface approx

    n_st = len(ego_pts)
    d_left_div = np.full(n_st, np.nan)
    d_left_brd = np.full(n_st, np.nan)
    d_right_brd = np.full(n_st, np.nan)
    div_hit_style = []
    fwd_arr = np.zeros((n_st, 2))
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
        fwd_arr[i] = fwd
        left_arr[i] = left
        p = ego_pts[i, :2]
        in_jct[i] = float(np.linalg.norm(p - jct_center)) < 27.0

        # Ray intersections for left/right road edges and left divider
        hit_r = nearest_ray_hit(p, -left, border_segs, 0.8, 7.5)
        hit_l = nearest_ray_hit(p, left, border_segs, 1.5, 11.5)
        hit_d = None
        hit_ds = ("dashed", "inferred")
        for (a, b), st in zip(divider_segs, divider_styles):
            tt = ray_segment_hit_t(p, left, a, b)
            if tt is not None and 0.9 <= tt <= 3.6:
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

    # Fill missing road edges by linear interpolation, fallback to typical German suburban width
    idx_all = np.arange(n_st)

    def fill_nan(arr, lo, hi, default_val):
        ok = np.isfinite(arr)
        if not ok.any():
            return np.full_like(arr, default_val)
        f = np.interp(idx_all, idx_all[ok], arr[ok])
        return smooth_1d(np.clip(f, lo, hi), k=5)

    r_off = fill_nan(d_right_brd, 1.2, 4.2, 1.9)
    l_brd_off = fill_nan(d_left_brd, 3.2, 10.5, 5.5)

    # For left divider: prefer observed/healed divider, else midpoint of total width capped [1.5..2.4]
    div_obs_mask = np.isfinite(d_left_div)
    l_div_raw = np.where(div_obs_mask, d_left_div, np.clip(0.5 * (l_brd_off - r_off), 1.55, 2.5))
    # Cap opposing edge at least 2.2m beyond divider for normal 2-lane roads
    l_div_off = smooth_1d(np.clip(l_div_raw, 1.35, 3.2), k=5)

    # Construct 3D boundary polylines along all stations
    right_outer = np.column_stack([ego_pts[:, :2] - r_off[:, None] * left_arr, ego_z_road])
    center_div = np.column_stack([ego_pts[:, :2] + l_div_off[:, None] * left_arr, ego_z_road])
    left_outer = np.column_stack([ego_pts[:, :2] + l_brd_off[:, None] * left_arr, ego_z_road])

    ego_center = np.column_stack([ego_pts[:, :2] + (0.5 * (l_div_off - r_off))[:, None] * left_arr, ego_z_road])
    opp_center = np.column_stack([ego_pts[:, :2] + (0.5 * (l_div_off + l_brd_off))[:, None] * left_arr, ego_z_road])

    # Segment into ~25 m Lanelets (10 stations = 25 m), forcing clean breaks at junction entry/exit
    chunk_breaks = [0]
    last = 0
    for i in range(1, n_st):
        if in_jct[i] != in_jct[i - 1] or (i - last >= 10):
            if i - last >= 3:
                chunk_breaks.append(i)
                last = i
    if chunk_breaks[-1] != n_st - 1:
        chunk_breaks.append(n_st - 1)

    # Propagate active speed limit along ego corridor from QA-verified/observed signs
    sign_events = []
    for s in traffic_signs:
        lbl = s["properties"].get("qa_verified_label") or s["properties"].get("landmark_subtype", "")
        if lbl in SPEED_SIGN_MAP:
            sp_xy = np.array(s["geometry"]["coordinates"][:2])
            dists = np.linalg.norm(ego_pts[:, :2] - sp_xy, axis=1)
            si = int(dists.argmin())
            if dists[si] < 16.0:
                sign_events.append((si, SPEED_SIGN_MAP[lbl], s["properties"]["instance_id"]))
    sign_events.sort()
    speed_at_st = np.full(n_st, 50, dtype=int)  # German urban default 50 km/h
    for si, spd, _ in sign_events:
        speed_at_st[si:] = spd

    lanelets = []
    shared_ways = {}  # key -> {"pts": array, "tags": dict}
    ego_ll_ids = []
    opp_ll_ids = []

    for seg_idx in range(len(chunk_breaks) - 1):
        i0, i1 = chunk_breaks[seg_idx], chunk_breaks[seg_idx + 1]
        is_jct = bool(in_jct[i0:i1 + 1].mean() >= 0.5)
        obs_frac = float(div_obs_mask[i0:i1 + 1].mean())
        styles_in = [div_hit_style[k][0] for k in range(i0, i1 + 1) if div_obs_mask[k]]
        div_style = "solid" if (styles_in and styles_in.count("solid") > styles_in.count("dashed")) else "dashed"
        bound_src = "observed_divider" if obs_frac >= 0.35 else ("virtual_junction" if is_jct else "inferred_from_road_boundary")
        spd = int(np.median(speed_at_st[i0:i1 + 1]))

        w_div_key = f"div_{seg_idx}"
        w_right_key = f"rgt_{seg_idx}"
        shared_ways[w_div_key] = {
            "pts": center_div[i0:i1 + 1],
            "tags": {
                "type": "virtual" if is_jct else "line_thin",
                "subtype": "virtual" if is_jct else div_style,
                "bound_source": bound_src,
            },
        }
        shared_ways[w_right_key] = {
            "pts": right_outer[i0:i1 + 1],
            "tags": {"type": "virtual" if is_jct else "curbstone", "subtype": "virtual" if is_jct else "road_border"},
        }

        lid_ego = f"ll_ego_{seg_idx}"
        ego_w = float(np.mean(l_div_off[i0:i1 + 1] + r_off[i0:i1 + 1]))
        lanelets.append({
            "id": lid_ego,
            "direction": "ego_forward",
            "is_junction": is_jct,
            "s_start": round(float(s_new[i0]), 1),
            "s_end": round(float(s_new[i1]), 1),
            "width_m": round(ego_w, 2),
            "speed_limit_kmh": spd,
            "bound_source": bound_src,
            "left_way": w_div_key,
            "left_rev": False,
            "right_way": w_right_key,
            "right_rev": False,
            "centerline": ego_center[i0:i1 + 1],
            "reg_elements": [],
            "predecessors": [],
            "successors": [],
            "adjacent_opposite": None,
        })
        ego_ll_ids.append(lid_ego)

        # Opposing lanelet (shares the EXACT reversed center divider as its left_bound!)
        opp_w = float(np.mean(l_brd_off[i0:i1 + 1] - l_div_off[i0:i1 + 1]))
        if (not is_jct) and opp_w >= 2.2:
            w_opp_r_key = f"opp_rgt_{seg_idx}"
            shared_ways[w_opp_r_key] = {
                "pts": left_outer[i0:i1 + 1][::-1],  # oriented in opposing travel direction!
                "tags": {"type": "curbstone", "subtype": "road_border"},
            }
            lid_opp = f"ll_opp_{seg_idx}"
            lanelets.append({
                "id": lid_opp,
                "direction": "opposing_inferred",
                "is_junction": False,
                "s_start": round(float(s_new[i0]), 1),
                "s_end": round(float(s_new[i1]), 1),
                "width_m": round(opp_w, 2),
                "speed_limit_kmh": 50,
                "bound_source": bound_src,
                "left_way": w_div_key,     # SHARED divider way!
                "left_rev": True,
                "right_way": w_opp_r_key,
                "right_rev": False,
                "centerline": opp_center[i0:i1 + 1][::-1],
                "reg_elements": [],
                "predecessors": [],
                "successors": [],
                "adjacent_opposite": lid_ego,
            })
            lanelets[-2]["adjacent_opposite"] = lid_opp
            opp_ll_ids.append(lid_opp)

    # Link directed successor/predecessor topology edges
    ll_by_id = {ll["id"]: ll for ll in lanelets}
    for k in range(len(ego_ll_ids) - 1):
        a, b = ll_by_id[ego_ll_ids[k]], ll_by_id[ego_ll_ids[k + 1]]
        a["successors"].append(b["id"])
        b["predecessors"].append(a["id"])
    # Link opposing lanelets in reverse travel order (where consecutive segments exist)
    opp_segs = sorted([(int(lid.split("_")[-1]), lid) for lid in opp_ll_ids], reverse=True)
    for k in range(len(opp_segs) - 1):
        idx_a, lid_a = opp_segs[k]
        idx_b, lid_b = opp_segs[k + 1]
        if idx_a - idx_b == 1:
            ll_by_id[lid_a]["successors"].append(lid_b)
            ll_by_id[lid_b]["predecessors"].append(lid_a)

    # Attach Regulatory Elements (traffic lights, front-facing signs, stop lines) to nearest approaching ego lanelet
    reg_elements = []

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

    # Pre-index stop lines for ref_line linking
    stop_line_pts = [np.array(sl["geometry"]["coordinates"], dtype=np.float64) for sl in stop_lines]

    for tl in traffic_lights:
        lbl = tl["properties"].get("qa_verified_label") or tl["properties"].get("landmark_subtype", "traffic_light")
        if lbl == "side_or_back_facing":
            continue
        p = np.array(tl["geometry"]["coordinates"], dtype=np.float64)
        lid = attach_to_ego_lanelet(p[:2], max_lat=22.0)
        if lid is None:
            continue
        # Nearest stop line within 28 m
        sl_ref = None
        best_sd = 999.0
        for idx_s, spts in enumerate(stop_line_pts):
            d = float(np.linalg.norm(spts.mean(axis=0)[:2] - p[:2]))
            if d < best_sd and d < 28.0:
                best_sd = d
                sl_ref = idx_s
        rid = f"reg_tl_{tl['properties']['instance_id']}"
        reg_elements.append({
            "id": rid, "subtype": "traffic_light", "label": lbl,
            "instance_id": tl["properties"]["instance_id"],
            "pos_local": [round(float(v), 3) for v in p],
            "lanelet_id": lid, "stop_line_idx": sl_ref,
        })
        ll_by_id[lid]["reg_elements"].append(rid)

    for ts in traffic_signs:
        lbl = ts["properties"].get("qa_verified_label") or ts["properties"].get("landmark_subtype", "unclassified")
        if lbl in ("back_facing", "unclassified_or_backfacing", "not_visible_in_cam0", "unclassified_tiny"):
            continue
        p = np.array(ts["geometry"]["coordinates"], dtype=np.float64)
        lid = attach_to_ego_lanelet(p[:2], max_lat=15.0)
        if lid is None:
            continue
        rid = f"reg_sign_{ts['properties']['instance_id']}"
        reg_elements.append({
            "id": rid, "subtype": "traffic_sign", "label": lbl,
            "instance_id": ts["properties"]["instance_id"],
            "pos_local": [round(float(v), 3) for v in p],
            "lanelet_id": lid, "stop_line_idx": None,
        })
        ll_by_id[lid]["reg_elements"].append(rid)

    # ---- Export valid Lanelet2 OSM XML with shared ways & <relation type="lanelet"> + regulatory_element ----
    osm = ET.Element("osm", version="0.6", generator="14_build_lanelet2_topology.py")
    nid_cnt = 1
    wid_cnt = 1
    rid_cnt = 1

    def add_node(pt_local: np.ndarray, tags: dict | None = None) -> str:
        nonlocal nid_cnt
        lat, lon = wgs.to_latlon(pt_local[:2] + origin[:2])
        nid = str(nid_cnt); nid_cnt += 1
        nd = ET.SubElement(osm, "node", id=nid, lat=f"{lat:.8f}", lon=f"{lon:.8f}", visible="true", version="1")
        ET.SubElement(nd, "tag", k="local_x", v=f"{pt_local[0]:.3f}")
        ET.SubElement(nd, "tag", k="local_y", v=f"{pt_local[1]:.3f}")
        ET.SubElement(nd, "tag", k="ele", v=f"{pt_local[2]:.3f}")
        if tags:
            for k, v in tags.items():
                ET.SubElement(nd, "tag", k=str(k), v=str(v))
        return nid

    def add_way(pts_local: np.ndarray, tags: dict) -> str:
        nonlocal wid_cnt
        # Reuse endpoint nodes only inside way; Lanelet2 readers match shared ways by way id
        nids = [add_node(p) for p in pts_local]
        wid = str(wid_cnt); wid_cnt += 1
        w = ET.SubElement(osm, "way", id=wid, visible="true", version="1")
        for n in nids:
            ET.SubElement(w, "nd", ref=n)
        for k, v in tags.items():
            ET.SubElement(w, "tag", k=str(k), v=str(v))
        return wid

    way_osm_ids = {}
    for wk, wobj in shared_ways.items():
        way_osm_ids[wk] = add_way(wobj["pts"], wobj["tags"])

    sl_osm_ids = {}
    for idx_s, spts in enumerate(stop_line_pts):
        sl_osm_ids[idx_s] = add_way(spts, {"type": "stop_line", "layer": "stop_line"})

    for gr in guard_rails:
        pts_g = np.array(gr["geometry"]["coordinates"], dtype=np.float64)
        add_way(pts_g, {"type": "guard_rail"})

    # Regulatory element relations
    reg_osm_ids = {}
    for reg in reg_elements:
        ref_nid = add_node(
            np.array(reg["pos_local"]),
            {"type": reg["subtype"], "subtype": reg["label"], "instance_id": str(reg["instance_id"])},
        )
        roid = str(rid_cnt); rid_cnt += 1
        rel = ET.SubElement(osm, "relation", id=roid, visible="true", version="1")
        ET.SubElement(rel, "member", type="node", ref=ref_nid, role="refers")
        if reg["stop_line_idx"] is not None and reg["stop_line_idx"] in sl_osm_ids:
            ET.SubElement(rel, "member", type="way", ref=sl_osm_ids[reg["stop_line_idx"]], role="ref_line")
        ET.SubElement(rel, "tag", k="type", v="regulatory_element")
        ET.SubElement(rel, "tag", k="subtype", v=reg["subtype"])
        ET.SubElement(rel, "tag", k="label", v=reg["label"])
        reg_osm_ids[reg["id"]] = roid

    # Lanelet relations (left, right, centerline, regulatory_element!)
    for ll in lanelets:
        cl_wid = add_way(ll["centerline"], {"type": "virtual", "subtype": "centerline"})
        loid = str(rid_cnt); rid_cnt += 1
        rel = ET.SubElement(osm, "relation", id=loid, visible="true", version="1")
        ET.SubElement(rel, "member", type="way", ref=way_osm_ids[ll["left_way"]], role="left")
        ET.SubElement(rel, "member", type="way", ref=way_osm_ids[ll["right_way"]], role="right")
        ET.SubElement(rel, "member", type="way", ref=cl_wid, role="centerline")
        for r_id in ll["reg_elements"]:
            if r_id in reg_osm_ids:
                ET.SubElement(rel, "member", type="relation", ref=reg_osm_ids[r_id], role="regulatory_element")
        ET.SubElement(rel, "tag", k="type", v="lanelet")
        ET.SubElement(rel, "tag", k="subtype", v="road")
        ET.SubElement(rel, "tag", k="location", v="urban")
        ET.SubElement(rel, "tag", k="one_way", v="yes")
        ET.SubElement(rel, "tag", k="speed_limit", v=str(ll["speed_limit_kmh"]))
        ET.SubElement(rel, "tag", k="lane_id", v=ll["id"])
        ET.SubElement(rel, "tag", k="direction", v=ll["direction"])
        ET.SubElement(rel, "tag", k="is_junction", v="yes" if ll["is_junction"] else "no")
        ET.SubElement(rel, "tag", k="bound_source", v=ll["bound_source"])

    osm_out = VEC_DIR / "hdmap_0003_lanelet2_full.osm"
    ET.indent(osm, space="  ")
    ET.ElementTree(osm).write(osm_out, encoding="utf-8", xml_declaration=True)

    # ---- Export Lane Graph JSON (for Planning / Viewer / Phase 3 eval) ----
    graph_nodes = []
    graph_edges = []
    for ll in lanelets:
        lw_pts = shared_ways[ll["left_way"]]["pts"]
        rw_pts = shared_ways[ll["right_way"]]["pts"]
        if ll["left_rev"]:
            lw_pts = lw_pts[::-1]
        if ll["right_rev"]:
            rw_pts = rw_pts[::-1]
        graph_nodes.append({
            "id": ll["id"],
            "direction": ll["direction"],
            "is_junction": ll["is_junction"],
            "s_start": ll["s_start"],
            "s_end": ll["s_end"],
            "width_m": ll["width_m"],
            "speed_limit_kmh": ll["speed_limit_kmh"],
            "bound_source": ll["bound_source"],
            "centerline": np.round(ll["centerline"], 3).tolist(),
            "left_bound": np.round(lw_pts, 3).tolist(),
            "right_bound": np.round(rw_pts, 3).tolist(),
            "reg_elements": ll["reg_elements"],
            "predecessors": ll["predecessors"],
            "successors": ll["successors"],
            "adjacent_opposite": ll["adjacent_opposite"],
        })
        for nxt in ll["successors"]:
            graph_edges.append({"from": ll["id"], "to": nxt, "type": "successor"})
        if ll["adjacent_opposite"] is not None:
            graph_edges.append({"from": ll["id"], "to": ll["adjacent_opposite"], "type": "adjacent_opposite"})

    graph_out = VEC_DIR / "lane_graph_0003.json"
    graph_out.write_text(json.dumps({
        "seq": SEQ,
        "origin_world": np.round(origin, 3).tolist(),
        "n_lanelets": len(graph_nodes),
        "n_edges": len(graph_edges),
        "n_regulatory_elements": len(reg_elements),
        "lanelets": graph_nodes,
        "edges": graph_edges,
        "regulatory_elements": reg_elements,
        "stop_lines": [np.round(sp, 3).tolist() for sp in stop_line_pts],
    }, separators=(",", ":")), encoding="utf-8")

    # ---- Verification figures (Overview + Big Intersection Zoom) ----
    def plot_topology(ax, xlim=None, ylim=None, title=""):
        ax.set_facecolor("#0b1017")
        for f in feats:
            if f["properties"]["layer"] == "road_boundary":
                p = np.array(f["geometry"]["coordinates"][0])
                col = "#1e293b" if f["properties"].get("ring") == "outer" else "#0b1017"
                ax.fill(p[:, 0], p[:, 1], color=col, alpha=0.85, zorder=0)
                ax.plot(p[:, 0], p[:, 1], color="#475569", lw=0.8, zorder=1)
        for ll in graph_nodes:
            lb = np.array(ll["left_bound"])[:, :2]
            rb = np.array(ll["right_bound"])[:, :2]
            poly = np.vstack([lb, rb[::-1]])
            if ll["is_junction"]:
                fc, ec = "#a855f7", "#d8b4fe"
            elif ll["direction"] == "ego_forward":
                fc, ec = "#0ea5e9", "#38bdf8"
            else:
                fc, ec = "#f59e0b", "#fcd34d"
            ax.add_patch(MplPolygon(poly, closed=True, facecolor=fc, edgecolor=ec, alpha=0.22, lw=0.7, zorder=2))
            cl = np.array(ll["centerline"])[:, :2]
            ax.plot(cl[:, 0], cl[:, 1], color=ec, lw=1.2, zorder=3)
            # Draw directional arrow mid-lanelet
            mid_i = len(cl) // 2
            if mid_i < len(cl) - 1:
                ax.annotate("", xy=cl[mid_i + 1], xytext=cl[mid_i],
                            arrowprops=dict(arrowstyle="->", color=ec, lw=1.3), zorder=4)
        for sp in stop_line_pts:
            ax.plot(sp[:, 0], sp[:, 1], color="#f43f5e", lw=2.2, zorder=5)
        for reg in reg_elements:
            p = reg["pos_local"]
            col = "#22c55e" if reg["subtype"] == "traffic_light" else "#ef4444"
            ax.scatter([p[0]], [p[1]], s=34, c=col, edgecolors="white", lw=0.5, zorder=6)
            ll_c = next(n for n in graph_nodes if n["id"] == reg["lanelet_id"])
            cm = np.array(ll_c["centerline"]).mean(axis=0)
            ax.plot([p[0], cm[0]], [p[1], cm[1]], color=col, ls=":", lw=0.9, alpha=0.75, zorder=5)
        if xlim and ylim:
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=11)
        ax.tick_params(colors="#cbd5e1")
        ax.set_xlabel("local X (m)", color="#cbd5e1"); ax.set_ylabel("local Y (m)", color="#cbd5e1")

    fig, ax = plt.subplots(figsize=(10.5, 12.5), dpi=130, facecolor="#0b1017")
    plot_topology(ax, title=f"KITTI-360 ({SEQ}) — Lanelet2 Topology ({len(lanelets)} lanelets, {len(reg_elements)} reg_elements)")
    # Custom legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#0ea5e9", edgecolor="#38bdf8", alpha=0.5, label=f"ego_forward ({len(ego_ll_ids)})"),
        Patch(facecolor="#f59e0b", edgecolor="#fcd34d", alpha=0.5, label=f"opposing_inferred ({len(opp_ll_ids)})"),
        Patch(facecolor="#a855f7", edgecolor="#d8b4fe", alpha=0.5, label="junction_connector"),
        Patch(facecolor="#f43f5e", label=f"stop_line ({len(stop_line_pts)})"),
        Patch(facecolor="#22c55e", label="traffic_light link"),
        Patch(facecolor="#ef4444", label="traffic_sign link"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, facecolor="#111827", edgecolor="#334155", labelcolor="#f1f5f9")
    plt.tight_layout(); plt.savefig(OUT_DIR / "14_lanelet2_topology_overview.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 9.5), dpi=130, facecolor="#0b1017")
    plot_topology(ax, xlim=(-675, -595), ylim=(-630, -550), title="Big Intersection — Lanelets, Stop Lines & Regulatory Element Links")
    plt.tight_layout(); plt.savefig(OUT_DIR / "14_lanelet2_topology_junction.png"); plt.close(fig)

    # ---- Report ----
    src_counts = Counter(ll["bound_source"] for ll in lanelets)
    reg_counts = Counter(r["label"] for r in reg_elements)
    elapsed = time.perf_counter() - t0
    rpt = "\n".join([
        f"=== PHASE 2 STEP 3: LANELET2 TOPOLOGY REPORT ({SEQ}) ===",
        f"Runtime                : {elapsed:.2f} s",
        f"Lanelets total         : {len(lanelets)} ({len(ego_ll_ids)} ego_forward + {len(opp_ll_ids)} opposing_inferred)",
        f"  - junction connectors: {sum(1 for ll in lanelets if ll['is_junction'])}",
        f"Graph edges            : {len(graph_edges)} (successor + adjacent_opposite)",
        f"Shared boundary ways   : {len(shared_ways)}",
        f"Stop lines linked      : {len(stop_line_pts)}",
        f"Regulatory elements    : {len(reg_elements)}",
        *[f"  - {k:26s}: {v}" for k, v in sorted(reg_counts.items())],
        "",
        "--- Center Divider Boundary Source Breakdown ---",
        *[f"  - {k:28s}: {v}" for k, v in sorted(src_counts.items())],
        "",
        "--- Exported Files ---",
        f"Lanelet2 OSM (full)    : {osm_out.name} ({osm_out.stat().st_size / 1024:.1f} KB, {nid_cnt-1} nodes, {wid_cnt-1} ways, {rid_cnt-1} relations)",
        f"Lane Graph JSON        : {graph_out.name} ({graph_out.stat().st_size / 1024:.1f} KB)",
        "",
        "--- Honest Assumptions & Limitations ---",
        "1. Opposing lanelets are inferred along the main 2-lane corridor sharing the center divider; side arms not traversed by the mapping car are not yet populated.",
        "2. Inside the big intersection, only the ego traversal connector is generated automatically (other turning movements require manual/multi-trip traces).",
        "3. Speed limits propagate from visually QA-verified speed_limit signs (70 -> 40 -> 30) with German urban default 50 km/h before the first sign.",
        "4. Lanelet XML follows Lanelet2 relation/role schema (left, right, centerline, regulatory_element); verify in JOSM/Autoware lanelet2_io before vehicle deployment.",
        "",
    ])
    (OUT_DIR / "14_topology_report.txt").write_text(rpt, encoding="utf-8")
    print("\n" + rpt, flush=True)


if __name__ == "__main__":
    main()
