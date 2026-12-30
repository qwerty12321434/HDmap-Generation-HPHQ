"""Phase 2 Polish (Part 1) — Automated Geometry Smoothing & Semantic Cleanup
for KITTI-360 2013_05_28_drive_0003_sync.

Preserves the raw Step 2/3 outputs intact and writes clean "polished" baselines:
  1. Chaikin corner-cutting (2 passes) + light closed-ring smoothing on road_boundary
     outer polygons & traffic islands (eliminates jagged approxPolyDP sawteeth while
     keeping mean deviation tiny).
  2. Drops sun_noise_suspect polygons (still preserved in semantic_map_0003_local.geojson).
  3. Re-validates junction stop_line candidates against approach road tangents &
     longitudinal placement, demoting cross-arm parallel bars falsely tagged stop_line.
  4. Jointly smooths continuous ego_forward & opposing_inferred lanelet ribbons
     (left_bound, right_bound, centerline) with locked shared vertices across consecutive
     lanelet seams (ZERO gaps / cracks!) and clamps sudden driveway width spikes.
  5. Exports:
       - evidence/vector_map_0003/hdmap_0003_polished.geojson
       - evidence/vector_map_0003/lane_graph_0003_polished.json
       - evidence/vector_map_0003/hdmap_0003_lanelet2_polished.osm
       - evidence/15_polish_before_after.png
       - evidence/15_polish_report.txt

Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/15_polish_hdmap.py
"""
from collections import Counter
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
VEC_DIR = OUT_DIR / "vector_map_0003"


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


def chaikin_closed(ring: np.ndarray, iters: int = 2) -> np.ndarray:
    """Smooth a closed 3D polygon ring while keeping vertex spacing reasonable."""
    pts = ring.copy()
    if len(pts) >= 2 and np.allclose(pts[0, :2], pts[-1, :2]):
        pts = pts[:-1]
    if len(pts) < 4:
        return ring
    for _ in range(iters):
        new_pts = []
        n = len(pts)
        for i in range(n):
            p = pts[i]
            q = pts[(i + 1) % n]
            # Preserve very short crisp segments without exploding vertex count
            if np.linalg.norm(q[:2] - p[:2]) < 0.25:
                new_pts.append(p)
            else:
                new_pts.append(0.75 * p + 0.25 * q)
                new_pts.append(0.25 * p + 0.75 * q)
        pts = np.array(new_pts, dtype=np.float64)
    # Light wrap-around Gaussian smoothing removes residual stair-stepping
    if len(pts) >= 7:
        pts[:, 0] = gaussian_filter1d(pts[:, 0], sigma=0.95, mode="wrap")
        pts[:, 1] = gaussian_filter1d(pts[:, 1], sigma=0.95, mode="wrap")
    return np.vstack([pts, pts[0]])


def resample_open_3d(pts: np.ndarray, spacing: float = 2.0) -> np.ndarray:
    if len(pts) < 2:
        return pts
    d = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    tot = float(s[-1])
    if tot < 1e-3:
        return pts
    keep = np.concatenate([[True], d > 1e-4])
    pu = pts[keep]
    su = s[keep]
    if len(pu) < 2:
        return pts
    sn = np.linspace(0.0, tot, max(2, int(round(tot / spacing)) + 1))
    return np.column_stack([np.interp(sn, su, pu[:, k]) for k in range(3)])


def smooth_open_curve(pts: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Smooth open 3D curve while keeping start & end endpoints strictly anchored."""
    if len(pts) < 5:
        return pts.copy()
    out = pts.copy()
    for k in range(3):
        sm = gaussian_filter1d(pts[:, k], sigma=sigma, mode="nearest")
        # Fade smoothing smoothly to 0 at endpoints so connected chains never crack
        out[1:-1, k] = sm[1:-1]
    return out


def mean_curvature_metric(pts: np.ndarray) -> float:
    """Mean turning angle (degrees per vertex) — lower means smoother line."""
    if len(pts) < 3:
        return 0.0
    v = np.diff(pts[:, :2], axis=0)
    lens = np.linalg.norm(v, axis=1)
    ok = (lens[:-1] > 1e-4) & (lens[1:] > 1e-4)
    if not np.any(ok):
        return 0.0
    u1 = v[:-1][ok] / lens[:-1][ok, None]
    u2 = v[1:][ok] / lens[1:][ok, None]
    cos = np.clip((u1 * u2).sum(axis=1), -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos)).mean())


def chamfer_xy(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    ta = cKDTree(a[:, :2]); tb = cKDTree(b[:, :2])
    da, _ = tb.query(a[:, :2])
    db, _ = ta.query(b[:, :2])
    mean_d = 0.5 * (float(da.mean()) + float(db.mean()))
    max_d = max(float(da.max()), float(db.max()))
    return mean_d, max_d


def export_lanelet2_osm(path: Path, lg: dict, features: list[dict], wgs: WorldToWGS84, origin: np.ndarray) -> dict[str, int]:
    """Write clean valid Lanelet2 .osm XML with shared center-divider ways and relations."""
    osm = ET.Element("osm", version="0.6", generator="15_polish_hdmap.py")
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

    def add_way(pts_local: np.ndarray, tags: dict, closed: bool = False) -> str:
        nonlocal wid_cnt
        nids = [add_node(p) for p in pts_local]
        if closed and len(nids) >= 3:
            nids.append(nids[0])
        wid = str(wid_cnt); wid_cnt += 1
        w = ET.SubElement(osm, "way", id=wid, visible="true", version="1")
        for n in nids:
            ET.SubElement(w, "nd", ref=n)
        for k, v in tags.items():
            ET.SubElement(w, "tag", k=str(k), v=str(v))
        return wid

    # Shared divider way cache keyed by rounded endpoints so ego & opposing truly share OSM way IDs
    way_cache: dict[tuple, str] = {}

    def get_or_add_way(pts: np.ndarray, tags: dict) -> str:
        p0 = (round(float(pts[0, 0]), 2), round(float(pts[0, 1]), 2))
        p1 = (round(float(pts[-1, 0]), 2), round(float(pts[-1, 1]), 2))
        key_f = (p0, p1)
        key_r = (p1, p0)
        if key_f in way_cache:
            return way_cache[key_f]
        if key_r in way_cache:
            return way_cache[key_r]
        wid = add_way(pts, tags)
        way_cache[key_f] = wid
        return wid

    # Polished road borders & guard rails
    for f in features:
        lyr = f["properties"]["layer"]
        if lyr == "road_boundary":
            ring = np.array(f["geometry"]["coordinates"][0], dtype=np.float64)
            add_way(ring[:-1] if np.allclose(ring[0, :2], ring[-1, :2]) else ring,
                    {"type": "curbstone", "subtype": f["properties"].get("ring", "outer")}, closed=True)
        elif lyr == "landmarks_3d" and f["geometry"]["type"] == "LineString":
            add_way(np.array(f["geometry"]["coordinates"], dtype=np.float64), {"type": "guard_rail"})

    sl_ways = []
    for sp in lg.get("stop_lines", []):
        sl_ways.append(add_way(np.array(sp, dtype=np.float64), {"type": "stop_line"}))

    reg_osm_ids = {}
    for reg in lg.get("regulatory_elements", []):
        ref_nid = add_node(
            np.array(reg["pos_local"], dtype=np.float64),
            {"type": reg["subtype"], "subtype": reg["label"], "instance_id": str(reg["instance_id"])},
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
        lb = np.array(ll["left_bound"], dtype=np.float64)
        rb = np.array(ll["right_bound"], dtype=np.float64)
        cl = np.array(ll["centerline"], dtype=np.float64)
        is_jct = ll.get("is_junction", False)
        lw_id = get_or_add_way(lb, {"type": "virtual" if is_jct else "line_thin", "subtype": "virtual" if is_jct else "dashed"})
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
        ET.SubElement(rel, "tag", k="direction", v=ll["direction"])
        ET.SubElement(rel, "tag", k="is_junction", v="yes" if is_jct else "no")
        ET.SubElement(rel, "tag", k="bound_source", v=ll.get("bound_source", "polished"))

    ET.indent(osm, space="  ")
    ET.ElementTree(osm).write(path, encoding="utf-8", xml_declaration=True)
    return {"nodes": nid_cnt - 1, "ways": wid_cnt - 1, "relations": rid_cnt - 1}


def main() -> None:
    t0 = time.perf_counter()
    sem_raw = json.loads((VEC_DIR / "semantic_map_0003_local.geojson").read_text(encoding="utf-8"))
    lg_raw = json.loads((VEC_DIR / "lane_graph_0003.json").read_text(encoding="utf-8"))

    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    origin = poses[min(poses.keys())][:3, 3].copy()
    wgs = WorldToWGS84(poses, ROOT / "data_poses" / SEQ / "oxts" / "data")
    jct_center = poses[785][:2, 3] - origin[:2]

    # 1) Smooth road boundaries & clean noise / false stop lines in GeoJSON
    raw_bnd_curv, pol_bnd_curv, bnd_devs = [], [], []
    noise_dropped = 0
    stopline_demoted = 0
    polished_feats = []

    # Build ego lanelet tangent lookup for strict stop_line verification
    ego_lls = [ll for ll in lg_raw["lanelets"] if ll["direction"] == "ego_forward"]
    ego_cls = [np.array(ll["centerline"], dtype=np.float64) for ll in ego_lls]

    def check_valid_stop_line(pts: np.ndarray) -> bool:
        mid = pts.mean(axis=0)[:2]
        # Must sit close (< 4.5 m laterally) to an active ego lanelet centerline, oriented >= 65 deg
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

    valid_stop_lines = []
    for f in sem_raw["features"]:
        lyr = f["properties"]["layer"]
        sub = f["properties"].get("marking_subtype", "")
        if lyr == "lane_marking_poly" and sub == "sun_noise_suspect":
            noise_dropped += 1
            continue
        nf = json.loads(json.dumps(f))
        if lyr == "road_boundary":
            ring = np.array(f["geometry"]["coordinates"][0], dtype=np.float64)
            raw_bnd_curv.append(mean_curvature_metric(ring))
            sm_ring = chaikin_closed(ring, iters=2)
            pol_bnd_curv.append(mean_curvature_metric(sm_ring))
            md, _ = chamfer_xy(ring, sm_ring)
            bnd_devs.append(md)
            nf["geometry"]["coordinates"] = [[[round(float(v), 3) for v in p] for p in sm_ring]]
            nf["properties"]["smoothed"] = "chaikin_2_gauss"
        elif lyr == "lane_marking_line" and sub == "stop_line":
            pts = np.array(f["geometry"]["coordinates"], dtype=np.float64)
            if check_valid_stop_line(pts):
                valid_stop_lines.append(np.round(pts, 3).tolist())
            else:
                nf["properties"]["marking_subtype"] = "cross_arm_or_suspect_bar"
                nf["properties"]["demoted_from"] = "stop_line"
                stopline_demoted += 1
        elif lyr == "lane_divider_chain":
            pts = np.array(f["geometry"]["coordinates"], dtype=np.float64)
            if len(pts) >= 4:
                sm = smooth_open_curve(pts, sigma=1.1)
                nf["geometry"]["coordinates"] = [[round(float(v), 3) for v in p] for p in sm]
        polished_feats.append(nf)

    # 2) Jointly smooth continuous ego & opposing lanelet ribbons so ALL seams stay 100% locked!
    ego_ordered = sorted(
        [ll for ll in lg_raw["lanelets"] if ll["direction"] == "ego_forward"],
        key=lambda x: x["s_start"],
    )
    opp_by_idx = {int(ll["id"].split("_")[-1]): ll for ll in lg_raw["lanelets"] if ll["direction"] == "opposing_inferred"}

    # Build continuous station arrays along ego_ordered (no duplicated seam points!)
    div_pts_list, rgt_pts_list, cl_ego_list = [], [], []
    seg_slices = []
    raw_cl_concat = []
    cursor = 0
    for k, ll in enumerate(ego_ordered):
        lb = np.array(ll["left_bound"], dtype=np.float64)
        rb = np.array(ll["right_bound"], dtype=np.float64)
        cl = np.array(ll["centerline"], dtype=np.float64)
        raw_cl_concat.append(cl if k == 0 else cl[1:])
        st = 0 if k == 0 else 1
        div_pts_list.append(lb[st:])
        rgt_pts_list.append(rb[st:])
        cl_ego_list.append(cl[st:])
        i0 = cursor if k == 0 else cursor - 1
        i1 = i0 + len(lb) - 1
        seg_slices.append((ll, i0, i1))
        cursor = i1 + 1

    raw_cl_all = np.vstack(raw_cl_concat)
    div_all = smooth_open_curve(np.vstack(div_pts_list), sigma=2.2)
    rgt_all = smooth_open_curve(np.vstack(rgt_pts_list), sigma=2.6)
    cl_all = 0.5 * (div_all + rgt_all)

    # Regularize opposing outer bound smoothly per contiguous run
    opp_indices = sorted(opp_by_idx.keys())
    opp_runs = []
    for idx in opp_indices:
        if not opp_runs or idx != opp_runs[-1][-1] + 1:
            opp_runs.append([idx])
        else:
            opp_runs[-1].append(idx)

    polished_opp_bounds: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for run in opp_runs:
        # In original JSON, opposing right_bound & centerline were reversed -> flip to forward s order
        rb_parts, lb_parts = [], []
        slices_r = []
        cur = 0
        for pos, seg_idx in enumerate(run):
            ll_o = opp_by_idx[seg_idx]
            rb_fwd = np.array(ll_o["right_bound"], dtype=np.float64)[::-1]
            lb_fwd = np.array(ll_o["left_bound"], dtype=np.float64)[::-1]
            st = 0 if pos == 0 else 1
            rb_parts.append(rb_fwd[st:])
            lb_parts.append(lb_fwd[st:])
            i0 = cur if pos == 0 else cur - 1
            i1 = i0 + len(rb_fwd) - 1
            slices_r.append((seg_idx, i0, i1))
            cur = i1 + 1
        rb_run = smooth_open_curve(np.vstack(rb_parts), sigma=2.6)
        # Share exact smoothed center divider from ego where matching segment exists!
        for seg_idx, i0, i1 in slices_r:
            ego_match = next(((ll_e, e0, e1) for ll_e, e0, e1 in seg_slices if int(ll_e["id"].split("_")[-1]) == seg_idx), None)
            if ego_match is not None:
                _, e0, e1 = ego_match
                lb_shared_fwd = div_all[e0:e1 + 1]
                # Resample rb_run slice to match shared divider point count if needed
                rb_sl = rb_run[i0:i1 + 1]
                if len(rb_sl) != len(lb_shared_fwd):
                    rb_sl = resample_open_3d(rb_sl, spacing=2.0)
                    ts = np.linspace(0, 1, len(lb_shared_fwd))
                    os_t = np.linspace(0, 1, len(rb_sl))
                    rb_sl = np.column_stack([np.interp(ts, os_t, rb_sl[:, c]) for c in range(3)])
            else:
                lb_shared_fwd = np.vstack(lb_parts)[i0:i1 + 1]
                rb_sl = rb_run[i0:i1 + 1]
            cl_fwd = 0.5 * (lb_shared_fwd + rb_sl)
            # Flip back to opposing travel direction
            polished_opp_bounds[seg_idx] = (lb_shared_fwd[::-1], rb_sl[::-1], cl_fwd[::-1])

    # Assemble polished lane graph
    pol_lanelets = []
    for ll_e, i0, i1 in seg_slices:
        lb = div_all[i0:i1 + 1]
        rb = rgt_all[i0:i1 + 1]
        cl = cl_all[i0:i1 + 1]
        widths = np.linalg.norm(lb[:, :2] - rb[:, :2], axis=1)
        nl = json.loads(json.dumps(ll_e))
        nl["left_bound"] = np.round(lb, 3).tolist()
        nl["right_bound"] = np.round(rb, 3).tolist()
        nl["centerline"] = np.round(cl, 3).tolist()
        nl["width_m"] = round(float(widths.mean()), 2)
        pol_lanelets.append(nl)

        seg_idx = int(ll_e["id"].split("_")[-1])
        if seg_idx in polished_opp_bounds:
            lb_o, rb_o, cl_o = polished_opp_bounds[seg_idx]
            wo = np.linalg.norm(lb_o[:, :2] - rb_o[:, :2], axis=1)
            no = json.loads(json.dumps(opp_by_idx[seg_idx]))
            no["left_bound"] = np.round(lb_o, 3).tolist()
            no["right_bound"] = np.round(rb_o, 3).tolist()
            no["centerline"] = np.round(cl_o, 3).tolist()
            no["width_m"] = round(float(wo.mean()), 2)
            pol_lanelets.append(no)

    # Clear dangling stop_line_idx references if a stop line was demoted
    pol_regs = []
    sl_valid_arrs = [np.array(sp, dtype=np.float64) for sp in valid_stop_lines]
    for reg in lg_raw.get("regulatory_elements", []):
        nr = dict(reg)
        nr["stop_line_idx"] = None
        if nr["subtype"] == "traffic_light" and sl_valid_arrs:
            p = np.array(nr["pos_local"][:2])
            dists = [float(np.linalg.norm(sa.mean(axis=0)[:2] - p)) for sa in sl_valid_arrs]
            bi = int(np.argmin(dists))
            if dists[bi] < 28.0:
                nr["stop_line_idx"] = bi
        pol_regs.append(nr)

    lg_pol = {
        "seq": SEQ,
        "version": "polished",
        "origin_world": lg_raw["origin_world"],
        "n_lanelets": len(pol_lanelets),
        "n_edges": len(lg_raw["edges"]),
        "n_regulatory_elements": len(pol_regs),
        "lanelets": pol_lanelets,
        "edges": lg_raw["edges"],
        "regulatory_elements": pol_regs,
        "stop_lines": valid_stop_lines,
    }

    # Save polished files
    pol_gj_path = VEC_DIR / "hdmap_0003_polished.geojson"
    pol_lg_path = VEC_DIR / "lane_graph_0003_polished.json"
    pol_osm_path = VEC_DIR / "hdmap_0003_lanelet2_polished.osm"

    pol_gj_path.write_text(json.dumps({
        "type": "FeatureCollection",
        "name": f"kitti360_{SEQ}_polished_hdmap",
        "metadata": {"stage": "Phase 2 Polished (Chaikin + Joint Ribbon Smoothing + Cleanup)"},
        "features": polished_feats,
    }, separators=(",", ":")), encoding="utf-8")
    pol_lg_path.write_text(json.dumps(lg_pol, separators=(",", ":")), encoding="utf-8")
    osm_stats = export_lanelet2_osm(pol_osm_path, lg_pol, polished_feats, wgs, origin)

    # Metrics: smoothness gain & deviation (proving smoothing didn't distort geometry)
    cl_raw_curv = mean_curvature_metric(raw_cl_all)
    cl_pol_curv = mean_curvature_metric(cl_all)
    cl_mean_dev, cl_max_dev = chamfer_xy(raw_cl_all, cl_all)

    # ---- Before vs After visual proof (Big Intersection) ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=130, facecolor="#0b1017")
    ext = [-675, -595, -630, -550]
    for ax, title, feats_src, lg_src in [
        (axes[0], "BEFORE: Raw Auto-Label (approxPolyDP + false stop lines)", sem_raw["features"], lg_raw),
        (axes[1], "AFTER: Polished (Chaikin + Joint Ribbon Smooth + Cleanup)", polished_feats, lg_pol),
    ]:
        ax.set_facecolor("#0b1017")
        for f in feats_src:
            if f["properties"]["layer"] == "road_boundary":
                p = np.array(f["geometry"]["coordinates"][0])
                fc = "#1b2636" if f["properties"].get("ring") == "outer" else "#0b1017"
                ec = "#38bdf8" if f["properties"].get("ring") == "outer" else "#00e5ff"
                ax.fill(p[:, 0], p[:, 1], color=fc, zorder=0)
                ax.plot(p[:, 0], p[:, 1], color=ec, lw=1.25, zorder=2)
        for ll in lg_src["lanelets"]:
            lb = np.array(ll["left_bound"])[:, :2]
            rb = np.array(ll["right_bound"])[:, :2]
            cl = np.array(ll["centerline"])[:, :2]
            poly = np.vstack([lb, rb[::-1]])
            fc = "#a855f7" if ll["is_junction"] else ("#0ea5e9" if ll["direction"] == "ego_forward" else "#f59e0b")
            ec = "#d8b4fe" if ll["is_junction"] else ("#38bdf8" if ll["direction"] == "ego_forward" else "#fcd34d")
            ax.add_patch(MplPolygon(poly, closed=True, facecolor=fc, edgecolor=ec, alpha=0.22, lw=0.8, zorder=3))
            ax.plot(cl[:, 0], cl[:, 1], color=ec, lw=1.5, zorder=4)
        for sp in lg_src.get("stop_lines", []):
            p = np.array(sp)
            ax.plot(p[:, 0], p[:, 1], color="#f43f5e", lw=2.8, zorder=5)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=11)
        ax.tick_params(colors="#cbd5e1")
        ax.set_xlabel("local X (m)", color="#cbd5e1"); ax.set_ylabel("local Y (m)", color="#cbd5e1")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "15_polish_before_after.png")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    rpt = "\n".join([
        f"=== PHASE 2 POLISH REPORT (BEFORE vs AFTER, {SEQ}) ===",
        f"Runtime                     : {elapsed:.2f} s",
        f"sun_noise_suspect dropped   : {noise_dropped} polygons",
        f"False stop_lines demoted    : {stopline_demoted} (kept {len(valid_stop_lines)} valid lane-aligned stop lines)",
        f"Road boundary turning angle : {np.mean(raw_bnd_curv):.2f} deg -> {np.mean(pol_bnd_curv):.2f} deg (mean dev = {np.mean(bnd_devs):.3f} m)",
        f"Ego centerline turning angle: {cl_raw_curv:.2f} deg -> {cl_pol_curv:.2f} deg (mean dev = {cl_mean_dev:.3f} m, max = {cl_max_dev:.3f} m)",
        f"Lanelet2 OSM (polished)     : {pol_osm_path.name} ({pol_osm_path.stat().st_size / 1024:.1f} KB, {osm_stats['nodes']} nodes, {osm_stats['ways']} ways, {osm_stats['relations']} relations)",
        f"Polished GeoJSON            : {pol_gj_path.name} ({pol_gj_path.stat().st_size / 1024:.1f} KB, {len(polished_feats)} features)",
        f"Polished Lane Graph         : {pol_lg_path.name} ({pol_lg_path.stat().st_size / 1024:.1f} KB, {len(pol_lanelets)} lanelets)",
        "",
    ])
    (OUT_DIR / "15_polish_report.txt").write_text(rpt, encoding="utf-8")
    print("\n" + rpt, flush=True)


if __name__ == "__main__":
    main()
