"""Lightweight local web viewer for exploring KITTI-360 (2013_05_28_drive_0003_sync).
CPU-only, low RAM (reads one frame on demand from disk), offline-ready (zero CDN deps).
Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/kitti360_viewer/app.py
Then open: http://127.0.0.1:8765
"""
from datetime import datetime
import gc
from io import BytesIO
import json
from pathlib import Path
import re
import resource
import sys
import threading
import time
import xml.etree.ElementTree as ET

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from vector_to_lanelets import rebuild_lanelets_from_vectors, write_lanelet2_osm

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import open3d as o3d
from flask import Flask, Response, jsonify, render_template, request, send_file

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
EVIDENCE = Path("/home/phong/Data2/VAM/evidence")
SEQ = "2013_05_28_drive_0003_sync"

KITTI360_LABELS = {
    0: "unlabeled", 1: "ego vehicle", 2: "rectification border", 3: "out of roi",
    4: "static", 5: "dynamic", 6: "ground", 7: "road", 8: "sidewalk", 9: "parking",
    10: "rail track", 11: "building", 12: "wall", 13: "fence", 14: "guard rail",
    15: "bridge", 16: "tunnel", 17: "pole", 18: "polegroup", 19: "traffic light",
    20: "traffic sign", 21: "vegetation", 22: "terrain", 23: "sky", 24: "person",
    25: "rider", 26: "car", 27: "truck", 28: "bus", 29: "caravan", 30: "trailer",
    31: "train", 32: "motorcycle", 33: "bicycle", 34: "garage", 35: "gate",
    36: "stop", 37: "smallpole", 38: "lamp", 39: "trash bin", 40: "vending machine",
    41: "box", 42: "unknown construction", 43: "unknown vehicle", 44: "unknown object",
}

POSMODE_MAP = {0: "None", 1: "Fixed", 2: "SPS", 3: "SBAS", 4: "DGPS", 5: "RTK Float", 6: "RTK Integer"}


def parse_ts_file(path: Path):
    strs, secs = [], []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        strs.append(s)
        d_part, t_part = s.split(" ")
        hms, frac = t_part.split(".")
        ns = int(frac.ljust(9, "0")[:9])
        dt = datetime.strptime(f"{d_part} {hms}", "%Y-%m-%d %H:%M:%S")
        secs.append(dt.timestamp() + ns * 1e-9)
    return strs, np.array(secs, dtype=np.float64)


def load_mat34(path: Path) -> np.ndarray:
    vals = [float(x) for x in path.read_text().strip().split()]
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.array(vals, dtype=np.float64).reshape(3, 4)
    return M


def load_cam_to_pose(path: Path) -> dict[str, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        p = line.strip().split()
        if not p:
            continue
        M = np.eye(4, dtype=np.float64)
        M[:3, :] = np.array([float(x) for x in p[1:]], dtype=np.float64).reshape(3, 4)
        out[p[0].rstrip(":")] = M
    return out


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
    out = {}
    for line in path.read_text().splitlines():
        vals = line.split()
        if len(vals) < 13:
            continue
        idx = int(vals[0])
        M = np.eye(4, dtype=np.float64)
        M[:3, :] = np.array([float(x) for x in vals[1:13]], dtype=np.float64).reshape(3, 4)
        out[idx] = M
    return out


def parse_opencv_mat(elem: ET.Element) -> np.ndarray:
    r = int(elem.findtext("rows"))
    c = int(elem.findtext("cols"))
    return np.array([float(x) for x in elem.findtext("data").split()], dtype=np.float64).reshape(r, c)


def load_static_bboxes(xml_path: Path):
    tree = ET.parse(xml_path)
    objs = []
    for child in tree.getroot():
        if child.findtext("dynamic") != "0":
            continue
        lbl = child.findtext("label")
        if not lbl:
            continue
        T = parse_opencv_mat(child.find("transform"))
        V = parse_opencv_mat(child.find("vertices"))
        Vh = np.hstack([V, np.ones((len(V), 1))])
        Vw = (T @ Vh.T).T[:, :3]
        # Store 2D convex-ish XY footprint via centroid-angle sort of top/bottom corners
        pts2 = Vw[:, :2]
        c = pts2.mean(axis=0)
        angles = np.arctan2(pts2[:, 1] - c[1], pts2[:, 0] - c[0])
        order = np.argsort(angles)
        # Keep unique hull points approximately (4 corners)
        hull = cv2.convexHull(pts2.astype(np.float32)).reshape(-1, 2)
        objs.append({
            "label": lbl,
            "center": T[:3, 3].tolist(),
            "footprint": hull.tolist(),
        })
    return objs


def latlon_to_mercator(lat: np.ndarray, lon: np.ndarray, alt: np.ndarray):
    er = 6378137.0
    scale = np.cos(lat[0] * np.pi / 180.0)
    x = scale * er * np.deg2rad(lon)
    y = scale * er * np.log(np.tan(np.deg2rad(90.0 + lat) / 2.0))
    return x - x[0], y - y[0], alt - alt[0]


# ---- Preload small metadata tables (~4 MB RAM total) ----
print("Loading KITTI-360 metadata tables...", flush=True)
TS_STR, TS_SEC = {}, {}
for name, rel in [
    ("image_00", ROOT / "data_2d_raw" / SEQ / "image_00" / "timestamps.txt"),
    ("image_01", ROOT / "data_2d_raw" / SEQ / "image_01" / "timestamps.txt"),
    ("image_02", ROOT / "data_2d_raw" / SEQ / "image_02" / "timestamps.txt"),
    ("image_03", ROOT / "data_2d_raw" / SEQ / "image_03" / "timestamps.txt"),
    ("velodyne", ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "timestamps.txt"),
    ("oxts", ROOT / "data_poses" / SEQ / "oxts" / "timestamps.txt"),
]:
    if rel.is_file():
        TS_STR[name], TS_SEC[name] = parse_ts_file(rel)

N_FRAMES = len(TS_STR["image_00"])
CAM_TO_POSE = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt")
T_CAM0_TO_VELO = load_mat34(ROOT / "calibration" / "calib_cam_to_velo.txt")
T_VELO_TO_CAM0 = np.linalg.inv(T_CAM0_TO_VELO)
T_VELO_TO_POSE = CAM_TO_POSE["image_00"] @ T_VELO_TO_CAM0
PERSP = load_perspective(ROOT / "calibration" / "perspective.txt")
R_RECT_00 = np.eye(4, dtype=np.float64)
R_RECT_00[:3, :3] = PERSP["R_rect_00"].reshape(3, 3)
P_RECT_00 = PERSP["P_rect_00"].reshape(3, 4)
P_RECT_01 = PERSP["P_RECT_01".lower()].reshape(3, 4) if "p_rect_01" in PERSP else PERSP["P_rect_01"].reshape(3, 4)


def _parse_mei_yaml(path: Path) -> dict | None:
    if not path.is_file():
        return None
    txt = path.read_text(encoding="utf-8")
    out = {}
    for k in ("image_width", "image_height", "xi", "k1", "k2", "p1", "p2", "gamma1", "gamma2", "u0", "v0"):
        m = re.search(rf"{k}:\s*([0-9eE+\-\.]+)", txt)
        if not m:
            return None
        out[k] = float(m.group(1))
    return out


MEI_CAMS = {
    name: _parse_mei_yaml(ROOT / "calibration" / f"{name}.yaml")
    for name in ("image_02", "image_03")
}


def mei_project(p_cam: np.ndarray, c: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MEI omnidirectional forward projection: (N,3) camera pts -> (u, v, valid)."""
    if len(p_cam) == 0:
        z0 = np.zeros(0, dtype=np.float64)
        return z0, z0, np.zeros(0, dtype=bool)
    r = np.linalg.norm(p_cam, axis=1)
    ok = r > 0.2
    xs = np.zeros(len(p_cam), dtype=np.float64)
    ys = np.zeros(len(p_cam), dtype=np.float64)
    zs = np.zeros(len(p_cam), dtype=np.float64)
    xs[ok] = p_cam[ok, 0] / r[ok]
    ys[ok] = p_cam[ok, 1] / r[ok]
    zs[ok] = p_cam[ok, 2] / r[ok]
    denom = zs + c["xi"]
    ok &= (denom > 0.1) & (zs > -0.25)
    mx = np.zeros(len(p_cam), dtype=np.float64)
    my = np.zeros(len(p_cam), dtype=np.float64)
    mx[ok] = xs[ok] / denom[ok]
    my[ok] = ys[ok] / denom[ok]
    r2 = mx * mx + my * my
    rad = 1.0 + c["k1"] * r2 + c["k2"] * r2 * r2
    mxd = mx * rad + 2.0 * c["p1"] * mx * my + c["p2"] * (r2 + 2.0 * mx * mx)
    myd = my * rad + c["p1"] * (r2 + 2.0 * my * my) + 2.0 * c["p2"] * mx * my
    u = c["gamma1"] * mxd + c["u0"]
    v = c["gamma2"] * myd + c["v0"]
    ok &= (u >= 0.0) & (u < c["image_width"]) & (v >= 0.0) & (v < c["image_height"])
    return u, v, ok


def mei_unproject(u: np.ndarray, v: np.ndarray, c: dict) -> tuple[np.ndarray, np.ndarray]:
    """MEI omnidirectional inverse via damped 2x2 Newton: (u,v) -> (unit ray (N,3), valid)."""
    mxd = (u - c["u0"]) / c["gamma1"]
    myd = (v - c["v0"]) / c["gamma2"]
    mx = mxd * 0.8
    my = myd * 0.8
    k1, k2, p1, p2 = c["k1"], c["k2"], c["p1"], c["p2"]
    for _ in range(18):
        r2 = mx * mx + my * my
        rad = 1.0 + k1 * r2 + k2 * r2 * r2
        drad = 2.0 * k1 + 4.0 * k2 * r2
        fx = mx * rad + 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx) - mxd
        fy = my * rad + p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my - myd
        j11 = rad + mx * mx * drad + 2.0 * p1 * my + 6.0 * p2 * mx
        j12 = mx * my * drad + 2.0 * p1 * mx + 2.0 * p2 * my
        j22 = rad + my * my * drad + 6.0 * p1 * my + 2.0 * p2 * mx
        det = j11 * j22 - j12 * j12
        good = np.abs(det) > 1e-12
        safe_det = np.where(good, det, 1.0)
        dmx = np.where(good, (j22 * fx - j12 * fy) / safe_det, 0.0)
        dmy = np.where(good, (-j12 * fx + j11 * fy) / safe_det, 0.0)
        mx -= np.clip(dmx, -0.25, 0.25)
        my -= np.clip(dmy, -0.25, 0.25)
    r2 = mx * mx + my * my
    rad = 1.0 + k1 * r2 + k2 * r2 * r2
    fx = mx * rad + 2.0 * p1 * mx * my + p2 * (r2 + 2.0 * mx * mx) - mxd
    fy = my * rad + p1 * (r2 + 2.0 * my * my) + 2.0 * p2 * mx * my - myd
    disc = 1.0 + (1.0 - c["xi"] ** 2) * r2
    ok = (np.hypot(fx, fy) < 1e-4) & (disc >= 0.0)
    fact = (c["xi"] + np.sqrt(np.maximum(disc, 0.0))) / (r2 + 1.0)
    d = np.column_stack([fact * mx, fact * my, fact - c["xi"]])
    ok &= d[:, 2] > -0.25
    return d, ok

POSES = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
ORIGIN = POSES[min(POSES.keys())][:3, 3].copy()

OXTS_FILES = sorted((ROOT / "data_poses" / SEQ / "oxts" / "data").glob("*.txt"))
OXTS = np.array([np.loadtxt(p) for p in OXTS_FILES], dtype=np.float64)
OX_X, OX_Y, OX_Z = latlon_to_mercator(OXTS[:, 0], OXTS[:, 1], OXTS[:, 2])

STATIC_BBOXES = load_static_bboxes(ROOT / "data_3d_bboxes" / "train" / f"{SEQ}.xml")
print(f"Ready: {N_FRAMES} frames, {len(POSES)} poses, {len(STATIC_BBOXES)} static 3D bboxes.", flush=True)

# Pre-load downsampled 2D BEV of base map 280..380 if present (small: ~1.5 MB)
BASE_MAP_CACHE = None
base_ply = EVIDENCE / "05_base_map_280_380.ply"
if base_ply.is_file():
    pcd_bm = o3d.io.read_point_cloud(str(base_ply))
    pts_bm = np.asarray(pcd_bm.points)
    int_bm = np.asarray(pcd_bm.colors)[:, 0]
    # Stride to ~60k points for instant browser canvas rendering
    step_bm = max(1, len(pts_bm) // 60000)
    bm_origin = POSES[280][:3, 3]
    bm_bboxes = []
    xmin, xmax = pts_bm[:, 0].min() - 5, pts_bm[:, 0].max() + 5
    ymin, ymax = pts_bm[:, 1].min() - 5, pts_bm[:, 1].max() + 5
    for obj in STATIC_BBOXES:
        cx = obj["center"][0] - bm_origin[0]
        cy = obj["center"][1] - bm_origin[1]
        if xmin <= cx <= xmax and ymin <= cy <= ymax:
            fp = [[p[0] - bm_origin[0], p[1] - bm_origin[1]] for p in obj["footprint"]]
            bm_bboxes.append({"label": obj["label"], "cx": cx, "cy": cy, "fp": fp})
    bm_traj = [[float(POSES[i][0, 3] - bm_origin[0]), float(POSES[i][1, 3] - bm_origin[1])]
               for i in range(280, 381, 2) if i in POSES]
    BASE_MAP_CACHE = {
        "x": np.round(pts_bm[::step_bm, 0], 2).tolist(),
        "y": np.round(pts_bm[::step_bm, 1], 2).tolist(),
        "z": np.round(pts_bm[::step_bm, 2], 2).tolist(),
        "i": np.round(int_bm[::step_bm], 3).tolist(),
        "total_pts": int(len(pts_bm)),
        "shown_pts": int(len(pts_bm[::step_bm])),
        "traj": bm_traj,
        "bboxes": bm_bboxes,
    }

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True


def encode_jpeg(bgr: np.ndarray, quality: int = 90) -> Response:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return Response("encode error", status=500)
    return Response(buf.tobytes(), mimetype="image/jpeg")


def colorize_values(vals: np.ndarray, vmin: float, vmax: float, cmap_name: str) -> np.ndarray:
    norm = np.clip((vals - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    rgba = cm.get_cmap(cmap_name)(norm)
    bgr = (rgba[:, [2, 1, 0]] * 255.0).astype(np.uint8)
    return bgr


@app.route("/")
def index():
    return render_template("index.html", seq=SEQ, n_frames=N_FRAMES)


@app.route("/api/summary")
def api_summary():
    missing_poses = [i for i in range(N_FRAMES) if i not in POSES]
    ev_imgs = sorted(p.name for p in EVIDENCE.glob("*.png"))
    ev_txts = sorted(p.name for p in EVIDENCE.glob("*.txt"))
    return jsonify({
        "seq": SEQ,
        "n_frames": N_FRAMES,
        "n_poses": len(POSES),
        "missing_poses": missing_poses,
        "has_base_map": BASE_MAP_CACHE is not None,
        "evidence_images": ev_imgs,
        "evidence_texts": ev_txts,
        "bookmarks": [
            {"frame": 0, "label": "0 (Start, thiếu pose)"},
            {"frame": 145, "label": "145 (Cua gắt)"},
            {"frame": 300, "label": "300 (Đường 2 chiều)"},
            {"frame": 516, "label": "516 (Parking + Lề)"},
            {"frame": 761, "label": "761 (Giao lộ lớn)"},
            {"frame": 794, "label": "794 (Rẽ + Đèn đỏ)"},
            {"frame": 1030, "label": "1030 (End)"},
        ],
    })


@app.route("/api/frame/<int:fid>")
def api_frame(fid: int):
    if fid < 0 or fid >= N_FRAMES:
        return jsonify({"error": "out of range"}), 404
    p0 = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{fid:010d}.png"
    p1 = ROOT / "data_2d_raw" / SEQ / "image_01" / "data_rect" / f"{fid:010d}.png"
    p2 = ROOT / "data_2d_raw" / SEQ / "image_02" / "data_rgb" / f"{fid:010d}.png"
    p3 = ROOT / "data_2d_raw" / SEQ / "image_03" / "data_rgb" / f"{fid:010d}.png"
    pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
    ps = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic" / f"{fid:010d}.png"

    o = OXTS[fid]
    posmode = int(o[27])
    pose_info = None
    if fid in POSES:
        t = POSES[fid][:3, 3]
        pose_info = {
            "x": round(float(t[0] - ORIGIN[0]), 3),
            "y": round(float(t[1] - ORIGIN[1]), 3),
            "z": round(float(t[2] - ORIGIN[2]), 3),
            "world_x": round(float(t[0]), 3),
            "world_y": round(float(t[1]), 3),
            "world_z": round(float(t[2]), 3),
        }

    sem_stats = []
    if ps.is_file():
        sarr = cv2.imread(str(ps), cv2.IMREAD_UNCHANGED)
        vals, cnts = np.unique(sarr, return_counts=True)
        tot = float(sarr.size)
        order = np.argsort(-cnts)
        for idx in order[:12]:
            cid = int(vals[idx])
            cnt = int(cnts[idx])
            sem_stats.append({
                "id": cid,
                "name": KITTI360_LABELS.get(cid, f"id_{cid}"),
                "pct": round(100.0 * cnt / tot, 2),
                "px": cnt,
            })

    img_meta = {}
    for k, p in [("image_00", p0), ("image_01", p1), ("image_02", p2), ("image_03", p3)]:
        if p.is_file():
            img = cv2.imread(str(p))
            h, w, c = img.shape
            img_meta[k] = {
                "filename": p.name,
                "kb": round(p.stat().st_size / 1024.0, 1),
                "shape": f"{w}×{h}×{c}",
            }

    velo_info = None
    if pb.is_file():
        n_pts = pb.stat().st_size // 16
        velo_info = {
            "filename": pb.name,
            "kb": round(pb.stat().st_size / 1024.0, 1),
            "points": int(n_pts),
        }

    t0 = TS_SEC["image_00"][fid]
    ts_map = {
        "image_00": TS_STR["image_00"][fid],
        "image_01": TS_STR["image_01"][fid],
        "velodyne": TS_STR["velodyne"][fid],
        "oxts": TS_STR["oxts"][fid],
    }
    off_map = {
        "image_01": round((TS_SEC["image_01"][fid] - t0) * 1000.0, 3),
        "velodyne": round((TS_SEC["velodyne"][fid] - t0) * 1000.0, 3),
        "oxts": round((TS_SEC["oxts"][fid] - t0) * 1000.0, 3),
    }
    for fc in ("image_02", "image_03"):
        if fc in TS_STR and fid < len(TS_STR[fc]):
            ts_map[fc] = TS_STR[fc][fid]
            off_map[fc] = round((TS_SEC[fc][fid] - t0) * 1000.0, 3)
    return jsonify({
        "frame": fid,
        "timestamps": ts_map,
        "offsets_ms": off_map,
        "has_pose": fid in POSES,
        "pose": pose_info,
        "has_semantic": ps.is_file(),
        "semantic_stats": sem_stats,
        "cameras": img_meta,
        "velodyne": velo_info,
        "oxts": {
            "lat": round(float(o[0]), 6),
            "lon": round(float(o[1]), 6),
            "alt": round(float(o[2]), 2),
            "roll_deg": round(float(np.rad2deg(o[3])), 2),
            "pitch_deg": round(float(np.rad2deg(o[4])), 2),
            "yaw_deg": round(float(np.rad2deg(o[5])), 2),
            "speed_kmh": round(float(o[8] * 3.6), 1),
            "ax": round(float(o[11]), 2),
            "ay": round(float(o[12]), 2),
            "az": round(float(o[13]), 2),
            "wz_deg_s": round(float(np.rad2deg(o[19])), 2),
            "pos_acc_m": round(float(o[23]), 4),
            "vel_acc_ms": round(float(o[24]), 4),
            "navstat": int(o[25]),
            "numsats": int(o[26]),
            "posmode": posmode,
            "posmode_name": POSMODE_MAP.get(posmode, str(posmode)),
        },
    })


@app.route("/api/image/<int:fid>")
def api_image(fid: int):
    mode = request.args.get("mode", "image_00")
    alpha = float(request.args.get("alpha", "0.48"))
    dot = max(1, min(4, int(request.args.get("dot", "2"))))

    p0 = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{fid:010d}.png"
    p1 = ROOT / "data_2d_raw" / SEQ / "image_01" / "data_rect" / f"{fid:010d}.png"
    p2 = ROOT / "data_2d_raw" / SEQ / "image_02" / "data_rgb" / f"{fid:010d}.png"
    p3 = ROOT / "data_2d_raw" / SEQ / "image_03" / "data_rgb" / f"{fid:010d}.png"
    psem = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic_rgb" / f"{fid:010d}.png"

    if mode == "image_00":
        return send_file(p0, mimetype="image/png")
    if mode == "image_01":
        return send_file(p1, mimetype="image/png")
    if mode == "image_02":
        if not p2.is_file():
            return Response("No image_02 frame", status=404)
        return send_file(p2, mimetype="image/png")
    if mode == "image_03":
        if not p3.is_file():
            return Response("No image_03 frame", status=404)
        return send_file(p3, mimetype="image/png")
    if mode in ("lidar_f02", "lidar_f03", "lidar_f02_int", "lidar_f03_int"):
        cname = "image_02" if "f02" in mode else "image_03"
        cpath = p2 if cname == "image_02" else p3
        cmei = MEI_CAMS.get(cname)
        if not cpath.is_file() or cmei is None:
            return Response("Missing fisheye image or calib", status=404)
        img = cv2.imread(str(cpath))
        pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
        pts = np.fromfile(pb, dtype=np.float32).reshape(-1, 4).astype(np.float64)
        T_v2c = np.linalg.inv(CAM_TO_POSE[cname]) @ T_VELO_TO_POSE
        ph = np.hstack([pts[:, :3], np.ones((len(pts), 1))])
        pc = (T_v2c @ ph.T).T[:, :3]
        rng = np.linalg.norm(pc, axis=1)
        u, v, ok = mei_project(pc, cmei)
        m = ok & (rng > 1.0) & (rng < 45.0)
        u, v, rng_m, inten_m = u[m].astype(np.int32), v[m].astype(np.int32), rng[m], pts[m, 3]
        if mode.endswith("_int"):
            cols = colorize_values(inten_m, 0.0, 0.7, "viridis")
        else:
            cols = colorize_values(rng_m, 2.0, 32.0, "turbo_r")
        for uu, vv, cc in zip(u, v, cols):
            cv2.circle(img, (int(uu), int(vv)), dot, (int(cc[0]), int(cc[1]), int(cc[2])), -1)
        return encode_jpeg(img, quality=90)
    if mode == "semantic_rgb":
        if not psem.is_file():
            return Response("No semantic frame", status=404)
        return send_file(psem, mimetype="image/png")
    if mode == "overlay":
        img = cv2.imread(str(p0))
        if not psem.is_file():
            return encode_jpeg(img)
        sem = cv2.imread(str(psem))
        blend = cv2.addWeighted(img, 1.0 - alpha, sem, alpha, 0.0)
        return encode_jpeg(blend, quality=92)
    if mode in ("lidar_depth", "lidar_intensity"):
        img = cv2.imread(str(p0))
        h, w = img.shape[:2]
        pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
        pts = np.fromfile(pb, dtype=np.float32).reshape(-1, 4).astype(np.float64)
        pts_h = np.hstack([pts[:, :3], np.ones((len(pts), 1))])
        pts_cr = (R_RECT_00 @ T_VELO_TO_CAM0 @ pts_h.T).T
        front = pts_cr[:, 2] > 1.0
        pf = pts_cr[front]
        inten = pts[front, 3]
        uv = (P_RECT_00 @ pf.T).T
        u = (uv[:, 0] / uv[:, 2]).astype(np.int32)
        v = (uv[:, 1] / uv[:, 2]).astype(np.int32)
        z = pf[:, 2]
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z, inten = u[inside], v[inside], z[inside], inten[inside]
        if mode == "lidar_depth":
            cols = colorize_values(z, 2.0, 55.0, "turbo_r")
        else:
            cols = colorize_values(inten, 0.0, 0.7, "viridis")
        for uu, vv, cc in zip(u, v, cols):
            cv2.circle(img, (int(uu), int(vv)), dot, (int(cc[0]), int(cc[1]), int(cc[2])), -1)
        return encode_jpeg(img, quality=92)
    return Response("Invalid mode", status=400)


@app.route("/api/lidar/<int:fid>")
def api_lidar(fid: int):
    max_pts = min(40000, max(5000, int(request.args.get("max_pts", "24000"))))
    pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
    if not pb.is_file():
        return jsonify({"error": "missing"}), 404
    pts = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
    rng = np.linalg.norm(pts[:, :3], axis=1)
    step = max(1, len(pts) // max_pts)
    sub = pts[::step]
    srng = rng[::step]

    # Nearby static 3D bboxes transformed into current Velodyne frame (if pose exists!)
    bboxes_velo = []
    if fid in POSES:
        T_world_to_velo = np.linalg.inv(POSES[fid] @ T_VELO_TO_POSE)
        for obj in STATIC_BBOXES:
            c_h = np.array([obj["center"][0], obj["center"][1], obj["center"][2], 1.0])
            c_v = T_world_to_velo @ c_h
            if abs(c_v[0]) < 65 and abs(c_v[1]) < 50:
                fp_v = []
                for p in obj["footprint"]:
                    ph = np.array([p[0], p[1], obj["center"][2], 1.0])
                    pv = T_world_to_velo @ ph
                    fp_v.append([round(float(pv[0]), 2), round(float(pv[1]), 2)])
                bboxes_velo.append({
                    "label": obj["label"],
                    "cx": round(float(c_v[0]), 2),
                    "cy": round(float(c_v[1]), 2),
                    "fp": fp_v,
                })

    return jsonify({
        "frame": fid,
        "total_pts": int(len(pts)),
        "shown_pts": int(len(sub)),
        "stats": {
            "x_min": round(float(pts[:, 0].min()), 2),
            "x_max": round(float(pts[:, 0].max()), 2),
            "y_min": round(float(pts[:, 1].min()), 2),
            "y_max": round(float(pts[:, 1].max()), 2),
            "z_min": round(float(pts[:, 2].min()), 2),
            "z_max": round(float(pts[:, 2].max()), 2),
            "r_med": round(float(np.median(rng)), 2),
            "r_max": round(float(rng.max()), 2),
            "i_max": round(float(pts[:, 3].max()), 3),
        },
        "x": np.round(sub[:, 0], 2).tolist(),
        "y": np.round(sub[:, 1], 2).tolist(),
        "z": np.round(sub[:, 2], 2).tolist(),
        "i": np.round(sub[:, 3], 3).tolist(),
        "r": np.round(srng, 2).tolist(),
        "bboxes": bboxes_velo,
    })


@app.route("/api/trajectory")
def api_trajectory():
    pose_ids = sorted(POSES.keys())
    px = [round(float(POSES[i][0, 3] - ORIGIN[0]), 2) for i in pose_ids]
    py = [round(float(POSES[i][1, 3] - ORIGIN[1]), 2) for i in pose_ids]
    pz = [round(float(POSES[i][2, 3] - ORIGIN[2]), 2) for i in pose_ids]
    # Shift OXTS to frame 1 origin
    f0 = pose_ids[0]
    ox = [round(float(OX_X[i] - OX_X[f0]), 2) for i in range(N_FRAMES)]
    oy = [round(float(OX_Y[i] - OX_Y[f0]), 2) for i in range(N_FRAMES)]
    missing = [i for i in range(N_FRAMES) if i not in POSES]
    return jsonify({
        "pose_ids": pose_ids,
        "px": px, "py": py, "pz": pz,
        "ox": ox, "oy": oy,
        "missing": missing,
        "speed_kmh": np.round(OXTS[:, 8] * 3.6, 1).tolist(),
        "pos_acc_m": np.round(OXTS[:, 23], 4).tolist(),
        "numsats": OXTS[:, 26].astype(int).tolist(),
    })


@app.route("/api/basemap")
def api_basemap():
    if BASE_MAP_CACHE is None:
        return jsonify({"error": "base map not built"}), 404
    return jsonify(BASE_MAP_CACHE)


FULL_MAP_CACHE = None
full_npz = EVIDENCE / "09_full_map_0003_web.npz"
if full_npz.is_file():
    d = np.load(full_npz)
    xyz_f = d["xyz"].astype(np.float32)
    fm_bboxes = []
    for obj in STATIC_BBOXES:
        cx = obj["center"][0] - ORIGIN[0]
        cy = obj["center"][1] - ORIGIN[1]
        fp = [[round(float(p[0] - ORIGIN[0]), 2), round(float(p[1] - ORIGIN[1]), 2)] for p in obj["footprint"]]
        fm_bboxes.append({"label": obj["label"], "cx": round(float(cx), 2), "cy": round(float(cy), 2), "fp": fp})
    FULL_MAP_CACHE = {
        "x": np.round(xyz_f[:, 0], 2).tolist(),
        "y": np.round(xyz_f[:, 1], 2).tolist(),
        "z": np.round(xyz_f[:, 2], 2).tolist(),
        "i": d["inten"].tolist(),
        "rgb": d["rgb"].tolist(),
        "sem_rgb": d["sem_rgb"].tolist(),
        "has_cam": d["has_cam"].astype(int).tolist(),
        "traj": np.round(d["traj"], 2).tolist(),
        "total_pts": int(d["total_pts"]),
        "shown_pts": int(d["shown_pts"]),
        "bboxes": fm_bboxes,
        "meta": {
            "is_custom": False,
            "source_label": "Prebuilt cache (09_full_map_0003_web.npz)",
            "params": {
                "voxel": 0.35, "step": 5, "max_range": 42.0,
                "frame_start": 0, "frame_end": 1030,
                "filter_dynamic": True, "sem_filter": "all",
                "max_display": 100000,
            },
        },
    }

# ---- Interactive Base Map Builder (RAM-safe background worker) ----
DYNAMIC_IDS_LIST = [24, 25, 26, 27, 28, 29, 30, 31, 32, 33]
SEM_FILTER_MAP = {
    "all": None,
    "road_sidewalk": [7, 8, 9],
    "road": [7],
}
FM_MAX_VOXELS = 3_000_000
FM_MIN_AVAIL_MB = 280.0
FM_BUILD_LOCK = threading.Lock()
FM_CANCEL_EVENT = threading.Event()
FM_CUSTOM_MAP = None
FM_BUILD_STATE = {
    "status": "idle",  # idle | running | done | error | cancelled
    "done_scans": 0,
    "total_scans": 0,
    "raw_pts": 0,
    "dyn_removed": 0,
    "unique_pts": 0,
    "colored_pts": 0,
    "semantic_pts": 0,
    "shown_pts": 0,
    "elapsed_s": 0.0,
    "avail_mb": 0.0,
    "peak_mb": 0.0,
    "msg": "",
    "saved_ply": None,
    "params": None,
    "version": 0,
}


def available_ram_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 9999.0


def voxel_dedup_arrays(xyz, inten, rgb, sem_rgb, has_cam, has_sem, voxel: float):
    """Deduplicate points into voxel cells, preferring semantic > RGB > LiDAR-only."""
    if len(xyz) == 0:
        return xyz, inten, rgb, sem_rgb, has_cam, has_sem
    keys = np.floor(xyz / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    d1, d2 = int(dims[1]), int(dims[2])
    prio = has_sem.astype(np.int8) * 2 + has_cam.astype(np.int8)
    if int(dims[0]) * d1 * d2 < (1 << 62):
        packed = (keys[:, 0] * d1 + keys[:, 1]) * d2 + keys[:, 2]
        order = np.lexsort((-prio, packed))
        _, first_idx = np.unique(packed[order], return_index=True)
    else:
        order = np.lexsort((-prio, keys[:, 2], keys[:, 1], keys[:, 0]))
        ks = keys[order]
        diff = np.ones(len(ks), dtype=bool)
        diff[1:] = np.any(ks[1:] != ks[:-1], axis=1)
        first_idx = np.flatnonzero(diff)
    keep = order[first_idx]
    return xyz[keep], inten[keep], rgb[keep], sem_rgb[keep], has_cam[keep], has_sem[keep]


def write_binary_ply_fast(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Compact binary PLY writer using float32/uint8 (far lower RAM than Open3D Vector3dVector)."""
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty(len(xyz), dtype=dtype)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["red"] = rgb[:, 0]
    arr["green"] = rgb[:, 1]
    arr["blue"] = rgb[:, 2]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(arr)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        arr.tofile(f)


def build_fullmap_worker(params: dict) -> None:
    global FM_CUSTOM_MAP
    t0 = time.perf_counter()
    voxel = params["voxel"]
    step = params["step"]
    max_range = params["max_range"]
    f_start = params["frame_start"]
    f_end = params["frame_end"]
    filter_dynamic = params["filter_dynamic"]
    sem_filter = params["sem_filter"]
    allowed_sem_ids = SEM_FILTER_MAP[sem_filter]
    max_display = params["max_display"]
    save_ply = params["save_ply"]

    T_velo_to_cam_rect = R_RECT_00 @ T_VELO_TO_CAM0
    frames = [f for f in range(f_start, f_end + 1, step) if f in POSES]

    with FM_BUILD_LOCK:
        FM_BUILD_STATE.update({
            "status": "running",
            "done_scans": 0,
            "total_scans": len(frames),
            "raw_pts": 0,
            "dyn_removed": 0,
            "unique_pts": 0,
            "colored_pts": 0,
            "semantic_pts": 0,
            "shown_pts": 0,
            "elapsed_s": 0.0,
            "avail_mb": round(available_ram_mb(), 0),
            "msg": f"Bắt đầu xử lý {len(frames)} scans...",
            "saved_ply": None,
            "params": params,
        })

    if not frames:
        with FM_BUILD_LOCK:
            FM_BUILD_STATE.update({"status": "error", "msg": "Không có frame nào có pose trong khoảng đã chọn."})
        return

    acc_xyz, acc_int, acc_rgb, acc_sem, acc_hc, acc_hs = [], [], [], [], [], []
    raw_total = 0
    dyn_removed = 0
    traj = []

    try:
        for k, fid in enumerate(frames):
            if FM_CANCEL_EVENT.is_set():
                with FM_BUILD_LOCK:
                    FM_BUILD_STATE.update({
                        "status": "cancelled",
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "msg": f"Đã hủy tại scan {k}/{len(frames)}.",
                    })
                return

            pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
            pimg = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{fid:010d}.png"
            psem = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic" / f"{fid:010d}.png"
            psem_rgb = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic_rgb" / f"{fid:010d}.png"
            if not pb.is_file() or not pimg.is_file():
                continue

            scan = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
            r = np.linalg.norm(scan[:, :3], axis=1)
            keep_r = (r > 2.5) & (r < max_range) & (scan[:, 2] > -4.0)
            scan = scan[keep_r]
            raw_total += len(scan)
            if len(scan) == 0:
                continue

            img_rgb = cv2.cvtColor(cv2.imread(str(pimg)), cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            has_sem_file = psem.is_file() and psem_rgb.is_file()
            if has_sem_file:
                sem_id_img = cv2.imread(str(psem), cv2.IMREAD_UNCHANGED)
                sem_rgb_img = cv2.cvtColor(cv2.imread(str(psem_rgb)), cv2.COLOR_BGR2RGB)

            pts_h = np.hstack([scan[:, :3].astype(np.float64), np.ones((len(scan), 1))])
            pts_cr = (T_velo_to_cam_rect @ pts_h.T).T
            front = pts_cr[:, 2] > 1.0
            uv = np.zeros((len(scan), 2), dtype=np.int32)
            in_fov = np.zeros(len(scan), dtype=bool)
            if front.any():
                uv_h = (P_RECT_00 @ pts_cr[front].T).T
                u = (uv_h[:, 0] / uv_h[:, 2]).astype(np.int32)
                v = (uv_h[:, 1] / uv_h[:, 2]).astype(np.int32)
                ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                front_idx = np.flatnonzero(front)[ok]
                uv[front_idx, 0] = u[ok]
                uv[front_idx, 1] = v[ok]
                in_fov[front_idx] = True

            rgb = np.full((len(scan), 3), 110, dtype=np.uint8)
            sem_rgb = np.full((len(scan), 3), 90, dtype=np.uint8)
            has_sem = np.zeros(len(scan), dtype=bool)
            keep_s = np.ones(len(scan), dtype=bool)

            if in_fov.any():
                fi = np.flatnonzero(in_fov)
                ui = uv[fi, 0]
                vi = uv[fi, 1]
                rgb[fi] = img_rgb[vi, ui]
                if has_sem_file:
                    sids = sem_id_img[vi, ui]
                    sem_rgb[fi] = sem_rgb_img[vi, ui]
                    has_sem[fi] = True
                    if filter_dynamic:
                        dyn_local = np.isin(sids, DYNAMIC_IDS_LIST)
                        if dyn_local.any():
                            dyn_removed += int(dyn_local.sum())
                            keep_s[fi[dyn_local]] = False
                    if allowed_sem_ids is not None:
                        keep_sem = np.isin(sids, allowed_sem_ids)
                        keep_s[fi[~keep_sem]] = False

            # When filtering by semantic class, also drop points without 2D semantic label
            if allowed_sem_ids is not None:
                keep_s &= has_sem

            if not keep_s.any():
                traj.append((POSES[fid][:3, 3] - ORIGIN).tolist())
                continue
            if not keep_s.all():
                scan = scan[keep_s]
                pts_h = pts_h[keep_s]
                rgb = rgb[keep_s]
                sem_rgb = sem_rgb[keep_s]
                in_fov = in_fov[keep_s]
                has_sem = has_sem[keep_s]

            T_v_w = POSES[fid] @ T_VELO_TO_POSE
            xyz_w = ((T_v_w @ pts_h.T).T[:, :3] - ORIGIN).astype(np.float32)
            inten = np.clip(scan[:, 3], 0.0, 1.0).astype(np.float32)

            xyz_d, int_d, rgb_d, sem_d, hc_d, hs_d = voxel_dedup_arrays(
                xyz_w, inten, rgb, sem_rgb, in_fov, has_sem, voxel
            )
            acc_xyz.append(xyz_d); acc_int.append(int_d)
            acc_rgb.append(rgb_d); acc_sem.append(sem_d)
            acc_hc.append(hc_d); acc_hs.append(hs_d)
            traj.append((POSES[fid][:3, 3] - ORIGIN).tolist())

            if (k + 1) % 20 == 0 or (k + 1) == len(frames):
                mx = np.vstack(acc_xyz); mi = np.concatenate(acc_int)
                mr = np.vstack(acc_rgb); ms = np.vstack(acc_sem)
                mhc = np.concatenate(acc_hc); mhs = np.concatenate(acc_hs)
                acc_xyz = acc_int = acc_rgb = acc_sem = acc_hc = acc_hs = None
                mx, mi, mr, ms, mhc, mhs = voxel_dedup_arrays(mx, mi, mr, ms, mhc, mhs, voxel)
                acc_xyz, acc_int, acc_rgb, acc_sem, acc_hc, acc_hs = [mx], [mi], [mr], [ms], [mhc], [mhs]
                gc.collect()

                avail = available_ram_mb()
                peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                n_uniq = len(mx)
                with FM_BUILD_LOCK:
                    FM_BUILD_STATE.update({
                        "done_scans": k + 1,
                        "raw_pts": raw_total,
                        "dyn_removed": dyn_removed,
                        "unique_pts": n_uniq,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "avail_mb": round(avail, 0),
                        "peak_mb": round(peak_mb, 1),
                        "msg": f"Đang xử lý {k + 1}/{len(frames)} scans → {n_uniq:,} voxels...",
                    })

                if n_uniq > FM_MAX_VOXELS:
                    with FM_BUILD_LOCK:
                        FM_BUILD_STATE.update({
                            "status": "error",
                            "msg": (
                                f"Vượt ngưỡng an toàn {FM_MAX_VOXELS:,} voxels (đạt {n_uniq:,} tại scan {k+1}/{len(frames)}). "
                                "Hãy tăng voxel, tăng step, thu hẹp khoảng frame, hoặc bật lọc 'Chỉ mặt đường (road)'."
                            ),
                        })
                    return
                if avail < FM_MIN_AVAIL_MB:
                    with FM_BUILD_LOCK:
                        FM_BUILD_STATE.update({
                            "status": "error",
                            "msg": (
                                f"Dừng sớm để tránh tràn RAM (còn {avail:.0f} MB < {FM_MIN_AVAIL_MB:.0f} MB). "
                                "Hãy tăng voxel/step hoặc thu hẹp khoảng frame."
                            ),
                        })
                    return

        if not acc_xyz or len(acc_xyz[0]) == 0:
            with FM_BUILD_LOCK:
                FM_BUILD_STATE.update({"status": "error", "msg": "Không có điểm nào sau khi lọc."})
            return

        xyz = acc_xyz[0]; inten = acc_int[0]
        rgb = acc_rgb[0]; sem_rgb = acc_sem[0]
        has_cam = acc_hc[0]; has_sem = acc_hs[0]
        total_pts = int(len(xyz))
        colored_pts = int(has_cam.sum())
        semantic_pts = int(has_sem.sum())

        saved_ply = None
        if save_ply:
            tag = f"v{int(round(voxel*100)):03d}_s{step}_r{int(max_range)}_{f_start}_{f_end}_{sem_filter}"
            ply_path = EVIDENCE / f"custom_map_{tag}.ply"
            write_binary_ply_fast(ply_path, xyz, rgb)
            saved_ply = ply_path.name

        # Stride for browser rendering
        stride = max(1, (total_pts + max_display - 1) // max_display)
        if total_pts > max_display:
            idx = np.linspace(0, total_pts - 1, max_display, dtype=np.int64)
        else:
            idx = np.arange(total_pts, dtype=np.int64)
        shown_pts = int(len(idx))

        xs, ys, zs = xyz[idx, 0], xyz[idx, 1], xyz[idx, 2]
        x_lo, x_hi = float(xs.min()) - 8.0, float(xs.max()) + 8.0
        y_lo, y_hi = float(ys.min()) - 8.0, float(ys.max()) + 8.0
        bboxes_sub = []
        for obj in STATIC_BBOXES:
            cx = obj["center"][0] - ORIGIN[0]
            cy = obj["center"][1] - ORIGIN[1]
            if x_lo <= cx <= x_hi and y_lo <= cy <= y_hi:
                fp = [[round(float(p[0] - ORIGIN[0]), 2), round(float(p[1] - ORIGIN[1]), 2)] for p in obj["footprint"]]
                bboxes_sub.append({"label": obj["label"], "cx": round(float(cx), 2), "cy": round(float(cy), 2), "fp": fp})

        elapsed_s = round(time.perf_counter() - t0, 2)
        peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        avail = round(available_ram_mb(), 0)

        FM_CUSTOM_MAP = {
            "x": np.round(xs, 2).tolist(),
            "y": np.round(ys, 2).tolist(),
            "z": np.round(zs, 2).tolist(),
            "i": np.round(inten[idx] * 255.0).astype(np.uint8).tolist(),
            "rgb": rgb[idx].tolist(),
            "sem_rgb": sem_rgb[idx].tolist(),
            "has_cam": has_cam[idx].astype(int).tolist(),
            "traj": np.round(np.array(traj, dtype=np.float32), 2).tolist(),
            "total_pts": total_pts,
            "shown_pts": shown_pts,
            "bboxes": bboxes_sub,
            "meta": {
                "is_custom": True,
                "source_label": f"Custom build ({f_start}..{f_end}, voxel={voxel}m, step={step})",
                "params": params,
                "raw_pts": raw_total,
                "dyn_removed": dyn_removed,
                "colored_pts": colored_pts,
                "semantic_pts": semantic_pts,
                "elapsed_s": elapsed_s,
                "peak_mb": peak_mb,
                "saved_ply": saved_ply,
            },
        }
        del xyz, inten, rgb, sem_rgb, has_cam, has_sem, acc_xyz, acc_int, acc_rgb, acc_sem, acc_hc, acc_hs
        gc.collect()

        with FM_BUILD_LOCK:
            FM_BUILD_STATE["version"] += 1
            FM_BUILD_STATE.update({
                "status": "done",
                "done_scans": len(frames),
                "total_scans": len(frames),
                "raw_pts": raw_total,
                "dyn_removed": dyn_removed,
                "unique_pts": total_pts,
                "colored_pts": colored_pts,
                "semantic_pts": semantic_pts,
                "shown_pts": shown_pts,
                "elapsed_s": elapsed_s,
                "avail_mb": avail,
                "peak_mb": peak_mb,
                "saved_ply": saved_ply,
                "msg": f"Hoàn tất {total_pts:,} voxels (hiển thị {shown_pts:,}) trong {elapsed_s}s.",
            })
    except MemoryError:
        gc.collect()
        with FM_BUILD_LOCK:
            FM_BUILD_STATE.update({
                "status": "error",
                "msg": "Hết bộ nhớ (MemoryError). Hãy tăng voxel/step hoặc thu hẹp khoảng frame.",
            })
    except Exception as exc:
        with FM_BUILD_LOCK:
            FM_BUILD_STATE.update({
                "status": "error",
                "msg": f"Lỗi khi dựng map: {exc}",
            })


@app.route("/api/fullmap")
def api_fullmap():
    source = request.args.get("source", "auto")
    if source == "default":
        target = FULL_MAP_CACHE
    elif source == "custom":
        target = FM_CUSTOM_MAP
    else:
        target = FM_CUSTOM_MAP if FM_CUSTOM_MAP is not None else FULL_MAP_CACHE
    if target is None:
        return jsonify({"error": "full map not built"}), 404
    return jsonify(target)


@app.route("/api/fullmap/build", methods=["POST"])
def api_fullmap_build():
    with FM_BUILD_LOCK:
        if FM_BUILD_STATE["status"] == "running":
            return jsonify({"error": "Đang có tiến trình dựng map chạy, vui lòng đợi hoặc bấm Hủy."}), 409
    body = request.get_json(silent=True) or {}
    try:
        voxel = max(0.05, min(2.0, round(float(body.get("voxel", 0.35)), 3)))
        step = max(1, min(30, int(body.get("step", 5))))
        max_range = max(10.0, min(90.0, float(body.get("max_range", 42.0))))
        frame_start = max(0, min(N_FRAMES - 1, int(body.get("frame_start", 0))))
        frame_end = max(frame_start, min(N_FRAMES - 1, int(body.get("frame_end", N_FRAMES - 1))))
        filter_dynamic = bool(body.get("filter_dynamic", True))
        sem_filter = str(body.get("sem_filter", "all"))
        if sem_filter not in SEM_FILTER_MAP:
            sem_filter = "all"
        max_display = max(20000, min(300000, int(body.get("max_display", 100000))))
        save_ply = bool(body.get("save_ply", False))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Tham số không hợp lệ: {exc}"}), 400

    params = {
        "voxel": voxel,
        "step": step,
        "max_range": max_range,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "filter_dynamic": filter_dynamic,
        "sem_filter": sem_filter,
        "max_display": max_display,
        "save_ply": save_ply,
    }
    FM_CANCEL_EVENT.clear()
    th = threading.Thread(target=build_fullmap_worker, args=(params,), daemon=True)
    th.start()
    return jsonify({"started": True, "params": params, "avail_mb": round(available_ram_mb(), 0)})


@app.route("/api/fullmap/status")
def api_fullmap_status():
    with FM_BUILD_LOCK:
        st = dict(FM_BUILD_STATE)
    st["avail_mb"] = round(available_ram_mb(), 0)
    return jsonify(st)


@app.route("/api/fullmap/cancel", methods=["POST"])
def api_fullmap_cancel():
    FM_CANCEL_EVENT.set()
    return jsonify({"ok": True})


# ---- OFFICIAL data_3d_semantics (on-demand binary PLY reader, zero RAM bloat) ----
OFFICIAL_3D_ROOT = ROOT / "data_3d_semantics" / "train"
SEM_VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])
SEM_PALETTE = {
    0: (0, 0, 0), 4: (0, 0, 0), 6: (81, 0, 81), 7: (128, 64, 128),
    8: (244, 35, 232), 9: (250, 170, 160), 10: (230, 150, 140), 11: (70, 70, 70),
    12: (102, 102, 156), 13: (190, 153, 153), 14: (180, 165, 180), 15: (150, 100, 100),
    16: (150, 120, 90), 17: (153, 153, 153), 19: (250, 170, 30), 20: (220, 220, 0),
    21: (107, 142, 35), 22: (152, 251, 152), 23: (70, 130, 180), 24: (220, 20, 60),
    25: (255, 0, 0), 26: (0, 0, 142), 27: (0, 0, 70), 28: (0, 60, 100),
    29: (0, 0, 90), 30: (0, 0, 110), 31: (0, 80, 100), 32: (0, 0, 230),
    33: (119, 11, 32), 34: (64, 128, 128), 35: (190, 153, 153), 36: (150, 120, 90),
    37: (153, 153, 153), 38: (0, 64, 64), 39: (0, 128, 192), 40: (128, 64, 0),
    41: (64, 64, 128), 42: (102, 0, 0), 43: (51, 0, 51), 44: (32, 32, 32),
}


def read_ply_header_count(path: Path) -> int:
    with open(path, "rb") as f:
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                return int(line.split()[-1])
            if line == "end_header":
                return 0


O3D_SEM_FILTERS = {
    "all": None,
    "road": ("include", [7]),
    "road_sidewalk": ("include", [7, 8, 9]),
    "hdmap_layers": ("include", [7, 8, 9, 14, 17, 19, 20, 37, 38]),
    "no_vehicles": ("exclude", [24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 43]),
    "no_vehicles_veg": ("exclude", [21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 43]),
    "no_veg_bldg": ("exclude", [11, 21, 22, 34]),
}


def voxel_dedup_official(arr: np.ndarray, voxel: float) -> np.ndarray:
    """Voxel downsample official KITTI-360 structured vertex array, keeping highest-confidence vertex per cell."""
    if len(arr) == 0 or voxel <= 0.0:
        return arr
    xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
    keys = np.floor(xyz / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    d1, d2 = int(dims[1]), int(dims[2])
    conf = arr["confidence"]
    if int(dims[0]) * d1 * d2 < (1 << 62):
        packed = (keys[:, 0] * d1 + keys[:, 1]) * d2 + keys[:, 2]
        order = np.lexsort((-conf, packed))
        _, first_idx = np.unique(packed[order], return_index=True)
    else:
        order = np.lexsort((-conf, keys[:, 2], keys[:, 1], keys[:, 0]))
        ks = keys[order]
        diff = np.ones(len(ks), dtype=bool)
        diff[1:] = np.any(ks[1:] != ks[:-1], axis=1)
        first_idx = np.flatnonzero(diff)
    return arr[order[first_idx]]


def read_official_ply_filtered(
    path: Path,
    max_sample: int,
    voxel: float = 0.0,
    min_conf: float = 0.0,
    visible_only: bool = False,
    sem_filter: str = "all",
    class_id: int | None = None,
) -> tuple[int, int, np.ndarray]:
    with open(path, "rb") as f:
        n_verts = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
            elif line == "end_header":
                break
        data = np.fromfile(f, dtype=SEM_VERTEX_DTYPE, count=n_verts)

    mask = np.ones(len(data), dtype=bool)
    if min_conf > 0.0:
        mask &= data["confidence"] >= min_conf
    if visible_only:
        mask &= data["visible"] > 0
    if class_id is not None:
        mask &= data["semantic"] == class_id
    else:
        flt = O3D_SEM_FILTERS.get(sem_filter)
        if flt is not None:
            mode, ids = flt
            hit = np.isin(data["semantic"], ids)
            mask &= hit if mode == "include" else ~hit

    filtered = data[mask]
    del data, mask
    n_filtered = len(filtered)
    if n_filtered == 0:
        return n_verts, 0, filtered

    if voxel > 0.0:
        # Guard against huge raw ALL-window clouds on low-RAM laptops
        pre_cap = max(max_sample * 8, 250000) if n_filtered > 1_200_000 else n_filtered
        if n_filtered > pre_cap:
            idx = np.linspace(0, n_filtered - 1, pre_cap, dtype=np.int64)
            filtered = filtered[idx]
        filtered = voxel_dedup_official(filtered, voxel)
        n_after_vox = len(filtered)
        if n_after_vox > max_sample:
            idx = np.linspace(0, n_after_vox - 1, max_sample, dtype=np.int64)
            filtered = filtered[idx]
        return n_verts, n_after_vox, filtered.copy()

    if n_filtered > max_sample:
        idx = np.linspace(0, n_filtered - 1, max_sample, dtype=np.int64)
        filtered = filtered[idx]
    return n_verts, n_filtered, filtered.copy()


@app.route("/api/official3d/list")
def api_official3d_list():
    if not OFFICIAL_3D_ROOT.is_dir():
        return jsonify({"available": False, "sequences": {}})
    seqs = {}
    for d in sorted(OFFICIAL_3D_ROOT.iterdir()):
        st = d / "static"
        if not d.is_dir() or not st.is_dir():
            continue
        wins = []
        for p in sorted(st.glob("*.ply")):
            wins.append({
                "name": p.name,
                "mb": round(p.stat().st_size / 1048576.0, 1),
            })
        seqs[d.name] = wins
    return jsonify({"available": True, "sequences": seqs})


@app.route("/api/official3d/load")
def api_official3d_load():
    t0 = time.perf_counter()
    seq_name = request.args.get("seq", SEQ)
    win = request.args.get("win", "ALL")
    max_pts = min(300000, max(10000, int(request.args.get("max_pts", "100000"))))
    try:
        voxel = max(0.0, min(2.0, round(float(request.args.get("voxel", "0")), 3)))
    except ValueError:
        voxel = 0.0
    try:
        min_conf = max(0.0, min(1.0, float(request.args.get("min_conf", "0"))))
    except ValueError:
        min_conf = 0.0
    visible_only = request.args.get("visible_only", "0") in ("1", "true", "True")
    sem_filter = request.args.get("sem_filter", "all")
    if sem_filter not in O3D_SEM_FILTERS:
        sem_filter = "all"
    class_id_raw = request.args.get("class_id", "").strip()
    class_id = None
    if class_id_raw != "":
        try:
            class_id = int(class_id_raw)
        except ValueError:
            class_id = None

    st_dir = (OFFICIAL_3D_ROOT / seq_name / "static").resolve()
    if not str(st_dir).startswith(str(OFFICIAL_3D_ROOT.resolve())) or not st_dir.is_dir():
        return jsonify({"error": "invalid sequence"}), 404

    if win == "ALL":
        files = sorted(st_dir.glob("*.ply"))
        per_file = max(2000, max_pts // max(1, len(files)))
    else:
        target = (st_dir / win).resolve()
        if not str(target).startswith(str(st_dir)) or not target.is_file():
            return jsonify({"error": "invalid window"}), 404
        files = [target]
        per_file = max_pts

    total_raw = 0
    total_filtered = 0
    chunks = []
    for f in files:
        n_v, n_f, arr = read_official_ply_filtered(
            f, per_file,
            voxel=voxel,
            min_conf=min_conf,
            visible_only=visible_only,
            sem_filter=sem_filter,
            class_id=class_id,
        )
        total_raw += n_v
        total_filtered += n_f
        if len(arr) > 0:
            chunks.append(arr)
    if not chunks:
        return jsonify({"error": "Không còn điểm nào sau bộ lọc (thử giảm Confidence hoặc đổi lớp Semantic)."}), 404
    merged = np.concatenate(chunks)
    if len(merged) == 0:
        return jsonify({"error": "empty"}), 404
    if voxel > 0.0 and len(files) > 1:
        merged = voxel_dedup_official(merged, voxel)
    if len(merged) > max_pts:
        idx = np.linspace(0, len(merged) - 1, max_pts, dtype=np.int64)
        merged = merged[idx]

    # Origin = centroid of XY, median Z
    ox = float(merged["x"].mean())
    oy = float(merged["y"].mean())
    oz = float(np.median(merged["z"]))

    sem_ids = merged["semantic"]
    sem_rgb = np.full((len(merged), 3), 120, dtype=np.uint8)
    for sid, col in SEM_PALETTE.items():
        m = sem_ids == sid
        if m.any():
            sem_rgb[m] = col

    vals, cnts = np.unique(sem_ids, return_counts=True)
    order = np.argsort(-cnts)
    stats = []
    for idx in order[:12]:
        cid = int(vals[idx])
        c = int(cnts[idx])
        stats.append({
            "id": cid,
            "name": KITTI360_LABELS.get(cid, f"id_{cid}"),
            "pct": round(100.0 * c / len(merged), 2),
        })

    elapsed_s = round(time.perf_counter() - t0, 2)
    return jsonify({
        "seq": seq_name,
        "win": win,
        "n_windows": len(files),
        "total_pts": int(total_raw),
        "filtered_pts": int(total_filtered),
        "shown_pts": int(len(merged)),
        "elapsed_s": elapsed_s,
        "params": {
            "voxel": voxel,
            "max_pts": max_pts,
            "min_conf": min_conf,
            "visible_only": visible_only,
            "sem_filter": sem_filter,
            "class_id": class_id,
        },
        "mean_conf": round(float(merged["confidence"].mean()), 3),
        "vis_pct": round(float(100.0 * (merged["visible"] > 0).mean()), 1),
        "z_min": round(float(np.percentile(merged["z"] - oz, 1)), 2),
        "z_max": round(float(np.percentile(merged["z"] - oz, 99)), 2),
        "origin_offset": [
            round(float(ox - ORIGIN[0]), 3),
            round(float(oy - ORIGIN[1]), 3),
            round(float(oz - ORIGIN[2]), 3),
        ],
        "has_vectormap": (seq_name == SEQ) and (EVIDENCE / "vector_map_0003" / "vector_map_0003_local.geojson").is_file(),
        "x": np.round(merged["x"] - ox, 2).tolist(),
        "y": np.round(merged["y"] - oy, 2).tolist(),
        "z": np.round(merged["z"] - oz, 2).tolist(),
        "rgb": np.column_stack([merged["r"], merged["g"], merged["b"]]).tolist(),
        "sem_rgb": sem_rgb.tolist(),
        "conf": np.round(merged["confidence"], 2).tolist(),
        "sem_stats": stats,
    })


@app.route("/api/official3d/roi")
def api_official3d_roi():
    """Stream 100% un-downsampled Official 3D Semantic points inside a local XY box as aligned binary."""
    t0 = time.perf_counter()
    seq_name = request.args.get("seq", SEQ)
    try:
        x0 = float(request.args.get("x0", "-680"))
        x1 = float(request.args.get("x1", "-585"))
        y0 = float(request.args.get("y0", "-635"))
        y1 = float(request.args.get("y1", "-545"))
        min_conf = max(0.0, min(1.0, float(request.args.get("min_conf", "0"))))
        max_pts = max(10000, min(2_500_000, int(request.args.get("max_pts", "2000000"))))
    except ValueError:
        return jsonify({"error": "Tọa độ ROI không hợp lệ."}), 400
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    visible_only = request.args.get("visible_only", "0") in ("1", "true", "True")
    sem_filter = request.args.get("sem_filter", "all")
    if sem_filter not in O3D_SEM_FILTERS:
        sem_filter = "all"
    class_id_raw = request.args.get("class_id", "").strip()
    class_id = None
    if class_id_raw != "":
        try:
            class_id = int(class_id_raw)
        except ValueError:
            class_id = None

    st_dir = (OFFICIAL_3D_ROOT / seq_name / "static").resolve()
    if not str(st_dir).startswith(str(OFFICIAL_3D_ROOT.resolve())) or not st_dir.is_dir():
        return jsonify({"error": "invalid sequence"}), 404

    ox0, oy0 = float(ORIGIN[0]), float(ORIGIN[1])
    total_raw_in_box = 0
    chunks = []
    n_wins_hit = 0
    for pf in sorted(st_dir.glob("*.ply")):
        with open(pf, "rb") as f:
            n_v = 0
            while True:
                line = f.readline().decode("ascii").strip()
                if line.startswith("element vertex "):
                    n_v = int(line.split()[-1])
                elif line == "end_header":
                    break
            data = np.fromfile(f, dtype=SEM_VERTEX_DTYPE, count=n_v)
        rx = data["x"] - ox0
        ry = data["y"] - oy0
        m = (rx >= x0) & (rx <= x1) & (ry >= y0) & (ry <= y1)
        if not np.any(m):
            del data, rx, ry, m
            continue
        n_wins_hit += 1
        sub = data[m]
        total_raw_in_box += len(sub)
        del data, rx, ry, m

        fm = np.ones(len(sub), dtype=bool)
        if min_conf > 0.0:
            fm &= sub["confidence"] >= min_conf
        if visible_only:
            fm &= sub["visible"] > 0
        if class_id is not None:
            fm &= sub["semantic"] == class_id
        else:
            flt = O3D_SEM_FILTERS.get(sem_filter)
            if flt is not None:
                mode, ids = flt
                hit = np.isin(sub["semantic"], ids)
                fm &= hit if mode == "include" else ~hit
        if np.any(fm):
            chunks.append(sub[fm].copy())
        del sub, fm

    if not chunks:
        return jsonify({"error": "Không có điểm Official 3D nào trong vùng chọn (hoặc sau bộ lọc)."}), 404

    merged = np.concatenate(chunks)
    del chunks
    filtered_pts = int(len(merged))
    dropped_pts = 0
    if filtered_pts > max_pts:
        dropped_pts = filtered_pts - max_pts
        idx = np.linspace(0, filtered_pts - 1, max_pts, dtype=np.int64)
        merged = merged[idx]

    ox = float(merged["x"].mean())
    oy = float(merged["y"].mean())
    oz = float(np.median(merged["z"]))

    xs = (merged["x"] - ox).astype("<f4")
    ys = (merged["y"] - oy).astype("<f4")
    zs = (merged["z"] - oz).astype("<f4")
    rgb = np.ascontiguousarray(np.column_stack([merged["r"], merged["g"], merged["b"]]), dtype=np.uint8)

    sem_ids = merged["semantic"]
    sem_rgb = np.full((len(merged), 3), 120, dtype=np.uint8)
    for sid, col in SEM_PALETTE.items():
        sm = sem_ids == sid
        if sm.any():
            sem_rgb[sm] = col
    sem_rgb = np.ascontiguousarray(sem_rgb, dtype=np.uint8)
    conf_u8 = np.clip(np.rint(merged["confidence"] * 255.0), 0, 255).astype(np.uint8)
    vis_u8 = (merged["visible"] > 0).astype(np.uint8)
    sem_u8 = np.clip(sem_ids, 0, 255).astype(np.uint8)

    vals, cnts = np.unique(sem_ids, return_counts=True)
    order = np.argsort(-cnts)
    stats = [{
        "id": int(vals[i]),
        "name": KITTI360_LABELS.get(int(vals[i]), f"id_{int(vals[i])}"),
        "pct": round(100.0 * int(cnts[i]) / len(merged), 2),
        "count": int(cnts[i]),
    } for i in order[:14]]

    n = int(len(merged))
    mean_conf = round(float(merged["confidence"].mean()), 3)
    vis_pct = round(float(100.0 * (merged["visible"] > 0).mean()), 1)
    z_min = round(float(np.percentile(zs, 1)), 2)
    z_max = round(float(np.percentile(zs, 99)), 2)
    del merged, sem_ids
    gc.collect()

    hdr_dict = {
        "seq": seq_name,
        "win": f"ROI [{x0:.0f}..{x1:.0f}, {y0:.0f}..{y1:.0f}]",
        "is_roi": True,
        "n_windows": n_wins_hit,
        "total_pts": total_raw_in_box,
        "filtered_pts": filtered_pts,
        "shown_pts": n,
        "dropped_pts": dropped_pts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mean_conf": mean_conf,
        "vis_pct": vis_pct,
        "z_min": z_min,
        "z_max": z_max,
        "roi_box": [round(x0, 2), round(x1, 2), round(y0, 2), round(y1, 2)],
        "origin_offset": [
            round(float(ox - ORIGIN[0]), 3),
            round(float(oy - ORIGIN[1]), 3),
            round(float(oz - ORIGIN[2]), 3),
        ],
        "has_vectormap": (seq_name == SEQ) and (EVIDENCE / "vector_map_0003" / "vector_map_0003_local.geojson").is_file(),
        "params": {
            "voxel": 0.0,
            "max_pts": max_pts,
            "min_conf": min_conf,
            "visible_only": visible_only,
            "sem_filter": sem_filter,
            "class_id": class_id,
        },
        "sem_stats": stats,
    }
    raw_hdr = json.dumps(hdr_dict, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(raw_hdr) % 4)) % 4
    hdr_padded = raw_hdr + (b" " * pad)
    hdr_len_bytes = np.uint32(len(hdr_padded)).tobytes()

    payload = b"".join([
        hdr_len_bytes,
        hdr_padded,
        xs.tobytes(),
        ys.tobytes(),
        zs.tobytes(),
        rgb.tobytes(),
        sem_rgb.tobytes(),
        conf_u8.tobytes(),
        vis_u8.tobytes(),
        sem_u8.tobytes(),
    ])
    return Response(payload, mimetype="application/octet-stream")


TRIAL_ANNOT_DIR = EVIDENCE / "manual_trial_0003"


@app.route("/api/trial_annot/save", methods=["POST"])
def api_trial_annot_save():
    body = request.get_json(silent=True) or {}
    features = body.get("features") or []
    seg_points = body.get("seg_points") or []  # list of [point_idx, class_id]
    roi_box = body.get("roi_box")
    TRIAL_ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    gj_path = TRIAL_ANNOT_DIR / "trial_annotations.geojson"
    seg_path = TRIAL_ANNOT_DIR / "trial_seg_points.json"
    saved_at = datetime.now().isoformat(timespec="seconds")
    gj_path.write_text(json.dumps({
        "type": "FeatureCollection",
        "name": f"kitti360_{SEQ}_manual_trial",
        "metadata": {"saved_at": saved_at, "roi_box": roi_box, "n_features": len(features), "n_seg_points": len(seg_points)},
        "features": features,
    }, separators=(",", ":")), encoding="utf-8")
    seg_path.write_text(json.dumps({
        "saved_at": saved_at,
        "roi_box": roi_box,
        "n_seg_points": len(seg_points),
        "points": seg_points,
    }, separators=(",", ":")), encoding="utf-8")
    return jsonify({
        "ok": True,
        "saved_geojson": gj_path.name,
        "saved_seg": seg_path.name,
        "n_features": len(features),
        "n_seg_points": len(seg_points),
        "saved_at": saved_at,
    })


@app.route("/api/trial_annot/load")
def api_trial_annot_load():
    gj_path = TRIAL_ANNOT_DIR / "trial_annotations.geojson"
    seg_path = TRIAL_ANNOT_DIR / "trial_seg_points.json"
    if not gj_path.is_file():
        return jsonify({"available": False, "features": [], "seg_points": []})
    gj = json.loads(gj_path.read_text(encoding="utf-8"))
    seg_pts = []
    if seg_path.is_file():
        seg_pts = json.loads(seg_path.read_text(encoding="utf-8")).get("points", [])
    return jsonify({
        "available": True,
        "features": gj.get("features", []),
        "metadata": gj.get("metadata", {}),
        "seg_points": seg_pts,
    })


@app.route("/api/trial_annot/reset", methods=["POST"])
def api_trial_annot_reset():
    removed = []
    for fn in ("trial_annotations.geojson", "trial_seg_points.json"):
        p = TRIAL_ANNOT_DIR / fn
        if p.is_file():
            p.unlink()
            removed.append(fn)
    return jsonify({"ok": True, "removed": removed})


_T_CAM_RECT_TO_VELO = np.linalg.inv(R_RECT_00 @ T_VELO_TO_CAM0)
_ROAD_Z_CACHE = None


def _get_road_z_at(lx: float, ly: float, fallback_z: float) -> tuple[float, bool]:
    """Lazy 1.0 m local road #7 elevation lookup across drive_0003_sync (~1 MB RAM)."""
    global _ROAD_Z_CACHE
    if _ROAD_Z_CACHE is None:
        st_dir = OFFICIAL_3D_ROOT / SEQ / "static"
        z_map: dict[tuple[int, int], list[float]] = {}
        if st_dir.is_dir():
            ox0, oy0, oz0 = float(ORIGIN[0]), float(ORIGIN[1]), float(ORIGIN[2])
            for pf in sorted(st_dir.glob("*.ply")):
                with open(pf, "rb") as f:
                    n_v = 0
                    while True:
                        ln = f.readline().decode("ascii").strip()
                        if ln.startswith("element vertex "):
                            n_v = int(ln.split()[-1])
                        elif ln == "end_header":
                            break
                    d = np.fromfile(f, dtype=SEM_VERTEX_DTYPE, count=n_v)
                m = d["semantic"] == 7
                if np.any(m):
                    rx = (d["x"][m] - ox0)[::8]
                    ry = (d["y"][m] - oy0)[::8]
                    rz = (d["z"][m] - oz0)[::8]
                    ix = np.floor(rx).astype(np.int32)
                    iy = np.floor(ry).astype(np.int32)
                    for gx, gy, gz in zip(ix.tolist(), iy.tolist(), rz.tolist()):
                        key = (gx, gy)
                        slot = z_map.get(key)
                        if slot is None:
                            z_map[key] = [gz, 1.0]
                        else:
                            slot[0] += gz
                            slot[1] += 1.0
                del d
        _ROAD_Z_CACHE = {k: v[0] / v[1] for k, v in z_map.items()}
    cx, cy = int(np.floor(lx)), int(np.floor(ly))
    if (cx, cy) in _ROAD_Z_CACHE:
        return float(_ROAD_Z_CACHE[(cx, cy)]), True
    # Small 3x3 neighborhood fallback
    vals = [_ROAD_Z_CACHE[(cx + dx, cy + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (cx + dx, cy + dy) in _ROAD_Z_CACHE]
    if vals:
        return float(np.median(vals)), True
    return float(fallback_z), False


def _cam_to_world_mat(fid: int, cam: str) -> tuple[np.ndarray, str, dict]:
    """Return (T_cam_to_world, model_type, intrinsics) for image_00..image_03."""
    if cam in ("image_02", "image_03") and MEI_CAMS.get(cam) is not None:
        return POSES[fid] @ CAM_TO_POSE[cam], "mei", MEI_CAMS[cam]
    T_cr0_w = POSES[fid] @ T_VELO_TO_POSE @ _T_CAM_RECT_TO_VELO
    if cam == "image_01":
        # Rectified stereo right camera sits at (+baseline, 0, 0) in cam0_rect
        fx = float(P_RECT_01[0, 0])
        baseline = -float(P_RECT_01[0, 3]) / fx
        T_shift = np.eye(4, dtype=np.float64)
        T_shift[0, 3] = baseline
        return T_cr0_w @ T_shift, "pinhole", {
            "fx": fx, "fy": float(P_RECT_01[1, 1]),
            "cx": float(P_RECT_01[0, 2]), "cy": float(P_RECT_01[1, 2]),
            "w": 1408, "h": 376,
        }
    return T_cr0_w, "pinhole", {
        "fx": float(P_RECT_00[0, 0]), "fy": float(P_RECT_00[1, 1]),
        "cx": float(P_RECT_00[0, 2]), "cy": float(P_RECT_00[1, 2]),
        "w": 1408, "h": 376,
    }


@app.route("/api/cam2d/raycast", methods=["POST"])
def api_cam2d_raycast():
    body = request.get_json(silent=True) or {}
    try:
        fid = int(body.get("frame", 760))
        cam = str(body.get("cam", "image_00"))
        uvs = body.get("points_uv") or []
        max_dist = float(body.get("max_dist", 45.0))
    except (TypeError, ValueError):
        return jsonify({"error": "Tham số raycast không hợp lệ."}), 400
    if fid not in POSES:
        return jsonify({"error": f"Frame {fid} không có pose."}), 400
    if cam not in ("image_00", "image_01", "image_02", "image_03"):
        cam = "image_00"

    T_c2w, model, intr = _cam_to_world_mat(fid, cam)
    o_w = T_c2w[:3, 3] - ORIGIN
    R = T_c2w[:3, :3]
    z_fallback = float(POSES[fid][2, 3] - ORIGIN[2]) - 0.90

    out = []
    for uv in uvs:
        if len(uv) < 2:
            continue
        u, v = float(uv[0]), float(uv[1])
        if model == "mei":
            d_arr, ok_arr = mei_unproject(np.array([u]), np.array([v]), intr)
            if not ok_arr[0]:
                out.append({"u": round(u, 1), "v": round(v, 1), "ok": False, "reason": "outside_fov"})
                continue
            dc = d_arr[0]
        else:
            dc = np.array([(u - intr["cx"]) / intr["fx"], (v - intr["cy"]) / intr["fy"], 1.0], dtype=np.float64)
            dc /= np.linalg.norm(dc)
        dw = R @ dc
        if dw[2] >= -0.005:
            out.append({"u": round(u, 1), "v": round(v, 1), "ok": False, "reason": "above_horizon"})
            continue
        z_est = z_fallback
        hit_road = False
        pt = None
        t = 0.0
        for _ in range(5):
            t = (z_est - o_w[2]) / dw[2]
            if t <= 0.5 or t > max_dist * 1.4:
                pt = None
                break
            pt = o_w + t * dw
            z_new, hit_road = _get_road_z_at(float(pt[0]), float(pt[1]), z_fallback)
            if abs(z_new - z_est) < 0.008:
                z_est = z_new
                break
            z_est = z_new
        if pt is None or t > max_dist:
            out.append({"u": round(u, 1), "v": round(v, 1), "ok": False, "dist_m": round(float(t), 2) if t > 0 else 999.0, "reason": "too_far"})
            continue
        pt = o_w + ((z_est - o_w[2]) / dw[2]) * dw
        out.append({
            "u": round(u, 1),
            "v": round(v, 1),
            "ok": True,
            "xyz": [round(float(pt[0]), 3), round(float(pt[1]), 3), round(float(pt[2]), 3)],
            "dist_m": round(float(np.linalg.norm(pt - o_w)), 2),
            "hit_road": bool(hit_road),
        })
    return jsonify({
        "ok": True,
        "frame": fid,
        "cam": cam,
        "model": model,
        "cam_origin": [round(float(c), 3) for c in o_w],
        "points": out,
    })


@app.route("/api/cam2d/project", methods=["POST"])
def api_cam2d_project():
    body = request.get_json(silent=True) or {}
    try:
        fid = int(body.get("frame", 760))
        cam = str(body.get("cam", "image_00"))
    except (TypeError, ValueError):
        return jsonify({"error": "frame không hợp lệ."}), 400
    features = body.get("features") or []
    if cam not in ("image_00", "image_01", "image_02", "image_03"):
        cam = "image_00"
    if fid not in POSES:
        return jsonify({"ok": False, "error": f"Frame {fid} không có pose.", "projected": []}), 200

    T_c2w, model, intr = _cam_to_world_mat(fid, cam)
    T_w2c = np.linalg.inv(T_c2w)
    img_w = int(intr["image_width"] if model == "mei" else intr["w"])
    img_h = int(intr["image_height"] if model == "mei" else intr["h"])
    projected = []

    for f in features:
        geom = f.get("geometry") or {}
        gtype = geom.get("type", "")
        is_poly = (gtype == "Polygon")
        coords = (geom.get("coordinates") or [[]])[0] if is_poly else (geom.get("coordinates") or [])
        if len(coords) < 2:
            continue
        pts3 = np.array([[float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else -5.2] for p in coords], dtype=np.float64)
        segs_uv = []

        if model == "mei":
            # Subdivide 3D edges every 0.6 m so lines curve smoothly on fisheye sphere
            dense = []
            for i in range(len(pts3) - 1):
                a, b = pts3[i], pts3[i + 1]
                n_sub = max(1, min(60, int(np.ceil(np.linalg.norm(b - a) / 0.6))))
                for s in range(n_sub):
                    dense.append(a + (s / n_sub) * (b - a))
            dense.append(pts3[-1])
            pw = np.array(dense, dtype=np.float64) + ORIGIN
            pc = (T_w2c @ np.hstack([pw, np.ones((len(pw), 1))]).T).T[:, :3]
            u, v, ok = mei_project(pc, intr)
            cur = []
            for i in range(len(pc)):
                if ok[i]:
                    pt_uv = [round(float(u[i]), 1), round(float(v[i]), 1)]
                    if cur and (abs(pt_uv[0] - cur[-1][0]) > 220 or abs(pt_uv[1] - cur[-1][1]) > 220):
                        if len(cur) >= 2:
                            segs_uv.append(cur)
                        cur = [pt_uv]
                    else:
                        cur.append(pt_uv)
                else:
                    if len(cur) >= 2:
                        segs_uv.append(cur)
                    cur = []
            if len(cur) >= 2:
                segs_uv.append(cur)
        else:
            pw = pts3 + ORIGIN
            p_cr = (T_w2c @ np.hstack([pw, np.ones((len(pw), 1))]).T).T
            cur = []
            def proj_pt(pc):
                return [
                    round(float(intr["fx"] * pc[0] / pc[2] + intr["cx"]), 1),
                    round(float(intr["fy"] * pc[1] / pc[2] + intr["cy"]), 1),
                ]
            for i in range(len(p_cr) - 1):
                a, b = p_cr[i], p_cr[i + 1]
                a_ok, b_ok = a[2] > 1.0, b[2] > 1.0
                if a_ok and b_ok:
                    if not cur:
                        cur.append(proj_pt(a))
                    cur.append(proj_pt(b))
                elif a_ok and not b_ok:
                    alpha = (1.0 - a[2]) / (b[2] - a[2])
                    c = a + alpha * (b - a)
                    if not cur:
                        cur.append(proj_pt(a))
                    cur.append(proj_pt(c))
                    if len(cur) >= 2:
                        segs_uv.append(cur)
                    cur = []
                elif (not a_ok) and b_ok:
                    alpha = (1.0 - a[2]) / (b[2] - a[2])
                    c = a + alpha * (b - a)
                    cur = [proj_pt(c), proj_pt(b)]
                else:
                    if len(cur) >= 2:
                        segs_uv.append(cur)
                    cur = []
            if len(cur) >= 2:
                segs_uv.append(cur)

        if segs_uv:
            projected.append({
                "id": (f.get("properties") or {}).get("id", ""),
                "label": (f.get("properties") or {}).get("label", "stop_line"),
                "is_poly": is_poly,
                "segs": segs_uv,
            })
    return jsonify({"ok": True, "frame": fid, "cam": cam, "model": model, "img_w": img_w, "img_h": img_h, "projected": projected})


@app.route("/api/vectormap")
def api_vectormap():
    seq_name = request.args.get("seq", SEQ)
    version = request.args.get("version", "auto")
    if seq_name != SEQ:
        return jsonify({"available": False, "error": f"Chưa có vector map cho {seq_name}."}), 404
    vdir = EVIDENCE / "vector_map_0003"
    if version == "raw":
        candidates = [vdir / "semantic_map_0003_local.geojson", vdir / "vector_map_0003_local.geojson"]
    elif version == "qa":
        candidates = [vdir / "vector_qa_edited.geojson", vdir / "hdmap_0003_polished.geojson", vdir / "semantic_map_0003_local.geojson"]
    else:
        candidates = [vdir / "hdmap_0003_polished.geojson", vdir / "semantic_map_0003_local.geojson", vdir / "vector_map_0003_local.geojson"]
    gj_path = next((p for p in candidates if p.is_file()), None)
    if gj_path is None:
        return jsonify({"available": False, "error": "Chưa chạy 11_vectorize_geometry.py."}), 404
    data = json.loads(gj_path.read_text(encoding="utf-8"))
    return jsonify({
        "available": True,
        "seq": SEQ,
        "name": data.get("name", ""),
        "source_file": gj_path.name,
        "n_features": len(data.get("features", [])),
        "features": data.get("features", []),
    })


def _build_wgs_fit():
    er = 6378137.0
    lat0 = float(OXTS[0, 0])
    scale = float(np.cos(np.deg2rad(lat0)))
    mx = scale * er * np.deg2rad(OXTS[:, 1])
    my = scale * er * np.log(np.tan(np.deg2rad(90.0 + OXTS[:, 0]) / 2.0))
    fids = sorted(POSES.keys())
    P = np.array([POSES[f][:2, 3] for f in fids], dtype=np.float64)
    Q = np.column_stack([mx[fids], my[fids]])
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = qc - R @ pc

    def to_ll(world_xy):
        mxy = R @ world_xy + t
        lon = float(np.rad2deg(mxy[0] / (scale * er)))
        lat = float(np.rad2deg(2.0 * np.arctan(np.exp(mxy[1] / (scale * er))) - np.pi / 2.0))
        return lat, lon

    return to_ll


def _write_lanelet2_osm_from_lg(path: Path, lg: dict) -> dict[str, int]:
    to_ll = _build_wgs_fit()
    osm = ET.Element("osm", version="0.6", generator="kitti360_viewer_qa_editor")
    nid_cnt = 1
    wid_cnt = 1
    rid_cnt = 1

    def add_node(pt, tags=None):
        nonlocal nid_cnt
        lat, lon = to_ll(np.array([pt[0] + ORIGIN[0], pt[1] + ORIGIN[1]], dtype=np.float64))
        nid = str(nid_cnt); nid_cnt += 1
        nd = ET.SubElement(osm, "node", id=nid, lat=f"{lat:.8f}", lon=f"{lon:.8f}", visible="true", version="1")
        ET.SubElement(nd, "tag", k="local_x", v=f"{pt[0]:.3f}")
        ET.SubElement(nd, "tag", k="local_y", v=f"{pt[1]:.3f}")
        ET.SubElement(nd, "tag", k="ele", v=f"{pt[2] if len(pt) > 2 else 0.0:.3f}")
        if tags:
            for k, v in tags.items():
                ET.SubElement(nd, "tag", k=str(k), v=str(v))
        return nid

    def add_way(pts, tags):
        nonlocal wid_cnt
        nids = [add_node(p) for p in pts]
        wid = str(wid_cnt); wid_cnt += 1
        w = ET.SubElement(osm, "way", id=wid, visible="true", version="1")
        for n in nids:
            ET.SubElement(w, "nd", ref=n)
        for k, v in tags.items():
            ET.SubElement(w, "tag", k=str(k), v=str(v))
        return wid

    way_cache = {}

    def get_or_add_way(pts, tags):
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

    # Carry forward polished road boundaries into QA OSM for completeness
    vdir = EVIDENCE / "vector_map_0003"
    gj_src = vdir / "hdmap_0003_polished.geojson"
    if not gj_src.is_file():
        gj_src = vdir / "semantic_map_0003_local.geojson"
    if gj_src.is_file():
        gj = json.loads(gj_src.read_text(encoding="utf-8"))
        for f in gj.get("features", []):
            if f["properties"].get("layer") == "road_boundary":
                ring = f["geometry"]["coordinates"][0]
                if len(ring) >= 3:
                    add_way(ring, {"type": "curbstone", "subtype": f["properties"].get("ring", "outer")})

    sl_ways = [add_way(sp, {"type": "stop_line"}) for sp in lg.get("stop_lines", []) if len(sp) >= 2]
    reg_osm_ids = {}
    for reg in lg.get("regulatory_elements", []):
        ref_nid = add_node(reg["pos_local"], {"type": reg["subtype"], "subtype": reg["label"], "instance_id": str(reg.get("instance_id", ""))})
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
        lw = get_or_add_way(lb, {"type": "virtual" if is_jct else "line_thin", "subtype": "virtual" if is_jct else "dashed"})
        rw = get_or_add_way(rb, {"type": "virtual" if is_jct else "curbstone", "subtype": "virtual" if is_jct else "road_border"})
        cw = add_way(cl, {"type": "virtual", "subtype": "centerline"})
        loid = str(rid_cnt); rid_cnt += 1
        rel = ET.SubElement(osm, "relation", id=loid, visible="true", version="1")
        ET.SubElement(rel, "member", type="way", ref=lw, role="left")
        ET.SubElement(rel, "member", type="way", ref=rw, role="right")
        ET.SubElement(rel, "member", type="way", ref=cw, role="centerline")
        for rid in ll.get("reg_elements", []):
            if rid in reg_osm_ids:
                ET.SubElement(rel, "member", type="relation", ref=reg_osm_ids[rid], role="regulatory_element")
        ET.SubElement(rel, "tag", k="type", v="lanelet")
        ET.SubElement(rel, "tag", k="subtype", v="road")
        ET.SubElement(rel, "tag", k="one_way", v="yes")
        ET.SubElement(rel, "tag", k="speed_limit", v=str(ll.get("speed_limit_kmh", 50)))
        ET.SubElement(rel, "tag", k="lane_id", v=ll["id"])
        ET.SubElement(rel, "tag", k="direction", v=ll.get("direction", "ego_forward"))
        ET.SubElement(rel, "tag", k="is_junction", v="yes" if is_jct else "no")
        ET.SubElement(rel, "tag", k="bound_source", v=ll.get("bound_source", "human_qa"))

    ET.indent(osm, space="  ")
    ET.ElementTree(osm).write(path, encoding="utf-8", xml_declaration=True)
    return {"nodes": nid_cnt - 1, "ways": wid_cnt - 1, "relations": rid_cnt - 1}


def _compute_qa_diff(base_lg: dict, qa_lg: dict) -> dict:
    from scipy.spatial import cKDTree
    base_cls = [np.array(ll["centerline"], dtype=np.float64)[:, :2] for ll in base_lg.get("lanelets", []) if len(ll.get("centerline", [])) >= 2]
    qa_cls = [np.array(ll["centerline"], dtype=np.float64)[:, :2] for ll in qa_lg.get("lanelets", []) if len(ll.get("centerline", [])) >= 2]
    if base_cls and qa_cls:
        pa = np.vstack(base_cls); pb = np.vstack(qa_cls)
        da, _ = cKDTree(pb).query(pa)
        db, _ = cKDTree(pa).query(pb)
        chamfer = 0.5 * (float(da.mean()) + float(db.mean()))
        rmse = float(np.sqrt(0.5 * (np.mean(da ** 2) + np.mean(db ** 2))))
    else:
        chamfer, rmse = 0.0, 0.0

    b_map = {ll["id"]: ll for ll in base_lg.get("lanelets", [])}
    q_map = {ll["id"]: ll for ll in qa_lg.get("lanelets", [])}
    added = len(set(q_map) - set(b_map))
    deleted = len(set(b_map) - set(q_map))
    edited_speed = sum(1 for k in set(b_map) & set(q_map) if b_map[k].get("speed_limit_kmh") != q_map[k].get("speed_limit_kmh"))
    b_regs = {r["id"]: r.get("label") for r in base_lg.get("regulatory_elements", [])}
    q_regs = {r["id"]: r.get("label") for r in qa_lg.get("regulatory_elements", [])}
    edited_regs = sum(1 for k in set(b_regs) & set(q_regs) if b_regs[k] != q_regs[k])
    return {
        "chamfer_m": round(chamfer, 4),
        "rmse_m": round(rmse, 4),
        "lanelets_base": len(b_map),
        "lanelets_qa": len(q_map),
        "added_lanelets": added,
        "deleted_lanelets": deleted,
        "edited_speed_limits": edited_speed,
        "edited_reg_labels": edited_regs,
        "deleted_markings": len(qa_lg.get("deleted_marking_ids", [])),
    }


@app.route("/api/lanegraph")
def api_lanegraph():
    version = request.args.get("version", "auto")
    vdir = EVIDENCE / "vector_map_0003"
    p_qa = vdir / "lane_graph_0003_qa.json"
    p_pol = vdir / "lane_graph_0003_polished.json"
    p_raw = vdir / "lane_graph_0003.json"

    if version == "qa" and p_qa.is_file():
        target, vlabel = p_qa, "qa"
    elif version == "polished" and p_pol.is_file():
        target, vlabel = p_pol, "polished"
    elif version == "raw" and p_raw.is_file():
        target, vlabel = p_raw, "raw"
    elif p_qa.is_file():
        target, vlabel = p_qa, "qa"
    elif p_pol.is_file():
        target, vlabel = p_pol, "polished"
    elif p_raw.is_file():
        target, vlabel = p_raw, "raw"
    else:
        return jsonify({"available": False, "error": "Chưa chạy 14_build_lanelet2_topology.py."}), 404

    data = json.loads(target.read_text(encoding="utf-8"))
    data["available"] = True
    data["version_loaded"] = vlabel
    data["has_qa"] = p_qa.is_file()
    data["has_polished"] = p_pol.is_file()
    return jsonify(data)


@app.route("/api/qa/save", methods=["POST"])
def api_qa_save():
    vdir = EVIDENCE / "vector_map_0003"
    body = request.get_json(silent=True) or {}
    lg = body.get("lane_graph")
    if not isinstance(lg, dict) or "lanelets" not in lg:
        return jsonify({"error": "Dữ liệu lane_graph không hợp lệ."}), 400
    lg["version"] = "qa"
    lg["n_lanelets"] = len(lg.get("lanelets", []))
    lg["n_edges"] = len(lg.get("edges", []))
    lg["n_regulatory_elements"] = len(lg.get("regulatory_elements", []))
    lg["saved_at"] = datetime.now().isoformat(timespec="seconds")

    p_qa = vdir / "lane_graph_0003_qa.json"
    p_osm = vdir / "hdmap_0003_lanelet2_qa.osm"
    p_qa.write_text(json.dumps(lg, separators=(",", ":")), encoding="utf-8")
    osm_stats = _write_lanelet2_osm_from_lg(p_osm, lg)

    p_base = vdir / "lane_graph_0003_polished.json"
    if not p_base.is_file():
        p_base = vdir / "lane_graph_0003.json"
    diff = _compute_qa_diff(json.loads(p_base.read_text(encoding="utf-8")), lg) if p_base.is_file() else {}
    return jsonify({
        "ok": True,
        "saved_json": p_qa.name,
        "saved_osm": p_osm.name,
        "osm_stats": osm_stats,
        "diff_vs_polished": diff,
    })


@app.route("/api/qa/reset", methods=["POST"])
def api_qa_reset():
    vdir = EVIDENCE / "vector_map_0003"
    for fn in ("lane_graph_0003_qa.json", "hdmap_0003_lanelet2_qa.osm"):
        p = vdir / fn
        if p.is_file():
            p.unlink()
    return jsonify({"ok": True})


@app.route("/api/qa/diff")
def api_qa_diff():
    vdir = EVIDENCE / "vector_map_0003"
    p_qa = vdir / "lane_graph_0003_qa.json"
    p_pol = vdir / "lane_graph_0003_polished.json"
    p_raw = vdir / "lane_graph_0003.json"
    if not p_qa.is_file():
        return jsonify({"available": False, "error": "Chưa có bản QA đã lưu."}), 404
    qa = json.loads(p_qa.read_text(encoding="utf-8"))
    out = {"available": True}
    if p_pol.is_file():
        out["vs_polished"] = _compute_qa_diff(json.loads(p_pol.read_text(encoding="utf-8")), qa)
    if p_raw.is_file():
        out["vs_raw"] = _compute_qa_diff(json.loads(p_raw.read_text(encoding="utf-8")), qa)
    return jsonify(out)


@app.route("/api/qa/download_osm")
def api_qa_download_osm():
    version = request.args.get("version", "auto")
    vdir = EVIDENCE / "vector_map_0003"
    p_qa = vdir / "hdmap_0003_lanelet2_qa.osm"
    p_pol = vdir / "hdmap_0003_lanelet2_polished.osm"
    p_raw = vdir / "hdmap_0003_lanelet2_full.osm"
    if version == "qa" and p_qa.is_file():
        t = p_qa
    elif version == "polished" and p_pol.is_file():
        t = p_pol
    elif version == "raw" and p_raw.is_file():
        t = p_raw
    else:
        t = next((p for p in (p_qa, p_pol, p_raw) if p.is_file()), None)
    if t is None:
        return Response("Not found", status=404)
    return send_file(t, as_attachment=True, download_name=t.name)


@app.route("/api/ortho/meta")
def api_ortho_meta():
    meta_path = EVIDENCE / "ortho" / "ortho_meta.json"
    if not meta_path.is_file():
        return jsonify({"available": False, "layers": []}), 404
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    layers = []
    for lyr in meta.get("layers", []):
        fn = lyr.get("file", "")
        if not fn or not (EVIDENCE / "ortho" / fn).is_file():
            continue
        item = dict(lyr)
        item["url"] = f"/api/evidence/ortho/{fn}"
        layers.append(item)
    return jsonify({"available": bool(layers), "seq": meta.get("seq", SEQ), "layers": layers})


@app.route("/api/vectors_clean")
def api_vectors_clean():
    version = request.args.get("version", "auto")
    vdir = EVIDENCE / "vector_map_0003"
    p_qa = vdir / "vector_qa_edited.geojson"
    p_pol = vdir / "hdmap_0003_polished.geojson"
    p_raw = vdir / "semantic_map_0003_local.geojson"

    if version == "qa" and p_qa.is_file():
        target, vlabel = p_qa, "qa"
    elif version == "polished" and p_pol.is_file():
        target, vlabel = p_pol, "polished"
    elif version == "raw" and p_raw.is_file():
        target, vlabel = p_raw, "raw"
    elif p_qa.is_file():
        target, vlabel = p_qa, "qa"
    elif p_pol.is_file():
        target, vlabel = p_pol, "polished"
    elif p_raw.is_file():
        target, vlabel = p_raw, "raw"
    else:
        return jsonify({"available": False, "error": "Chưa có file vector."}), 404

    data = json.loads(target.read_text(encoding="utf-8"))
    return jsonify({
        "available": True,
        "seq": SEQ,
        "source_file": target.name,
        "version_loaded": vlabel,
        "has_qa_vectors": p_qa.is_file(),
        "has_polished": p_pol.is_file(),
        "n_features": len(data.get("features", [])),
        "features": data.get("features", []),
    })


@app.route("/api/vectors/save_and_rebuild", methods=["POST"])
def api_vectors_save_and_rebuild():
    vdir = EVIDENCE / "vector_map_0003"
    body = request.get_json(silent=True) or {}
    features = body.get("features")
    if not isinstance(features, list) or not features:
        return jsonify({"error": "Danh sách features vector không hợp lệ."}), 400

    p_vec_qa = vdir / "vector_qa_edited.geojson"
    p_lg_qa = vdir / "lane_graph_0003_qa.json"
    p_osm_qa = vdir / "hdmap_0003_lanelet2_qa.osm"

    # Persist edited vectors first (single source of truth!)
    saved_at = datetime.now().isoformat(timespec="seconds")
    p_vec_qa.write_text(json.dumps({
        "type": "FeatureCollection",
        "name": f"kitti360_{SEQ}_vector_qa_edited",
        "metadata": {"stage": "Vector-First QA Edited", "saved_at": saved_at, "n_features": len(features)},
        "features": features,
    }, separators=(",", ":")), encoding="utf-8")

    # Rebuild lanelets strictly from the edited vectors
    lg = rebuild_lanelets_from_vectors(features, POSES, ORIGIN, seq=SEQ, version="qa")
    lg["saved_at"] = saved_at

    # Carry forward optional manual QA overrides (extra drawn lanelets, speed/reg tweaks)
    extra_lls = body.get("extra_lanelets")
    if isinstance(extra_lls, list):
        for ex in extra_lls:
            if isinstance(ex, dict) and ex.get("id") and len(ex.get("centerline", [])) >= 2:
                if not any(x["id"] == ex["id"] for x in lg["lanelets"]):
                    lg["lanelets"].append(ex)
    spd_ov = body.get("speed_overrides") or {}
    if isinstance(spd_ov, dict):
        for ll in lg["lanelets"]:
            if ll["id"] in spd_ov:
                try:
                    ll["speed_limit_kmh"] = int(spd_ov[ll["id"]])
                except (TypeError, ValueError):
                    pass
    reg_ov = body.get("reg_overrides") or {}
    if isinstance(reg_ov, dict):
        for r in lg["regulatory_elements"]:
            if r["id"] in reg_ov:
                r["label"] = str(reg_ov[r["id"]])

    lg["n_lanelets"] = len(lg["lanelets"])
    lg["n_edges"] = len(lg["edges"])
    lg["n_regulatory_elements"] = len(lg["regulatory_elements"])
    p_lg_qa.write_text(json.dumps(lg, separators=(",", ":")), encoding="utf-8")

    to_ll = _build_wgs_fit()
    osm_stats = write_lanelet2_osm(
        p_osm_qa, lg, features, to_ll, ORIGIN, generator="kitti360_viewer_vector_first_qa"
    )

    p_base = vdir / "lane_graph_0003_polished.json"
    if not p_base.is_file():
        p_base = vdir / "lane_graph_0003.json"
    diff = _compute_qa_diff(json.loads(p_base.read_text(encoding="utf-8")), lg) if p_base.is_file() else {}

    lg_resp = dict(lg)
    lg_resp["available"] = True
    lg_resp["version_loaded"] = "qa"
    lg_resp["has_qa"] = True
    lg_resp["has_polished"] = (vdir / "lane_graph_0003_polished.json").is_file()

    return jsonify({
        "ok": True,
        "saved_geojson": p_vec_qa.name,
        "saved_json": p_lg_qa.name,
        "saved_osm": p_osm_qa.name,
        "osm_stats": osm_stats,
        "diff_vs_polished": diff,
        "stats_rebuild": lg.get("stats_rebuild", {}),
        "lane_graph": lg_resp,
    })


@app.route("/api/vectors/reset", methods=["POST"])
def api_vectors_reset():
    vdir = EVIDENCE / "vector_map_0003"
    removed = []
    for fn in ("vector_qa_edited.geojson", "lane_graph_0003_qa.json", "hdmap_0003_lanelet2_qa.osm"):
        p = vdir / fn
        if p.is_file():
            p.unlink()
            removed.append(fn)
    return jsonify({"ok": True, "removed": removed})


DUAL_MESH_CACHE = None


def load_dual_mesh_cache():
    global DUAL_MESH_CACHE
    if DUAL_MESH_CACHE is not None:
        return DUAL_MESH_CACHE
    obj_path = EVIDENCE / "dual_map_0003" / "dual_map_0003_scene.obj"
    mtl_path = EVIDENCE / "dual_map_0003" / "dual_map_0003_scene.mtl"
    if not obj_path.is_file():
        return None
    colors = {}
    if mtl_path.is_file():
        cur_m = None
        for line in mtl_path.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if not p:
                continue
            if p[0] == "newmtl":
                cur_m = p[1]
            elif p[0] == "Kd" and cur_m:
                colors[cur_m] = [int(round(float(x) * 255)) for x in p[1:4]]

    verts = []
    mats = []
    mat_idx = {}
    tris = []  # [i1, i2, i3, mat_id]
    cur_mid = 0
    for line in obj_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([round(float(p[1]), 2), round(float(p[2]), 2), round(float(p[3]), 2)])
        elif p[0] == "usemtl":
            nm = p[1]
            if nm not in mat_idx:
                mat_idx[nm] = len(mats)
                mats.append({"name": nm, "rgb": colors.get(nm, [180, 180, 180])})
            cur_mid = mat_idx[nm]
        elif p[0] == "f":
            tris.append([int(p[1]) - 1, int(p[2]) - 1, int(p[3]) - 1, cur_mid])

    DUAL_MESH_CACHE = {
        "available": True,
        "seq": SEQ,
        "obj_kb": round(obj_path.stat().st_size / 1024.0, 1),
        "n_verts": len(verts),
        "n_tris": len(tris),
        "materials": mats,
        "verts": verts,
        "tris": tris,
    }
    return DUAL_MESH_CACHE


@app.route("/api/dualmap")
def api_dualmap():
    data = load_dual_mesh_cache()
    if data is None:
        return jsonify({"available": False, "error": "Chưa chạy 12_build_dual_map.py."}), 404
    return jsonify(data)


SIM_DATA_CACHE = None


def load_sim_data_cache():
    """Load ego poses (with heading/speed) and real dynamic 3D actor trajectories from KITTI-360 XML."""
    global SIM_DATA_CACHE
    if SIM_DATA_CACHE is not None:
        return SIM_DATA_CACHE

    # Ego frames sorted by fid
    ego_frames = []
    cum_s = 0.0
    prev_xy = None
    for fid in sorted(POSES.keys()):
        M = POSES[fid]
        x = float(M[0, 3] - ORIGIN[0])
        y = float(M[1, 3] - ORIGIN[1])
        z = float(M[2, 3] - ORIGIN[2])
        # Verified earlier: column 0 (+X) aligns 1.000 with vehicle velocity
        yaw = float(np.arctan2(M[1, 0], M[0, 0]))
        if prev_xy is not None:
            cum_s += float(np.hypot(x - prev_xy[0], y - prev_xy[1]))
        prev_xy = (x, y)
        spd_kmh = float(OXTS[fid, 8] * 3.6) if fid < len(OXTS) else 0.0
        ego_frames.append([
            int(fid),
            round(x, 3), round(y, 3), round(z, 3),
            round(yaw, 4), round(spd_kmh, 1), round(cum_s, 1),
        ])

    # Real dynamic actors from XML (dynamic == 1)
    xml_path = ROOT / "data_3d_bboxes" / "train" / f"{SEQ}.xml"
    actors_map = {}
    box_faces = None
    if xml_path.is_file():
        tree = ET.parse(xml_path)
        for ch in tree.getroot():
            if ch.findtext("dynamic") != "1":
                continue
            lbl = ch.findtext("label") or "object"
            inst = ch.findtext("instanceId") or "0"
            ts_txt = ch.findtext("timestamp")
            if not ts_txt:
                continue
            ts = int(ts_txt)
            T_el = ch.find("transform")
            V_el = ch.find("vertices")
            F_el = ch.find("faces")
            if T_el is None or V_el is None:
                continue
            T = parse_opencv_mat(T_el)
            V = parse_opencv_mat(V_el)
            if box_faces is None and F_el is not None:
                box_faces = parse_opencv_mat(F_el).astype(int).tolist()
            Vh = np.hstack([V, np.ones((len(V), 1))])
            Vw = (T @ Vh.T).T[:, :3] - ORIGIN
            key = f"{lbl}_{inst}"
            if key not in actors_map:
                actors_map[key] = {"id": key, "label": lbl, "frames": []}
            actors_map[key]["frames"].append([
                ts,
                [[round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2)] for p in Vw],
            ])

    actors = []
    for a in actors_map.values():
        a["frames"].sort(key=lambda r: r[0])
        # Deduplicate same timestamp if present
        dedup = []
        for r in a["frames"]:
            if not dedup or dedup[-1][0] != r[0]:
                dedup.append(r)
        a["frames"] = dedup
        actors.append(a)

    if box_faces is None:
        box_faces = [[0, 2, 1], [2, 3, 1], [4, 6, 5], [6, 7, 5]]

    SIM_DATA_CACHE = {
        "available": True,
        "seq": SEQ,
        "n_ego": len(ego_frames),
        "n_actors": len(actors),
        "box_faces": box_faces,
        "ego_frames": ego_frames,
        "actors": actors,
    }
    return SIM_DATA_CACHE


@app.route("/api/simdata")
def api_simdata():
    return jsonify(load_sim_data_cache())


@app.route("/api/evidence/<path:fname>")
def api_evidence(fname: str):
    target = (EVIDENCE / fname).resolve()
    if not str(target).startswith(str(EVIDENCE.resolve())) or not target.is_file():
        return Response("Not found", status=404)
    if target.suffix == ".txt":
        return Response(target.read_text(), mimetype="text/plain; charset=utf-8")
    return send_file(target)


@app.route("/api/calibration")
def api_calibration():
    cal_dir = ROOT / "calibration"
    files = {}
    for p in sorted(cal_dir.iterdir()):
        if p.is_file():
            files[p.name] = p.read_text()
    return jsonify(files)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False, threaded=True)
