"""Dual-Representation HDMap PoC for KITTI-360 (2013_05_28_drive_0003_sync).

Builds TWO complementary compact representations from the exact same local ORIGIN:

  [Layer A] Planning / HDMap / E2E GT / Simulator — Lightweight Vector + 3D Primitives
    - Smooth 2.5D Road Surface Mesh (preserves true ~17 m slope; locally smoothed Z)
    - Smooth 2.5D Parking Mesh
    - Cubic-spline smoothed lane_divider_chain & ego_trajectory_ref (control points + error)
    - 3D Primitives derived purely from data_3d_semantics (no XML label cheating):
        * pole / smallpole / lamp       -> Cylinders (cx, cy, z_min, z_max, radius)
        * traffic_sign / traffic_light  -> Oriented 3D Boxes (cx, cy, cz, sx, sy, sz, yaw)
        * guard_rail                    -> Swept 3D Bar along polyline
        * building / garage / wall      -> LOD1 Extruded Footprint Blocks (contour + z_min..z_max)
    - Exports: dual_map_0003_scene.obj (+ .mtl), dual_map_0003_primitives.json

  [Layer B] LiDAR Localization — Compressed Sparse Structural Map + RoadDNA-style Signature
    - loc_sparse_map.npz : permanent vertical structures (0.50 m voxel) + sparse road anchors
                           (1.0 m voxel, conf>=0.8), vegetation & dynamic objects DROPPED,
                           quantized to int16 (2 cm resolution) and zlib-compressed.
    - loc_roaddna.npz    : 1.0 m arc-length lateral cross-section strip along ego corridor
                           (vertical structure height profile + road footprint + landmark flags),
                           zlib-compressed (KB/km comparable to production lightweight strips).
    - Runs a REAL self-test using 60 raw Velodyne HDL-64E scans with perturbed initial poses:
        (1) RoadDNA strip coarse match (longitudinal + lateral)
        (2) Sparse structural KD-tree ICP refinement (2D+Z rigid alignment)

Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/12_build_dual_map.py
"""
from collections import defaultdict
import gc
import json
from pathlib import Path
import resource
import time
import zlib

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
DUAL_DIR = OUT_DIR / "dual_map_0003"
VEC_GJ = OUT_DIR / "vector_map_0003" / "vector_map_0003_local.geojson"
DUAL_DIR.mkdir(parents=True, exist_ok=True)

SEM_VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])

# Permanent structural classes (no vegetation, no dynamic) vs full static classes (no dynamic)
VERT_LOC_IDS = [11, 12, 13, 14, 17, 19, 20, 34, 35, 37, 38]
STATIC_LOC_IDS = [6, 7, 8, 9, 11, 12, 13, 14, 17, 19, 20, 21, 22, 34, 35, 37, 38]
BLOCK_NAMES = {11: "building", 12: "wall", 34: "garage"}
CYL_NAMES = {17: "pole", 37: "smallpole", 38: "lamp"}
BOX_NAMES = {19: "traffic_light", 20: "traffic_sign"}
LINEAR_NAMES = {14: "guard_rail"}

MTL_COLORS = {
    "road": (0.24, 0.27, 0.32),
    "parking": (0.34, 0.38, 0.44),
    "sidewalk": (0.55, 0.56, 0.58),
    "terrain": (0.25, 0.35, 0.22),
    "building": (0.36, 0.56, 0.78),
    "garage": (0.56, 0.48, 0.78),
    "wall": (0.58, 0.58, 0.66),
    "fence": (0.64, 0.58, 0.46),
    "pole": (0.95, 0.60, 0.26),
    "smallpole": (0.98, 0.82, 0.35),
    "lamp": (0.96, 0.85, 0.20),
    "traffic_sign": (0.94, 0.27, 0.27),
    "traffic_light": (0.20, 0.82, 0.45),
    "guard_rail": (0.75, 0.52, 0.98),
    "tree_trunk": (0.45, 0.30, 0.18),
    "tree_canopy": (0.24, 0.58, 0.25),
    "bush": (0.30, 0.52, 0.22),
}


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
    vals = [float(x) for x in path.read_text().strip().split()]
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.array(vals, dtype=np.float64).reshape(3, 4)
    return M


def load_cam_to_pose(path: Path, key: str = "image_00") -> np.ndarray:
    for line in path.read_text().splitlines():
        p = line.strip().split()
        if p and p[0].rstrip(":") == key:
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in p[1:]], dtype=np.float64).reshape(3, 4)
            return M
    raise KeyError(key)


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


def voxel_dedup_xyz(xyz: np.ndarray, tag: np.ndarray, conf: np.ndarray, voxel: float):
    if len(xyz) == 0:
        return xyz, tag, conf
    keys = np.floor(xyz / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    d1, d2 = int(dims[1]), int(dims[2])
    if int(dims[0]) * d1 * d2 < (1 << 62):
        packed = (keys[:, 0] * d1 + keys[:, 1]) * d2 + keys[:, 2]
        order = np.lexsort((-conf, packed))
        _, first = np.unique(packed[order], return_index=True)
    else:
        order = np.lexsort((-conf, keys[:, 2], keys[:, 1], keys[:, 0]))
        ks = keys[order]
        diff = np.ones(len(ks), dtype=bool)
        diff[1:] = np.any(ks[1:] != ks[:-1], axis=1)
        first = np.flatnonzero(diff)
    keep = order[first]
    return xyz[keep], tag[keep], conf[keep]


class ObjBuilder:
    """Minimal multi-material Wavefront OBJ writer for clean 3D primitives & meshes."""
    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.faces_by_mat: dict[str, list[tuple[int, int, int]]] = defaultdict(list)

    def add_vert(self, x: float, y: float, z: float) -> int:
        self.verts.append((float(x), float(y), float(z)))
        return len(self.verts)  # 1-indexed OBJ

    def add_tri(self, mat: str, i1: int, i2: int, i3: int) -> None:
        self.faces_by_mat[mat].append((i1, i2, i3))

    def add_quad(self, mat: str, i1: int, i2: int, i3: int, i4: int) -> None:
        self.faces_by_mat[mat].append((i1, i2, i3))
        self.faces_by_mat[mat].append((i1, i3, i4))

    def add_cylinder(self, mat: str, cx: float, cy: float, z0: float, z1: float, r: float, segs: int = 8) -> None:
        ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
        bot = [self.add_vert(cx + r * np.cos(a), cy + r * np.sin(a), z0) for a in ang]
        top = [self.add_vert(cx + r * np.cos(a), cy + r * np.sin(a), z1) for a in ang]
        cb = self.add_vert(cx, cy, z0)
        ct = self.add_vert(cx, cy, z1)
        for k in range(segs):
            kn = (k + 1) % segs
            self.add_quad(mat, bot[k], bot[kn], top[kn], top[k])
            self.add_tri(mat, cb, bot[kn], bot[k])
            self.add_tri(mat, ct, top[k], top[kn])

    def add_obb(self, mat: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, yaw: float) -> None:
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        c, s = np.cos(yaw), np.sin(yaw)
        local = [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        ]
        v = [self.add_vert(cx + c * lx - s * ly, cy + s * lx + c * ly, cz + lz) for lx, ly, lz in local]
        self.add_quad(mat, v[0], v[3], v[2], v[1])  # bottom
        self.add_quad(mat, v[4], v[5], v[6], v[7])  # top
        for k in range(4):
            kn = (k + 1) % 4
            self.add_quad(mat, v[k], v[kn], v[4 + kn], v[4 + k])

    def add_extruded_poly(self, mat: str, ring_xy: np.ndarray, z0: float, z1: float) -> None:
        if len(ring_xy) < 3:
            return
        n = len(ring_xy)
        bot = [self.add_vert(p[0], p[1], z0) for p in ring_xy]
        top = [self.add_vert(p[0], p[1], z1) for p in ring_xy]
        for k in range(n):
            kn = (k + 1) % n
            self.add_quad(mat, bot[k], bot[kn], top[kn], top[k])
        # Simple fan cap on centroid (good enough for convex/simple LOD1 footprints)
        cxy = ring_xy.mean(axis=0)
        ct = self.add_vert(cxy[0], cxy[1], z1)
        cb = self.add_vert(cxy[0], cxy[1], z0)
        for k in range(n):
            kn = (k + 1) % n
            self.add_tri(mat, ct, top[k], top[kn])
            self.add_tri(mat, cb, bot[kn], bot[k])

    def add_ribbon(self, mat: str, pts_xyz: np.ndarray, width: float, height: float) -> None:
        if len(pts_xyz) < 2:
            return
        hw = width * 0.5
        prev_ids = None
        for k in range(len(pts_xyz)):
            if k == 0:
                t = pts_xyz[1, :2] - pts_xyz[0, :2]
            elif k == len(pts_xyz) - 1:
                t = pts_xyz[-1, :2] - pts_xyz[-2, :2]
            else:
                t = pts_xyz[k + 1, :2] - pts_xyz[k - 1, :2]
            ln = np.linalg.norm(t)
            n = np.array([-t[1] / ln, t[0] / ln]) if ln > 1e-6 else np.array([0.0, 1.0])
            p = pts_xyz[k]
            cur_ids = (
                self.add_vert(p[0] + n[0] * hw, p[1] + n[1] * hw, p[2]),
                self.add_vert(p[0] - n[0] * hw, p[1] - n[1] * hw, p[2]),
                self.add_vert(p[0] - n[0] * hw, p[1] - n[1] * hw, p[2] + height),
                self.add_vert(p[0] + n[0] * hw, p[1] + n[1] * hw, p[2] + height),
            )
            if prev_ids is not None:
                for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
                    self.add_quad(mat, prev_ids[a], prev_ids[b], cur_ids[b], cur_ids[a])
            prev_ids = cur_ids

    def add_dome(self, mat: str, cx: float, cy: float, z_base: float, z_top: float, r_xy: float, segs: int = 8) -> None:
        """Low-poly 2-ring ellipsoid/crown canopy (24 tris) for crisp lightweight 3D trees & bushes."""
        h = max(0.4, z_top - z_base)
        zc = z_base + h * 0.45
        rz_up = h * 0.55
        rz_dn = h * 0.45
        ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
        r_mid = r_xy * 0.72
        ring_lo = [self.add_vert(cx + r_mid * np.cos(a), cy + r_mid * np.sin(a), zc - rz_dn * 0.55) for a in ang]
        ring_md = [self.add_vert(cx + r_xy * np.cos(a), cy + r_xy * np.sin(a), zc) for a in ang]
        v_bot = self.add_vert(cx, cy, z_base)
        v_top = self.add_vert(cx, cy, zc + rz_up)
        for k in range(segs):
            kn = (k + 1) % segs
            self.add_tri(mat, v_bot, ring_lo[kn], ring_lo[k])
            self.add_quad(mat, ring_lo[k], ring_lo[kn], ring_md[kn], ring_md[k])
            self.add_tri(mat, v_top, ring_md[k], ring_md[kn])

    def write(self, obj_path: Path, mtl_path: Path) -> dict[str, int]:
        mtl_lines = []
        for name, (r, g, b) in MTL_COLORS.items():
            mtl_lines.append(f"newmtl {name}\nKd {r:.3f} {g:.3f} {b:.3f}\nKa 0.2 0.2 0.2\nKs 0.1 0.1 0.1\n")
        mtl_path.write_text("\n".join(mtl_lines), encoding="utf-8")

        lines = [f"# KITTI-360 {SEQ} Dual-Map 3D Scene Mesh & Primitives", f"mtllib {mtl_path.name}"]
        for x, y, z in self.verts:
            lines.append(f"v {x:.3f} {y:.3f} {z:.3f}")
        total_faces = 0
        for mat, tris in self.faces_by_mat.items():
            lines.append(f"usemtl {mat}")
            for i1, i2, i3 in tris:
                lines.append(f"f {i1} {i2} {i3}")
            total_faces += len(tris)
        obj_path.write_text("\n".join(lines), encoding="utf-8")
        return {"vertices": len(self.verts), "triangles": total_faces}


def build_surface_mesh(
    mask: np.ndarray,
    z_smooth: np.ndarray,
    gx0: float,
    gy0: float,
    res: float,
    step: int,
    mat: str,
    obj: ObjBuilder,
    z_offset: float = 0.0,
) -> int:
    """Create a smooth 2.5D triangulated surface mesh on a coarse grid directly from occupied cells."""
    H, W = mask.shape
    sh = mask[::step, ::step]
    sz = z_smooth[::step, ::step]
    gH, gW = sh.shape
    vidx = np.full((gH, gW), -1, dtype=np.int32)
    cell = res * step

    # Create vertex only where cell is occupied and elevation finite
    occ_r, occ_c = np.nonzero((sh > 0) & np.isfinite(sz))
    for r, c in zip(occ_r, occ_c):
        x = gx0 + (c * step + 0.5) * res
        y = gy0 + (r * step + 0.5) * res
        vidx[r, c] = obj.add_vert(x, y, float(sz[r, c]) + z_offset)

    tris = 0
    for r in range(gH - 1):
        for c in range(gW - 1):
            a = int(vidx[r, c])
            b = int(vidx[r, c + 1])
            d = int(vidx[r + 1, c])
            e = int(vidx[r + 1, c + 1])
            valid = [v for v in (a, b, e, d) if v >= 0]
            if len(valid) == 4:
                obj.add_quad(mat, a, b, e, d)
                tris += 2
            elif len(valid) == 3:
                obj.add_tri(mat, valid[0], valid[1], valid[2])
                tris += 1
    return tris


def fit_cubic_spline_3d(pts: np.ndarray, n_ctrl: int = 8) -> dict:
    """Fit a compact smooth B-spline approximation and measure max/mean deviation."""
    if len(pts) < 4:
        return {"pts": pts, "rmse_m": 0.0, "max_m": 0.0, "n_raw": len(pts), "n_ctrl": len(pts)}
    d = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    keep = np.concatenate([[True], d > 0.05])
    pu = pts[keep]
    if len(pu) < 4:
        return {"pts": pu, "rmse_m": 0.0, "max_m": 0.0, "n_raw": len(pts), "n_ctrl": len(pu)}
    try:
        s_val = max(0.02, len(pu) * 0.008)
        k = min(3, len(pu) - 1)
        tck, u = splprep([pu[:, 0], pu[:, 1], pu[:, 2]], s=s_val, k=k)
        # Check approximation error at original points
        ev = np.column_stack(splev(u, tck))
        errs = np.linalg.norm(ev[:, :2] - pu[:, :2], axis=1)
        # Compact sample of control/eval points (~1 per 4m for ego, >=6)
        u_out = np.linspace(0.0, 1.0, max(6, min(len(pu), n_ctrl)))
        sm = np.column_stack(splev(u_out, tck))
        return {
            "tck_t": np.round(tck[0], 4).tolist(),
            "tck_c": [np.round(c, 3).tolist() for c in tck[1]],
            "tck_k": int(tck[2]),
            "pts": sm,
            "n_raw": int(len(pts)),
            "n_ctrl": int(len(tck[1][0])),
            "rmse_m": round(float(np.sqrt((errs ** 2).mean())), 3),
            "max_m": round(float(errs.max()), 3),
        }
    except Exception:
        return {"pts": pu, "rmse_m": 0.0, "max_m": 0.0, "n_raw": len(pts), "n_ctrl": len(pu)}


def build_block_primitives(
    pts_by_cls: dict[int, list[np.ndarray]],
    gx0: float,
    gy0: float,
    res: float = 0.50,
) -> list[dict]:
    """Turn vertical wall/building/garage point clouds into clean LOD1 extruded 2D-footprint blocks."""
    blocks = []
    for sid, name in BLOCK_NAMES.items():
        chunks = pts_by_cls.get(sid, [])
        if not chunks:
            continue
        arr = np.vstack(chunks)
        if len(arr) < 80:
            continue
        xmin, ymin = float(arr[:, 0].min()) - 2.0, float(arr[:, 1].min()) - 2.0
        xmax, ymax = float(arr[:, 0].max()) + 2.0, float(arr[:, 1].max()) + 2.0
        W = int(np.ceil((xmax - xmin) / res))
        H = int(np.ceil((ymax - ymin) / res))
        occ = np.zeros((H, W), dtype=np.uint8)
        ix = np.clip(((arr[:, 0] - xmin) / res).astype(np.int32), 0, W - 1)
        iy = np.clip(((arr[:, 1] - ymin) / res).astype(np.int32), 0, H - 1)
        occ[iy, ix] = 1
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, k_close)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
        min_area_m2 = 4.0 if name != "wall" else 2.5
        for cid in range(1, n_cc):
            area_m2 = float(stats[cid, cv2.CC_STAT_AREA]) * res * res
            if area_m2 < min_area_m2:
                continue
            xb = int(stats[cid, cv2.CC_STAT_LEFT])
            yb = int(stats[cid, cv2.CC_STAT_TOP])
            wb = int(stats[cid, cv2.CC_STAT_WIDTH])
            hb = int(stats[cid, cv2.CC_STAT_HEIGHT])
            sub = (labels[yb:yb + hb, xb:xb + wb] == cid).astype(np.uint8)
            # Gather member 3D points for accurate Z bounds
            in_b = (labels[iy, ix] == cid)
            if int(in_b.sum()) < 40:
                continue
            z0 = float(np.percentile(arr[in_b, 2], 3))
            z1 = float(np.percentile(arr[in_b, 2], 97))
            if z1 - z0 < 0.8:
                continue
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            if name in ("building", "garage"):
                # Oriented bounding box for ultra-clean architectural block
                rect = cv2.minAreaRect(c.astype(np.float32))
                box_px = cv2.boxPoints(rect)
                ring = np.column_stack([xmin + (xb + box_px[:, 0] + 0.5) * res, ymin + (yb + box_px[:, 1] + 0.5) * res])
            else:
                # Simplified polygon/OBB for walls
                approx = cv2.approxPolyDP(c, 0.45 / res, True).reshape(-1, 2).astype(np.float64)
                if len(approx) < 3:
                    continue
                ring = np.column_stack([xmin + (xb + approx[:, 0] + 0.5) * res, ymin + (yb + approx[:, 1] + 0.5) * res])
            blocks.append({
                "category": name,
                "ring_xy": np.round(ring, 3).tolist(),
                "z_min": round(z0, 3),
                "z_max": round(z1, 3),
                "height_m": round(z1 - z0, 3),
                "area_m2": round(area_m2, 1),
                "n_pts_src": int(in_b.sum()),
            })
    return blocks


def build_fence_primitives(
    fence_chunks: list[np.ndarray],
    res: float = 0.40,
) -> list[dict]:
    """Convert fence (#13) point clouds into simplified thin extruded strips."""
    if not fence_chunks:
        return []
    arr = np.vstack(fence_chunks)
    if len(arr) < 40:
        return []
    xmin, ymin = float(arr[:, 0].min()) - 2.0, float(arr[:, 1].min()) - 2.0
    xmax, ymax = float(arr[:, 0].max()) + 2.0, float(arr[:, 1].max()) + 2.0
    W = int(np.ceil((xmax - xmin) / res))
    H = int(np.ceil((ymax - ymin) / res))
    occ = np.zeros((H, W), dtype=np.uint8)
    ix = np.clip(((arr[:, 0] - xmin) / res).astype(np.int32), 0, W - 1)
    iy = np.clip(((arr[:, 1] - ymin) / res).astype(np.int32), 0, H - 1)
    occ[iy, ix] = 1
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(occ, connectivity=8)
    fences = []
    for cid in range(1, n_cc):
        area_m2 = float(stats[cid, cv2.CC_STAT_AREA]) * res * res
        if area_m2 < 1.2:
            continue
        xb = int(stats[cid, cv2.CC_STAT_LEFT]); yb = int(stats[cid, cv2.CC_STAT_TOP])
        wb = int(stats[cid, cv2.CC_STAT_WIDTH]); hb = int(stats[cid, cv2.CC_STAT_HEIGHT])
        in_f = labels[iy, ix] == cid
        if int(in_f.sum()) < 25:
            continue
        z0 = float(np.percentile(arr[in_f, 2], 5))
        z1 = float(np.clip(np.percentile(arr[in_f, 2], 95), z0 + 0.8, z0 + 3.2))
        sub = (labels[yb:yb + hb, xb:xb + wb] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        approx = cv2.approxPolyDP(c, 0.45 / res, True).reshape(-1, 2).astype(np.float64)
        if len(approx) < 3:
            continue
        ring = np.column_stack([xmin + (xb + approx[:, 0] + 0.5) * res, ymin + (yb + approx[:, 1] + 0.5) * res])
        fences.append({
            "category": "fence",
            "ring_xy": np.round(ring, 3).tolist(),
            "z_min": round(z0, 3),
            "z_max": round(z1, 3),
            "height_m": round(z1 - z0, 3),
            "n_pts_src": int(in_f.sum()),
        })
    return fences


def build_vegetation_primitives(
    veg_max_z: np.ndarray,
    veg_min_z: np.ndarray,
    veg_cnt: np.ndarray,
    gnd_z: np.ndarray,
    gx0: float,
    gy0: float,
    res: float,
) -> tuple[list[dict], list[dict]]:
    """Separate dense vegetation (#21, 4.6M pts) into lightweight 3D trees & bushes via local canopy peaks."""
    H, W = veg_cnt.shape
    height = np.where(veg_cnt >= 3, veg_max_z - np.where(np.isfinite(gnd_z), gnd_z, veg_min_z), 0.0)
    height = np.clip(height, 0.0, 22.0)
    h_smooth = gaussian_filter(height, sigma=1.1)

    # Tall trees: local canopy peaks separated by >= ~4.5 m
    win_sz = max(5, int(round(4.5 / res)) | 1)
    is_peak = (h_smooth == maximum_filter(h_smooth, size=win_sz)) & (height >= 3.2) & (veg_cnt >= 10)
    pr, pc = np.nonzero(is_peak)
    # Sort descending by height for greedy radius deduplication
    order = np.argsort(-height[pr, pc])
    trees = []
    tree_xy = []
    for idx in order:
        r, c = int(pr[idx]), int(pc[idx])
        cx = gx0 + (c + 0.5) * res
        cy = gy0 + (r + 0.5) * res
        if any(np.hypot(cx - tx, cy - ty) < 3.8 for tx, ty in tree_xy):
            continue
        zt = float(veg_max_z[r, c])
        zg = float(gnd_z[r, c]) if np.isfinite(gnd_z[r, c]) else float(veg_min_z[r, c])
        th = float(np.clip(zt - zg, 3.0, 18.0))
        # Estimate canopy radius from nearby cells above 55% of peak height
        rad_px = int(round(4.5 / res))
        patch = height[max(0, r - rad_px):min(H, r + rad_px + 1), max(0, c - rad_px):min(W, c + rad_px + 1)]
        area_m2 = float((patch >= th * 0.45).sum()) * res * res
        r_canopy = float(np.clip(np.sqrt(area_m2 / np.pi), 1.6, 4.2))
        trees.append({
            "category": "tree",
            "cx": round(cx, 3), "cy": round(cy, 3),
            "z_gnd": round(zg, 3), "z_top": round(zg + th, 3),
            "height_m": round(th, 2),
            "r_canopy": round(r_canopy, 2),
            "r_trunk": round(float(np.clip(0.14 + th * 0.015, 0.16, 0.34)), 3),
        })
        tree_xy.append((cx, cy))

    # Medium bushes / hedges (1.0 m <= h < 3.2 m) away from tall tree centers
    b_win = max(5, int(round(5.0 / res)) | 1)
    is_bpeak = (h_smooth == maximum_filter(h_smooth, size=b_win)) & (height >= 1.1) & (height < 3.2) & (veg_cnt >= 8)
    br, bc = np.nonzero(is_bpeak)
    b_order = np.argsort(-height[br, bc])
    bushes = []
    bush_xy = list(tree_xy)
    for idx in b_order:
        r, c = int(br[idx]), int(bc[idx])
        cx = gx0 + (c + 0.5) * res
        cy = gy0 + (r + 0.5) * res
        if any(np.hypot(cx - tx, cy - ty) < 3.6 for tx, ty in bush_xy):
            continue
        zt = float(veg_max_z[r, c])
        zg = float(gnd_z[r, c]) if np.isfinite(gnd_z[r, c]) else float(veg_min_z[r, c])
        bh = float(np.clip(zt - zg, 1.0, 3.2))
        r_b = float(np.clip(1.0 + bh * 0.45, 1.2, 2.5))
        bushes.append({
            "category": "bush",
            "cx": round(cx, 3), "cy": round(cy, 3),
            "z_gnd": round(zg, 3), "z_top": round(zg + bh, 3),
            "height_m": round(bh, 2), "r_bush": round(r_b, 2),
        })
        bush_xy.append((cx, cy))

    return trees, bushes


def compute_roaddna_signature(
    ego_pts: np.ndarray,
    vert_xyz: np.ndarray,
    road_mask: np.ndarray,
    gx0: float,
    gy0: float,
    b_res: float,
    lat_half: float = 16.0,
    lat_step: float = 1.0,
):
    """Build a TomTom-RoadDNA-inspired compact lateral cross-section strip along ego stations (1 m spacing)."""
    n_s = len(ego_pts)
    n_lat = int(round(2 * lat_half / lat_step))
    # Profiles (uint8 quantized):
    #   vert_prof: max vertical structure height above ego ground (0..10m -> 0..255)
    #   road_prof: binary road occupancy (0 or 1 -> packed later!)
    vert_prof = np.zeros((n_s, n_lat), dtype=np.uint8)
    road_prof = np.zeros((n_s, n_lat), dtype=np.uint8)
    headings = np.zeros(n_s, dtype=np.float32)

    # Pre-index vertical structural points in 2D KDTree for blazing fast station slabs
    tree_v = cKDTree(vert_xyz[:, :2])
    lat_offsets = np.linspace(-lat_half + lat_step * 0.5, lat_half - lat_step * 0.5, n_lat)
    bH, bW = road_mask.shape

    for i in range(n_s):
        if i == 0:
            t = ego_pts[1, :2] - ego_pts[0, :2]
        elif i == n_s - 1:
            t = ego_pts[-1, :2] - ego_pts[-2, :2]
        else:
            t = ego_pts[i + 1, :2] - ego_pts[i - 1, :2]
        yaw = float(np.arctan2(t[1], t[0]))
        headings[i] = yaw
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-np.sin(yaw), np.cos(yaw)])
        origin_xy = ego_pts[i, :2]
        z_gnd = ego_pts[i, 2] - 1.0  # approximate road level (~1.0m below pose body)

        # Sample road mask laterally
        s_pts = origin_xy[None, :] + lat_offsets[:, None] * left[None, :]
        mx = np.floor((s_pts[:, 0] - gx0) / b_res).astype(np.int32)
        my = np.floor((s_pts[:, 1] - gy0) / b_res).astype(np.int32)
        ok = (mx >= 0) & (mx < bW) & (my >= 0) & (my < bH)
        road_prof[i, ok] = road_mask[my[ok], mx[ok]]

        # Gather vertical structure hits inside 2m longitudinal slab around station i
        idxs = tree_v.query_ball_point(origin_xy, r=lat_half + 1.5)
        if idxs:
            pts = vert_xyz[idxs]
            rel = pts[:, :2] - origin_xy[None, :]
            along = rel @ fwd
            slab = np.abs(along) <= 1.0
            if np.any(slab):
                lat = (rel[slab] @ left)
                h = np.clip(pts[slab, 2] - z_gnd, 0.0, 10.0)
                bins = np.floor((lat + lat_half) / lat_step).astype(np.int32)
                ok_b = (bins >= 0) & (bins < n_lat)
                for b, hv in zip(bins[ok_b], h[ok_b]):
                    q = int(round(hv * 25.5))
                    if q > vert_prof[i, b]:
                        vert_prof[i, b] = q

    return headings, vert_prof, road_prof


def run_p2pl_icp(src_pts: np.ndarray, T_init: np.ndarray, T_gt: np.ndarray, tgt_pcd: o3d.geometry.PointCloud) -> tuple[float, float, float]:
    """2-stage Open3D Point-to-Plane ICP (3.5 m -> 1.2 m) returning (xy_err_m, yaw_err_deg, elapsed_ms)."""
    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(src_pts)
    t0 = time.perf_counter()
    reg1 = o3d.pipelines.registration.registration_icp(
        src, tgt_pcd, 3.5, T_init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
    )
    reg2 = o3d.pipelines.registration.registration_icp(
        src, tgt_pcd, 1.2, reg1.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    T_est = reg2.transformation
    xy_err = float(np.linalg.norm(T_est[:2, 3] - T_gt[:2, 3]))
    dR = T_est[:2, :2] @ T_gt[:2, :2].T
    yaw_err = abs(float(np.rad2deg(np.arctan2(dR[1, 0], dR[0, 0]))))
    return xy_err, yaw_err, dt_ms


def run_localization_benchmark(
    poses: dict[int, np.ndarray],
    origin: np.ndarray,
    ego_1m: np.ndarray,
    headings: np.ndarray,
    vert_prof: np.ndarray,
    sparse_vert_xyz: np.ndarray,
    sparse_full_xyz: np.ndarray,
    T_v2p: np.ndarray,
    lat_half: float = 16.0,
    lat_step: float = 1.0,
) -> dict:
    """Self-test 3 lightweight localization strategies on ~60 held-out raw Velodyne HDL-64E scans."""
    rng = np.random.default_rng(42)
    fids = [f for f in range(60, 960, 15) if f in poses]
    tgt_struct = o3d.geometry.PointCloud()
    tgt_struct.points = o3d.utility.Vector3dVector(sparse_vert_xyz.astype(np.float64))
    tgt_struct.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=20))

    tgt_full = o3d.geometry.PointCloud()
    tgt_full.points = o3d.utility.Vector3dVector(sparse_full_xyz.astype(np.float64))
    tgt_full.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=20))

    tree_ego = cKDTree(ego_1m[:, :2])
    n_lat = vert_prof.shape[1]
    vert_f = vert_prof.astype(np.float32) / 25.5

    def scan_pts(fid: int, max_pts: int = 1600):
        pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
        if not pb.is_file():
            return None
        sc = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
        rng_xy = np.linalg.norm(sc[:, :2], axis=1)
        m = (rng_xy > 3.0) & (rng_xy < 32.0) & (sc[:, 2] > -2.2) & (sc[:, 2] < 6.5)
        sub = sc[m]
        if len(sub) < 200:
            return None
        stride = max(1, len(sub) // max_pts)
        return sub[::stride, :3].astype(np.float64)

    init_errs, roaddna_errs, icp_struct_errs, icp_full_errs, icp_full_yaws = [], [], [], [], []
    ms_rd, ms_struct, ms_full = [], [], []

    for fid in fids:
        src_pts = scan_pts(fid, max_pts=1600)
        if src_pts is None:
            continue
        sc_h = np.hstack([src_pts, np.ones((len(src_pts), 1))])
        gt_pose = poses[fid]
        gt_xyz_local = gt_pose[:3, 3] - origin
        T_gt = gt_pose @ T_v2p
        T_gt[:3, 3] -= origin

        _, gt_s = tree_ego.query(gt_xyz_local[:2])
        yaw_gt = float(headings[gt_s])
        fwd = np.array([np.cos(yaw_gt), np.sin(yaw_gt)])
        left = np.array([-np.sin(yaw_gt), np.cos(yaw_gt)])
        d_along = float(rng.uniform(-4.0, 4.0))
        d_lat = float(rng.uniform(-2.0, 2.0))
        d_yaw = float(np.deg2rad(rng.uniform(-4.0, 4.0)))
        init_xy = gt_xyz_local[:2] + d_along * fwd + d_lat * left

        ca, sa = np.cos(d_yaw), np.sin(d_yaw)
        R_d = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        T_init = T_gt.copy()
        T_init[:3, :3] = R_d @ T_init[:3, :3]
        T_init[:2, 3] = init_xy
        init_errs.append(float(np.linalg.norm(T_init[:2, 3] - T_gt[:2, 3])))

        # (B1) Structural-only Point-to-Plane ICP (NO vegetation)
        e_s, _, t_s = run_p2pl_icp(src_pts, T_init, T_gt, tgt_struct)
        icp_struct_errs.append(e_s); ms_struct.append(t_s)

        # (B2) Sparse Static Point-to-Plane ICP (0.75 m voxel, incl. static trees/curbs, NO dynamic)
        e_f, y_f, t_f = run_p2pl_icp(src_pts, T_init, T_gt, tgt_full)
        icp_full_errs.append(e_f); icp_full_yaws.append(y_f); ms_full.append(t_f)

        # (B3) RoadDNA-style height profile matching over 5 longitudinal slabs
        t1 = time.perf_counter()
        rel_pts = (T_init @ sc_h.T).T[:, :3]
        slab_offsets = [-6, -3, 0, 3, 6]
        yaw_i = yaw_gt + d_yaw
        fwd_i = np.array([np.cos(yaw_i), np.sin(yaw_i)])
        left_i = np.array([-np.sin(yaw_i), np.cos(yaw_i)])
        rel_xy = rel_pts[:, :2] - init_xy[None, :]
        along = rel_xy @ fwd_i
        lat = rel_xy @ left_i
        h_all = np.clip(rel_pts[:, 2] - (gt_xyz_local[2] - 1.0), 0.0, 10.0)
        q_profs = np.zeros((len(slab_offsets), n_lat), dtype=np.float32)
        for oi, so in enumerate(slab_offsets):
            sm = (np.abs(along - so) <= 1.5) & (h_all > 0.35)
            if np.any(sm):
                bins = np.floor((lat[sm] + lat_half) / lat_step).astype(np.int32)
                ok = (bins >= 0) & (bins < n_lat)
                for b, hv in zip(bins[ok], h_all[sm][ok]):
                    if hv > q_profs[oi, b]:
                        q_profs[oi, b] = hv

        _, s_center = tree_ego.query(init_xy)
        best_cost = 1e18
        best_pos = init_xy.copy()
        for s_idx in range(max(6, s_center - 10), min(len(ego_1m) - 6, s_center + 11)):
            for shift in range(-3, 4):
                cost = 0.0
                for oi, so in enumerate(slab_offsets):
                    mp = vert_f[s_idx + so]
                    qp = q_profs[oi]
                    if shift >= 0:
                        cost += float(np.mean(np.abs(qp[shift:] - mp[:n_lat - shift])))
                    else:
                        cost += float(np.mean(np.abs(qp[:n_lat + shift] - mp[-shift:])))
                if cost < best_cost:
                    best_cost = cost
                    lv = np.array([-np.sin(headings[s_idx]), np.cos(headings[s_idx])])
                    best_pos = ego_1m[s_idx, :2] + (shift * lat_step) * lv
        ms_rd.append((time.perf_counter() - t1) * 1000.0)
        roaddna_errs.append(float(np.linalg.norm(best_pos - gt_xyz_local[:2])))

    return {
        "n_queries": len(init_errs),
        "init_median_m": round(float(np.median(init_errs)), 3),
        "init_p95_m": round(float(np.percentile(init_errs, 95)), 3),
        "roaddna_median_m": round(float(np.median(roaddna_errs)), 3),
        "roaddna_p95_m": round(float(np.percentile(roaddna_errs, 95)), 3),
        "roaddna_ms": round(float(np.median(ms_rd)), 2),
        "struct_icp_median_m": round(float(np.median(icp_struct_errs)), 3),
        "struct_icp_p95_m": round(float(np.percentile(icp_struct_errs, 95)), 3),
        "struct_icp_ms": round(float(np.median(ms_struct)), 2),
        "struct_lt05_pct": round(float(100.0 * np.mean(np.array(icp_struct_errs) < 0.5)), 1),
        "full_icp_median_m": round(float(np.median(icp_full_errs)), 3),
        "full_icp_p95_m": round(float(np.percentile(icp_full_errs, 95)), 3),
        "full_icp_yaw_med_deg": round(float(np.median(icp_full_yaws)), 3),
        "full_icp_ms": round(float(np.median(ms_full)), 2),
        "full_lt05_pct": round(float(100.0 * np.mean(np.array(icp_full_errs) < 0.5)), 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    fids = sorted(poses.keys())
    origin = poses[fids[0]][:3, 3].copy()
    T_c2p = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt", "image_00")
    T_v2p = T_c2p @ np.linalg.inv(load_mat34(ROOT / "calibration" / "calib_cam_to_velo.txt"))

    st_dir = ROOT / "data_3d_semantics" / "train" / SEQ / "static"
    ply_files = sorted(st_dir.glob("*.ply"))
    raw_disk_mb = sum(f.stat().st_size for f in ply_files) / (1024.0 * 1024.0)

    print(f"Pass 1: scanning {len(ply_files)} PLYs ({raw_disk_mb:.1f} MB total)...", flush=True)
    xmin, ymin = 1e18, 1e18
    xmax, ymax = -1e18, -1e18
    lm_inst: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    block_pts: dict[int, list[np.ndarray]] = defaultdict(list)
    fence_chunks: list[np.ndarray] = []
    vert_loc_xyz, vert_loc_tag, vert_loc_conf = [], [], []
    full_loc_xyz, full_loc_tag, full_loc_conf = [], [], []
    road_loc_xyz, road_loc_tag, road_loc_conf = [], [], []
    total_raw_pts = 0
    veg_pts = 0

    for pf in ply_files:
        d = read_ply_vertices(pf)
        total_raw_pts += len(d)
        veg_pts += int((d["semantic"] == 21).sum())
        xs = d["x"] - origin[0]
        ys = d["y"] - origin[1]
        zs = d["z"] - origin[2]

        m_r = np.isin(d["semantic"], [6, 7, 8, 9, 22])
        if np.any(m_r):
            xmin = min(xmin, float(xs[m_r].min())); xmax = max(xmax, float(xs[m_r].max()))
            ymin = min(ymin, float(ys[m_r].min())); ymax = max(ymax, float(ys[m_r].max()))
        m_r7 = d["semantic"] == 7
        if np.any(m_r7):
            mr_hi = m_r7 & (d["visible"] > 0) & (d["confidence"] >= 0.8)
            if np.any(mr_hi):
                rz, rt, rc = voxel_dedup_xyz(
                    np.column_stack([xs[mr_hi], ys[mr_hi], zs[mr_hi]]).astype(np.float32),
                    np.full(int(mr_hi.sum()), 7, dtype=np.uint8),
                    d["confidence"][mr_hi].astype(np.float32),
                    voxel=1.00,
                )
                road_loc_xyz.append(rz); road_loc_tag.append(rt); road_loc_conf.append(rc)

        # Permanent vertical structures for Localization Map B1 (0.50 m voxel, NO vegetation)
        m_v = np.isin(d["semantic"], VERT_LOC_IDS) & (d["confidence"] >= 0.5)
        if np.any(m_v):
            vz, vt, vc = voxel_dedup_xyz(
                np.column_stack([xs[m_v], ys[m_v], zs[m_v]]).astype(np.float32),
                d["semantic"][m_v].astype(np.uint8),
                d["confidence"][m_v].astype(np.float32),
                voxel=0.50,
            )
            vert_loc_xyz.append(vz); vert_loc_tag.append(vt); vert_loc_conf.append(vc)

        # Full static sparse geometry for Localization Map B2 (0.75 m voxel, incl. foliage/curbs, NO dynamic)
        m_fs = np.isin(d["semantic"], STATIC_LOC_IDS) & (d["confidence"] >= 0.5)
        if np.any(m_fs):
            fz, ft, fc = voxel_dedup_xyz(
                np.column_stack([xs[m_fs], ys[m_fs], zs[m_fs]]).astype(np.float32),
                d["semantic"][m_fs].astype(np.uint8),
                d["confidence"][m_fs].astype(np.float32),
                voxel=0.75,
            )
            full_loc_xyz.append(fz); full_loc_tag.append(ft); full_loc_conf.append(fc)

        # Blocks (building, garage, wall) & Fence (#13)
        for bid in BLOCK_NAMES:
            mb = d["semantic"] == bid
            if np.any(mb):
                bxyz = np.column_stack([xs[mb], ys[mb], zs[mb]]).astype(np.float32)
                step_b = max(1, len(bxyz) // 40000)
                block_pts[bid].append(bxyz[::step_b])
        mf = d["semantic"] == 13
        if np.any(mf):
            fxyz = np.column_stack([xs[mf], ys[mf], zs[mf]]).astype(np.float32)
            step_f = max(1, len(fxyz) // 25000)
            fence_chunks.append(fxyz[::step_f])

        # Instance-level primitives (pole, smallpole, lamp, sign, light, guard_rail)
        m_lm = np.isin(d["semantic"], list(CYL_NAMES) + list(BOX_NAMES) + list(LINEAR_NAMES))
        if np.any(m_lm):
            sids = d["semantic"][m_lm]
            iids = d["instance"][m_lm]
            lx, ly, lz = xs[m_lm], ys[m_lm], zs[m_lm]
            for sid in np.unique(sids):
                ms = sids == sid
                for iid in np.unique(iids[ms]):
                    if iid < 0:
                        continue
                    mi = ms & (iids == iid)
                    lm_inst[(int(sid), int(iid))].append(np.column_stack([lx[mi], ly[mi], lz[mi]]).astype(np.float32))
        del d
        gc.collect()

    # Build smoothed 2.5D grids for ALL static surfaces (road, parking, sidewalk, terrain) + vegetation height
    gx0, gy0 = float(np.floor(xmin - 4.0)), float(np.floor(ymin - 4.0))
    gx1, gy1 = float(np.ceil(xmax + 4.0)), float(np.ceil(ymax + 4.0))
    b_res = 0.50
    W, H = int(np.ceil((gx1 - gx0) / b_res)), int(np.ceil((gy1 - gy0) / b_res))
    road_mask = np.zeros((H, W), dtype=np.uint8)
    park_mask = np.zeros((H, W), dtype=np.uint8)
    sw_mask = np.zeros((H, W), dtype=np.uint8)
    ter_mask = np.zeros((H, W), dtype=np.uint8)
    z_sum = np.zeros((H, W), dtype=np.float32)
    z_cnt = np.zeros((H, W), dtype=np.float32)
    v_max = np.full((H, W), -1e9, dtype=np.float32)
    v_min = np.full((H, W), 1e9, dtype=np.float32)
    v_cnt = np.zeros((H, W), dtype=np.int32)

    print("Pass 2: building locally-flattened 2.5D static grids + vegetation canopy...", flush=True)
    for pf in ply_files:
        d = read_ply_vertices(pf)
        xs = d["x"] - origin[0]
        ys = d["y"] - origin[1]
        zs = (d["z"] - origin[2]).astype(np.float32)
        sids = d["semantic"]

        def splat_surf(m_sel, mask_arr, add_z: bool = True):
            if not np.any(m_sel):
                return
            ix = np.clip(((xs[m_sel] - gx0) / b_res).astype(np.int32), 0, W - 1)
            iy = np.clip(((ys[m_sel] - gy0) / b_res).astype(np.int32), 0, H - 1)
            mask_arr[iy, ix] = 1
            if add_z:
                np.add.at(z_sum, (iy, ix), zs[m_sel])
                np.add.at(z_cnt, (iy, ix), 1.0)

        splat_surf(sids == 7, road_mask, True)
        splat_surf(sids == 9, park_mask, True)
        splat_surf(sids == 8, sw_mask, True)
        splat_surf(np.isin(sids, [6, 22]), ter_mask, True)

        m_veg = sids == 21
        if np.any(m_veg):
            ix = np.clip(((xs[m_veg] - gx0) / b_res).astype(np.int32), 0, W - 1)
            iy = np.clip(((ys[m_veg] - gy0) / b_res).astype(np.int32), 0, H - 1)
            zv = zs[m_veg]
            np.maximum.at(v_max, (iy, ix), zv)
            np.minimum.at(v_min, (iy, ix), zv)
            np.add.at(v_cnt, (iy, ix), 1)
        del d
        gc.collect()

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    road_clean = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, k3)
    park_clean = cv2.morphologyEx(park_mask, cv2.MORPH_CLOSE, k3)
    sw_clean = cv2.morphologyEx(sw_mask, cv2.MORPH_CLOSE, k3)
    ter_clean = cv2.morphologyEx(ter_mask, cv2.MORPH_CLOSE, k3)
    # Prevent terrain/sidewalk overlapping on top of road cells cleanly
    sw_clean[road_clean > 0] = 0
    ter_clean[(road_clean > 0) | (sw_clean > 0) | (park_clean > 0)] = 0

    valid = (z_cnt > 0).astype(np.float32)
    z_raw = np.where(z_cnt > 0, z_sum / np.maximum(z_cnt, 1.0), 0.0)
    z_num = gaussian_filter(z_raw * valid, sigma=2.5)
    z_den = gaussian_filter(valid, sigma=2.5)
    z_smooth = np.where(z_den > 0.02, z_num / np.maximum(z_den, 1e-4), np.nan)
    del z_sum, z_cnt, z_raw, valid, z_num, z_den

    # ---- Layer A: Build Complete Static Lightweight 3D Mesh + Primitives (NO ghosts/dynamic/parked cars!) ----
    obj = ObjBuilder()
    road_tris = build_surface_mesh(road_clean, z_smooth, gx0, gy0, b_res, step=4, mat="road", obj=obj)            # 2.0 m
    park_tris = build_surface_mesh(park_clean, z_smooth, gx0, gy0, b_res, step=4, mat="parking", obj=obj, z_offset=-0.02)
    sw_tris = build_surface_mesh(sw_clean, z_smooth, gx0, gy0, b_res, step=4, mat="sidewalk", obj=obj, z_offset=0.10)  # raised ~10 cm curb
    ter_tris = build_surface_mesh(ter_clean, z_smooth, gx0, gy0, b_res, step=8, mat="terrain", obj=obj, z_offset=-0.05) # 4.0 m coarse terrain

    trees, bushes = build_vegetation_primitives(v_max, v_min, v_cnt, z_smooth, gx0, gy0, b_res)
    for tr in trees:
        z_split = tr["z_gnd"] + tr["height_m"] * 0.42
        obj.add_cylinder("tree_trunk", tr["cx"], tr["cy"], tr["z_gnd"], z_split, tr["r_trunk"], segs=6)
        obj.add_dome("tree_canopy", tr["cx"], tr["cy"], z_split - 0.35, tr["z_top"], tr["r_canopy"], segs=8)
    for bu in bushes:
        obj.add_dome("bush", bu["cx"], bu["cy"], bu["z_gnd"], bu["z_top"], bu["r_bush"], segs=6)
    del v_max, v_min, v_cnt

    cylinders, boxes, guard_rails = [], [], []
    for (sid, iid), parts in sorted(lm_inst.items()):
        arr = np.vstack(parts)
        if len(arr) < 15:
            continue
        cx, cy = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        z0, z1 = float(np.percentile(arr[:, 2], 2)), float(np.percentile(arr[:, 2], 98))
        if sid in CYL_NAMES:
            cat = CYL_NAMES[sid]
            rad = float(np.clip(np.median(np.linalg.norm(arr[:, :2] - np.array([cx, cy]), axis=1)), 0.07, 0.28))
            obj.add_cylinder(cat, cx, cy, z0, max(z1, z0 + 0.5), rad, segs=8)
            cylinders.append({"category": cat, "id": iid, "cx": round(cx, 3), "cy": round(cy, 3), "z0": round(z0, 3), "z1": round(max(z1, z0 + 0.5), 3), "r": round(rad, 3)})
        elif sid in BOX_NAMES:
            cat = BOX_NAMES[sid]
            c2 = arr[:, :2] - np.array([cx, cy])
            evals, evecs = np.linalg.eigh(np.cov(c2.T))
            major = evecs[:, 1]
            yaw = float(np.arctan2(major[1], major[0]))
            u = c2 @ major
            v = c2 @ evecs[:, 0]
            sx = float(np.clip(np.percentile(u, 97) - np.percentile(u, 3), 0.25, 2.5))
            sy = float(np.clip(np.percentile(v, 97) - np.percentile(v, 3), 0.12, 1.2))
            sz = float(np.clip(z1 - z0, 0.25, 2.0))
            cz = 0.5 * (z0 + z1)
            obj.add_obb(cat, cx, cy, cz, sx, sy, sz, yaw)
            boxes.append({"category": cat, "id": iid, "cx": round(cx, 3), "cy": round(cy, 3), "cz": round(cz, 3), "sx": round(sx, 3), "sy": round(sy, 3), "sz": round(sz, 3), "yaw": round(yaw, 4)})
        elif sid in LINEAR_NAMES:
            c2 = arr[:, :2] - arr[:, :2].mean(axis=0)
            _, evecs = np.linalg.eigh(np.cov(c2.T))
            major = evecs[:, 1]
            pu = c2 @ major
            bins = np.linspace(float(pu.min()), float(pu.max()), 12)
            poly = []
            for b in range(len(bins) - 1):
                m = (pu >= bins[b]) & (pu <= bins[b + 1])
                if np.any(m):
                    poly.append([float(arr[m, 0].mean()), float(arr[m, 1].mean()), float(np.median(arr[m, 2])) - 0.35])
            if len(poly) >= 2:
                pa = np.array(poly, dtype=np.float64)
                obj.add_ribbon("guard_rail", pa, width=0.20, height=0.70)
                guard_rails.append({"category": "guard_rail", "id": iid, "pts": np.round(pa, 3).tolist(), "width": 0.20, "height": 0.70})

    blocks = build_block_primitives(block_pts, gx0, gy0, res=0.50)
    for bl in blocks:
        obj.add_extruded_poly(bl["category"], np.array(bl["ring_xy"], dtype=np.float64), bl["z_min"], bl["z_max"])
    fences = build_fence_primitives(fence_chunks, res=0.40)
    for fc in fences:
        obj.add_extruded_poly("fence", np.array(fc["ring_xy"], dtype=np.float64), fc["z_min"], fc["z_max"])

    obj_path = DUAL_DIR / "dual_map_0003_scene.obj"
    mtl_path = DUAL_DIR / "dual_map_0003_scene.mtl"
    obj_stats = obj.write(obj_path, mtl_path)

    # Fit smooth Cubic Splines to ego_trajectory_ref + long lane_divider_chain features from Step 1
    splines = []
    vec_gj = json.loads(VEC_GJ.read_text(encoding="utf-8"))
    for feat in vec_gj["features"]:
        lyr = feat["properties"]["layer"]
        if lyr in ("ego_trajectory_ref", "lane_divider_chain"):
            pts = np.array(feat["geometry"]["coordinates"], dtype=np.float64)
            n_ctrl = max(12, min(200, int(len(pts) // 2))) if lyr == "ego_trajectory_ref" else max(6, min(18, len(pts)))
            sp = fit_cubic_spline_3d(pts, n_ctrl=n_ctrl)
            splines.append({
                "id": feat["properties"].get("id", lyr),
                "layer": lyr,
                "n_raw": sp["n_raw"],
                "n_ctrl": sp["n_ctrl"],
                "rmse_m": sp["rmse_m"],
                "max_m": sp["max_m"],
                "pts": np.round(sp["pts"], 3).tolist(),
            })

    prim_path = DUAL_DIR / "dual_map_0003_primitives.json"
    prim_payload = {
        "seq": SEQ,
        "origin_world": np.round(origin, 3).tolist(),
        "road_mesh_tris": road_tris,
        "parking_mesh_tris": park_tris,
        "sidewalk_mesh_tris": sw_tris,
        "terrain_mesh_tris": ter_tris,
        "cylinders": cylinders,
        "boxes": boxes,
        "guard_rails": guard_rails,
        "blocks": blocks,
        "fences": fences,
        "trees": trees,
        "bushes": bushes,
        "splines": splines,
    }
    prim_path.write_text(json.dumps(prim_payload, separators=(",", ":")), encoding="utf-8")

    # ---- Layer B: Compressed Localization Maps + RoadDNA Signature ----
    sv_xyz, sv_tag, sv_conf = voxel_dedup_xyz(
        np.vstack(vert_loc_xyz), np.concatenate(vert_loc_tag), np.concatenate(vert_loc_conf), voxel=0.50
    )
    sr_xyz, sr_tag, sr_conf = voxel_dedup_xyz(
        np.vstack(road_loc_xyz), np.concatenate(road_loc_tag), np.concatenate(road_loc_conf), voxel=1.00
    )
    sf_xyz, sf_tag, sf_conf = voxel_dedup_xyz(
        np.vstack(full_loc_xyz), np.concatenate(full_loc_tag), np.concatenate(full_loc_conf), voxel=0.75
    )

    def save_quantized_npz(path: Path, xyz_arr: np.ndarray, tag_arr: np.ndarray) -> float:
        ctr = xyz_arr.mean(axis=0).astype(np.float32)
        qs = 0.02
        xq = np.clip(np.round((xyz_arr - ctr) / qs), -32767, 32767).astype(np.int16)
        np.savez_compressed(path, xyz_q=xq, tag=tag_arr, center=ctr, q_step=np.float32(qs))
        return path.stat().st_size / 1024.0

    loc_xyz = np.vstack([sv_xyz, sr_xyz])
    loc_tag = np.concatenate([sv_tag, sr_tag])
    loc_sparse_path = DUAL_DIR / "loc_sparse_struct.npz"
    sparse_kb = save_quantized_npz(loc_sparse_path, loc_xyz, loc_tag)

    loc_full_path = DUAL_DIR / "loc_sparse_fullstatic.npz"
    full_sparse_kb = save_quantized_npz(loc_full_path, sf_xyz, sf_tag)

    # Build ego 1.0 m arc-length stations for RoadDNA signature (built from static height envelope >0.35m)
    ego_raw = np.array([poses[f][:3, 3] - origin for f in fids], dtype=np.float64)
    ds = np.linalg.norm(np.diff(ego_raw[:, :2], axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(ds)])
    ego_len_m = float(s_cum[-1])
    s_new = np.arange(0.0, ego_len_m, 1.0)
    ego_1m = np.column_stack([np.interp(s_new, s_cum, ego_raw[:, k]) for k in range(3)])

    sf_above_gnd = sf_xyz[~np.isin(sf_tag, [6, 7, 8, 9, 22])]
    headings, vert_prof, road_prof = compute_roaddna_signature(
        ego_1m, sf_above_gnd, road_clean, gx0, gy0, b_res, lat_half=16.0, lat_step=1.0
    )
    road_packed = np.packbits(road_prof, axis=1)
    roaddna_path = DUAL_DIR / "loc_roaddna.npz"
    np.savez_compressed(
        roaddna_path,
        stations_xy=ego_1m[:, :2].astype(np.float16),
        headings=headings.astype(np.float16),
        vert_prof=vert_prof,
        road_packed=road_packed,
    )

    print("Pass 3: running real LiDAR localization self-test on 60 Velodyne scans...", flush=True)
    bench = run_localization_benchmark(poses, origin, ego_1m, headings, vert_prof, sv_xyz, sf_xyz, T_v2p)

    # Size calculations (KB/km)
    km = ego_len_m / 1000.0
    obj_kb = obj_path.stat().st_size / 1024.0
    prim_kb = prim_path.stat().st_size / 1024.0
    vec_kb = VEC_GJ.stat().st_size / 1024.0
    roaddna_kb = roaddna_path.stat().st_size / 1024.0
    raw_kb_km = (raw_disk_mb * 1024.0) / km

    # ---- Visual comparison figure ----
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), dpi=130)
    fig.patch.set_facecolor("#0b1017")
    for ax in axes:
        ax.set_facecolor("#0b1017")

    # Zoom straight + junction onto the dual layers (big intersection: -675..-595, -630..-550)
    ext = [-675, -595, -630, -550]
    # Panel 1: Layer A (Complete Static Primitives incl. Trees/Bushes/Fences + Road Mesh + Splines)
    for tr in trees:
        if ext[0] - 5 <= tr["cx"] <= ext[1] + 5 and ext[2] - 5 <= tr["cy"] <= ext[3] + 5:
            axes[0].add_patch(plt.Circle((tr["cx"], tr["cy"]), tr["r_canopy"], facecolor="#22c55e", edgecolor="#14532d", alpha=0.35, lw=0.8, zorder=1))
    for bu in bushes:
        if ext[0] - 5 <= bu["cx"] <= ext[1] + 5 and ext[2] - 5 <= bu["cy"] <= ext[3] + 5:
            axes[0].add_patch(plt.Circle((bu["cx"], bu["cy"]), bu["r_bush"], facecolor="#4d7c0f", edgecolor="#365314", alpha=0.35, lw=0.6, zorder=1))
    for bl in blocks:
        r = np.array(bl["ring_xy"])
        if ext[0] - 20 <= r[:, 0].mean() <= ext[1] + 20 and ext[2] - 20 <= r[:, 1].mean() <= ext[3] + 20:
            axes[0].add_patch(MplPolygon(r, closed=True, facecolor="#60a5fa", edgecolor="#93c5fd", alpha=0.45, lw=1.0))
    for fc in fences:
        r = np.array(fc["ring_xy"])
        if ext[0] - 10 <= r[:, 0].mean() <= ext[1] + 10 and ext[2] - 10 <= r[:, 1].mean() <= ext[3] + 10:
            axes[0].add_patch(MplPolygon(r, closed=True, facecolor="#a16207", edgecolor="#facc15", alpha=0.45, lw=0.8))
    for gr in guard_rails:
        p = np.array(gr["pts"])
        axes[0].plot(p[:, 0], p[:, 1], color="#c084fc", lw=2.5)
    for feat in vec_gj["features"]:
        lyr = feat["properties"]["layer"]
        if lyr == "road_boundary":
            p = np.array(feat["geometry"]["coordinates"][0])
            if feat["properties"]["ring"] == "outer":
                axes[0].fill(p[:, 0], p[:, 1], color="#1e293b", alpha=0.9, zorder=0)
            else:
                axes[0].fill(p[:, 0], p[:, 1], color="#0b1017", zorder=1)
            axes[0].plot(p[:, 0], p[:, 1], color="#00e5ff", lw=1.1, zorder=2)
    for sp in splines:
        p = np.array(sp["pts"])
        col = "#34d399" if sp["layer"] == "ego_trajectory_ref" else "#f87171"
        ls = ":" if sp["layer"] == "ego_trajectory_ref" else "-"
        axes[0].plot(p[:, 0], p[:, 1], color=col, ls=ls, lw=1.5, zorder=3)
    for c in cylinders:
        if ext[0] <= c["cx"] <= ext[1] and ext[2] <= c["cy"] <= ext[3]:
            axes[0].scatter([c["cx"]], [c["cy"]], s=36, c="#fb923c", edgecolors="black", lw=0.4, zorder=5)
    for b in boxes:
        if ext[0] <= b["cx"] <= ext[1] and ext[2] <= b["cy"] <= ext[3]:
            col = "#22c55e" if b["category"] == "traffic_light" else "#ef4444"
            axes[0].scatter([b["cx"]], [b["cy"]], s=48, marker="s", c=col, edgecolors="white", lw=0.5, zorder=6)
    axes[0].set_xlim(ext[0], ext[1]); axes[0].set_ylim(ext[2], ext[3]); axes[0].set_aspect("equal")
    axes[0].set_title(f"(A) Planning/HDMap: Mesh + Primitives\n{prim_kb:.0f} KB + {vec_kb:.0f} KB vector ({obj_stats['triangles']:,} tris)", color="#f8fafc", fontsize=10.5)

    # Panel 2: Layer B2 (Sparse static localization cloud 0.75m — incl. trees/curbs, NO dynamic!)
    m_in = (sf_xyz[:, 0] >= ext[0]) & (sf_xyz[:, 0] <= ext[1]) & (sf_xyz[:, 1] >= ext[2]) & (sf_xyz[:, 1] <= ext[3])
    lp = sf_xyz[m_in]; lt = sf_tag[m_in]
    m_gnd = np.isin(lt, [6, 7, 8, 9, 22])
    m_veg = lt == 21
    m_str = (~m_gnd) & (~m_veg)
    axes[1].scatter(lp[m_gnd, 0], lp[m_gnd, 1], s=1.4, c="#475569", label="ground/road/sidewalk")
    axes[1].scatter(lp[m_veg, 0], lp[m_veg, 1], s=1.8, c="#4ade80", alpha=0.55, label="static trees (0.75m)")
    axes[1].scatter(lp[m_str, 0], lp[m_str, 1], s=3.0, c="#fbbf24", label="poles/signs/walls")
    axes[1].set_xlim(ext[0], ext[1]); axes[1].set_ylim(ext[2], ext[3]); axes[1].set_aspect("equal")
    axes[1].legend(loc="upper left", fontsize=8, facecolor="#111827", edgecolor="#334155", labelcolor="#f1f5f9")
    axes[1].set_title(f"(B2) Localization: Sparse Static (0.75m)\n{full_sparse_kb/1024:.2f} MB ({full_sparse_kb/km:.0f} KB/km) | ICP med={bench['full_icp_median_m']} m", color="#f8fafc", fontsize=10.5)

    # Panel 3: RoadDNA compressed cross-section signature strip (full 1.38 km!)
    im = axes[2].imshow(vert_prof.T, aspect="auto", origin="lower", cmap="magma", extent=[0, len(ego_1m), -16, 16])
    axes[2].set_xlabel("Station s along road (m)", color="#cbd5e1")
    axes[2].set_ylabel("Lateral offset t (m)", color="#cbd5e1")
    axes[2].set_title(f"(B3) RoadDNA-style Height Signature\n{roaddna_kb:.1f} KB ({roaddna_kb/km:.1f} KB/km) | coarse med={bench['roaddna_median_m']} m", color="#f8fafc", fontsize=10.5)
    cbar = plt.colorbar(im, ax=axes[2], fraction=0.04, pad=0.03)
    cbar.ax.tick_params(colors="#cbd5e1")
    cbar.set_label("Struct height (quant. 0..255 = 0..10m)", color="#cbd5e1", fontsize=8)

    for ax in axes[:2]:
        ax.set_xlabel("local X (m)", color="#cbd5e1")
        ax.set_ylabel("local Y (m)", color="#cbd5e1")
    for ax in axes:
        ax.tick_params(colors="#cbd5e1")
    plt.tight_layout()
    fig_path = OUT_DIR / "12_dual_map_comparison.png"
    plt.savefig(fig_path)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    report = "\n".join([
        f"=== DUAL-REPRESENTATION HDMAP REPORT ({SEQ}, {ego_len_m:.1f} m / {km:.3f} km) ===",
        f"Runtime                : {elapsed:.2f} s",
        f"Peak RSS RAM           : {peak_mb:.1f} MB",
        f"Raw official 3D map    : {total_raw_pts:,} pts ({raw_disk_mb:.1f} MB = {raw_kb_km/1024:.1f} MB/km) | vegetation = {veg_pts:,} pts ({100*veg_pts/total_raw_pts:.1f}%)",
        "",
        "--- [Layer A] Full Static Lightweight 3D Scene (NO ghosts/dynamic/parked cars) ---",
        f"Road 2.5D mesh         : {road_tris:,} triangles (2.0 m grid, slope-preserving locally smoothed Z)",
        f"Sidewalk 2.5D mesh     : {sw_tris:,} triangles (2.0 m grid, +0.10 m curb elevation)",
        f"Parking 2.5D mesh      : {park_tris:,} triangles",
        f"Terrain 2.5D mesh      : {ter_tris:,} triangles (4.0 m coarse grid)",
        f"Trees & Bushes (veg)   : {len(trees)} trees (trunk+dome) + {len(bushes)} bushes (from {veg_pts:,} veg pts!)",
        f"3D Cylinders (poles)   : {len(cylinders)} ({sum(1 for c in cylinders if c['category']=='pole')} pole, {sum(1 for c in cylinders if c['category']=='smallpole')} smallpole, {sum(1 for c in cylinders if c['category']=='lamp')} lamp)",
        f"3D OBB Boxes           : {len(boxes)} ({sum(1 for b in boxes if b['category']=='traffic_sign')} sign, {sum(1 for b in boxes if b['category']=='traffic_light')} light)",
        f"LOD1 Extruded Blocks   : {len(blocks)} ({sum(1 for b in blocks if b['category']=='building')} building, {sum(1 for b in blocks if b['category']=='garage')} garage, {sum(1 for b in blocks if b['category']=='wall')} wall)",
        f"Fences (#13)           : {len(fences)} extruded strips",
        f"Guard rail bars        : {len(guard_rails)}",
        f"Cubic Splines fitted   : {len(splines)} (ego + lane_divider_chains)",
        f"dual_map_0003_scene.obj: {obj_kb:.1f} KB ({obj_stats['vertices']:,} verts, {obj_stats['triangles']:,} tris)",
        f"primitives.json        : {prim_kb:.1f} KB ({prim_kb/km:.1f} KB/km)",
        f"vector_map GeoJSON     : {vec_kb:.1f} KB ({vec_kb/km:.1f} KB/km)",
        "",
        "--- [Layer B] LiDAR Localization (Compressed, No Dynamic Objects) ---",
        f"B1 loc_sparse_struct   : {sparse_kb:.1f} KB ({sparse_kb/km:.1f} KB/km) | {len(loc_xyz):,} pts (NO vegetation) | {(raw_disk_mb*1024)/sparse_kb:.0f}x smaller!",
        f"B2 loc_sparse_fullstat : {full_sparse_kb:.1f} KB ({full_sparse_kb/km:.1f} KB/km) | {len(sf_xyz):,} pts (0.75m incl. trees/curbs) | {(raw_disk_mb*1024)/full_sparse_kb:.0f}x smaller!",
        f"B3 loc_roaddna.npz     : {roaddna_kb:.1f} KB ({roaddna_kb/km:.1f} KB/km) | {len(ego_1m)} stations x 32 m lateral | {(raw_disk_mb*1024)/roaddna_kb:.0f}x smaller!",
        "",
        f"--- Real Localization Self-Test ({bench['n_queries']} raw Velodyne HDL-64E scans) ---",
        f"Perturbed init error   : median = {bench['init_median_m']} m | p95 = {bench['init_p95_m']} m (+-4m along, +-2m lat, +-4 deg)",
        f"B1 struct-only ICP     : median = {bench['struct_icp_median_m']} m | p95 = {bench['struct_icp_p95_m']} m | <0.5m = {bench['struct_lt05_pct']}% | {bench['struct_icp_ms']} ms/query",
        f"B2 full-static ICP     : median = {bench['full_icp_median_m']} m | p95 = {bench['full_icp_p95_m']} m | yaw = {bench['full_icp_yaw_med_deg']} deg | <0.5m = {bench['full_lt05_pct']}% | {bench['full_icp_ms']} ms/query",
        f"B3 RoadDNA 5-slab match: median = {bench['roaddna_median_m']} m | p95 = {bench['roaddna_p95_m']} m | {bench['roaddna_ms']} ms/query",
        "",
        "--- Notes & Limitations ---",
        "1. Self-test uses scans from the same drive (different passes/days needed for true cross-season validation).",
        "2. LOD1 building/wall blocks use connected-component 2D footprints from semantic PLYs (no roof slopes).",
        "3. RoadDNA-style strip here encodes vertical structure height + road mask (adding intensity/camera landmarks further boosts longitudinal disambiguation on straight featureless roads).",
        "",
    ])
    rpt_path = OUT_DIR / "12_dual_map_report.txt"
    rpt_path.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
