"""Build the full 1.38 km 3D Base Map of KITTI-360 sequence 2013_05_28_drive_0003_sync
using ONLY the downloaded subset:
  - Velodyne HDL-64E scans + poses.txt + calibration/
  - image_00 RGB color projection
  - image_00 2D semantic projection + dynamic-object point filtering
  - Static 3D Bounding Box landmarks
Saves:
  - evidence/09_full_map_0003_rgb.ply
  - evidence/09_full_map_0003_semantic.ply
  - evidence/09_full_map_0003_web.npz
  - evidence/09_full_map_0003_overview.png
  - evidence/09_full_map_0003_report.txt
"""
import argparse
import resource
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import open3d as o3d

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DYNAMIC_IDS = {24, 25, 26, 27, 28, 29, 30, 31, 32, 33}  # person, rider, car, truck, bus, caravan, trailer, train, moto, bike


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


def load_perspective(path: Path) -> dict[str, np.ndarray]:
    d = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        try:
            d[k.strip()] = np.array([float(x) for x in v.strip().split()], dtype=np.float64)
        except ValueError:
            pass
    return d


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


def voxel_dedup(xyz, inten, rgb, sem_rgb, has_cam, has_sem, voxel: float):
    """Fast numpy voxel deduplication preferring points with semantic > RGB > LiDAR-only."""
    keys = np.floor(xyz / voxel).astype(np.int64)
    # Shift to positive for packed 1D hash
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    packed = (keys[:, 0] * int(dims[1]) + keys[:, 1]) * int(dims[2]) + keys[:, 2]
    # Priority: higher score wins -> sort descending by priority then take first unique
    prio = has_sem.astype(np.int8) * 2 + has_cam.astype(np.int8)
    order = np.lexsort((-prio, packed))
    packed_s = packed[order]
    _, first_idx = np.unique(packed_s, return_index=True)
    keep = order[first_idx]
    return xyz[keep], inten[keep], rgb[keep], sem_rgb[keep], has_cam[keep], has_sem[keep]


def parse_opencv_mat(elem: ET.Element) -> np.ndarray:
    r = int(elem.findtext("rows"))
    c = int(elem.findtext("cols"))
    return np.array([float(x) for x in elem.findtext("data").split()], dtype=np.float64).reshape(r, c)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--voxel", type=float, default=0.35)
    parser.add_argument("--max-range", type=float, default=42.0)
    args = parser.parse_args()

    t0 = time.perf_counter()
    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    T_cam0_to_pose = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt", "image_00")
    T_cam0_to_velo = load_mat34(ROOT / "calibration" / "calib_cam_to_velo.txt")
    T_velo_to_cam0 = np.linalg.inv(T_cam0_to_velo)
    T_velo_to_pose = T_cam0_to_pose @ T_velo_to_cam0

    persp = load_perspective(ROOT / "calibration" / "perspective.txt")
    R_rect_00 = np.eye(4, dtype=np.float64)
    R_rect_00[:3, :3] = persp["R_rect_00"].reshape(3, 3)
    P_rect_00 = persp["P_rect_00"].reshape(3, 4)
    T_velo_to_cam_rect = R_rect_00 @ T_velo_to_cam0

    frames = sorted(f for f in range(0, 1031, args.step) if f in poses)
    origin = poses[min(poses.keys())][:3, 3].copy()

    raw_total = 0
    dyn_removed = 0
    acc_xyz, acc_int, acc_rgb, acc_sem, acc_hc, acc_hs = [], [], [], [], [], []
    traj = []

    print(f"Building full {SEQ} map: {len(frames)} scans (step={args.step}, voxel={args.voxel}m, max_range={args.max_range}m)...", flush=True)
    for k, fid in enumerate(frames):
        pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
        pimg = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{fid:010d}.png"
        psem = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic" / f"{fid:010d}.png"
        psem_rgb = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic_rgb" / f"{fid:010d}.png"
        if not pb.is_file() or not pimg.is_file():
            continue

        scan = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
        r = np.linalg.norm(scan[:, :3], axis=1)
        # Drop ego roof hits, far noisy returns, and gross below-ground multipath hits
        keep_r = (r > 2.5) & (r < args.max_range) & (scan[:, 2] > -4.0)
        scan = scan[keep_r]
        raw_total += len(scan)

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
            uv_h = (P_RECT_MUL := (P_rect_00 @ pts_cr[front].T).T)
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
        drop_dyn = np.zeros(len(scan), dtype=bool)

        if in_fov.any():
            ui = uv[in_fov, 0]
            vi = uv[in_fov, 1]
            rgb[in_fov] = img_rgb[vi, ui]
            if has_sem_file:
                sids = sem_id_img[vi, ui]
                sem_rgb[in_fov] = sem_rgb_img[vi, ui]
                has_sem[in_fov] = True
                dyn_local = np.isin(sids, list(DYNAMIC_IDS))
                drop_dyn[np.flatnonzero(in_fov)[dyn_local]] = True

        if drop_dyn.any():
            dyn_removed += int(drop_dyn.sum())
            keep_s = ~drop_dyn
            scan = scan[keep_s]
            pts_h = pts_h[keep_s]
            rgb = rgb[keep_s]
            sem_rgb = sem_rgb[keep_s]
            in_fov = in_fov[keep_s]
            has_sem = has_sem[keep_s]

        T_v_w = poses[fid] @ T_velo_to_pose
        xyz_w = ((T_v_w @ pts_h.T).T[:, :3] - origin).astype(np.float32)
        inten = np.clip(scan[:, 3], 0.0, 1.0).astype(np.float32)

        xyz_d, int_d, rgb_d, sem_d, hc_d, hs_d = voxel_dedup(
            xyz_w, inten, rgb, sem_rgb, in_fov, has_sem, args.voxel
        )
        acc_xyz.append(xyz_d); acc_int.append(int_d)
        acc_rgb.append(rgb_d); acc_sem.append(sem_d)
        acc_hc.append(hc_d); acc_hs.append(hs_d)
        traj.append((poses[fid][:3, 3] - origin).tolist())

        # Periodically compact merged buffer to keep peak RAM very low
        if (k + 1) % 40 == 0 or (k + 1) == len(frames):
            mx = np.vstack(acc_xyz); mi = np.concatenate(acc_int)
            mr = np.vstack(acc_rgb); ms = np.vstack(acc_sem)
            mhc = np.concatenate(acc_hc); mhs = np.concatenate(acc_hs)
            mx, mi, mr, ms, mhc, mhs = voxel_dedup(mx, mi, mr, ms, mhc, mhs, args.voxel)
            acc_xyz, acc_int, acc_rgb, acc_sem, acc_hc, acc_hs = [mx], [mi], [mr], [ms], [mhc], [mhs]
            print(f"  processed {k+1}/{len(frames)} scans -> {len(mx):,} unique voxels", flush=True)

    xyz = acc_xyz[0]; inten = acc_int[0]
    rgb = acc_rgb[0]; sem_rgb = acc_sem[0]
    has_cam = acc_hc[0]; has_sem = acc_hs[0]
    traj = np.array(traj, dtype=np.float32)

    # Save PLY files (RGB and Semantic)
    pcd_rgb = o3d.geometry.PointCloud()
    pcd_rgb.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd_rgb.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    ply_rgb = OUT_DIR / "09_full_map_0003_rgb.ply"
    o3d.io.write_point_cloud(str(ply_rgb), pcd_rgb)

    pcd_sem = o3d.geometry.PointCloud()
    pcd_sem.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd_sem.colors = o3d.utility.Vector3dVector(sem_rgb.astype(np.float64) / 255.0)
    ply_sem = OUT_DIR / "09_full_map_0003_semantic.ply"
    o3d.io.write_point_cloud(str(ply_sem), pcd_sem)

    # Save compact web cache (~60k strided points + all static bboxes? Actually save up to 120k for crisp zoom!)
    step_web = max(1, len(xyz) // 100000)
    npz_path = OUT_DIR / "09_full_map_0003_web.npz"
    np.savez_compressed(
        npz_path,
        xyz=xyz[::step_web].astype(np.float16),
        inten=(inten[::step_web] * 255).astype(np.uint8),
        rgb=rgb[::step_web],
        sem_rgb=sem_rgb[::step_web],
        has_cam=has_cam[::step_web],
        traj=traj,
        total_pts=np.int32(len(xyz)),
        shown_pts=np.int32(len(xyz[::step_web])),
    )

    # Load static 3D bboxes for overview figure
    tree = ET.parse(ROOT / "data_3d_bboxes" / "train" / f"{SEQ}.xml")
    static_objs = []
    for child in tree.getroot():
        if child.findtext("dynamic") != "0":
            continue
        lbl = child.findtext("label")
        if not lbl:
            continue
        T = parse_opencv_mat(child.find("transform"))
        V = parse_opencv_mat(child.find("vertices"))
        Vw = (T @ np.hstack([V, np.ones((len(V), 1))]).T).T[:, :3] - origin
        static_objs.append((lbl, Vw, T[:3, 3] - origin))

    # Render 2x2 overview figure (using strided points for clean fast matplotlib)
    p = xyz[::step_web]
    it = inten[::step_web]
    rg = rgb[::step_web].astype(np.float32) / 255.0
    sm = sem_rgb[::step_web].astype(np.float32) / 255.0
    hc = has_cam[::step_web]

    fig, axes = plt.subplots(2, 2, figsize=(14, 13))
    ax = axes[0, 0]
    sc = ax.scatter(p[:, 0], p[:, 1], c=np.clip(p[:, 2], -9, 12), s=0.18, cmap="turbo", alpha=0.85, linewidths=0)
    ax.plot(traj[:, 0], traj[:, 1], color="white", linewidth=1.2)
    ax.set_aspect("equal"); ax.set_title(f"Full 0003_sync ({len(xyz):,} pts, voxel {args.voxel}m) — Height Z")
    plt.colorbar(sc, ax=ax, shrink=0.75, label="Z (m)")

    ax = axes[0, 1]
    sc = ax.scatter(p[:, 0], p[:, 1], c=np.clip(it, 0, 0.7), s=0.18, cmap="gray", alpha=0.9, linewidths=0)
    ax.plot(traj[:, 0], traj[:, 1], color="red", linewidth=0.9, alpha=0.7)
    ax.set_aspect("equal"); ax.set_title("Reflectance Intensity (Road & Markings)")
    plt.colorbar(sc, ax=ax, shrink=0.75, label="Intensity")

    ax = axes[1, 0]
    ax.set_facecolor("#11161e")
    ax.scatter(p[~hc, 0], p[~hc, 1], c="#4a5568", s=0.12, alpha=0.45, linewidths=0)
    ax.scatter(p[hc, 0], p[hc, 1], c=rg[hc], s=0.28, alpha=0.95, linewidths=0)
    ax.plot(traj[:, 0], traj[:, 1], color="cyan", linewidth=0.8, alpha=0.8)
    ax.set_aspect("equal"); ax.set_title(f"Camera RGB Projected (image_00 FOV: {100*has_cam.mean():.1f}% pts colored)")

    ax = axes[1, 1]
    ax.set_facecolor("#11161e")
    ax.scatter(p[~hc, 0], p[~hc, 1], c="#4a5568", s=0.12, alpha=0.35, linewidths=0)
    ax.scatter(p[hc, 0], p[hc, 1], c=sm[hc], s=0.28, alpha=0.95, linewidths=0)
    ax.plot(traj[:, 0], traj[:, 1], color="white", linewidth=0.8, alpha=0.7)
    # Overlay static pole/sign/light centers
    for lbl, _, c in static_objs:
        if lbl in ("trafficSign", "trafficLight"):
            ax.scatter([c[0]], [c[1]], c="yellow", s=14, edgecolor="black", linewidth=0.3, zorder=5)
        elif lbl in ("bigPole", "lamp"):
            ax.scatter([c[0]], [c[1]], c="orange", s=6, zorder=4)
    ax.set_aspect("equal"); ax.set_title("2D→3D Semantic + Static Signs/Lights (yellow) & Poles (orange)")

    for a in axes.flat:
        a.set_xlabel("X local world (m)"); a.set_ylabel("Y local world (m)")
    plt.tight_layout()
    png_path = OUT_DIR / "09_full_map_0003_overview.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    dt = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rep = "\n".join([
        f"=== FULL SEQUENCE 3D BASE MAP REPORT ({SEQ}) ===",
        f"Scans accumulated : {len(frames)} (step={args.step}, max_range={args.max_range}m, voxel={args.voxel}m)",
        f"Raw filtered pts  : {raw_total:,}",
        f"Dynamic pts drop  : {dyn_removed:,} (from 2D semantic dynamic classes in image_00 FOV)",
        f"Final unique pts  : {len(xyz):,}",
        f"Colored by RGB    : {int(has_cam.sum()):,} ({100*has_cam.mean():.1f}%)",
        f"Labeled semantic  : {int(has_sem.sum()):,} ({100*has_sem.mean():.1f}%)",
        f"Static 3D bboxes  : {len(static_objs)}",
        f"RGB PLY size      : {ply_rgb.stat().st_size / 1048576:.2f} MB",
        f"Semantic PLY size : {ply_sem.stat().st_size / 1048576:.2f} MB",
        f"Web NPZ size      : {npz_path.stat().st_size / 1048576:.2f} MB (shown {len(p):,} pts)",
        f"CPU runtime       : {dt:.2f} s",
        f"Peak RSS memory   : {peak_mb:.1f} MB",
    ]) + "\n"
    (OUT_DIR / "09_full_map_0003_report.txt").write_text(rep)
    print(rep)


if __name__ == "__main__":
    main()
