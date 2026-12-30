"""Export & visualize 100% of ALL points (ZERO downsampling!) inside the Big Intersection
of KITTI-360 2013_05_28_drive_0003_sync (x in [-680..-585], y in [-635..-545]).

Generates:
  - evidence/17_junction_full_points.png   (1,147,483 Official 3D pts: RGB / Semantic / Height Z)
  - evidence/17_junction_core_zoom.png     (Zoom core comparison: Sparse Full-Map cache vs 100% Official RGB vs 100% Official Sem vs Raw Velodyne step=1)
  - evidence/17_junction_full_report.txt   (Exact counts per class + visibility + confidence)

Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/17_junction_full_points.py
"""
from collections import Counter
import gc
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")

X0, X1, Y0, Y1 = -680.0, -585.0, -635.0, -545.0
CX0, CX1, CY0, CY1 = -658.0, -608.0, -618.0, -568.0  # core intersection zoom

SEM_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])

LABELS = {
    0: "unlabeled", 4: "static", 6: "ground", 7: "road", 8: "sidewalk", 9: "parking",
    11: "building", 12: "wall", 13: "fence", 14: "guard rail", 17: "pole",
    19: "traffic light", 20: "traffic sign", 21: "vegetation", 22: "terrain",
    24: "person", 26: "car", 27: "truck", 34: "garage", 35: "gate", 37: "smallpole",
    38: "lamp", 39: "trash bin", 41: "box", 42: "unknown constr", 44: "unknown obj",
}

SEM_PALETTE = {
    0: (40, 40, 40), 4: (60, 60, 60), 6: (81, 0, 81), 7: (128, 64, 128),
    8: (244, 35, 232), 9: (250, 170, 160), 10: (230, 150, 140), 11: (90, 90, 90),
    12: (102, 102, 156), 13: (190, 153, 153), 14: (180, 165, 180), 15: (150, 100, 100),
    17: (200, 200, 200), 19: (250, 170, 30), 20: (245, 230, 30),
    21: (107, 142, 35), 22: (152, 251, 152), 23: (70, 130, 180), 24: (220, 20, 60),
    25: (255, 0, 0), 26: (56, 189, 248), 27: (96, 165, 250), 28: (0, 60, 100),
    34: (64, 128, 128), 35: (190, 153, 153), 37: (180, 180, 180), 38: (255, 210, 90),
}


def load_poses(path: Path) -> dict[int, np.ndarray]:
    poses = {}
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) >= 13:
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in v[1:13]], dtype=np.float64).reshape(3, 4)
            poses[int(v[0])] = M
    return poses


def splat_topdown(xyz: np.ndarray, colors: np.ndarray, x0: float, x1: float, y0: float, y1: float, res: float, z_mode: str = "max") -> np.ndarray:
    """Pixel-exact top-down point splat with Z-buffer (higher points occlude lower points)."""
    W = int(np.ceil((x1 - x0) / res))
    H = int(np.ceil((y1 - y0) / res))
    img = np.full((H, W, 3), [9, 13, 18], dtype=np.uint8)
    m = (xyz[:, 0] >= x0) & (xyz[:, 0] < x1) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)
    if not np.any(m):
        return img
    p = xyz[m]
    c = colors[m]
    px = np.clip(((p[:, 0] - x0) / res).astype(np.int32), 0, W - 1)
    py = np.clip(((y1 - p[:, 1]) / res).astype(np.int32), 0, H - 1)
    if z_mode == "max":
        order = np.argsort(p[:, 2])  # paint lowest first -> highest wins
    else:
        order = np.argsort(-p[:, 2])  # paint highest first -> ground/road wins!
    img[py[order], px[order]] = c[order]
    return img


def color_sem(sem_ids: np.ndarray) -> np.ndarray:
    out = np.full((len(sem_ids), 3), 120, dtype=np.uint8)
    for sid, col in SEM_PALETTE.items():
        m = sem_ids == sid
        if m.any():
            out[m] = col
    return out


def color_height(zs: np.ndarray, zlo: float, zhi: float) -> np.ndarray:
    t = np.clip((zs - zlo) / max(zhi - zlo, 1e-6), 0.0, 1.0)
    cmap = plt.get_cmap("turbo")
    return (cmap(t)[:, :3] * 255.0).astype(np.uint8)


def main() -> None:
    t0 = time.perf_counter()
    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    origin = poses[min(poses.keys())][:3, 3].copy()
    traj_xy = np.array([poses[f][:2, 3] - origin[:2] for f in sorted(poses.keys()) if 720 <= f <= 850], dtype=np.float64)

    # 1) Load 100% of ALL Official 3D Semantic points inside junction box
    st_dir = ROOT / "data_3d_semantics" / "train" / SEQ / "static"
    chunks = []
    ply_hits = []
    for pf in sorted(st_dir.glob("*.ply")):
        with open(pf, "rb") as f:
            n = 0
            while True:
                ln = f.readline().decode("ascii").strip()
                if ln.startswith("element vertex "):
                    n = int(ln.split()[-1])
                elif ln == "end_header":
                    break
            d = np.fromfile(f, dtype=SEM_DTYPE, count=n)
        rx = d["x"] - origin[0]
        ry = d["y"] - origin[1]
        m = (rx >= X0) & (rx <= X1) & (ry >= Y0) & (ry <= Y1)
        if m.any():
            chunks.append(d[m].copy())
            ply_hits.append((pf.name, int(m.sum()), int(n)))
        del d
    all_pts = np.concatenate(chunks)
    del chunks
    gc.collect()

    xyz = np.column_stack([all_pts["x"] - origin[0], all_pts["y"] - origin[1], all_pts["z"] - origin[2]]).astype(np.float32)
    rgb = np.column_stack([all_pts["r"], all_pts["g"], all_pts["b"]]).astype(np.uint8)
    sem = all_pts["semantic"]
    sem_col = color_sem(sem)
    vis = all_pts["visible"] > 0
    conf = all_pts["confidence"]
    zlo, zhi = float(np.percentile(xyz[:, 2], 1)), float(np.percentile(xyz[:, 2], 99))
    z_col = color_height(xyz[:, 2], zlo, zhi)

    # Road-priority view keeps road markings/cars visible even under overhanging tree canopies
    res_full = 0.08
    img_rgb = splat_topdown(xyz, rgb, X0, X1, Y0, Y1, res_full, z_mode="min")
    img_sem = splat_topdown(xyz, sem_col, X0, X1, Y0, Y1, res_full, z_mode="max")
    img_z = splat_topdown(xyz, z_col, X0, X1, Y0, Y1, res_full, z_mode="max")

    fig, axes = plt.subplots(1, 3, figsize=(21, 7.2), dpi=140, facecolor="#0b1017")
    for ax, im, title in [
        (axes[0], img_rgb, f"100% Official 3D RGB ({len(all_pts):,} pts, ground-priority)"),
        (axes[1], img_sem, f"100% Official 3D Semantic ({len(all_pts):,} pts, top-surface)"),
        (axes[2], img_z, f"100% Height Z ({zlo:.1f}m .. {zhi:.1f}m, turbo)"),
    ]:
        ax.imshow(im, extent=[X0, X1, Y0, Y1])
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], color="#ffffff", lw=1.2, alpha=0.85)
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=11)
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.set_xlabel("local X (m)", color="#cbd5e1", fontsize=9)
    axes[0].set_ylabel("local Y (m)", color="#cbd5e1", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "17_junction_full_points.png")
    plt.close(fig)

    # 2) Core Zoom Comparison (Full Map sparse cache vs 100% Official RGB vs 100% Official Sem vs Raw Velodyne step=1)
    fm = np.load(OUT_DIR / "09_full_map_0003_web.npz")
    fm_xyz = fm["xyz"].astype(np.float32)
    fm_sem = fm["sem_rgb"].astype(np.uint8)
    m_fm = (fm_xyz[:, 0] >= CX0) & (fm_xyz[:, 0] <= CX1) & (fm_xyz[:, 1] >= CY0) & (fm_xyz[:, 1] <= CY1)

    # Raw Velodyne step=1 inside core box (frames 720..850)
    T_c2v = np.eye(4); T_c2v[:3] = np.loadtxt(ROOT / "calibration" / "calib_cam_to_velo.txt").reshape(3, 4)
    c2p = {}
    for ln in (ROOT / "calibration" / "calib_cam_to_pose.txt").read_text().splitlines():
        p = ln.split()
        if p:
            M = np.eye(4); M[:3] = np.array([float(x) for x in p[1:]]).reshape(3, 4); c2p[p[0].rstrip(":")] = M
    T_v2p = c2p["image_00"] @ np.linalg.inv(T_c2v)
    raw_c, raw_i = [], []
    for fid in range(720, 851):
        if fid not in poses:
            continue
        pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
        if not pb.is_file():
            continue
        s = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
        ph = np.hstack([s[:, :3].astype(np.float64), np.ones((len(s), 1))])
        pw = (poses[fid] @ T_v2p @ ph.T).T[:, :3] - origin
        mc = (pw[:, 0] >= CX0) & (pw[:, 0] <= CX1) & (pw[:, 1] >= CY0) & (pw[:, 1] <= CY1)
        if mc.any():
            raw_c.append(pw[mc].astype(np.float32))
            raw_i.append(np.clip(s[mc, 3], 0.0, 0.7))
    raw_xyz = np.vstack(raw_c)
    raw_int = np.concatenate(raw_i)
    raw_col = (plt.get_cmap("viridis")(raw_int / 0.7)[:, :3] * 255.0).astype(np.uint8)
    del raw_c, raw_i; gc.collect()

    m_core = (xyz[:, 0] >= CX0) & (xyz[:, 0] <= CX1) & (xyz[:, 1] >= CY0) & (xyz[:, 1] <= CY1)
    rc = 0.05
    im_fm = splat_topdown(fm_xyz[m_fm], fm_sem[m_fm], CX0, CX1, CY0, CY1, 0.25, z_mode="max")
    im_o_rgb = splat_topdown(xyz[m_core], rgb[m_core], CX0, CX1, CY0, CY1, rc, z_mode="min")
    im_o_sem = splat_topdown(xyz[m_core], sem_col[m_core], CX0, CX1, CY0, CY1, rc, z_mode="max")
    im_raw = splat_topdown(raw_xyz, raw_col, CX0, CX1, CY0, CY1, rc, z_mode="min")

    fig, axes = plt.subplots(2, 2, figsize=(15, 14), dpi=140, facecolor="#0b1017")
    panels = [
        (axes[0, 0], im_fm, f"BEFORE: Full Map cache 0.35m ({int(m_fm.sum()):,} pts)"),
        (axes[0, 1], im_o_rgb, f"100% Official 3D RGB ({int(m_core.sum()):,} pts, 0.05m/px)"),
        (axes[1, 0], im_o_sem, f"100% Official 3D Semantic ({int(m_core.sum()):,} pts, 0.05m/px)"),
        (axes[1, 1], im_raw, f"100% Raw Velodyne step=1 ({len(raw_xyz):,} pts, intensity)"),
    ]
    for ax, im, title in panels:
        ax.imshow(im, extent=[CX0, CX1, CY0, CY1], interpolation="nearest")
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], color="#ffffff", lw=1.2, alpha=0.85)
        ax.set_xlim(CX0, CX1); ax.set_ylim(CY0, CY1); ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=11)
        ax.tick_params(colors="#cbd5e1", labelsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "17_junction_core_zoom.png")
    plt.close(fig)

    # 3) Exact breakdown report
    u, cnt = np.unique(sem, return_counts=True)
    order = np.argsort(-cnt)
    lines = [
        f"=== FULL JUNCTION POINT AUDIT ({SEQ}) ===",
        f"ROI box (local ORIGIN)     : X=[{X0}, {X1}], Y=[{Y0}, {Y1}] ({X1-X0:.0f} x {Y1-Y0:.0f} m)",
        f"Core zoom box              : X=[{CX0}, {CX1}], Y=[{CY0}, {CY1}] ({CX1-CX0:.0f} x {CY1-CY0:.0f} m)",
        f"Runtime                    : {time.perf_counter() - t0:.2f} s",
        "",
        f"Full Map cache (0.35m, 100k): {int(m_fm.sum()):,} pts in core box",
        f"Official 3D Semantic (ALL) : {len(all_pts):,} pts in ROI ({int(m_core.sum()):,} in core)",
        f"  - Visible > 0            : {int(vis.sum()):,} ({100.0 * vis.mean():.1f}%)",
        f"  - Mean confidence        : {float(conf.mean()):.3f}",
        f"  - Z range (p1..p99)      : {zlo:.2f} .. {zhi:.2f} m",
        *[f"  - PLY {fn}: {h:,} / {tot:,}" for fn, h, tot in ply_hits],
        f"Raw Velodyne (step=1, 720..850): {len(raw_xyz):,} pts in core box",
        "",
        "--- Official 3D Class Breakdown (ROI) ---",
        *[f"  #{int(u[i]):2d} {LABELS.get(int(u[i]), f'id_{int(u[i])}'):18s}: {int(cnt[i]):9,} ({100.0*cnt[i]/len(all_pts):5.2f}%)" for i in order],
        "",
    ]
    rpt = "\n".join(lines)
    (OUT_DIR / "17_junction_full_report.txt").write_text(rpt, encoding="utf-8")
    print(rpt, flush=True)


if __name__ == "__main__":
    main()
