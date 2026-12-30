"""Pure 100% Point-Cloud Cross-Check (ZERO vectors, ZERO lanes!)
Big Intersection of KITTI-360 2013_05_28_drive_0003_sync: X=[-680..-585], Y=[-635..-545].

Compares:
  - 100% Official 3D Semantics static PLYs (`0000000617_0000000738`, `0000000731_0000000893`)
  - 100% Raw Velodyne scans (step=1, ALL frames 617..893 covering the exact same span!)

Audits:
  - Exact point counts & cell coverage at 0.25 m XY grid (Both / Only-Raw / Only-Official)
  - Visibility==0 points (147k hidden/backside pts) & Confidence < 0.5 points
  - Exports evidence/18_junction_pure_points_compare.png & evidence/18_junction_compare_report.txt

Run:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/18_compare_raw_vs_official_100pct.py
"""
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
RES = 0.10  # 0.10 m/px => 950 x 900 crisp pixels (zero vector lines!)

SEM_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])

SEM_PALETTE = {
    0: (40, 40, 40), 4: (60, 60, 60), 6: (81, 0, 81), 7: (128, 64, 128),
    8: (244, 35, 232), 9: (250, 170, 160), 10: (230, 150, 140), 11: (90, 90, 90),
    12: (102, 102, 156), 13: (190, 153, 153), 14: (180, 165, 180), 17: (200, 200, 200),
    19: (250, 170, 30), 20: (245, 230, 30), 21: (107, 142, 35), 22: (152, 251, 152),
    24: (220, 20, 60), 26: (56, 189, 248), 27: (96, 165, 250), 34: (64, 128, 128),
    37: (180, 180, 180), 38: (255, 210, 90),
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


def splat(xyz: np.ndarray, col: np.ndarray, W: int, H: int, res: float, z_mode: str = "max") -> np.ndarray:
    img = np.full((H, W, 3), [9, 13, 18], dtype=np.uint8)
    if len(xyz) == 0:
        return img
    px = np.clip(((xyz[:, 0] - X0) / res).astype(np.int32), 0, W - 1)
    py = np.clip(((Y1 - xyz[:, 1]) / res).astype(np.int32), 0, H - 1)
    order = np.argsort(xyz[:, 2]) if z_mode == "max" else np.argsort(-xyz[:, 2])
    img[py[order], px[order]] = col[order]
    return img


def main() -> None:
    t0 = time.perf_counter()
    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    origin = poses[min(poses.keys())][:3, 3].copy()
    W = int(np.ceil((X1 - X0) / RES))
    H = int(np.ceil((Y1 - Y0) / RES))

    # 1) Load 100% Official 3D Semantic points inside ROI
    st_dir = ROOT / "data_3d_semantics" / "train" / SEQ / "static"
    off_chunks = []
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
        m = (rx >= X0) & (rx < X1) & (ry >= Y0) & (ry < Y1)
        if m.any():
            off_chunks.append(d[m].copy())
        del d
    off = np.concatenate(off_chunks)
    del off_chunks
    gc.collect()

    o_xyz = np.column_stack([off["x"] - origin[0], off["y"] - origin[1], off["z"] - origin[2]]).astype(np.float32)
    o_rgb = np.column_stack([off["r"], off["g"], off["b"]]).astype(np.uint8)
    o_sem = off["semantic"]
    o_vis = off["visible"] > 0
    o_conf = off["confidence"]
    del off; gc.collect()

    o_sem_col = np.full((len(o_sem), 3), 120, dtype=np.uint8)
    for sid, c in SEM_PALETTE.items():
        m = o_sem == sid
        if m.any():
            o_sem_col[m] = c

    zlo, zhi = float(np.percentile(o_xyz[:, 2], 1)), float(np.percentile(o_xyz[:, 2], 99))
    o_z_col = (plt.get_cmap("turbo")(np.clip((o_xyz[:, 2] - zlo) / max(zhi - zlo, 1e-6), 0, 1))[:, :3] * 255).astype(np.uint8)
    o_vis_col = np.where(o_vis[:, None], np.array([[52, 211, 153]], dtype=np.uint8), np.array([[244, 63, 94]], dtype=np.uint8))

    # 2) Stream ALL Raw Velodyne frames 617..893 (step=1) to compare occupancy & render full raw intensity!
    T_c2v = np.eye(4); T_c2v[:3] = np.loadtxt(ROOT / "calibration" / "calib_cam_to_velo.txt").reshape(3, 4)
    c2p = {}
    for ln in (ROOT / "calibration" / "calib_cam_to_pose.txt").read_text().splitlines():
        p = ln.split()
        if p:
            M = np.eye(4); M[:3] = np.array([float(x) for x in p[1:]]).reshape(3, 4); c2p[p[0].rstrip(":")] = M
    T_v2p = c2p["image_00"] @ np.linalg.inv(T_c2v)

    # Accumulate top-down Raw Velodyne intensity + max/min occupancy directly into pixel grid (ultra low RAM!)
    raw_img = np.full((H, W, 3), [9, 13, 18], dtype=np.uint8)
    raw_zbuf = np.full((H, W), 1e9, dtype=np.float32)  # min Z wins (ground-priority to see road & markings!)
    cmap_vir = (plt.get_cmap("viridis")(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)

    # Occupancy grid at 0.25 m for honest Official vs Raw coverage diff
    g_res = 0.25
    gW, gH = int(np.ceil((X1 - X0) / g_res)), int(np.ceil((Y1 - Y0) / g_res))
    occ_raw = np.zeros((gH, gW), dtype=bool)
    occ_off = np.zeros((gH, gW), dtype=bool)
    gx_o = np.clip(((o_xyz[:, 0] - X0) / g_res).astype(np.int32), 0, gW - 1)
    gy_o = np.clip(((Y1 - o_xyz[:, 1]) / g_res).astype(np.int32), 0, gH - 1)
    occ_off[gy_o, gx_o] = True

    raw_total_in_roi = 0
    frames_used = 0
    for fid in range(617, 894):
        if fid not in poses:
            continue
        pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
        if not pb.is_file():
            continue
        frames_used += 1
        s = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
        ph = np.hstack([s[:, :3].astype(np.float64), np.ones((len(s), 1))])
        pw = (poses[fid] @ T_v2p @ ph.T).T[:, :3] - origin
        m = (pw[:, 0] >= X0) & (pw[:, 0] < X1) & (pw[:, 1] >= Y0) & (pw[:, 1] < Y1)
        if not m.any():
            continue
        p = pw[m].astype(np.float32)
        inten = np.clip(s[m, 3] / 0.7, 0.0, 1.0)
        raw_total_in_roi += len(p)

        # Occupancy 0.25m
        gx = np.clip(((p[:, 0] - X0) / g_res).astype(np.int32), 0, gW - 1)
        gy = np.clip(((Y1 - p[:, 1]) / g_res).astype(np.int32), 0, gH - 1)
        occ_raw[gy, gx] = True

        # Ground-priority Z-buffer splat at 0.10m
        px = np.clip(((p[:, 0] - X0) / RES).astype(np.int32), 0, W - 1)
        py = np.clip(((Y1 - p[:, 1]) / RES).astype(np.int32), 0, H - 1)
        # Keep lowest Z per pixel (per-scan order handles overlaps cleanly)
        zvals = p[:, 2]
        order = np.argsort(-zvals)
        px_s, py_s, z_s, i_s = px[order], py[order], zvals[order], inten[order]
        better = z_s < raw_zbuf[py_s, px_s]
        if better.any():
            raw_zbuf[py_s[better], px_s[better]] = z_s[better]
            ci = np.clip((i_s[better] * 255).astype(np.int32), 0, 255)
            raw_img[py_s[better], px_s[better]] = cmap_vir[ci]

    both = occ_raw & occ_off
    only_raw = occ_raw & (~occ_off)
    only_off = occ_off & (~occ_raw)
    union = occ_raw | occ_off

    diff_img = np.full((gH, gW, 3), [9, 13, 18], dtype=np.uint8)
    diff_img[both] = [56, 189, 248]       # cyan = BOTH Official & Raw
    diff_img[only_raw] = [250, 204, 21]   # yellow = ONLY in Raw Velodyne (missing in Official 3D static)
    diff_img[only_off] = [244, 114, 182]  # magenta = ONLY in Official 3D

    # Render crisp 2x3 pure point comparison (ZERO vectors, ZERO lanes!)
    im_rgb = splat(o_xyz, o_rgb, W, H, RES, z_mode="min")
    im_sem = splat(o_xyz, o_sem_col, W, H, RES, z_mode="max")
    im_z = splat(o_xyz, o_z_col, W, H, RES, z_mode="max")
    im_vis = splat(o_xyz, o_vis_col, W, H, RES, z_mode="min")

    fig, axes = plt.subplots(2, 3, figsize=(21, 13.5), dpi=135, facecolor="#0b1017")
    panels = [
        (axes[0, 0], im_rgb, f"1) Official 3D RGB ({len(o_xyz):,} pts, 100%, ground-priority)"),
        (axes[0, 1], im_sem, f"2) Official 3D Semantic ({len(o_xyz):,} pts, 100%, top-surface)"),
        (axes[0, 2], im_z, f"3) Official 3D Height Z ({zlo:.1f}..{zhi:.1f} m, turbo)"),
        (axes[1, 0], im_vis, f"4) Visibility: Green={int(o_vis.sum()):,} | Red(hidden)={int((~o_vis).sum()):,}"),
        (axes[1, 1], raw_img, f"5) Raw Velodyne step=1 ({raw_total_in_roi:,} pts, f=617..893)"),
        (axes[1, 2], diff_img, f"6) Diff 0.25m: Cyan=Both | Yellow=OnlyRaw ({int(only_raw.sum())}) | Pink=OnlyOff ({int(only_off.sum())})"),
    ]
    for ax, im, title in panels:
        ax.imshow(im, extent=[X0, X1, Y0, Y1], interpolation="nearest")
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=10.5)
        ax.tick_params(colors="#cbd5e1", labelsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "18_junction_pure_points_compare.png")
    plt.close(fig)

    rpt = "\n".join([
        f"=== PURE 100% POINT CROSS-CHECK (NO VECTOR, NO LANE) — {SEQ} ===",
        f"ROI box (ORIGIN local)      : X=[{X0}, {X1}], Y=[{Y0}, {Y1}] ({X1-X0:.0f} x {Y1-Y0:.0f} m)",
        f"Runtime                     : {time.perf_counter() - t0:.2f} s",
        f"Official 3D Semantic (100%) : {len(o_xyz):,} pts",
        f"  - Visible > 0             : {int(o_vis.sum()):,} ({100.0*o_vis.mean():.2f}%)",
        f"  - Hidden (visible == 0)   : {int((~o_vis).sum()):,} ({100.0*(~o_vis).mean():.2f}%)",
        f"  - Confidence < 0.50       : {int((o_conf < 0.5).sum()):,} ({100.0*(o_conf < 0.5).mean():.2f}%)",
        f"  - Confidence >= 0.80      : {int((o_conf >= 0.8).sum()):,} ({100.0*(o_conf >= 0.8).mean():.2f}%)",
        f"Raw Velodyne (617..893, s=1): {raw_total_in_roi:,} pts across {frames_used} scans",
        "",
        "--- 0.25 m Cell Occupancy Diff (Official vs Raw Velodyne) ---",
        f"  - Union cells             : {int(union.sum()):,} ({union.sum()*g_res*g_res:.1f} m2)",
        f"  - Both Official & Raw     : {int(both.sum()):,} ({100.0*both.sum()/max(1,union.sum()):.2f}%)",
        f"  - ONLY in Raw Velodyne    : {int(only_raw.sum()):,} ({100.0*only_raw.sum()/max(1,union.sum()):.2f}%)",
        f"  - ONLY in Official 3D     : {int(only_off.sum()):,} ({100.0*only_off.sum()/max(1,union.sum()):.2f}%)",
        "",
    ])
    (OUT_DIR / "18_junction_compare_report.txt").write_text(rpt, encoding="utf-8")
    print(rpt, flush=True)


if __name__ == "__main__":
    main()
