"""Standalone native Open3D 3D viewer for inspecting 100% of ALL points (ZERO vectors, ZERO lanes!)
at the Big Intersection (X=[-680..-585], Y=[-635..-545], KITTI-360 2013_05_28_drive_0003_sync).

Usage:
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/open_junction_compare_o3d.py --mode official --color rgb
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/open_junction_compare_o3d.py --mode official --color sem
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/open_junction_compare_o3d.py --mode official --color vis
    /home/phong/Data2/VAM/.venv/bin/python /home/phong/Data2/VAM/src/open_junction_compare_o3d.py --mode raw --core-only
"""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"

SEM_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])

SEM_PALETTE = {
    7: (128, 64, 128), 8: (244, 35, 232), 9: (250, 170, 160), 11: (90, 90, 90),
    13: (190, 153, 153), 17: (200, 200, 200), 19: (250, 170, 30), 20: (245, 230, 30),
    21: (107, 142, 35), 22: (152, 251, 152), 26: (56, 189, 248), 27: (96, 165, 250),
}


def load_poses(path: Path) -> dict[int, np.ndarray]:
    out = {}
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) >= 13:
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in v[1:13]], dtype=np.float64).reshape(3, 4)
            out[int(v[0])] = M
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["official", "raw"], default="official")
    ap.add_argument("--color", choices=["rgb", "sem", "vis", "z"], default="rgb")
    ap.add_argument("--core-only", action="store_true", help="Crop to core 50x50m [-658..-608, -618..-568]")
    ap.add_argument("--dry-run", action="store_true", help="Print point count without opening GUI window")
    args = ap.parse_args()

    x0, x1, y0, y1 = (-658.0, -608.0, -618.0, -568.0) if args.core_only else (-680.0, -585.0, -635.0, -545.0)
    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    origin = poses[min(poses.keys())][:3, 3].copy()

    if args.mode == "official":
        chunks = []
        for pf in sorted((ROOT / "data_3d_semantics" / "train" / SEQ / "static").glob("*.ply")):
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
            m = (rx >= x0) & (rx <= x1) & (ry >= y0) & (ry <= y1)
            if m.any():
                chunks.append(d[m].copy())
            del d
        all_pts = np.concatenate(chunks)
        xyz = np.column_stack([all_pts["x"] - origin[0], all_pts["y"] - origin[1], all_pts["z"] - origin[2]])
        if args.color == "rgb":
            col = np.column_stack([all_pts["r"], all_pts["g"], all_pts["b"]]).astype(np.float64) / 255.0
        elif args.color == "sem":
            col = np.full((len(all_pts), 3), 120.0 / 255.0)
            for sid, c in SEM_PALETTE.items():
                col[all_pts["semantic"] == sid] = np.array(c) / 255.0
        elif args.color == "vis":
            vis = all_pts["visible"] > 0
            col = np.where(vis[:, None], np.array([[0.20, 0.83, 0.60]]), np.array([[0.96, 0.25, 0.37]]))
        else:
            import matplotlib.pyplot as plt
            zlo, zhi = np.percentile(xyz[:, 2], 1), np.percentile(xyz[:, 2], 99)
            t = np.clip((xyz[:, 2] - zlo) / max(zhi - zlo, 1e-6), 0, 1)
            col = plt.get_cmap("turbo")(t)[:, :3]
        print(f"[Official 3D] Loaded {len(xyz):,} points (100%, NO downsampling) in [{x0}..{x1}, {y0}..{y1}]")
    else:
        import matplotlib.pyplot as plt
        T_c2v = np.eye(4); T_c2v[:3] = np.loadtxt(ROOT / "calibration" / "calib_cam_to_velo.txt").reshape(3, 4)
        c2p = {}
        for ln in (ROOT / "calibration" / "calib_cam_to_pose.txt").read_text().splitlines():
            p = ln.split()
            if p:
                M = np.eye(4); M[:3] = np.array([float(x) for x in p[1:]]).reshape(3, 4); c2p[p[0].rstrip(":")] = M
        T_v2p = c2p["image_00"] @ np.linalg.inv(T_c2v)
        c_xyz, c_int = [], []
        for fid in range(720, 851):
            if fid not in poses:
                continue
            pb = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{fid:010d}.bin"
            if not pb.is_file():
                continue
            s = np.fromfile(pb, dtype=np.float32).reshape(-1, 4)
            ph = np.hstack([s[:, :3].astype(np.float64), np.ones((len(s), 1))])
            pw = (poses[fid] @ T_v2p @ ph.T).T[:, :3] - origin
            m = (pw[:, 0] >= x0) & (pw[:, 0] <= x1) & (pw[:, 1] >= y0) & (pw[:, 1] <= y1)
            if m.any():
                c_xyz.append(pw[m].astype(np.float32))
                c_int.append(np.clip(s[m, 3] / 0.7, 0, 1))
        xyz = np.vstack(c_xyz)
        inten = np.concatenate(c_int)
        col = plt.get_cmap("viridis")(inten)[:, :3]
        print(f"[Raw Velodyne f=720..850 s=1] Loaded {len(xyz):,} points (100%, NO downsampling) in [{x0}..{x1}, {y0}..{y1}]")

    if args.dry_run:
        return

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(col)
    o3d.visualization.draw_geometries(
        [pcd],
        window_name=f"KITTI-360 Junction 100% ({args.mode}, {args.color}, {len(xyz):,} pts)",
        width=1440,
        height=900,
    )


if __name__ == "__main__":
    main()
