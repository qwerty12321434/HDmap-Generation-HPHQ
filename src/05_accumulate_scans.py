"""Step 7: Accumulate N consecutive Velodyne scans into a small 3D Base Map using
official global poses (poses.txt) and extrinsics:
    T_velo_to_world = T_pose_to_world @ T_cam0_to_pose @ inv(T_cam0_to_velo)
Uses Open3D voxel downsampling to keep RAM low on 7.1 GiB systems.
Saves:
  - evidence/05_base_map_{start}_{end}.ply
  - evidence/05_base_map_{start}_{end}.png
"""
import argparse
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_mat34_file(path: Path) -> np.ndarray:
    vals = [float(x) for x in path.read_text().strip().split()]
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.array(vals, dtype=np.float64).reshape(3, 4)
    return M


def load_cam_to_pose(path: Path, key: str = "image_00") -> np.ndarray:
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if parts and parts[0].rstrip(":") == key:
                M = np.eye(4, dtype=np.float64)
                M[:3, :] = np.array([float(x) for x in parts[1:]], dtype=np.float64).reshape(3, 4)
                return M
    raise KeyError(f"{key} not found in {path}")


def load_poses(path: Path) -> dict[int, np.ndarray]:
    poses = {}
    with open(path) as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 13:
                continue
            idx = int(vals[0])
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in vals[1:13]], dtype=np.float64).reshape(3, 4)
            poses[idx] = M
    return poses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=280)
    parser.add_argument("--end", type=int, default=380)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--voxel", type=float, default=0.20)
    parser.add_argument("--max-range", type=float, default=45.0)
    args = parser.parse_args()

    poses = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    T_cam0_to_pose = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt", "image_00")
    T_cam0_to_velo = load_mat34_file(ROOT / "calibration" / "calib_cam_to_velo.txt")
    T_velo_to_pose = T_cam0_to_pose @ np.linalg.inv(T_cam0_to_velo)

    frames = [f for f in range(args.start, args.end + 1, args.step) if f in poses]
    print(f"Accumulating {len(frames)} scans (frame {frames[0]}..{frames[-1]}, step={args.step}, voxel={args.voxel}m)")

    origin = poses[frames[0]][:3, 3].copy()
    traj = []
    all_pts = []
    all_int = []
    raw_total = 0

    for f in frames:
        bin_path = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{f:010d}.bin"
        if not bin_path.is_file():
            continue
        scan = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
        # Filter near-ego hits and far noisy points
        r = np.linalg.norm(scan[:, :3], axis=1)
        keep = (r > 2.5) & (r < args.max_range)
        scan = scan[keep]
        raw_total += len(scan)

        T_v_w = poses[f] @ T_velo_to_pose
        pts_h = np.hstack([scan[:, :3].astype(np.float64), np.ones((len(scan), 1))])
        pts_w = (T_v_w @ pts_h.T).T[:, :3] - origin

        # Per-scan downsample to keep RAM very small
        pcd_s = o3d.geometry.PointCloud()
        pcd_s.points = o3d.utility.Vector3dVector(pts_w)
        # Store intensity in red channel so voxel_down_sample averages it cleanly
        c = np.clip(scan[:, 3:4], 0.0, 1.0)
        pcd_s.colors = o3d.utility.Vector3dVector(np.repeat(c, 3, axis=1))
        pcd_s = pcd_s.voxel_down_sample(voxel_size=args.voxel)

        all_pts.append(np.asarray(pcd_s.points))
        all_int.append(np.asarray(pcd_s.colors)[:, 0])
        traj.append(poses[f][:3, 3] - origin)

    merged_pts = np.vstack(all_pts)
    merged_int = np.concatenate(all_int)
    traj = np.array(traj)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(merged_pts)
    pcd.colors = o3d.utility.Vector3dVector(np.repeat(merged_int[:, None], 3, axis=1))
    pcd = pcd.voxel_down_sample(voxel_size=args.voxel)

    final_pts = np.asarray(pcd.points)
    final_int = np.asarray(pcd.colors)[:, 0]
    ply_path = OUT_DIR / f"05_base_map_{frames[0]}_{frames[-1]}.ply"
    o3d.io.write_point_cloud(str(ply_path), pcd)
    print(f"Raw points (range filtered): {raw_total:,} -> After voxel ({args.voxel}m): {len(final_pts):,} points")
    print(f"Saved {ply_path} ({ply_path.stat().st_size/1048576:.2f} MB)")

    # Plot 3 views: BEV height, BEV intensity, and zoomed road strip
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0])

    ax1 = fig.add_subplot(gs[0, 0])
    sc1 = ax1.scatter(final_pts[:, 0], final_pts[:, 1], c=np.clip(final_pts[:, 2], -2.5, 6.0), s=0.25, cmap="turbo", alpha=0.8)
    ax1.plot(traj[:, 0], traj[:, 1], color="white", linewidth=2.0)
    ax1.plot(traj[:, 0], traj[:, 1], color="black", linewidth=0.9, linestyle="--", label="Vehicle trajectory")
    ax1.set_aspect("equal")
    ax1.set_xlabel("X local world (m)")
    ax1.set_ylabel("Y local world (m)")
    ax1.set_title(f"3D Base Map BEV — Height Z ({len(frames)} scans, voxel {args.voxel}m)")
    ax1.legend(fontsize=8)
    plt.colorbar(sc1, ax=ax1, label="Z (m)", shrink=0.85)

    ax2 = fig.add_subplot(gs[0, 1])
    sc2 = ax2.scatter(final_pts[:, 0], final_pts[:, 1], c=np.clip(final_int, 0.0, 0.7), s=0.25, cmap="gray", alpha=0.9)
    ax2.plot(traj[:, 0], traj[:, 1], color="red", linewidth=1.0, alpha=0.8)
    ax2.set_aspect("equal")
    ax2.set_xlabel("X local world (m)")
    ax2.set_ylabel("Y local world (m)")
    ax2.set_title("3D Base Map BEV — Reflectance (Lane/Road Markings)")
    plt.colorbar(sc2, ax=ax2, label="Intensity", shrink=0.85)

    # Side elevation view along trajectory
    ax3 = fig.add_subplot(gs[1, :])
    sc3 = ax3.scatter(final_pts[:, 0], final_pts[:, 2], c=np.clip(final_int, 0.0, 0.7), s=0.25, cmap="plasma", alpha=0.7)
    ax3.plot(traj[:, 0], traj[:, 2], color="cyan", linewidth=1.5, label="Pose Z")
    ax3.set_xlabel("X local world (m)")
    ax3.set_ylabel("Z local world (m)")
    ax3.set_title(f"Side Profile of Accumulated Map (frames {frames[0]}..{frames[-1]}, {len(final_pts):,} pts)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8)

    plt.tight_layout()
    png_path = OUT_DIR / f"05_base_map_{frames[0]}_{frames[-1]}.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
