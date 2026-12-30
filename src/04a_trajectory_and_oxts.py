"""Step 4 (OXTS) & Step 6 (Trajectory): Plot global poses.txt trajectory vs OXTS local ENU
and visualize OXTS IMU/GPS measurements for 2013_05_28_drive_0003_sync.
Saves:
  - evidence/04_trajectory_and_oxts.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_poses(path: Path):
    ids, xyz = [], []
    with open(path) as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 13:
                continue
            ids.append(int(vals[0]))
            M = np.array([float(x) for x in vals[1:13]], dtype=np.float64).reshape(3, 4)
            xyz.append(M[:, 3])
    return np.array(ids), np.array(xyz)


def load_oxts(oxts_dir: Path):
    files = sorted(oxts_dir.glob("*.txt"))
    rows = [np.loadtxt(p) for p in files]
    return np.array(rows, dtype=np.float64)


def latlon_to_mercator(lat: np.ndarray, lon: np.ndarray, alt: np.ndarray):
    # Standard KITTI Mercator projection used by official devkit
    er = 6378137.0
    scale = np.cos(lat[0] * np.pi / 180.0)
    x = scale * er * np.deg2rad(lon)
    y = scale * er * np.log(np.tan(np.deg2rad(90.0 + lat) / 2.0))
    return x - x[0], y - y[0], alt - alt[0]


def main() -> None:
    pose_ids, pose_xyz = load_poses(ROOT / "data_poses" / SEQ / "poses.txt")
    oxts = load_oxts(ROOT / "data_poses" / SEQ / "oxts" / "data")

    lat, lon, alt = oxts[:, 0], oxts[:, 1], oxts[:, 2]
    ox, oy, oz = latlon_to_mercator(lat, lon, alt)

    # Shift pose trajectory to start at (0, 0, 0) for direct visual comparison
    p_rel = pose_xyz - pose_xyz[0]

    # Compute pointwise diff at frames that have poses (shifted to frame 1 origin)
    ox_at_pose = np.column_stack([ox[pose_ids] - ox[pose_ids[0]], oy[pose_ids] - oy[pose_ids[0]], oz[pose_ids] - oz[pose_ids[0]]])
    diff_xy = np.linalg.norm(p_rel[:, :2] - ox_at_pose[:, :2], axis=1)
    diff_z = np.abs(p_rel[:, 2] - ox_at_pose[:, 2])
    print(f"Frames: poses={len(pose_ids)}, oxts={len(oxts)}")
    print(f"Total path length (poses.txt): {np.sum(np.linalg.norm(np.diff(pose_xyz, axis=0), axis=1)):.2f} m")
    print(f"Total path length (OXTS raw):  {np.sum(np.linalg.norm(np.diff(np.column_stack([ox, oy, oz]), axis=0), axis=1)):.2f} m")
    print(f"Origin-aligned XY diff (poses vs OXTS): med={np.median(diff_xy):.3f} m, max={diff_xy.max():.3f} m")
    print(f"Origin-aligned Z  diff (poses vs OXTS): med={np.median(diff_z):.3f} m, max={diff_z.max():.3f} m")
    print(f"OXTS forward speed vf: min={oxts[:,8].min():.2f}, med={np.median(oxts[:,8]):.2f}, max={oxts[:,8].max():.2f} m/s")
    print(f"OXTS pos_accuracy (m): min={oxts[:,23].min():.4f}, med={np.median(oxts[:,23]):.4f}, max={oxts[:,23].max():.4f}")

    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0])

    # 1. Top-down 2D trajectory
    ax1 = fig.add_subplot(gs[0, 0])
    sc = ax1.scatter(p_rel[:, 0], p_rel[:, 1], c=pose_ids, cmap="viridis", s=8, label="poses.txt (optimized)")
    ax1.plot(ox_at_pose[:, 0], ox_at_pose[:, 1], color="red", alpha=0.5, linewidth=1.1, linestyle="--", label="OXTS Mercator (shifted)")
    ax1.scatter([0], [0], color="green", s=60, zorder=5, label="Start (frame 1)")
    ax1.scatter([p_rel[-1, 0]], [p_rel[-1, 1]], color="black", marker="x", s=70, zorder=5, label=f"End (frame {pose_ids[-1]})")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_xlabel("X local (m)")
    ax1.set_ylabel("Y local (m)")
    ax1.set_title(f"2D Trajectory — {SEQ}")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    plt.colorbar(sc, ax=ax1, label="Frame ID", shrink=0.85)

    # 2. Elevation Z vs frame
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(pose_ids, pose_xyz[:, 2], label="poses.txt Z (m)", linewidth=1.4)
    ax2.plot(np.arange(len(oxts)), alt, label="OXTS altitude (m)", linewidth=1.1, linestyle="--", alpha=0.8)
    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Elevation / Altitude (m)")
    ax2.set_title("Elevation Profile (Optimized Pose vs OXTS)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    # 3. Forward speed & yaw
    frames = np.arange(len(oxts))
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(frames, oxts[:, 8] * 3.6, color="#1f77b4", label="Speed vf (km/h)")
    ax3.set_xlabel("Frame Index")
    ax3.set_ylabel("Speed (km/h)", color="#1f77b4")
    ax3.tick_params(axis="y", labelcolor="#1f77b4")
    ax3.grid(True, alpha=0.3)
    ax3b = ax3.twinx()
    ax3b.plot(frames, np.rad2deg(oxts[:, 5]), color="#ff7f0e", alpha=0.8, label="Yaw (deg)")
    ax3b.set_ylabel("Yaw (deg)", color="#ff7f0e")
    ax3b.tick_params(axis="y", labelcolor="#ff7f0e")
    ax3.set_title("OXTS Forward Speed & Heading")

    # 4. Accelerations & position accuracy
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(frames, oxts[:, 14], label="af (forward acc, m/s²)", linewidth=0.9, alpha=0.85)
    ax4.plot(frames, oxts[:, 15], label="al (leftward acc, m/s²)", linewidth=0.9, alpha=0.85)
    ax4.plot(frames, oxts[:, 23], label="pos_accuracy (m)", linewidth=1.1, color="crimson")
    ax4.set_xlabel("Frame Index")
    ax4.set_ylabel("m/s² or m")
    ax4.set_title("OXTS Accelerations & GPS Position Accuracy")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_trajectory_and_oxts.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT_DIR / '04_trajectory_and_oxts.png'}")


if __name__ == "__main__":
    main()
