"""Step 4: Read and visualize raw KITTI-360 sensor data (single frame, CPU-friendly):
  - Velodyne HDL-64E scan (.bin: float32 x, y, z, reflectance) -> BEV + height/reflectance + side view
  - Perspective stereo cameras (image_00 & image_01, if downloaded)
Saves:
  - evidence/02_velodyne_frame_0001.png
  - evidence/02_camera_stereo_frame_0001.png (when images exist)
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_velodyne(bin_path: Path) -> np.ndarray:
    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    return pts


def viz_velodyne(frame: int) -> None:
    bin_path = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{frame:010d}.bin"
    if not bin_path.is_file():
        print(f"[skip] Velodyne missing: {bin_path}")
        return
    pts = load_velodyne(bin_path)
    rng = np.linalg.norm(pts[:, :3], axis=1)
    print(f"Velodyne frame {frame:010d}: {len(pts):,} points")
    print(f"  x: [{pts[:,0].min():.2f}, {pts[:,0].max():.2f}] m")
    print(f"  y: [{pts[:,1].min():.2f}, {pts[:,1].max():.2f}] m")
    print(f"  z: [{pts[:,2].min():.2f}, {pts[:,2].max():.2f}] m")
    print(f"  intensity: [{pts[:,3].min():.3f}, {pts[:,3].max():.3f}]")
    print(f"  range: [{rng.min():.2f}, {rng.max():.2f}] m (median {np.median(rng):.2f} m)")

    mask = (np.abs(pts[:, 0]) < 60) & (np.abs(pts[:, 1]) < 40)
    p = pts[mask]

    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1.0])

    # 1. BEV colored by height z
    ax1 = fig.add_subplot(gs[0, 0])
    sc1 = ax1.scatter(p[:, 0], p[:, 1], c=np.clip(p[:, 2], -2.5, 4.0), s=0.35, cmap="turbo", alpha=0.8)
    ax1.scatter([0], [0], c="red", s=35, marker="^", label="Velodyne origin")
    ax1.set_aspect("equal")
    ax1.set_xlabel("X forward (m)")
    ax1.set_ylabel("Y left (m)")
    ax1.set_title(f"Velodyne BEV — Height Z (frame {frame:010d}, {len(pts):,} pts)")
    ax1.legend(fontsize=8)
    plt.colorbar(sc1, ax=ax1, label="Z (m)", shrink=0.85)

    # 2. BEV colored by reflectance
    ax2 = fig.add_subplot(gs[0, 1])
    sc2 = ax2.scatter(p[:, 0], p[:, 1], c=np.clip(p[:, 3], 0.0, 0.8), s=0.35, cmap="viridis", alpha=0.8)
    ax2.scatter([0], [0], c="red", s=35, marker="^")
    ax2.set_aspect("equal")
    ax2.set_xlabel("X forward (m)")
    ax2.set_ylabel("Y left (m)")
    ax2.set_title("Velodyne BEV — Reflectance / Intensity")
    plt.colorbar(sc2, ax=ax2, label="Intensity", shrink=0.85)

    # 3. Side profile (X vs Z)
    ax3 = fig.add_subplot(gs[1, 0])
    side = p[np.abs(p[:, 1]) < 12]
    ax3.scatter(side[:, 0], side[:, 2], c=side[:, 3], s=0.4, cmap="plasma", vmin=0, vmax=0.7)
    ax3.set_xlabel("X forward (m)")
    ax3.set_ylabel("Z up (m)")
    ax3.set_title("Side Slice (|Y| < 12 m) — Road Flatness & Sensor Height")
    ax3.set_ylim(-3.5, 6.0)
    ax3.grid(True, alpha=0.3)

    # 4. Range & intensity histograms
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(rng[rng < 100], bins=60, color="#1f77b4", alpha=0.75, edgecolor="white", linewidth=0.3)
    ax4.set_xlabel("3D Range from Sensor (m)")
    ax4.set_ylabel("Point count")
    ax4.set_title("Point Range Distribution (< 100 m)")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = OUT_DIR / f"02_velodyne_frame_{frame:04d}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def viz_cameras(frame: int) -> None:
    p0 = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{frame:010d}.png"
    p1 = ROOT / "data_2d_raw" / SEQ / "image_01" / "data_rect" / f"{frame:010d}.png"
    if not p0.is_file():
        print(f"[skip] image_00 missing: {p0}")
        return
    img0 = cv2.cvtColor(cv2.imread(str(p0)), cv2.COLOR_BGR2RGB)
    print(f"image_00 frame {frame:010d}: shape={img0.shape}, dtype={img0.dtype}")
    if p1.is_file():
        img1 = cv2.cvtColor(cv2.imread(str(p1)), cv2.COLOR_BGR2RGB)
        print(f"image_01 frame {frame:010d}: shape={img1.shape}, dtype={img1.dtype}")
        fig, axes = plt.subplots(2, 1, figsize=(13, 6.8))
        axes[0].imshow(img0)
        axes[0].set_title(f"image_00 (Left Rectified Perspective) — frame {frame:010d} ({img0.shape[1]}x{img0.shape[0]})")
        axes[0].axis("off")
        axes[1].imshow(img1)
        axes[1].set_title(f"image_01 (Right Rectified Perspective) — frame {frame:010d} ({img1.shape[1]}x{img1.shape[0]})")
        axes[1].axis("off")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(13, 4))
        ax.imshow(img0)
        ax.set_title(f"image_00 (Left Rectified Perspective) — frame {frame:010d}")
        ax.axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / f"02_camera_stereo_frame_{frame:04d}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int, default=300)
    args = parser.parse_args()
    viz_velodyne(args.frame)
    viz_cameras(args.frame)
