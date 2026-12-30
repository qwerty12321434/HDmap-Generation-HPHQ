"""Step 6: Project Velodyne HDL-64E points onto rectified image_00 using official calibration:
    p_cam0      = inv(T_cam0_to_velo) @ p_velo
    p_cam0_rect = R_rect_00 @ p_cam0
    uv          = P_rect_00 @ p_cam0_rect
Saves: evidence/04_lidar_projection_frame_XXXX.png
"""
import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_cam_to_velo(path: Path) -> np.ndarray:
    vals = [float(x) for x in path.read_text().strip().split()]
    M = np.eye(4, dtype=np.float64)
    M[:3, :] = np.array(vals, dtype=np.float64).reshape(3, 4)
    return M


def load_perspective(path: Path) -> dict[str, np.ndarray]:
    d = {}
    with open(path) as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            try:
                d[k.strip()] = np.array([float(x) for x in v.strip().split()], dtype=np.float64)
            except ValueError:
                pass
    return d


def project_frame(frame: int) -> None:
    bin_path = ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data" / f"{frame:010d}.bin"
    img_path = ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect" / f"{frame:010d}.png"
    assert bin_path.is_file() and img_path.is_file(), f"Missing frame {frame}"

    pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4).astype(np.float64)
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    T_cam0_to_velo = load_cam_to_velo(ROOT / "calibration" / "calib_cam_to_velo.txt")
    T_velo_to_cam0 = np.linalg.inv(T_cam0_to_velo)

    persp = load_perspective(ROOT / "calibration" / "perspective.txt")
    R_rect_00 = np.eye(4, dtype=np.float64)
    R_rect_00[:3, :3] = persp["R_rect_00"].reshape(3, 3)
    P_rect_00 = persp["P_rect_00"].reshape(3, 4)

    pts_h = np.hstack([pts[:, :3], np.ones((len(pts), 1), dtype=np.float64)])
    pts_cam_rect = (R_rect_00 @ T_velo_to_cam0 @ pts_h.T).T

    # Keep points in front of camera
    z = pts_cam_rect[:, 2]
    front = z > 1.0
    pts_front = pts_cam_rect[front]
    intens_front = pts[front, 3]
    z_front = z[front]

    uv_h = (P_rect_00 @ pts_front.T).T
    u = uv_h[:, 0] / uv_h[:, 2]
    v = uv_h[:, 1] / uv_h[:, 2]

    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u_in, v_in = u[inside], v[inside]
    z_in = z_front[inside]
    i_in = intens_front[inside]
    print(f"Frame {frame:010d}: total={len(pts):,}, z>1m={front.sum():,}, inside image ({w}x{h})={inside.sum():,} ({100*inside.sum()/len(pts):.1f}%)")
    print(f"  Projected depth range: [{z_in.min():.2f}, {z_in.max():.2f}] m (med {np.median(z_in):.2f} m)")

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6))

    # Top: colored by depth
    axes[0].imshow(img)
    sc0 = axes[0].scatter(u_in, v_in, c=np.clip(z_in, 1.0, 60.0), s=1.0, cmap="turbo_r", alpha=0.85, linewidths=0)
    axes[0].set_xlim(0, w)
    axes[0].set_ylim(h, 0)
    axes[0].set_title(f"LiDAR → image_00 Projection (Colored by Depth) — frame {frame:010d} ({inside.sum():,} pts)")
    axes[0].axis("off")
    plt.colorbar(sc0, ax=axes[0], label="Depth Z (m)", fraction=0.018, pad=0.01)

    # Bottom: colored by reflectance intensity (highlights road markings / signs!)
    axes[1].imshow(img)
    sc1 = axes[1].scatter(u_in, v_in, c=np.clip(i_in, 0.0, 0.7), s=1.0, cmap="viridis", alpha=0.85, linewidths=0)
    axes[1].set_xlim(0, w)
    axes[1].set_ylim(h, 0)
    axes[1].set_title("LiDAR → image_00 Projection (Colored by Reflectance Intensity)")
    axes[1].axis("off")
    plt.colorbar(sc1, ax=axes[1], label="Intensity", fraction=0.018, pad=0.01)

    plt.tight_layout()
    out_path = OUT_DIR / f"04_lidar_projection_frame_{frame:04d}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", type=int, default=300)
    args = parser.parse_args()
    project_frame(args.frame)
