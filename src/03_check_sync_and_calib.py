"""Step 5: Verify timestamps, intrinsic/extrinsic calibrations, and coordinate chains
for KITTI-360 sequence 2013_05_28_drive_0003_sync.
Saves:
  - evidence/03_calibration_report.txt
  - evidence/03_timestamp_sync.png
"""
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_timestamps(path: Path) -> np.ndarray:
    ts = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            date_part, time_part = s.split(" ")
            hms, frac = time_part.split(".")
            ns = int(frac.ljust(9, "0")[:9])
            dt = datetime.strptime(f"{date_part} {hms}", "%Y-%m-%d %H:%M:%S")
            ts.append(dt.timestamp() + ns * 1e-9)
    return np.array(ts, dtype=np.float64)


def load_cam_to_pose(path: Path) -> dict[str, np.ndarray]:
    mats = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            key = parts[0].rstrip(":")
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in parts[1:]], dtype=np.float64).reshape(3, 4)
            mats[key] = M
    return mats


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
            k = k.strip()
            try:
                nums = np.array([float(x) for x in v.strip().split()], dtype=np.float64)
                d[k] = nums
            except ValueError:
                pass
    return d


def load_poses_dict(path: Path, cols: int) -> dict[int, np.ndarray]:
    out = {}
    with open(path) as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 1 + cols:
                continue
            idx = int(vals[0])
            arr = np.array([float(x) for x in vals[1:1 + cols]], dtype=np.float64)
            M = np.eye(4, dtype=np.float64)
            if cols == 12:
                M[:3, :] = arr.reshape(3, 4)
            else:
                M = arr.reshape(4, 4)
            out[idx] = M
    return out


def main() -> None:
    streams = {
        "image_00": ROOT / "data_2d_raw" / SEQ / "image_00" / "timestamps.txt",
        "image_01": ROOT / "data_2d_raw" / SEQ / "image_01" / "timestamps.txt",
        "velodyne": ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "timestamps.txt",
        "oxts":     ROOT / "data_poses" / SEQ / "oxts" / "timestamps.txt",
    }
    ts = {k: read_timestamps(p) for k, p in streams.items()}

    report_lines = []
    report_lines.append(f"=== KITTI-360 TIMESTAMP & CALIBRATION REPORT ({SEQ}) ===\n")

    report_lines.append("1. Timestamps summary:")
    for k, arr in ts.items():
        dt_ms = np.diff(arr) * 1000.0
        report_lines.append(
            f"  {k:<10}: N={len(arr)}, duration={arr[-1]-arr[0]:.2f}s, "
            f"dt min/med/max = {dt_ms.min():.2f} / {np.median(dt_ms):.2f} / {dt_ms.max():.2f} ms "
            f"(~{1000.0/np.median(dt_ms):.2f} Hz)"
        )

    report_lines.append("\n2. Pairwise offset relative to image_00 (ms):")
    offsets = {}
    for k in ["image_01", "velodyne", "oxts"]:
        diff_ms = (ts[k] - ts["image_00"]) * 1000.0
        offsets[k] = diff_ms
        report_lines.append(
            f"  {k:<10} - image_00: min={diff_ms.min():.3f}, med={np.median(diff_ms):.3f}, "
            f"max={diff_ms.max():.3f}, std={diff_ms.std():.3f} ms"
        )

    # Check calibration matrices
    cam_to_pose = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt")
    cam0_to_velo = load_cam_to_velo(ROOT / "calibration" / "calib_cam_to_velo.txt")
    sick_to_velo = load_cam_to_velo(ROOT / "calibration" / "calib_sick_to_velo.txt")
    persp = load_perspective(ROOT / "calibration" / "perspective.txt")

    report_lines.append("\n3. Intrinsic / Rectification check (perspective.txt):")
    for cam in ["00", "01"]:
        K = persp[f"K_{cam}"].reshape(3, 3)
        P = persp[f"P_rect_{cam}"].reshape(3, 4)
        R = persp[f"R_rect_{cam}"].reshape(3, 3)
        S = persp[f"S_rect_{cam}"]
        report_lines.append(f"  cam_{cam}: S_rect={S.astype(int).tolist()}, K[{cam}][2,2]={K[2,2]}, P_rect[{cam}][2,2]={P[2,2]}")
        report_lines.append(f"    P_rect_{cam}: fx={P[0,0]:.3f}, fy={P[1,1]:.3f}, cx={P[0,2]:.3f}, cy={P[1,2]:.3f}, Tx={P[0,3]:.3f}")
        report_lines.append(f"    det(R_rect_{cam})={np.linalg.det(R):.6f}")
    baseline = -persp["P_rect_01"][3] / persp["P_rect_01"][0]
    report_lines.append(f"  Stereo baseline (-P_rect_01[0,3]/fx) = {baseline:.4f} m")

    report_lines.append("\n4. Extrinsic matrix check (orthonormality & translation norm):")
    for name, M in [
        ("calib_cam_to_pose[image_00]", cam_to_pose["image_00"]),
        ("calib_cam_to_pose[image_01]", cam_to_pose["image_01"]),
        ("calib_cam_to_pose[image_02]", cam_to_pose["image_02"]),
        ("calib_cam_to_pose[image_03]", cam_to_pose["image_03"]),
        ("calib_cam_to_velo", cam0_to_velo),
        ("calib_sick_to_velo", sick_to_velo),
    ]:
        R = M[:3, :3]
        t = M[:3, 3]
        ortho_err = np.linalg.norm(R.T @ R - np.eye(3))
        det_r = np.linalg.det(R)
        report_lines.append(
            f"  {name:<28}: det(R)={det_r:.6f}, ||R^T R - I||={ortho_err:.2e}, t={np.round(t, 4).tolist()} (|t|={np.linalg.norm(t):.4f} m)"
        )

    # Numerically verify poses.txt vs cam0_to_world.txt!
    poses = load_poses_dict(ROOT / "data_poses" / SEQ / "poses.txt", 12)
    cam0_w = load_poses_dict(ROOT / "data_poses" / SEQ / "cam0_to_world.txt", 16)
    R_rect_00 = np.eye(4, dtype=np.float64)
    R_rect_00[:3, :3] = persp["R_rect_00"].reshape(3, 3)

    common = sorted(set(poses.keys()) & set(cam0_w.keys()))
    err_no_rect = []
    err_with_rect_inv = []
    err_with_rect = []
    T_cam0_to_pose = cam_to_pose["image_00"]
    for idx in common:
        T_p_w = poses[idx]
        T_c_w_gt = cam0_w[idx]
        err_no_rect.append(np.linalg.norm((T_p_w @ T_cam0_to_pose) - T_c_w_gt))
        err_with_rect_inv.append(np.linalg.norm((T_p_w @ T_cam0_to_pose @ np.linalg.inv(R_rect_00)) - T_c_w_gt))
        err_with_rect.append(np.linalg.norm((T_p_w @ T_cam0_to_pose @ R_rect_00) - T_c_w_gt))

    report_lines.append(f"\n5. Consistency check: poses.txt -> cam0_to_world.txt ({len(common)} common frames):")
    report_lines.append(f"  max || T_pose_world @ T_cam0_to_pose                  - cam0_to_world || = {max(err_no_rect):.4e}")
    report_lines.append(f"  max || T_pose_world @ T_cam0_to_pose @ R_rect_00^-1   - cam0_to_world || = {max(err_with_rect_inv):.4e}")
    report_lines.append(f"  max || T_pose_world @ T_cam0_to_pose @ R_rect_00      - cam0_to_world || = {max(err_with_rect):.4e}")

    report_text = "\n".join(report_lines) + "\n"
    (OUT_DIR / "03_calibration_report.txt").write_text(report_text)
    print(report_text)

    # Plot timestamp sync evidence figure
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    x = np.arange(len(ts["image_00"]))

    for k, color in [("image_00", "#1f77b4"), ("velodyne", "#ff7f0e"), ("oxts", "#2ca02c")]:
        axes[0].plot(x[1:], np.diff(ts[k]) * 1000.0, label=f"{k} Δt", alpha=0.85, linewidth=1.1, color=color)
    axes[0].set_ylabel("Δt between frames (ms)")
    axes[0].set_title(f"KITTI-360 ({SEQ}) — Frame Interval & Synchronization Offset")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    for k, color in [("image_01", "#9467bd"), ("velodyne", "#ff7f0e"), ("oxts", "#2ca02c")]:
        axes[1].plot(x, offsets[k], label=f"{k} - image_00", alpha=0.85, linewidth=1.0, color=color)
    axes[1].axhline(0, color="black", linewidth=0.7, linestyle="--")
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("Offset vs image_00 (ms)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_timestamp_sync.png", dpi=150)
    plt.close(fig)
    print(f"Saved {OUT_DIR / '03_timestamp_sync.png'}")


if __name__ == "__main__":
    main()
