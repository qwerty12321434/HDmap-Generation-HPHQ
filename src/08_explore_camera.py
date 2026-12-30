"""Section 2.1: Detailed Camera Exploration for KITTI-360 (2013_05_28_drive_0003_sync).
Inspects:
  - Camera positions & orientations from calib_cam_to_pose.txt (all 4 cameras)
  - Intrinsic, distortion (D_00/D_01), and rectification (R_rect/P_rect/S_rect) status
  - Selects 3 real diverse frames with road, sidewalk/curb, lane markings, and traffic signs/lights
  - Reports exact filenames, timestamps, image dimensions (W x H x C), dtype, and file sizes (KB)
Saves:
  - evidence/08_camera_report.txt
  - evidence/08_camera_frames_overview.png
  - evidence/08_camera_rig_geometry.png
"""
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


def load_cam_to_pose(path: Path) -> dict[str, np.ndarray]:
    mats = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            k = parts[0].rstrip(":")
            M = np.eye(4, dtype=np.float64)
            M[:3, :] = np.array([float(x) for x in parts[1:]], dtype=np.float64).reshape(3, 4)
            mats[k] = M
    return mats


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


def load_timestamps(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    c2p = load_cam_to_pose(ROOT / "calibration" / "calib_cam_to_pose.txt")
    persp = load_perspective(ROOT / "calibration" / "perspective.txt")
    ts0 = load_timestamps(ROOT / "data_2d_raw" / SEQ / "image_00" / "timestamps.txt")
    ts1 = load_timestamps(ROOT / "data_2d_raw" / SEQ / "image_01" / "timestamps.txt")

    lines = [f"=== SECTION 2.1 CAMERA REPORT ({SEQ}) ===\n"]

    # 1. Positions & orientations in pose/IMU frame
    # Convention check from data: x_pose = M @ x_cam; camera optical axis is +Z_cam = [0, 0, 1]
    lines.append("1. Camera positions & optical axes in Pose/IMU frame (from calib_cam_to_pose.txt):")
    rig_data = {}
    for cam in ["image_00", "image_01", "image_02", "image_03"]:
        M = c2p[cam]
        pos = M[:3, 3]
        fwd = M[:3, :3] @ np.array([0.0, 0.0, 1.0])  # optical axis (+Z in cam frame)
        # Note: verify pose frame axes using image_00 (front-facing) & image_01 (offset ~0.594m right/left)
        yaw_deg = float(np.rad2deg(np.arctan2(fwd[1], fwd[0])))
        pitch_deg = float(np.rad2deg(np.arcsin(np.clip(fwd[2], -1.0, 1.0))))
        rig_data[cam] = (pos, fwd, yaw_deg, pitch_deg)
        lines.append(
            f"  {cam}: pos=[{pos[0]:+.4f}, {pos[1]:+.4f}, {pos[2]:+.4f}] m | "
            f"optical_axis (+Z_cam)=[{fwd[0]:+.4f}, {fwd[1]:+.4f}, {fwd[2]:+.4f}] | "
            f"azimuth={yaw_deg:+.2f}°, elev={pitch_deg:+.2f}°"
        )
    baseline_c2p = np.linalg.norm(c2p["image_01"][:3, 3] - c2p["image_00"][:3, 3])
    baseline_P = -persp["P_rect_01"][3] / persp["P_rect_01"][0]
    lines.append(f"  Stereo baseline (||t_01 - t_00|| in calib_cam_to_pose): {baseline_c2p:.4f} m")
    lines.append(f"  Stereo baseline (-P_rect_01[0,3]/fx):                {baseline_P:.4f} m\n")

    # 2. Rectification / distortion parameters
    lines.append("2. Rectification & Distortion status (calibration/perspective.txt + data_rect/):")
    for c in ["00", "01"]:
        S_raw = persp[f"S_{c}"].astype(int).tolist()
        S_rect = persp[f"S_rect_{c}"].astype(int).tolist()
        D = persp[f"D_{c}"]
        P = persp[f"P_rect_{c}"].reshape(3, 4)
        K = persp[f"K_{c}"].reshape(3, 3)
        lines.append(f"  image_{c}:")
        lines.append(f"    Raw (unrectified) size S_{c}: {S_raw[0]} x {S_raw[1]}, D_{c}={np.round(D, 6).tolist()}")
        lines.append(f"    Raw K_{c}[2,2] = {K[2,2]} (note: raw file stores 0.0 instead of 1.0)")
        lines.append(f"    Rectified size S_rect_{c}:    {S_rect[0]} x {S_rect[1]}, P_rect_{c}: fx={P[0,0]:.3f}, fy={P[1,1]:.3f}, cx={P[0,2]:.3f}, cy={P[1,2]:.3f}, Tx={P[0,3]:.3f}")
    lines.append("  Images downloaded in data_2d_raw/.../data_rect/ ARE ALREADY undistorted & stereo-rectified.\n")

    # 3. Pick 3 real diverse frames using 2D semantic masks (without inventing labels!)
    # Look for: (a) frame with largest traffic sign + traffic light area, (b) frame 300 (straight + cars + pole + curb),
    # (c) frame near curve/traffic sign around 500..900
    sem_dir = ROOT / "data_2d_semantics" / "train" / SEQ / "image_00" / "semantic"
    best_tl = (0, -1)
    best_ts_mid = (0, -1)
    best_ts_late = (0, -1)
    for p in sorted(sem_dir.glob("*.png")):
        fid = int(p.stem)
        arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        tl_cnt = int(np.sum(arr == 19))  # traffic light
        ts_cnt = int(np.sum(arr == 20))  # traffic sign
        if tl_cnt > best_tl[0]:
            best_tl = (tl_cnt, fid)
        if 400 <= fid <= 700 and ts_cnt > best_ts_mid[0]:
            best_ts_mid = (ts_cnt, fid)
        if 750 <= fid <= 1020 and ts_cnt > best_ts_late[0]:
            best_ts_late = (ts_cnt, fid)

    chosen = []
    for fid in [best_tl[1], 300, best_ts_late[1]]:
        if fid >= 0 and fid not in chosen:
            chosen.append(fid)
    # Fallback if somehow fewer than 3
    for fid in [100, 516, 800]:
        if len(chosen) < 3 and fid not in chosen:
            chosen.append(fid)
    chosen = sorted(chosen)

    lines.append(f"3. Candidate semantic counts: best traffic_light={best_tl[0]} px @ frame {best_tl[1]}, "
                 f"best traffic_sign (400..700)={best_ts_mid[0]} px @ frame {best_ts_mid[1]}, "
                 f"best traffic_sign (750..1020)={best_ts_late[0]} px @ frame {best_ts_late[1]}\n")
    lines.append("4. Selected real frames metadata:")

    # Render overview grid: rows = chosen frames, cols = image_00 & image_01
    fig, axes = plt.subplots(len(chosen), 2, figsize=(15.5, 2.85 * len(chosen)))
    if len(chosen) == 1:
        axes = np.array([axes])

    for row, fid in enumerate(chosen):
        for col, (cam, ts_list) in enumerate([("image_00", ts0), ("image_01", ts1)]):
            img_path = ROOT / "data_2d_raw" / SEQ / cam / "data_rect" / f"{fid:010d}.png"
            raw_bgr = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            kb = img_path.stat().st_size / 1024.0
            ts_str = ts_list[fid]

            lines.append(
                f"  [{cam}] {img_path.name} | ts={ts_str} | shape={w}x{h}x{ch} ({img_rgb.dtype}) | size={kb:.1f} KB"
            )

            ax = axes[row, col]
            ax.imshow(img_rgb)
            ax.set_title(
                f"{cam}/{img_path.name}  |  {w}x{h}x{ch}  |  {kb:.1f} KB\n{ts_str}",
                fontsize=8.5,
            )
            ax.axis("off")

        # Also log semantic pixel counts of key HDMap elements for image_00 of selected frame
        sem_p = sem_dir / f"{fid:010d}.png"
        if sem_p.is_file():
            sarr = cv2.imread(str(sem_p), cv2.IMREAD_UNCHANGED)
            lines.append(
                f"    -> 2D semantic pixels (image_00): road={int((sarr==7).sum())}, sidewalk={int((sarr==8).sum())}, "
                f"parking={int((sarr==9).sum())}, pole={int((sarr==17).sum())}, smallpole={int((sarr==37).sum())}, "
                f"trafficSign={int((sarr==20).sum())}, trafficLight={int((sarr==19).sum())}"
            )

    plt.tight_layout()
    ov_path = OUT_DIR / "08_camera_frames_overview.png"
    fig.savefig(ov_path, dpi=150)
    plt.close(fig)

    # Render camera rig top-down geometry diagram (from actual calib_cam_to_pose.txt!)
    # Note: In KITTI-360 Pose/IMU frame (FRD): +X = Forward, +Y = Right, +Z = Down.
    # Plot horizontal = Y (Left on left, Right on right) and vertical = X (Forward up) for natural top-down intuition.
    fig2, ax = plt.subplots(figsize=(7.6, 6.2))
    cam_colors = {"image_00": "#1f77b4", "image_01": "#ff7f0e", "image_02": "#2ca02c", "image_03": "#d62728"}
    cam_desc = {
        "image_00": "image_00 (Front-Left Perspective)",
        "image_01": "image_01 (Front-Right Perspective)",
        "image_02": "image_02 (Left Fisheye 180°, not downloaded)",
        "image_03": "image_03 (Right Fisheye 180°, not downloaded)",
    }
    ax.scatter([0], [0], s=100, color="black", marker="s", zorder=5, label="Pose/IMU origin (0, 0, 0)")
    for cam in ["image_00", "image_01", "image_02", "image_03"]:
        pos, fwd, yaw_d, pitch_d = rig_data[cam]
        c = cam_colors[cam]
        ax.scatter([pos[1]], [pos[0]], s=90, color=c, zorder=6,
                   label=f"{cam_desc[cam]}\n  X={pos[0]:+.2f}, Y={pos[1]:+.2f}, Z={pos[2]:+.2f} m")
        ax.arrow(pos[1], pos[0], fwd[1] * 0.55, fwd[0] * 0.55, head_width=0.07, head_length=0.09, fc=c, ec=c, linewidth=1.9)
    # Draw subtle baseline segment between image_00 and image_01
    p0, p1 = rig_data["image_00"][0], rig_data["image_01"][0]
    ax.plot([p0[1], p1[1]], [p0[0], p1[0]], color="gray", linestyle="--", linewidth=1.0, zorder=4)
    ax.text((p0[1] + p1[1]) / 2, (p0[0] + p1[0]) / 2 - 0.14, f"baseline = {baseline_c2p:.4f} m", ha="center", fontsize=8, color="#333")
    ax.set_aspect("equal")
    ax.set_xlim(-1.0, 1.65)
    ax.set_ylim(-0.3, 2.45)
    ax.set_xlabel("Pose Y — Right (m)   [−Y Left  ←   →  +Y Right]")
    ax.set_ylabel("Pose X — Forward (m)   [↑ Front]")
    ax.set_title("Top-Down Camera Rig (FRD Pose Frame, from calib_cam_to_pose.txt)", fontsize=10.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, framealpha=0.95)
    plt.tight_layout()
    rig_path = OUT_DIR / "08_camera_rig_geometry.png"
    fig2.savefig(rig_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "08_camera_report.txt").write_text(report)
    print(report)
    print(f"Saved {ov_path}")
    print(f"Saved {rig_path}")


if __name__ == "__main__":
    main()
