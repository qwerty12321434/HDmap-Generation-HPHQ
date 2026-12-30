"""Supplementary evidence for Sections 3 & 5:
  1. Detailed IMU & GPS/GNSS statistics from oxts/data/*.txt (0003_sync)
  2. Parse 3D Bounding Box XML schema (check static map elements & check for any topology fields)
  3. Overlay real static 3D bounding boxes onto the accumulated 3D Base Map BEV (frames 280..380)
  4. Record actual CPU runtime & peak RSS memory
Saves:
  - evidence/07_imu_gnss_report.txt
  - evidence/07_imu_gnss_detail.png
  - evidence/07_base_map_with_3d_bboxes.png
"""
import resource
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_opencv_matrix(elem: ET.Element) -> np.ndarray:
    rows = int(elem.findtext("rows"))
    cols = int(elem.findtext("cols"))
    data = [float(x) for x in elem.findtext("data").split()]
    return np.array(data, dtype=np.float64).reshape(rows, cols)


def main() -> None:
    t0 = time.perf_counter()

    # 1. OXTS IMU & GNSS stats
    oxts_dir = ROOT / "data_poses" / SEQ / "oxts" / "data"
    oxts_files = sorted(oxts_dir.glob("*.txt"))
    oxts = np.array([np.loadtxt(p) for p in oxts_files], dtype=np.float64)

    # Columns per dataformat.txt:
    # 0:lat 1:lon 2:alt 3:roll 4:pitch 5:yaw
    # 11:ax 12:ay 13:az 14:af 15:al 16:au
    # 17:wx 18:wy 19:wz 23:pos_acc 24:vel_acc 25:navstat 26:numsats 27:posmode 28:velmode 29:orimode
    lines = [f"=== IMU / GNSS / 3D BBOX TOPOLOGY REPORT ({SEQ}) ===\n"]
    lines.append(f"1. OXTS frame count: {len(oxts)}")
    lines.append(f"   lat range: [{oxts[:,0].min():.6f}, {oxts[:,0].max():.6f}] deg")
    lines.append(f"   lon range: [{oxts[:,1].min():.6f}, {oxts[:,1].max():.6f}] deg")
    lines.append(f"   alt range: [{oxts[:,2].min():.2f}, {oxts[:,2].max():.2f}] m")
    lines.append(f"   roll  range: [{np.rad2deg(oxts[:,3]).min():.2f}, {np.rad2deg(oxts[:,3]).max():.2f}] deg")
    lines.append(f"   pitch range: [{np.rad2deg(oxts[:,4]).min():.2f}, {np.rad2deg(oxts[:,4]).max():.2f}] deg")
    lines.append(f"   yaw   range: [{np.rad2deg(oxts[:,5]).min():.2f}, {np.rad2deg(oxts[:,5]).max():.2f}] deg")
    lines.append("   IMU Accelerations (m/s^2):")
    for idx, nm in [(11, "ax"), (12, "ay"), (13, "az")]:
        lines.append(f"     {nm}: min={oxts[:,idx].min():.3f}, med={np.median(oxts[:,idx]):.3f}, max={oxts[:,idx].max():.3f}, std={oxts[:,idx].std():.3f}")
    lines.append("   IMU Angular rates (rad/s):")
    for idx, nm in [(17, "wx"), (18, "wy"), (19, "wz")]:
        lines.append(f"     {nm}: min={oxts[:,idx].min():.4f}, med={np.median(oxts[:,idx]):.4f}, max={oxts[:,idx].max():.4f}, std={oxts[:,idx].std():.4f}")
    lines.append("   GNSS quality / modes:")
    lines.append(f"     pos_accuracy (m)  : min={oxts[:,23].min():.4f}, med={np.median(oxts[:,23]):.4f}, max={oxts[:,23].max():.4f}")
    lines.append(f"     vel_accuracy (m/s): min={oxts[:,24].min():.4f}, med={np.median(oxts[:,24]):.4f}, max={oxts[:,24].max():.4f}")
    lines.append(f"     numsats           : min={int(oxts[:,26].min())}, med={int(np.median(oxts[:,26]))}, max={int(oxts[:,26].max())}")
    lines.append(f"     navstat counts    : {dict(Counter(oxts[:,25].astype(int).tolist()))}")
    lines.append(f"     posmode counts    : {dict(Counter(oxts[:,27].astype(int).tolist()))}")
    lines.append(f"     velmode counts    : {dict(Counter(oxts[:,28].astype(int).tolist()))}")
    lines.append(f"     orimode counts    : {dict(Counter(oxts[:,29].astype(int).tolist()))}")

    # Plot IMU & GNSS detail
    fr = np.arange(len(oxts))
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True)
    axes[0].plot(fr, oxts[:, 11], label="ax (forward)", linewidth=0.9)
    axes[0].plot(fr, oxts[:, 12], label="ay (left)", linewidth=0.9)
    axes[0].plot(fr, oxts[:, 13], label="az (up, ~9.81)", linewidth=0.9, alpha=0.8)
    axes[0].set_ylabel("Acceleration (m/s²)")
    axes[0].set_title(f"OXTS IMU & GNSS Details — {SEQ}")
    axes[0].grid(True, alpha=0.3); axes[0].legend(loc="upper right", fontsize=8, ncol=3)

    axes[1].plot(fr, np.rad2deg(oxts[:, 17]), label="wx (roll rate)", linewidth=0.9)
    axes[1].plot(fr, np.rad2deg(oxts[:, 18]), label="wy (pitch rate)", linewidth=0.9)
    axes[1].plot(fr, np.rad2deg(oxts[:, 19]), label="wz (yaw rate)", linewidth=0.9)
    axes[1].set_ylabel("Angular rate (deg/s)")
    axes[1].grid(True, alpha=0.3); axes[1].legend(loc="upper right", fontsize=8, ncol=3)

    axes[2].plot(fr, oxts[:, 26], color="#2ca02c", label="numsats", linewidth=1.2)
    axes[2].set_ylabel("Satellites", color="#2ca02c")
    axes[2].set_xlabel("Frame Index")
    axes[2].grid(True, alpha=0.3)
    ax2b = axes[2].twinx()
    ax2b.plot(fr, oxts[:, 23], color="crimson", label="pos_accuracy (m)", linewidth=1.1, alpha=0.9)
    ax2b.plot(fr, oxts[:, 24], color="purple", label="vel_accuracy (m/s)", linewidth=1.0, alpha=0.8, linestyle="--")
    ax2b.set_ylabel("Accuracy (m / m/s)", color="crimson")
    ax2b.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "07_imu_gnss_detail.png", dpi=150)
    plt.close(fig)

    # 2. Parse 3D bbox XML tags & overlay static map elements on base map 280..380
    xml_path = ROOT / "data_3d_bboxes" / "train" / f"{SEQ}.xml"
    tree = ET.parse(xml_path)
    xroot = tree.getroot()
    all_tags = set()
    static_objs = []
    for child in xroot:
        for sub in child:
            all_tags.add(sub.tag)
        dyn = child.findtext("dynamic")
        lbl = child.findtext("label")
        if dyn == "0" and lbl is not None:
            T = parse_opencv_matrix(child.find("transform"))
            V = parse_opencv_matrix(child.find("vertices"))
            Vh = np.hstack([V, np.ones((len(V), 1))])
            Vw = (T @ Vh.T).T[:, :3]
            static_objs.append((lbl, Vw, T[:3, 3]))

    lines.append(f"\n2. 3D BBox XML tags ({xml_path.name}): {sorted(all_tags)}")
    topo_hits = [t for t in all_tags if any(k in t.lower() for k in ["lane", "road", "link", "next", "prev", "succ", "pred", "topo", "junction", "edge", "node", "sign_type", "speed"])]
    lines.append(f"   Topology/lane-specific tags found: {topo_hits} (count={len(topo_hits)})")

    # Load base map 280..380 and frame 280 origin
    poses = {}
    with open(ROOT / "data_poses" / SEQ / "poses.txt") as f:
        for line in f:
            vals = line.split()
            if len(vals) >= 13:
                poses[int(vals[0])] = np.array([float(x) for x in vals[1:13]]).reshape(3, 4)
    origin = poses[280][:, 3]
    pcd = o3d.io.read_point_cloud(str(OUT_DIR / "05_base_map_280_380.ply"))
    pts = np.asarray(pcd.points)

    # Filter static objects inside base map XY bbox (with small margin)
    xmin, xmax = pts[:, 0].min() - 5, pts[:, 0].max() + 5
    ymin, ymax = pts[:, 1].min() - 5, pts[:, 1].max() + 5

    colors = {
        "bigPole": "#ff7f0e",
        "smallPole": "#ffbb78",
        "trafficSign": "#e31a1c",
        "trafficLight": "#33a02c",
        "lamp": "#ffd700",
        "building": "#1f78b4",
        "garage": "#6a3d9a",
        "box": "#8c564b",
        "trashbin": "#7f7f7f",
        "car": "#17becf",
        "truck": "#bcbd22",
    }

    in_region = Counter()
    fig, ax = plt.subplots(figsize=(10.5, 9.0))
    ax.scatter(pts[:, 0], pts[:, 1], c=np.clip(pts[:, 2], -2.5, 5.0), s=0.25, cmap="gray", alpha=0.55)
    traj_frames = [i for i in range(280, 381, 5) if i in poses]
    traj = np.array([poses[i][:, 3] - origin for i in traj_frames])
    ax.plot(traj[:, 0], traj[:, 1], color="cyan", linewidth=1.8, label="Trajectory (280..380)")

    seen_legend = set()
    for lbl, Vw, center in static_objs:
        c_loc = center - origin
        if not (xmin <= c_loc[0] <= xmax and ymin <= c_loc[1] <= ymax):
            continue
        in_region[lbl] += 1
        Vloc = Vw[:, :2] - origin[:2]
        # Convex hull / simple bottom-face ordering for clean 2D footprint
        from scipy.spatial import ConvexHull
        hull = ConvexHull(Vloc)
        poly_pts = Vloc[hull.vertices]
        col = colors.get(lbl, "#aaaaaa")
        poly = Polygon(poly_pts, closed=True, facecolor=col, edgecolor=col, alpha=0.45, linewidth=1.5,
                       label=lbl if lbl not in seen_legend else None)
        ax.add_patch(poly)
        if lbl in ("bigPole", "smallPole", "trafficSign", "trafficLight", "lamp"):
            ax.scatter([c_loc[0]], [c_loc[1]], color=col, s=28, edgecolor="black", linewidth=0.5, zorder=5)
        seen_legend.add(lbl)

    ax.set_aspect("equal")
    ax.set_xlabel("X local world (m)")
    ax.set_ylabel("Y local world (m)")
    ax.set_title(f"3D Base Map (frames 280..380) + Static 3D BBox Landmarks ({sum(in_region.values())} objects)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "07_base_map_with_3d_bboxes.png", dpi=150)
    plt.close(fig)

    lines.append(f"\n3. Static 3D BBox objects inside base map region (280..380): {dict(in_region)}")
    dt = time.perf_counter() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    lines.append(f"\n4. Script runtime: {dt:.2f} s, Peak RSS memory: {peak_mb:.1f} MB")

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "07_imu_gnss_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
