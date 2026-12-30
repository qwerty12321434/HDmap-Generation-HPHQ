"""Inspect and visualize the official KITTI-360 data_3d_semantics/train/2013_05_28_drive_0003_sync PLY windows.
Parses binary_little_endian PLY directly via numpy (low RAM, very fast on CPU).
Saves:
  - evidence/10_official_3d_semantics_report.txt
  - evidence/10_official_3d_semantics_0003.png
"""
from collections import Counter
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
SEQ = "2013_05_28_drive_0003_sync"
OUT_DIR = Path("/home/phong/Data2/VAM/evidence")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Official KITTI-360 labels & standard Cityscapes/KITTI-360 RGB palette
LABELS = {
    0: ("unlabeled", (0, 0, 0)),
    4: ("static", (0, 0, 0)),
    6: ("ground", (81, 0, 81)),
    7: ("road", (128, 64, 128)),
    8: ("sidewalk", (244, 35, 232)),
    9: ("parking", (250, 170, 160)),
    10: ("rail track", (230, 150, 140)),
    11: ("building", (70, 70, 70)),
    12: ("wall", (102, 102, 156)),
    13: ("fence", (190, 153, 153)),
    14: ("guard rail", (180, 165, 180)),
    15: ("bridge", (150, 100, 100)),
    16: ("tunnel", (150, 120, 90)),
    17: ("pole", (153, 153, 153)),
    19: ("traffic light", (250, 170, 30)),
    20: ("traffic sign", (220, 220, 0)),
    21: ("vegetation", (107, 142, 35)),
    22: ("terrain", (152, 251, 152)),
    23: ("sky", (70, 130, 180)),
    24: ("person", (220, 20, 60)),
    25: ("rider", (255, 0, 0)),
    26: ("car", (0, 0, 142)),
    27: ("truck", (0, 0, 70)),
    28: ("bus", (0, 60, 100)),
    29: ("caravan", (0, 0, 90)),
    30: ("trailer", (0, 0, 110)),
    31: ("train", (0, 80, 100)),
    32: ("motorcycle", (0, 0, 230)),
    33: ("bicycle", (119, 11, 32)),
    34: ("garage", (64, 128, 128)),
    35: ("gate", (190, 153, 153)),
    36: ("stop", (150, 120, 90)),
    37: ("smallpole", (153, 153, 153)),
    38: ("lamp", (0, 64, 64)),
    39: ("trash bin", (0, 128, 192)),
    40: ("vending machine", (128, 64, 0)),
    41: ("box", (64, 64, 128)),
    42: ("unknown construction", (102, 0, 0)),
    43: ("unknown vehicle", (51, 0, 51)),
    44: ("unknown object", (32, 32, 32)),
}

VERTEX_DTYPE = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ("semantic", "<i4"), ("instance", "<i4"),
    ("visible", "u1"), ("confidence", "<f4"),
])


def read_kitti360_ply(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        n_verts = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                n_verts = int(line.split()[-1])
            elif line == "end_header":
                break
        data = np.fromfile(f, dtype=VERTEX_DTYPE, count=n_verts)
    return data


def sem_to_rgb(sem_ids: np.ndarray) -> np.ndarray:
    out = np.full((len(sem_ids), 3), 120, dtype=np.uint8)
    for sid, (_, col) in LABELS.items():
        m = sem_ids == sid
        if m.any():
            out[m] = col
    return out


def main() -> None:
    t0 = time.perf_counter()
    static_files = sorted((ROOT / "data_3d_semantics" / "train" / SEQ / "static").glob("*.ply"))
    dyn_files = sorted((ROOT / "data_3d_semantics" / "train" / SEQ / "dynamic").glob("*.ply"))

    total_static = 0
    total_dyn = 0
    counts: Counter[int] = Counter()
    conf_sum = 0.0
    conf_min, conf_max = 1e9, -1e9
    vis_sum = 0

    all_xyz, all_rgb, all_sem = [], [], []
    zoom_xyz, zoom_rgb, zoom_sem = None, None, None
    zoom_name = ""

    for f in static_files:
        v = read_kitti360_ply(f)
        total_static += len(v)
        vals, cnts = np.unique(v["semantic"], return_counts=True)
        for sid, c in zip(vals.tolist(), cnts.tolist()):
            counts[sid] += c
        conf_sum += float(v["confidence"].sum())
        conf_min = min(conf_min, float(v["confidence"].min()))
        conf_max = max(conf_max, float(v["confidence"].max()))
        vis_sum += int((v["visible"] > 0).sum())

        # Stride heavily for crisp overview plot (~140k pts total)
        stride = max(1, len(v) // 20000)
        vs = v[::stride]
        all_xyz.append(np.column_stack([vs["x"], vs["y"], vs["z"]]))
        all_rgb.append(np.column_stack([vs["r"], vs["g"], vs["b"]]))
        all_sem.append(vs["semantic"])

        if "0000000731_0000000893" in f.name:
            zs = v[::max(1, len(v) // 90000)]
            zoom_xyz = np.column_stack([zs["x"], zs["y"], zs["z"]])
            zoom_rgb = np.column_stack([zs["r"], zs["g"], zs["b"]])
            zoom_sem = zs["semantic"]
            zoom_name = f.name

    for f in dyn_files:
        with open(f, "rb") as fp:
            while True:
                line = fp.readline().decode("ascii").strip()
                if line.startswith("element vertex "):
                    total_dyn += int(line.split()[-1])
                elif line == "end_header":
                    break

    xyz = np.vstack(all_xyz)
    origin = xyz[0].copy()
    xyz -= origin
    rgb = np.vstack(all_rgb).astype(np.float32) / 255.0
    sem_rgb = sem_to_rgb(np.concatenate(all_sem)).astype(np.float32) / 255.0

    # Report
    lines = [
        f"=== OFFICIAL data_3d_semantics REPORT ({SEQ}) ===",
        f"Static windows  : {len(static_files)} files, total vertices = {total_static:,}",
        f"Dynamic windows : {len(dyn_files)} files, total vertices = {total_dyn:,}",
        f"Visible (>0)    : {vis_sum:,} / {total_static:,} ({100.0*vis_sum/total_static:.1f}%)",
        f"Confidence      : min={conf_min:.3f}, mean={conf_sum/total_static:.3f}, max={conf_max:.3f}",
        f"All semantic IDs in static windows ({len(counts)} classes):",
    ]
    for sid, c in counts.most_common():
        name = LABELS.get(sid, (f"id_{sid}", (0, 0, 0)))[0]
        lines.append(f"  id={sid:>2}  {name:<22}  {100.0*c/total_static:6.2f}%  ({c:,} pts)")
    lines.append(f"\nElapsed CPU time: {time.perf_counter() - t0:.2f} s")

    rep = "\n".join(lines) + "\n"
    (OUT_DIR / "10_official_3d_semantics_report.txt").write_text(rep)
    print(rep)

    # Plot 2x2 overview: full 0003 static RGB/Semantic + intersection window zoom
    fig, axes = plt.subplots(2, 2, figsize=(14, 12.2))

    ax = axes[0, 0]
    ax.set_facecolor("#10141c")
    ax.scatter(xyz[:, 0], xyz[:, 1], c=rgb, s=0.16, linewidths=0, alpha=0.95)
    ax.set_aspect("equal"); ax.set_title(f"Official 0003_sync Static ({total_static:,} pts) — RGB 360°")
    ax.set_xlabel("X world local (m)"); ax.set_ylabel("Y world local (m)")

    ax = axes[0, 1]
    ax.set_facecolor("#10141c")
    ax.scatter(xyz[:, 0], xyz[:, 1], c=sem_rgb, s=0.16, linewidths=0, alpha=0.95)
    ax.set_aspect("equal"); ax.set_title("Official 0003_sync Static — 3D Semantic Labels")
    ax.set_xlabel("X world local (m)"); ax.set_ylabel("Y world local (m)")

    if zoom_xyz is not None:
        z_org = zoom_xyz.mean(axis=0)
        zl = zoom_xyz - z_org
        zrgb = zoom_rgb.astype(np.float32) / 255.0
        zsem = sem_to_rgb(zoom_sem).astype(np.float32) / 255.0

        ax = axes[1, 0]
        ax.set_facecolor("#10141c")
        ax.scatter(zl[:, 0], zl[:, 1], c=zrgb, s=0.25, linewidths=0, alpha=0.95)
        ax.set_aspect("equal"); ax.set_title(f"Zoom Intersection Window ({zoom_name}) — RGB")
        ax.set_xlabel("X local (m)"); ax.set_ylabel("Y local (m)")

        ax = axes[1, 1]
        ax.set_facecolor("#10141c")
        ax.scatter(zl[:, 0], zl[:, 1], c=zsem, s=0.25, linewidths=0, alpha=0.95)
        ax.set_aspect("equal"); ax.set_title(f"Zoom Intersection Window ({zoom_name}) — Semantic")
        ax.set_xlabel("X local (m)"); ax.set_ylabel("Y local (m)")

    plt.tight_layout()
    png_path = OUT_DIR / "10_official_3d_semantics_0003.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
