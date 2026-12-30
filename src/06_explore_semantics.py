"""Step 8: Explore KITTI-360 2D semantic labels (data_2d_semantics) & report available map elements.
Checks which sequences exist, summarizes semantic IDs (official KITTI-360 label mapping),
and renders an RGB + semantic_rgb overlay for a sample frame.
Saves:
  - evidence/06_semantics_report.txt
  - evidence/06_semantic_overlay.png
"""
from collections import Counter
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

# Official KITTI-360 / Cityscapes core semantic IDs (subset + extended KITTI-360 IDs)
KITTI360_LABELS = {
    0: "unlabeled", 1: "ego vehicle", 2: "rectification border", 3: "out of roi",
    4: "static", 5: "dynamic", 6: "ground", 7: "road", 8: "sidewalk", 9: "parking",
    10: "rail track", 11: "building", 12: "wall", 13: "fence", 14: "guard rail",
    15: "bridge", 16: "tunnel", 17: "pole", 18: "polegroup", 19: "traffic light",
    20: "traffic sign", 21: "vegetation", 22: "terrain", 23: "sky", 24: "person",
    25: "rider", 26: "car", 27: "truck", 28: "bus", 29: "caravan", 30: "trailer",
    31: "train", 32: "motorcycle", 33: "bicycle", 34: "garage", 35: "gate",
    36: "stop", 37: "smallpole", 38: "lamp", 39: "trash bin", 40: "vending machine",
    41: "box", 42: "unknown construction", 43: "unknown vehicle", 44: "unknown object",
}


def main() -> None:
    sem_root = ROOT / "data_2d_semantics" / "train"
    if not sem_root.is_dir():
        print(f"Missing {sem_root}")
        return

    seqs = sorted(p.name for p in sem_root.iterdir() if p.is_dir())
    lines = ["=== KITTI-360 2D SEMANTICS REPORT ===", f"Available sequences in train/: {seqs}"]
    for s in seqs:
        sem_dir = sem_root / s / "image_00" / "semantic"
        n = len(list(sem_dir.glob("*.png"))) if sem_dir.is_dir() else 0
        lines.append(f"  {s}: {n} semantic PNGs (image_00)")

    target_seq = SEQ if SEQ in seqs else seqs[0]
    sem_dir = sem_root / target_seq / "image_00" / "semantic"
    rgb_dir = sem_root / target_seq / "image_00" / "semantic_rgb"
    sem_files = sorted(sem_dir.glob("*.png"))
    lines.append(f"\nInspecting sequence: {target_seq} ({len(sem_files)} frames)")

    # Sample up to 30 frames evenly to compute pixel distribution (fast & low RAM)
    step = max(1, len(sem_files) // 30)
    sampled = sem_files[::step]
    counts: Counter[int] = Counter()
    for p in sampled:
        arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        vals, cnts = np.unique(arr, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            counts[v] += c

    total_px = sum(counts.values())
    lines.append(f"\nPixel class distribution (sampled {len(sampled)} frames, {total_px:,} px):")
    for cid, cnt in counts.most_common():
        name = KITTI360_LABELS.get(cid, f"id_{cid}")
        lines.append(f"  id={cid:>2}  {name:<22}  {100.0*cnt/total_px:6.2f}%  ({cnt:,} px)")

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "06_semantics_report.txt").write_text(report)
    print(report)

    # Render overlay for a middle frame
    sample_sem = sem_files[len(sem_files) // 2]
    frame_id = int(sample_sem.stem)
    sem_rgb_path = rgb_dir / sample_sem.name
    raw_img_path = ROOT / "data_2d_raw" / target_seq / "image_00" / "data_rect" / sample_sem.name

    sem_rgb = cv2.cvtColor(cv2.imread(str(sem_rgb_path)), cv2.COLOR_BGR2RGB)
    if raw_img_path.is_file():
        raw = cv2.cvtColor(cv2.imread(str(raw_img_path)), cv2.COLOR_BGR2RGB)
        blend = (0.52 * raw + 0.48 * sem_rgb).astype(np.uint8)
        fig, axes = plt.subplots(3, 1, figsize=(13, 9.5))
        axes[0].imshow(raw); axes[0].set_title(f"RGB image_00 — {target_seq} frame {frame_id:010d}"); axes[0].axis("off")
        axes[1].imshow(sem_rgb); axes[1].set_title("2D Semantic Label (semantic_rgb)"); axes[1].axis("off")
        axes[2].imshow(blend); axes[2].set_title("RGB + Semantic Overlay (48% label)"); axes[2].axis("off")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(13, 4))
        ax.imshow(sem_rgb)
        ax.set_title(f"2D Semantic Label (semantic_rgb) — {target_seq} frame {frame_id:010d} (raw RGB not downloaded for this seq)")
        ax.axis("off")

    plt.tight_layout()
    out_png = OUT_DIR / "06_semantic_overlay.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
