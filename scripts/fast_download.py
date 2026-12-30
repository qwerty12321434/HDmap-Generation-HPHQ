"""Parallel HTTP Range downloader (resume-safe) for KITTI-360 official S3 archives.
Downloads into data/KITTI-360, verifies Content-Length, extracts, and removes each .zip.
Uses low memory (writes chunks directly to disk at their byte offset).
"""
import concurrent.futures
import os
import sys
import threading
import time
import zipfile
from pathlib import Path
import requests

ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
BASE = "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360"
SEQ = "2013_05_28_drive_0003_sync"

TARGETS = [
    (f"{BASE}/data_3d_raw/{SEQ}_velodyne.zip", ROOT / "data_3d_raw"),
    (f"{BASE}/data_2d_raw/{SEQ}_image_00.zip", ROOT / "data_2d_raw"),
    (f"{BASE}/data_2d_raw/{SEQ}_image_01.zip", ROOT / "data_2d_raw"),
    (f"{BASE}/ed180d24c0a144f2f1ac71c2c655a3e986517ed8/data_2d_semantics.zip", ROOT),
]

CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB
WORKERS = 10


def download_parallel(url: str, dest_zip: Path, dest_extract: Path) -> None:
    session = requests.Session()
    head = session.head(url, timeout=30, allow_redirects=True)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    print(f"\n=== {dest_zip.name}: {total / 1048576:.1f} MB ({total} bytes) ===", flush=True)

    # Preserve any already-downloaded prefix (e.g. from wget)
    existing = dest_zip.stat().st_size if dest_zip.exists() else 0
    if existing > total:
        dest_zip.unlink()
        existing = 0

    meta_path = dest_zip.with_suffix(dest_zip.suffix + ".done_chunks")
    done_ranges: set[int] = set()
    start_offset = 0
    if meta_path.exists():
        for line in meta_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("PREFIX:"):
                start_offset = int(line.split(":", 1)[1])
            elif line.isdigit():
                done_ranges.add(int(line))
    elif existing > 0:
        # First resume: preserve prefix [0, existing) downloaded sequentially by wget
        start_offset = existing
        meta_path.write_text(f"PREFIX:{existing}\n")
        print(f"Resuming after existing sequential prefix: {existing / 1048576:.1f} MB", flush=True)

    # Pre-allocate / open r+b
    if not dest_zip.exists():
        with open(dest_zip, "wb") as f:
            f.truncate(total)
    elif dest_zip.stat().st_size < total:
        with open(dest_zip, "r+b") as f:
            f.truncate(total)

    chunks = []
    pos = start_offset
    while pos < total:
        end = min(pos + CHUNK_SIZE - 1, total - 1)
        if pos not in done_ranges:
            chunks.append((pos, end))
        pos = end + 1

    already_bytes = total - sum((e - s + 1) for s, e in chunks)
    lock = threading.Lock()
    state = {"bytes": already_bytes, "last_log": time.time(), "start": time.time(), "start_bytes": already_bytes}

    def fetch(pair):
        s, e = pair
        for attempt in range(5):
            try:
                r = requests.get(url, headers={"Range": f"bytes={s}-{e}"}, timeout=60, stream=True)
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code} for {s}-{e}")
                data = r.content
                if len(data) != (e - s + 1):
                    raise RuntimeError(f"Short read {len(data)} != {e - s + 1}")
                with lock:
                    with open(dest_zip, "r+b") as f:
                        f.seek(s)
                        f.write(data)
                    with open(meta_path, "a") as mf:
                        mf.write(f"{s}\n")
                    state["bytes"] += len(data)
                    now = time.time()
                    if now - state["last_log"] >= 15.0:
                        pct = 100.0 * state["bytes"] / total
                        spd = (state["bytes"] - state["start_bytes"]) / max(now - state["start"], 1e-3) / 1024
                        eta_m = (total - state["bytes"]) / max(spd * 1024, 1.0) / 60.0
                        print(f"  {dest_zip.name}: {pct:5.1f}% ({state['bytes']/1048576:.1f}/{total/1048576:.1f} MB) | {spd:.0f} KB/s | ETA {eta_m:.1f}m", flush=True)
                        state["last_log"] = now
                return
            except Exception as exc:
                if attempt == 4:
                    raise
                print(f"  retry {attempt+1} for {s}-{e}: {exc}", flush=True)
                time.sleep(2 ** attempt)

    if chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(fetch, chunks))

    final_sz = dest_zip.stat().st_size
    if final_sz != total:
        raise RuntimeError(f"Size mismatch for {dest_zip.name}: {final_sz} != {total}")

    print(f"=== Extracting {dest_zip.name} -> {dest_extract} ===", flush=True)
    dest_extract.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "r") as zf:
        zf.extractall(dest_extract)
    dest_zip.unlink()
    if meta_path.exists():
        meta_path.unlink()
    print(f"=== DONE {dest_zip.name} ===", flush=True)


def main():
    for url, dest_extract in TARGETS:
        name = url.rsplit("/", 1)[-1]
        # Skip if already extracted (marker checks)
        if name.endswith("_velodyne.zip") and (ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data").is_dir():
            cnt = len(list((ROOT / "data_3d_raw" / SEQ / "velodyne_points" / "data").glob("*.bin")))
            if cnt >= 1030:
                print(f"Skipping {name}, already extracted ({cnt} bins)", flush=True)
                continue
        if name.endswith("_image_00.zip") and (ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect").is_dir():
            cnt = len(list((ROOT / "data_2d_raw" / SEQ / "image_00" / "data_rect").glob("*.png")))
            if cnt >= 1030:
                print(f"Skipping {name}, already extracted ({cnt} pngs)", flush=True)
                continue
        if name.endswith("_image_01.zip") and (ROOT / "data_2d_raw" / SEQ / "image_01" / "data_rect").is_dir():
            cnt = len(list((ROOT / "data_2d_raw" / SEQ / "image_01" / "data_rect").glob("*.png")))
            if cnt >= 1030:
                print(f"Skipping {name}, already extracted ({cnt} pngs)", flush=True)
                continue
        if name == "data_2d_semantics.zip" and (ROOT / "data_2d_semantics" / "train").is_dir():
            print(f"Skipping {name}, already extracted", flush=True)
            continue
        download_parallel(url, ROOT / name, dest_extract)
    print("\n=== ALL SEQUENCE 0003 + 2D SEMANTICS DOWNLOADS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
