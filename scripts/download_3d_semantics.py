"""Resume-safe parallel HTTP Range downloader for official KITTI-360 data_3d_semantics.zip.
Checks disk space before extracting, verifies Content-Length, extracts only into data/KITTI-360,
and removes the .zip archive after successful extraction.
"""
import concurrent.futures
import shutil
import threading
import time
import zipfile
from pathlib import Path
import requests

URL = "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/6489aabd632d115c4280b978b2dcf72cb0142ad9/data_3d_semantics.zip"
ROOT = Path("/home/phong/Data2/VAM/data/KITTI-360")
DEST_ZIP = ROOT / "data_3d_semantics.zip"
META_PATH = ROOT / "data_3d_semantics.zip.done_chunks"

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB
WORKERS = 12


def main() -> None:
    head = requests.head(URL, timeout=30, allow_redirects=True)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    free_before = shutil.disk_usage(ROOT).free
    print(f"=== data_3d_semantics.zip ===", flush=True)
    print(f"Remote size : {total / 1073741824:.2f} GB ({total / 1048576:.1f} MB, {total} bytes)", flush=True)
    print(f"Disk free   : {free_before / 1073741824:.2f} GB", flush=True)
    if free_before < total * 1.2:
        raise RuntimeError(f"Not enough free space to even download safely: {free_before} < {total*1.2}")

    done_ranges: set[int] = set()
    if META_PATH.exists():
        for line in META_PATH.read_text().splitlines():
            line = line.strip()
            if line.isdigit():
                done_ranges.add(int(line))

    if not DEST_ZIP.exists():
        with open(DEST_ZIP, "wb") as f:
            f.truncate(total)
        done_ranges.clear()
        META_PATH.unlink(missing_ok=True)
    elif DEST_ZIP.stat().st_size != total:
        with open(DEST_ZIP, "r+b") as f:
            f.truncate(total)

    chunks = []
    pos = 0
    while pos < total:
        end = min(pos + CHUNK_SIZE - 1, total - 1)
        if pos not in done_ranges:
            chunks.append((pos, end))
        pos = end + 1

    already_bytes = total - sum((e - s + 1) for s, e in chunks)
    if already_bytes > 0:
        print(f"Resuming: {already_bytes / 1048576:.1f} MB already completed ({len(chunks)} chunks left)", flush=True)

    lock = threading.Lock()
    state = {
        "bytes": already_bytes,
        "last_log": time.time(),
        "start": time.time(),
        "start_bytes": already_bytes,
    }

    def fetch(pair):
        s, e = pair
        for attempt in range(6):
            try:
                r = requests.get(URL, headers={"Range": f"bytes={s}-{e}"}, timeout=90, stream=True)
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code} for {s}-{e}")
                data = r.content
                if len(data) != (e - s + 1):
                    raise RuntimeError(f"Short read {len(data)} != {e - s + 1}")
                with lock:
                    with open(DEST_ZIP, "r+b") as f:
                        f.seek(s)
                        f.write(data)
                    with open(META_PATH, "a") as mf:
                        mf.write(f"{s}\n")
                    state["bytes"] += len(data)
                    now = time.time()
                    if now - state["last_log"] >= 30.0:
                        pct = 100.0 * state["bytes"] / total
                        spd = (state["bytes"] - state["start_bytes"]) / max(now - state["start"], 1e-3) / 1024
                        eta_m = (total - state["bytes"]) / max(spd * 1024, 1.0) / 60.0
                        print(
                            f"  {pct:5.1f}% ({state['bytes']/1073741824:.2f}/{total/1073741824:.2f} GB) "
                            f"| {spd:.0f} KB/s | ETA {eta_m:.1f}m",
                            flush=True,
                        )
                        state["last_log"] = now
                return
            except Exception as exc:
                if attempt == 5:
                    raise
                print(f"  retry {attempt+1} for {s}-{e}: {exc}", flush=True)
                time.sleep(min(30, 2 ** attempt))

    if chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(fetch, chunks))

    if DEST_ZIP.stat().st_size != total:
        raise RuntimeError(f"Final size mismatch: {DEST_ZIP.stat().st_size} != {total}")

    print("=== Download complete! Inspecting archive uncompressed size... ===", flush=True)
    with zipfile.ZipFile(DEST_ZIP, "r") as zf:
        infos = zf.infolist()
        uncomp = sum(info.file_size for info in infos)
        free_now = shutil.disk_usage(ROOT).free
        print(f"Entries: {len(infos)}, Uncompressed total: {uncomp / 1073741824:.2f} GB, Disk free: {free_now / 1073741824:.2f} GB", flush=True)
        if free_now < uncomp + 2 * 1073741824:
            raise RuntimeError(
                f"Not enough free space to extract safely! Need ~{(uncomp + 2*1073741824)/1073741824:.2f} GB, have {free_now/1073741824:.2f} GB. Zip kept intact."
            )
        print("=== Extracting data_3d_semantics.zip -> data/KITTI-360 ... ===", flush=True)
        zf.extractall(ROOT)

    DEST_ZIP.unlink()
    META_PATH.unlink(missing_ok=True)
    print("=== DONE data_3d_semantics.zip ===", flush=True)
    print(f"Disk free after cleanup: {shutil.disk_usage(ROOT).free / 1073741824:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
