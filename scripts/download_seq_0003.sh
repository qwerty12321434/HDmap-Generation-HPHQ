#!/bin/bash
set -euo pipefail

# Filtered official KITTI-360 downloader for a single small sequence: 2013_05_28_drive_0003_sync
# Generated from official download_3d_velodyne.sh and download_2d_perspective.sh
# Exact sizes checked via HTTP HEAD before downloading.

SEQ="2013_05_28_drive_0003_sync"
ROOT_DIR="/home/phong/Data2/VAM/data/KITTI-360"
BASE_S3="https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360"

mkdir -p "$ROOT_DIR/data_3d_raw" "$ROOT_DIR/data_2d_raw"

download_and_extract() {
  local url="$1"
  local dest_dir="$2"
  local zip_name
  zip_name=$(basename "$url")
  local zip_path="$ROOT_DIR/$zip_name"

  echo "=== Downloading $zip_name ==="
  wget -c --progress=dot:giga "$url" -O "$zip_path"
  echo "=== Extracting $zip_name -> $dest_dir ==="
  unzip -q -o "$zip_path" -d "$dest_dir"
  rm -f "$zip_path"
  echo "=== Done $zip_name ==="
}

# 1. Timestamps (tiny: 0.57 MB + 1.06 MB)
download_and_extract "$BASE_S3/data_3d_raw/data_timestamps_velodyne.zip" "$ROOT_DIR/data_3d_raw"
download_and_extract "$BASE_S3/data_2d_raw/data_timestamps_perspective.zip" "$ROOT_DIR/data_2d_raw"

# 2. Sequence 0003 Raw Velodyne Scans (1354.0 MB)
download_and_extract "$BASE_S3/data_3d_raw/${SEQ}_velodyne.zip" "$ROOT_DIR/data_3d_raw"

# 3. Sequence 0003 Perspective Images - Left & Right Rectified (835.3 MB + 834.1 MB)
download_and_extract "$BASE_S3/data_2d_raw/${SEQ}_image_00.zip" "$ROOT_DIR/data_2d_raw"
download_and_extract "$BASE_S3/data_2d_raw/${SEQ}_image_01.zip" "$ROOT_DIR/data_2d_raw"

# 4. 2D Semantics of Left Perspective Camera (image_00, ~1.8 GB)
download_and_extract "$BASE_S3/ed180d24c0a144f2f1ac71c2c655a3e986517ed8/data_2d_semantics.zip" "$ROOT_DIR"

echo "=== ALL DOWNLOADS COMPLETE ==="
du -sh "$ROOT_DIR"/*
df -h "$ROOT_DIR"
