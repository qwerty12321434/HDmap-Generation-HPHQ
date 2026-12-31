# HDmap-Generation-HPHQ (KITTI-360 PoC)

PoC tạo **HDMap / Lanelet2** và trình xem nội bộ (`kitti360_viewer`) trên chuỗi **KITTI-360 `2013_05_28_drive_0003_sync` (~1.38 km)**.

> **Lưu ý:** Repo chỉ lưu mã nguồn (`src/`, `scripts/`) và kết quả nhỏ gọn (`evidence/` ~46 MB, đã loại `data/`, `.venv/`, và `evidence/*.ply` qua `.gitignore`).

## 1. Cấu trúc thư mục

- `src/`: các script xử lý từ kiểm tra dữ liệu → vector hóa → dựng 3D Scene Mesh → ngữ nghĩa/bóng râm → Lanelet2 topology → làm mượt & xuất `.osm`
  - `src/kitti360_viewer/app.py` + `templates/index.html`: web viewer local (`http://127.0.0.1:8765`)
  - `src/vector_to_lanelets.py`: module dựng lại `lane_graph` & Lanelet2 `.osm` từ Vector GeoJSON
  - `src/open_junction_compare_o3d.py`: mở trực tiếp Open3D xem 100% điểm tại ngã tư lớn
- `scripts/`: các script tải dữ liệu KITTI-360 chính thức (`download_3d_semantics.py` cho riêng base map 3D)
- `evidence/`: báo cáo, ảnh minh họa, `vector_map_0003/` (GeoJSON, `lane_graph`, `.osm`), `dual_map_0003/` (`scene.obj/.mtl`), `ortho/`

## 2. Hướng dẫn tải riêng Base Map 3D (`data_3d_semantics`)

> **Dung lượng thực tế:** Sau khi giải nén, `data/KITTI-360/data_3d_semantics/` chiếm **`22G`** trên đĩa (gồm 9 sequence `train`; riêng `2013_05_28_drive_0003_sync` chiếm **`368M`**: `static/` `330M` + `dynamic/` `39M`). Nên có sẵn tối thiểu **`~40 GB`** trống để chứa file `.zip` nén + giải nén an toàn (file `.zip` sẽ được xóa sau khi giải nén xong).

Link tải chính thức (khớp với `scripts/download_3d_semantics.py`):

```text
https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/6489aabd632d115c4280b978b2dcf72cb0142ad9/data_3d_semantics.zip
```

### Cách 1 — Tải song song & tự resume (dùng script sẵn có)

`scripts/download_3d_semantics.py` tải 12 luồng HTTP Range (`8 MiB/chunk`), tự resume qua `.done_chunks`, kiểm tra dung lượng đĩa và tự xóa `.zip` sau khi giải nén.

```bash
pip install requests
# Neu ban clone repo o duong dan khac /home/phong/Data2/VAM,
# sua bien ROOT = Path(...) trong scripts/download_3d_semantics.py truoc khi chay.
python scripts/download_3d_semantics.py
```

### Cách 2 — Tải trực tiếp bằng `wget` + `unzip` (không cần Python)

```bash
mkdir -p data/KITTI-360
cd data/KITTI-360
wget -c "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/6489aabd632d115c4280b978b2dcf72cb0142ad9/data_3d_semantics.zip" -O data_3d_semantics.zip
unzip -o data_3d_semantics.zip -d .
rm -f data_3d_semantics.zip
```

### Cấu trúc đúng sau khi giải nén

```text
data/KITTI-360/data_3d_semantics/train/
  ├── 2013_05_28_drive_0000_sync/   (3.5G)
  ├── 2013_05_28_drive_0002_sync/   (3.9G)
  ├── 2013_05_28_drive_0003_sync/   (368M: static/ 330M + dynamic/ 39M)
  ├── 2013_05_28_drive_0004_sync/   (2.8G)
  ├── 2013_05_28_drive_0005_sync/   (2.0G)
  ├── 2013_05_28_drive_0006_sync/   (3.0G)
  ├── 2013_05_28_drive_0007_sync/   (1.3G)
  ├── 2013_05_28_drive_0009_sync/   (4.4G)
  └── 2013_05_28_drive_0010_sync/   (1014M)
```

> **Phạm vi dữ liệu:** `data_3d_semantics.zip` chỉ chứa Base Map 3D (tọa độ + màu RGB 360° + nhãn semantic/instance + cờ `visible` + `confidence`). Gói này **không** bao gồm ảnh camera (`data_2d_raw`), LiDAR raw (`data_3d_raw`), nhãn 2D (`data_2d_semantics`), pose/OXTS (`data_poses`), bounding box 3D (`data_3d_bboxes`), hay `calibration`.

## 3. Chạy nhanh

```bash
# Chay local web viewer (can day du data_2d_raw/data_3d_raw/data_poses/calibration neu dung het cac tab)
python src/kitti360_viewer/app.py
# Mo trinh duyet: http://127.0.0.1:8765

# Hoac xem nhanh 100% 1,147,483 diem Official 3D tai nga tu lon (chi can data_3d_semantics + data_poses)
python src/open_junction_compare_o3d.py --mode official --color rgb
```

## 4. Hình ảnh Base Map & Minh chứng (Phase 1 / Thử nghiệm thăm dò)

| Base Map RGB toàn tuyến (~1.38 km) | Ngã tư lớn — 3D Semantic (top-down) |
| :---: | :---: |
| ![Base Map 1.38 km RGB](evidence/basemap_screenshots/basemap_03_corridor_1_38km_rgb_overview.jpg) | ![Junction Semantic](evidence/basemap_screenshots/basemap_01_junction_semantic_topdown.jpg) |

| Ngã tư lớn — 3D Orbit RGB (100% point cloud) | Trình xem 4 Camera (Pinhole + Fisheye MEI) ↔ 3D |
| :---: | :---: |
| ![Junction 3D RGB](evidence/basemap_screenshots/basemap_02_junction_rgb_3d_orbit.jpg) | ![4-Cam 2D to 3D Viewer](evidence/basemap_screenshots/basemap_04_four_cam_2d_to_3d_viewer.jpg) |

### Kiểm chứng chiếu đa camera (`image_00/01` Pinhole + `image_02/03` Fisheye MEI)

| Chiếu LiDAR lên 2 Camera Fisheye MEI | Chiếu đồng thời nét 3D mẫu lên cả 4 Camera |
| :---: | :---: |
| ![Fisheye MEI LiDAR Projection](evidence/20_fisheye_mei_proof.png) | ![4-Cam Projection Proof](evidence/21_four_cam_projection_proof.png) |

*(Tất cả ảnh báo cáo và thử nghiệm thăm dò khác nằm trong thư mục `evidence/`.)*
