# persepsiugv

Workspace ROS 2 Jazzy untuk sistem persepsi UGV: kamera + LiDAR Velodyne VLP-32C, estimasi
posisi objek, deteksi rintangan di depan UGV, dan tautan ke Ground Control Station (GCS).
Rincian tiap paket ada di README masing-masing.

| Paket | Isi |
|---|---|
| `b100_interfaces` | message kustom (DetectionArray, SpatialObjectArray, FrameQuality, ...) |
| `b100_camera` | konfigurasi kamera `cam1` (usb_cam) |
| `camera_preprocessing` | IQA dan preprocessing adaptif per frame |
| `object_classification` | deteksi person (YOLO), klasifikasi soldier/civilian, ByteTrack |
| `lidar_acquisition` | normalisasi point cloud Velodyne |
| `lidar_preprocessing` | ROI, ground segmentation (Patchwork++), keluaran `/lidar/points` |
| `obstacle_detection` | `obstacle_ahead`: rintangan di koridor depan UGV (2 m x 12 m) |
| `b100_spatial_estimation` | fusi deteksi kamera + LiDAR -> posisi objek di `base_link` |
| `b100_gcs_gateway` | (UGV) video + overlay, objek, peta lokal, status, rintangan -> UDP ke GCS |
| `b100_gcs` | (laptop) dashboard PySide6: video, peta 2D, log data |
| `b100_bringup` | launch file gabungan (`cam1_pipeline`, `lidar_pipeline`) |
| `usb_cam` | **tidak disimpan di repo**: upstream 0.8.1 + satu patch stamp waktu (lihat bawah) |

## Menyiapkan workspace

```bash
git clone <url-repo-ini> ~/persepsiugv && cd ~/persepsiugv
# usb_cam 0.8.1 + patch (perbaikan stamp waktu; alasan di patches/usb_cam/PATCH_NOTES.md)
vcs import src < persepsiugv.repos            # sudo apt install python3-vcstool
git -C src/usb_cam apply ../../patches/usb_cam/0001-utils-stamp.patch
cp patches/usb_cam/PATCH_NOTES.md src/usb_cam/
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
```

Bobot model **tidak** ada di repo. `object_classification` membaca `~/b100_models/best.pt`
(soldier/civilian) dan `~/b100_models/yolo26m.pt` (detektor person); salin file tersebut
ke folder itu, atau ubah `config/object_classification.yaml`.

## Menjalankan (PC/UGV)

Di setiap terminal (bila memakai miniconda, `LD_LIBRARY_PATH` harus dikosongkan **sebelum**
`source`):

```bash
unset LD_LIBRARY_PATH
cd ~/persepsiugv && source /opt/ros/jazzy/setup.bash && source install/setup.bash
```

Lalu satu perintah per terminal:

```bash
ros2 launch b100_bringup lidar_pipeline.launch.py publish_lidar_tf:=false   # LiDAR + obstacle_ahead
ros2 launch b100_spatial_estimation spatial_estimation.launch.py
ros2 launch b100_bringup cam1_pipeline.launch.py                             # calibration:=dummy bila belum dikalibrasi
ros2 launch b100_gcs_gateway gcs_gateway.launch.py gcs_host:=<IP laptop GCS>
```

Dashboard di laptop GCS: salin `src/b100_gcs`, lalu `cd b100_gcs && python3 -m b100_gcs.app`
(lihat `src/b100_gcs/README.md`).

## Status

Banyak algoritma masih **BASELINE** dan sebagian nilai (ekstrinsik sensor, dimensi UGV) masih
placeholder; lihat bagian keterbatasan di README tiap paket.
