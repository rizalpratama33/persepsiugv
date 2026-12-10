# b100_gcs_gateway (UGV / Jetson AGX Orin)

Mengirim hasil persepsi yang sudah ada ke laptop GCS. Persepsi tidak dihitung ulang di sini.

| Node | Masukan | Keluaran | Laju |
|---|---|---|---|
| `gcs_video_<cam>` (satu per kamera) | `image_topic` + `detections_topic` | RTP H.264/H.265 ke `gcs_host:<port kamera>` + `MSG_STREAM_INFO` | 15–30 fps (`video.fps`) |
| `gcs_perception_bridge` | `/<cam>/detections`, `/perception/spatial_objects`, `/perception/local_map`, `/perception/obstacle_ahead/range` | `MSG_OBJECTS`, `MSG_MAP` (zlib), `MSG_OBSTACLE` | 5 Hz |
| `gcs_status_bridge` | `/ugv/mode` (UInt8), `/ugv/battery` (BatteryState), topic sensor | `MSG_STATUS` | 1 Hz |
| `local_grid` (BASELINE, opsional) | `/lidar/points` + TF | `/perception/local_map` (nav_msgs/OccupancyGrid) | 5 Hz |

Format datagram ada di docstring `b100_gcs_gateway/protocol.py`. File itu disalin identik di `b100_gcs`. Versi protokol saat ini **2**; gateway dan dashboard harus sama versinya.

## Menjalankan

```bash
# di UGV, setelah pipeline persepsi berjalan
ros2 launch b100_gcs_gateway gcs_gateway.launch.py gcs_host:=<IP laptop GCS>
```

Konfigurasi ada di satu file, `config/gcs_link.yaml`: IP, port, topic, QoS, laju, encoder, dan empat kamera. Kamera dengan `enabled: false` tidak dijalankan. Saat ini hanya `cam1` yang ada di workspace.

## Aturan data

- **Overlay video.** Overlay hanya digambar dari `DetectionArray` yang stamp-nya sama dengan frame. `object_classification` menyalin header gambar ke deteksi, jadi stamp keduanya identik. Frame ditahan paling lama `overlay_max_wait_s`. Kalau deteksinya tidak datang, atau classifier melewati frame itu, frame dikirim tanpa kotak dengan tulisan `det: -`. Kotak dari frame lain tidak pernah digambar. Akibatnya video tertunda kira-kira sebesar latensi deteksi (terukur sekitar 110 ms pada 2026-12-06).
- **Laju video.**
  - Semua frame kamera masuk ke sinkronisasi. `OutputPacer` (`frame_sync.py`) lalu menurunkan laju keluaran ke `video.fps` berdasarkan stamp, dan mendahulukan frame yang punya deteksi sendiri.
  - Hasilnya, fps tetap tercapai, dan cakupan kotak mendekati min(laju classifier, fps) / fps. Contoh: kamera 30 fps, classifier 15 Hz, target 20 fps memberi 75 % frame berkotak (teruji).
  - Frame lainnya dikirim tanpa kotak dengan tulisan `det: -`, sehingga kotak bisa terlihat berkedip bila classifier jauh lebih lambat dari `video.fps`.
  - Laju classifier yang sebenarnya tercatat di log `object_classification` (Hz).
- **ID, kelas, dan confidence** di video dan di data objek berasal dari fungsi yang sama (`objects.py`):
  - ID = `Detection.id & 0xFFFF`, yaitu ID ByteTrack. Setelah 65535 track nilainya berputar ke 0, di video dan di data sekaligus.
  - Kelas = `fine_class`.
  - Confidence = `fine_score`, bisa diganti `coarse` di config.
- **Objek** berasal dari `SpatialObjectArray` yang digabung dengan `DetectionArray` ber-stamp sama (kunci `detection_id == Detection.id`).
  - Kalau spatial/LiDAR tidak mengirim, objek tetap dikirim dari deteksi dengan `position_valid = false`.
  - Kalau datanya lebih tua dari `object_timeout_s`, tidak ada objek yang dikirim.
- **Rintangan depan** (`MSG_OBSTACLE`) berasal dari `sensor_msgs/Range` milik `obstacle_ahead` (`perception.obstacle_topic`):
  - range hingga → OBSTACLE, `+Inf` → CLEAR, `NaN` → NO_DATA;
  - setiap tick 5 Hz mengirim keadaan **terburuk** dari semua sampel sejak tick sebelumnya (OBSTACLE > NO_DATA > CLEAR) dengan jarak terkecil, supaya rintangan sesaat tidak hilang di antara tick;
  - kalau tidak ada sampel lebih dari `obstacle_timeout_s` (0.6 s), dikirim STALE (node mati atau topic salah);
  - `obstacle_topic: ""` mematikan pengiriman. Di GCS, rintangan hanya muncul di log data.
- **Peta (occupancy grid) sementara tidak dikirim** (2026-12-10): `perception.map_topic: ""` di `gcs_link.yaml`. Dengan nilai kosong, `MSG_MAP` tidak dikirim dan `local_grid` tidak dijalankan oleh launch. Isi lagi `/perception/local_map` untuk mengaktifkan.
- **Peta** harus berupa `nav_msgs/OccupancyGrid` di `base_link` dengan orientasi identitas, karena protokol tidak membawa yaw. Setiap pesan berisi peta penuh (full update).
- **Status:**
  - Mode atau baterai yang tidak diterima dikirim sebagai *tidak diketahui* (mode 255, baterai NaN), tidak pernah sebagai "manual" atau "100 %".
  - Belum ada node di workspace yang menerbitkan `/ugv/mode` maupun `/ugv/battery`.
  - `sensors_ok` dihitung dari kesegaran topic di `status.sensors`.

## Tambahan terhadap struktur data yang disepakati

- `MSG_STATUS` membawa `battery_percent`, karena dashboard wajib menampilkan baterai, dan daftar sensor per nama, supaya peringatan bisa menyebut sensor mana yang gagal.
- `MSG_OBJECTS` membawa `age_ms` per objek dan status per kamera (`stale`, `detections_only`, `spatial`).
- `MSG_STREAM_INFO` (1 Hz per kamera) memberi tahu GCS bahwa UGV sedang mengirim video beserta codec dan encodernya.
- `MSG_OBSTACLE` (protokol v2, 2026-12-10): status rintangan koridor depan (CLEAR / OBSTACLE / NO_DATA / STALE), jarak, `range_min`/`range_max`, dan umur data.

## Jaringan

- Gateway hanya mengirim, jadi UGV tidak butuh port masuk.
- Laptop GCS harus menerima UDP di `data_port` dan port kamera, misalnya `sudo ufw allow 5610/udp` dan `sudo ufw allow 5600:5603/udp`.
- Uji di 127.0.0.1 tidak melewati firewall, jadi aturan ini baru teruji pada link UGV–laptop yang sebenarnya.

## Encoder

`video.encoder: auto` memakai encoder pertama yang tersedia, dengan urutan `nvv4l2` (Jetson, NVENC), `nvcodec` (GPU NVIDIA di PC), `x264`, lalu `x265`.

Setelan low-latency:
- tanpa B-frame,
- IDR setiap `keyframe_interval` frame,
- SPS/PPS diulang di setiap IDR,
- appsrc membuang frame lama kalau encoder tertinggal.

Pipeline `nvv4l2` belum diuji di Orin; di PC pengembangan tidak ada elemen `nvv4l2*`.

## `local_grid` (BASELINE)

`local_grid` memproyeksikan titik non-ground ke grid 2D di sekitar UGV untuk setiap scan, tanpa akumulasi dan tanpa SLAM.
- Ruang bebas ditandai dengan cara "bebas sampai pantulan pertama" per sektor azimut.
- Sektor tanpa pantulan tetap *tidak diketahui*, karena titik tanah sudah dibuang sebelumnya.
- Ganti dengan modul mapping lain cukup dengan menerbitkan OccupancyGrid di `perception.map_topic` lalu menjalankan `local_grid:=false`.
- Selama ekstrinsik LiDAR dan `sensor_height_m` masih placeholder, peta ini belum mencerminkan geometri UGV yang sebenarnya.
