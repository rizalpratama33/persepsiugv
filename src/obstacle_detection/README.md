# obstacle_detection

Obstacle Detection untuk **koridor depan UGV** (BASELINE). Node `obstacle_ahead` membaca point cloud non-ground dari `lidar_preprocessing`. Ia memeriksa apakah ada rintangan di dalam kotak selebar UGV, mulai dari ujung depan UGV sampai batas tabrakan.

```
/lidar/points (non-ground, frame LiDAR)
   └─ TF base_link <- lidar_link
        └─ obstacle_ahead ──> /perception/obstacle_ahead/status   std_msgs/UInt8
                          ──> /perception/obstacle_ahead/range    sensor_msgs/Range
                          ──> /perception/obstacle_ahead/markers  visualization_msgs/MarkerArray
                          ──> /perception/obstacle_ahead/points   PointCloud2 (opsional, debug)
```

## Koridor (default)

Tampak atas, di `base_link` (X depan, Y kiri):

```
          y = +1.0 m ┌──────────────────────────────────────┐
   ┌─────┐           │                                      │
   │ UGV │──> +X     │      koridor: lebar 2.0 m            │
   └─────┘           │                                      │
          y = -1.0 m └──────────────────────────────────────┘
                   x = 0.6 m                             x = 12.0 m
               (front_offset_m)                      (max_distance_m)
```

- **Lebar** = `ugv_width_m` (2.0 m, asumsi) + `lateral_margin_m` per sisi (default 0).
- **Panjang:** dari `front_offset_m` (0.6 m, placeholder untuk ujung depan UGV) sampai `max_distance_m` (12.0 m). Jarak dihitung dari **origin `base_link`**, bukan dari bemper. Untuk mengukur dari bemper, isi `max_distance_m = 12.0 + front_offset_m`.
- **Tinggi:** filter `min_z_m`/`max_z_m` mati secara default karena tinggi UGV dan posisi `base_link` belum diukur.

## Metode (per scan)

Kode ada di `algorithms/corridor.py`, tanpa rclpy.

1. **Transformasi.** Titik non-ground diubah ke `base_link` lewat TF di stamp cloud.
2. **Seleksi koridor.** NaN/Inf dibuang, lalu hanya titik di dalam kotak koridor yang disimpan.
3. **Clustering 2D.** Titik koridor dipetakan ke grid XY (`cell_size_m` 0.2 m). Sel terisi yang bersentuhan (8 tetangga) dihitung sebagai satu rintangan (`scipy.ndimage.label`).
4. **Filter derau.** Cluster dengan kurang dari `min_points` (3) titik dibuang.
5. **Jarak.** Jarak rintangan adalah **x terkecil** titiknya, yaitu jarak longitudinal searah gerak maju. Rintangan terdekat menentukan `range`.

## Keluaran dan artinya

| status (`UInt8`) | arti | `Range.range` |
|---|---|---|
| `0` CLEAR | tidak ada rintangan di koridor pada scan ini | `+Inf` |
| `1` OBSTACLE | ada ≥ 1 rintangan | x rintangan terdekat (m) |
| `2` NO_DATA | tidak ada data valid: belum ada scan, scan basi lebih dari `stale_timeout_s` (0.5 s), TF gagal, atau cloud rusak | `NaN` |

**NO_DATA tidak boleh dianggap aman.** Hanya CLEAR yang berarti koridor bersih. Watchdog menerbitkan NO_DATA setiap `watchdog_period_s` selama data tidak valid. Stamp ada di `Range.header`. `UInt8` tidak punya header; status dan range selalu diterbitkan berpasangan.

`Range` dipakai sebagai wadah standar. `field_of_view` diisi sudut yang dibentuk lebar koridor di ujung jauhnya. Nilai ini hanya pendekatan, karena koridor berbentuk kotak, bukan kerucut.

## Menjalankan

`obstacle_ahead` sudah termasuk di `lidar_pipeline.launch.py` (argumen `obstacle:=true`, default). Parameter bisa diganti dengan `obstacle_params:=<yaml>`.

```bash
ros2 launch b100_bringup lidar_pipeline.launch.py        # driver + preprocessing + obstacle_ahead
ros2 launch b100_bringup lidar_pipeline.launch.py obstacle:=false   # tanpa obstacle_ahead
ros2 launch obstacle_detection obstacle_ahead.launch.py  # node saja, kalau /lidar/points sudah ada
ros2 topic echo /perception/obstacle_ahead/range
```

## Integrasi ke GCS

`gcs_perception_bridge` (`b100_gcs_gateway`) membaca `/perception/obstacle_ahead/range` dan mengirim `MSG_OBSTACLE` (protokol B1GC v2) 5 Hz ke laptop. Di dashboard `b100_gcs`, rintangan **hanya** dicatat di log data (terdeteksi, jarak berubah, bersih, tidak ada data) dan di file CSV. Rintangan tidak digambar di video maupun peta, supaya tidak mengganggu pengamatan.

Di RViz, tambahkan MarkerArray `/perception/obstacle_ahead/markers` dengan fixed frame `base_link`. Warna koridor: hijau untuk CLEAR, merah untuk OBSTACLE, kuning untuk NO_DATA.

## Keterbatasan (BASELINE)

- **Belum dievaluasi pada data LiDAR nyata.** Pengujian sejauh ini hanya memakai scene sintetis.
- **Satu scan = satu keputusan.** Tidak ada akumulasi, tracking, kecepatan, atau prediksi tabrakan (time-to-collision), sehingga status bisa berkedip antar-scan.
- **Koridor lurus.** Koridor tidak mengikuti belokan atau sudut kemudi.
- **Zona buta dekat UGV.** Driver membuang titik di bawah `min_range` 0.9 m, dan balok terbawah VLP-32C ada di −25°. Benda setinggi H dengan sensor setinggi h baru terkena sinar mulai jarak horizontal sekitar (h − H) / tan 25°. Contohnya, h = 1.0 m dan H = 0.3 m menghasilkan sekitar 1.5 m. CLEAR tidak menjamin tidak ada benda rendah di dekat UGV.
- **Bergantung pada ground segmentation.** Kalau Patchwork++ melabeli rintangan rendah sebagai tanah, rintangan itu tidak terlihat. Sebaliknya, tanah yang lolos sebagai non-ground (ground leak) memicu OBSTACLE palsu.
- **Rintangan negatif tidak terdeteksi.** Lubang dan parit tidak terlihat oleh metode ini.
- **Banyak nilai masih placeholder.** Ekstrinsik LiDAR masih identitas, sehingga `base_link` = `lidar_link`. `front_offset_m` dan `sensor_height_m` di `lidar_preprocessing` juga belum diukur. Kotak `self_filter` di `lidar_preprocessing` (lebar 0.9 m) belum sesuai dengan asumsi lebar UGV 2 m.
