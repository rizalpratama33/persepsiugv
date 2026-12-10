# b100_gcs (laptop Ground Control Station)

Dashboard PySide6 yang menerima data dari `b100_gcs_gateway` lewat UDP. Dashboard tidak memakai DDS/rclpy, tidak mendeteksi ulang, dan tidak menggambar ulang bounding box: overlay sudah tertanam di video.

## Isi dashboard (tampilan sederhana, sejak 2026-12-10)

```
┌──────────────────────────────┬─────────────────────┐
│ Video + bounding box         │ Peta lokal 2D       │
├──────────────────────────────┴─────────────────────┤
│ Log data: objek terdeteksi + rintangan depan       │
├────────────────────────────────────────────────────┤
│ baris status: koneksi | mode | baterai | sensor | ⚠ │
└────────────────────────────────────────────────────┘
```

- **Video**: empat kamera dengan pemilihan kamera atau tampilan 2x2 (klik ganda pada tile untuk memilih). Bounding box sudah tertanam di video dari UGV. Keterangan tile (FPS, resolusi, encoder/codec di UGV, "TIDAK ADA SINYAL") ada di pojok kiri **bawah**, supaya tidak menutupi teks overlay UGV di kiri atas.
- **Peta lokal**: occupancy grid (hasil dekompresi zlib) dengan +X depan ke atas dan +Y kiri ke kiri. UGV berada di (0, 0). Objek dengan posisi valid hanya digambar sebagai **simbol berwarna kelas + jarak**. Legenda warna ada di pojok kiri atas: soldier merah, civilian hijau, uncertain kuning. ID, kelas, dan kamera tidak ditulis di peta; rinciannya ada di log data. Rintangan koridor depan **tidak** digambar di peta. Gulir mouse untuk zoom.
  **Sejak 2026-12-10 (sementara) occupancy grid dimatikan** (`display.occupancy_grid: false`): peta 2D hanya berisi posisi objek, tanpa peringatan peta. UGV juga tidak mengirim grid (`perception.map_topic: ""` di `gcs_link.yaml`). Untuk mengaktifkan lagi, ubah keduanya.
- **Log data**: lihat bagian di bawah. Baris di atas tabel merangkum keadaan saat ini: jumlah objek per kelas dan status rintangan depan.
- **Baris status** (bawah jendela): koneksi, kehilangan paket, mode, baterai, sensor, dan peringatan terberat. Arahkan mouse ke baris ini untuk melihat semua peringatan:
  - koneksi terputus;
  - timeout perception, peta, atau status;
  - sensor tidak normal;
  - E-STOP;
  - baterai rendah;
  - kamera tanpa posisi objek;
  - video tidak terdekode;
  - codec atau versi protokol tidak cocok.

## Log data

Log mencatat **peristiwa**, bukan setiap pesan 5 Hz. Baris terbaru ada di atas, paling banyak `logging.max_rows` baris. Kode aturan ada di `b100_gcs/datalog.py`, tanpa Qt.

| Jenis | Peristiwa | Kapan |
|---|---|---|
| OBJEK | terdeteksi | track punya kelas pasti (soldier/civilian), atau tetap `uncertain` selama `object_confirm_s` (1 s). Track sesaat yang hilang lebih cepat tidak dicatat. |
| OBJEK | kelas berubah | kelas pasti berganti (mis. civilian → soldier). Pergantian ke/dari `uncertain` tidak dicatat. |
| OBJEK | hilang | track tidak terlihat `object_lost_s` (2 s) **selama data perception masih segar**. Saat data timeout, track tidak dinyatakan hilang. |
| RINTANGAN | terdeteksi | ada rintangan di koridor depan (2 m × 12 m), dengan jarak. |
| RINTANGAN | jarak berubah | jarak bergeser ≥ `obstacle_step_m` (1 m) dari jarak yang terakhir dicatat; keterangan *mendekat* / *menjauh*. |
| RINTANGAN | bersih | koridor CLEAR terus-menerus selama `obstacle_clear_s` (1 s), baik setelah rintangan (keterangan: jarak terdekat selama kejadian) maupun setelah *tidak ada data* (keterangan: *data kembali*). Data yang putus-sambung tetap satu kejadian. |
| RINTANGAN | tidak ada data | obstacle_ahead NO_DATA, gateway tidak menerima keluarannya, atau tidak ada pesan rintangan dari UGV. Dicatat sekali per penyebab. **Tidak ada data ≠ bersih.** |

Soldier dan rintangan ditandai merah. Baris "tidak ada data" berwarna abu-abu.

**CSV**: setiap sesi menulis `gcs_log_YYYYmmdd_HHMMSS.csv` ke `logging.csv_dir` (default `~/b100_gcs_logs`), dengan kolom `waktu_laptop, jenis, peristiwa, kamera, id, kelas, confidence, x_m, y_m, jarak_m, keterangan`. File dibuat saat peristiwa pertama dan di-flush setiap baris. Isi `csv_dir: ""` untuk mematikan file. Jalur file atau galatnya tampil di bawah tabel log.

## Thread

| Thread | Tugas |
|---|---|
| GUI | menggambar saja |
| `gcs-data-rx` | UDP, reassembly fragmen, CRC, decode, dekompresi dan render peta |
| GStreamer (per kamera) | `udpsrc → rtpjitterbuffer → depay → parse → decoder → appsink (drop, 1 buffer)` |

Data berpindah ke GUI lewat sinyal Qt yang di-queue.

## Menjalankan

```bash
ros2 launch b100_gcs gcs.launch.py               # atau: ros2 run b100_gcs gcs_dashboard --config <file>
```

Prasyarat di laptop GCS:
- `sudo apt install gstreamer1.0-libav gstreamer1.0-plugins-bad libxcb-cursor0`
- `pip install --user --break-system-packages PySide6-Essentials`
- Firewall mengizinkan UDP masuk di `data_port` (5610) dan port kamera (5600–5603): `sudo ufw allow 5610/udp` dan `sudo ufw allow 5600:5603/udp`.

- Decoder diperiksa saat dashboard start. Kalau plugin baru dipasang saat dashboard sedang berjalan, dashboard harus di-restart.

Konfigurasi ada di `config/gcs.yaml`. Port dan codec harus sama dengan `gcs_link.yaml` di UGV.

**Versi protokol B1GC = 2** (menambah `MSG_OBSTACLE`). Dashboard dan gateway harus sama versinya; `protocol.py` di kedua paket identik. Datagram dengan versi lain dibuang dan muncul peringatan "versi protokol tidak cocok". Laptop GCS harus mendapat salinan `b100_gcs` yang baru, termasuk `config/gcs.yaml`.

Semua timeout memakai waktu terima di laptop. Stamp UGV hanya ditampilkan, karena jam UGV dan laptop tidak disinkronkan.
