# Satu objek generik (tanpa kelas identitas) dengan posisi relatif terhadap UGV.
# Frame keluaran: base_link (REP-103) -> X = depan, Y = kiri, Z = atas. Satuan meter.
#
# KONSUMEN WAJIB MEMERIKSA status SEBELUM MEMBACA position / jarak.
# Untuk NO_LIDAR_POINTS dan PROCESSING_FAILED, objek TETAP ADA (terdeteksi kamera);
# hanya posisinya yang tidak diketahui. Jangan menganggap area tersebut bebas.

uint8 STATUS_VALID=0               # posisi dan jarak berhasil diestimasi
uint8 STATUS_NO_LIDAR_POINTS=1     # tidak ada titik LiDAR yang sesuai untuk objek ini;
                                   # BUKAN berarti objek tidak ada
uint8 STATUS_PROCESSING_FAILED=2   # pemrosesan gagal (CameraInfo, TF, point cloud,
                                   # atau tahap algoritma error / belum diimplementasikan)

std_msgs/Header header             # stamp = stamp deteksi kamera (waktu gambar)
                                   # frame_id = "base_link"
uint32 detection_id                # = Detection.id (ID track per kamera)
string camera_id                   # "cam1", ...
uint8 status                       # STATUS_*

geometry_msgs/Point position       # m, titik representatif objek di base_link
                                   # NaN bila status != STATUS_VALID
float32 distance_to_ugv            # m, sqrt(position.x^2 + position.y^2): jarak horizontal
                                   # dari origin base_link. NaN bila status != STATUS_VALID
float32 distance_camera_to_object  # m, jarak Euclidean 3D dari pusat optik kamera ke titik
                                   # representatif objek. NaN bila status != STATUS_VALID
uint32 num_lidar_points            # jumlah titik LiDAR yang dipakai estimasi (0 bila tidak ada)

# --- diteruskan dari input, tidak dihitung ---
float32 detection_confidence       # = Detection.coarse_score
float32 u_min                      # bbox sumber, piksel (resolusi CameraInfo)
float32 v_min
float32 u_max
float32 v_max
builtin_interfaces/Time cloud_stamp  # stamp point cloud yang dipasangkan
