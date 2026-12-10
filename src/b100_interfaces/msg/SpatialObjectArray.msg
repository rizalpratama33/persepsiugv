# Semua objek dari satu kamera pada satu pasangan kamera-LiDAR yang tersinkron.
# Array kosong = kamera tidak mendeteksi objek. Tidak ada pesan = tidak ada pasangan
# tersinkron (input hilang / gagal sinkron).

std_msgs/Header header             # stamp = stamp deteksi kamera; frame_id = "base_link"
string camera_id
builtin_interfaces/Time cloud_stamp
SpatialObject[] objects            # setiap deteksi menghasilkan tepat satu objek (apa pun statusnya)
