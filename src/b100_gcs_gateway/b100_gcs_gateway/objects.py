"""
Aturan bersama untuk ID, kelas, dan confidence objek.

Dipakai OLEH KEDUANYA: overlay video (overlay.py) dan data perception
(perception_packer.py), sehingga ID/kelas/confidence yang tergambar di video sama
dengan yang dikirim di MSG_OBJECTS. Tanpa rclpy: menerima pesan ROS secara duck-typing.
"""
import math


def wire_id(raw_id) -> int:
    """
    ID track di jalur komunikasi = Detection.id & 0xFFFF (uint16).

    Detection.id (ByteTrack, object_classification) bertipe uint32 dan terus naik.
    Setelah 65535 track, ID di jalur komunikasi berputar ke 0; video dan data
    perception memakai fungsi yang sama sehingga tetap konsisten satu sama lain.
    """
    return int(raw_id) & 0xFFFF


def class_name(det) -> str:
    """Kelas tampilan: fine_class (soldier/civilian/uncertain), cadangan coarse_class."""
    fine = str(getattr(det, 'fine_class', '') or '')
    return fine if fine else str(getattr(det, 'coarse_class', '') or 'unknown')


def confidence(det, source: str = 'fine') -> float:
    """
    Confidence objek.

    'fine'   = Detection.fine_score: skor voting kelas yang ditampilkan (default).
    'coarse' = Detection.coarse_score: skor detektor person; 0 untuk kotak yang hanya
               diprediksi tracker tanpa deteksi yang cocok di frame itu.
    """
    v = float(det.fine_score if source == 'fine' else det.coarse_score)
    return v if math.isfinite(v) else math.nan
