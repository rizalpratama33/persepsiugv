"""
Konversi data ROS <-> numpy untuk lidar_preprocessing.

Hanya konversi format; tidak ada penyaringan. Fungsi PointCloud2 sengaja sama dengan
lidar_acquisition/cloud_format.py (disalin, bukan diimpor) agar paket ini dapat
dipasang dan diuji tanpa lidar_acquisition, mis. langsung dari rosbag driver.
"""
import array
import math
import sys
from typing import List

from geometry_msgs.msg import TransformStamped
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

XYZI_NAMES = ('x', 'y', 'z', 'intensity')
XYZI_POINT_STEP = 16


def stamp_to_ns(stamp) -> int:
    """builtin_interfaces/Time -> nanodetik (int)."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def xyzi_fields() -> List[PointField]:
    """Daftar PointField format x, y, z, intensity (FLOAT32)."""
    return [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(XYZI_NAMES)]


def pointcloud2_to_xyzi(msg: PointCloud2, intensity_field: str = 'intensity') -> np.ndarray:
    """
    Ambil x, y, z, intensitas dari PointCloud2 dengan layout apa pun.

    Output: (N,4) float32, N = width * height, urutan pesan, NaN/Inf tidak dibuang.
    Raise ValueError bila field wajib tidak ada atau ukuran buffer tidak konsisten.
    """
    names = [f.name for f in msg.fields]
    required = ['x', 'y', 'z', intensity_field]
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f'PointCloud2 tidak punya field {missing} (field tersedia: {names})')
    for f in msg.fields:
        if f.name in required and f.count != 1:
            raise ValueError(f'field {f.name} ber-count {f.count}; hanya count 1 didukung')
    n = int(msg.width) * int(msg.height)
    out = np.empty((n, 4), dtype=np.float32)
    if n == 0:
        return out
    if msg.row_step != msg.width * msg.point_step:
        raise ValueError(f'row_step {msg.row_step} != width {msg.width} * point_step '
                         f'{msg.point_step} (padding antar-baris tidak didukung)')
    if len(msg.data) != msg.row_step * msg.height:
        raise ValueError(f'panjang data {len(msg.data)} byte != row_step * height')
    try:
        points = point_cloud2.read_points(msg, field_names=required, skip_nans=False)
    except KeyError as err:
        raise ValueError(f'tipe PointField tidak dikenal: {err}') from err
    for i, name in enumerate(required):
        out[:, i] = points[name]
    return out


def xyzi_to_pointcloud2(points: np.ndarray, header: Header) -> PointCloud2:
    """(K,4) float32 -> PointCloud2 tak terorganisasi (height 1) x, y, z, intensity."""
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 4)
    n = pts.shape[0]
    msg = PointCloud2(
        header=header, height=1, width=n, fields=xyzi_fields(),
        is_bigendian=sys.byteorder != 'little', point_step=XYZI_POINT_STEP,
        row_step=XYZI_POINT_STEP * n, is_dense=bool(np.isfinite(pts).all()))
    buf = array.array('B')
    buf.frombytes(pts.tobytes())
    msg.data = buf
    return msg


def transform_to_matrix(tf: TransformStamped) -> np.ndarray:
    """
    geometry_msgs/TransformStamped -> matriks homogen (4,4) float64.

    Memetakan titik dari tf.child_frame_id ke tf.header.frame_id
    (lookup_transform(target, source) -> T_target_from_source).
    """
    q = tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError('kuaternion TF bernorma nol')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    t = tf.transform.translation
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), t.x],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), t.y],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), t.z],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
