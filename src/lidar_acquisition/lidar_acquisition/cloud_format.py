"""
Format point cloud kanonik XYZI dan konversi dari PointCloud2 driver vendor.

Format kanonik (keluaran lidar_acquisition)
    field  x, y, z, intensity : FLOAT32, count 1, offset 0 / 4 / 8 / 12
    point_step 16 byte, row_step = 16 * width, is_bigendian = urutan byte mesin.
    x, y, z dalam meter di frame sensor (header.frame_id).
    intensity = field intensitas driver (nama dapat diatur) * intensity_scale.

Urutan dan jumlah titik SAMA dengan pesan driver, termasuk titik NaN/Inf, sehingga
cloud terorganisasi (height > 1) tetap terorganisasi. Tidak ada penyaringan di sini;
penyaringan (NaN/Inf, jarak, self-filter) dilakukan paket lidar_preprocessing.

Driver vendor memakai tipe field berbeda (mis. intensity uint8/uint16/float32, ring,
timestamp float64), sehingga pembacaan memakai array terstruktur lalu setiap field
di-cast ke float32; read_points_numpy tidak dipakai karena hanya berlaku untuk cloud
yang semua field-nya bertipe sama.
"""
import array
import sys
from typing import List

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

XYZI_NAMES = ('x', 'y', 'z', 'intensity')
XYZI_POINT_STEP = 16


def xyzi_fields() -> List[PointField]:
    """Daftar PointField format kanonik x, y, z, intensity (FLOAT32)."""
    return [PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(XYZI_NAMES)]


def check_layout(msg: PointCloud2) -> None:
    """
    Periksa konsistensi ukuran buffer PointCloud2.

    Raise ValueError bila row_step / panjang data tidak cocok dengan width, height,
    dan point_step (padding di akhir baris tidak didukung).
    """
    n = int(msg.width) * int(msg.height)
    if n == 0:
        return
    if msg.point_step <= 0:
        raise ValueError(f'point_step tidak valid: {msg.point_step}')
    if msg.row_step != msg.width * msg.point_step:
        raise ValueError(f'row_step {msg.row_step} != width {msg.width} * point_step '
                         f'{msg.point_step} (padding antar-baris tidak didukung)')
    if len(msg.data) != msg.row_step * msg.height:
        raise ValueError(f'panjang data {len(msg.data)} byte != row_step {msg.row_step} * '
                         f'height {msg.height}')


def pointcloud2_to_xyzi(msg: PointCloud2, intensity_field: str = 'intensity',
                        intensity_scale: float = 1.0) -> np.ndarray:
    """
    Ambil x, y, z, dan intensitas dari PointCloud2 dengan layout apa pun.

    Input
        msg             : PointCloud2 dari driver (field boleh bertipe campuran).
        intensity_field : nama field intensitas di pesan (mis. 'intensity',
                          'reflectivity'); harus ada.
        intensity_scale : faktor pengali intensitas (mis. 1/255 agar 0..1).

    Output
        (N,4) float32 [x, y, z, intensity], N = width * height, urutan sama dengan
        pesan (cloud terorganisasi diratakan baris demi baris). NaN/Inf tidak dibuang.

    Raise ValueError bila field wajib tidak ada, field berisi count > 1, tipe field
    tidak dikenal, atau ukuran buffer tidak konsisten.
    """
    names = [f.name for f in msg.fields]
    required = ['x', 'y', 'z', intensity_field]
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f'PointCloud2 tidak punya field {missing} (field tersedia: {names})')
    for f in msg.fields:
        if f.name in required and f.count != 1:
            raise ValueError(f'field {f.name} ber-count {f.count}; hanya count 1 didukung')
    check_layout(msg)

    n = int(msg.width) * int(msg.height)
    out = np.empty((n, 4), dtype=np.float32)
    if n == 0:
        return out
    try:
        points = point_cloud2.read_points(msg, field_names=required, skip_nans=False)
    except KeyError as err:
        raise ValueError(f'tipe PointField tidak dikenal: {err}') from err
    for i, name in enumerate(required):
        out[:, i] = points[name]
    if intensity_scale != 1.0:
        out[:, 3] *= np.float32(intensity_scale)
    return out


def xyzi_to_pointcloud2(points: np.ndarray, header: Header, height: int = 1,
                        width: int = -1) -> PointCloud2:
    """
    (N,4) float32 [x, y, z, intensity] -> PointCloud2 format kanonik.

    height/width menentukan organisasi cloud (height * width harus = N); width < 0
    berarti cloud tak terorganisasi (height 1, width N). is_dense = True hanya bila
    semua nilai berhingga.
    """
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 4)
    n = pts.shape[0]
    if width < 0:
        height, width = 1, n
    if int(height) * int(width) != n:
        raise ValueError(f'height {height} * width {width} != jumlah titik {n}')
    msg = PointCloud2(
        header=header, height=int(height), width=int(width), fields=xyzi_fields(),
        is_bigendian=sys.byteorder != 'little', point_step=XYZI_POINT_STEP,
        row_step=XYZI_POINT_STEP * int(width), is_dense=bool(np.isfinite(pts).all()))
    buf = array.array('B')
    buf.frombytes(pts.tobytes())
    # Diisi lewat properti (bukan konstruktor): jalur cepat array.array('B').
    msg.data = buf
    return msg
