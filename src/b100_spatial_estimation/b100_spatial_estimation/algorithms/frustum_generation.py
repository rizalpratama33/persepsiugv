"""
Frustum generation: bounding box 2D -> frustum 3D.

Frustum objek adalah himpunan titik optical frame (X, Y, Z) yang:
    1. berada di antara bidang dekat dan jauh: z_min <= Z <= z_max, dan
    2. terproyeksi (model kamera K + D) ke dalam area pencarian piksel
       [u_min, u_max] x [v_min, v_max].
Area pencarian = bbox deteksi yang diperkecil (bbox_shrink_*) lalu dipotong ke
batas gambar. Pengecilan membuang tepi bbox yang biasanya berisi latar belakang
atau tanah, bukan objek.

Karena gambar deteksi (image_raw -> image_proc) tidak direktifikasi, tepi bbox
di ruang 3D sedikit melengkung akibat distorsi lensa. Frustum karena itu
disimpan dalam bentuk piksel dan diuji lewat proyeksi (frustum_point_selection),
bukan sebagai empat bidang datar, sehingga distorsi ikut diperhitungkan.
"""
from dataclasses import dataclass
import math
from typing import Any, Dict

from .camera_projection import max_monotonic_radius
from .parameters import read_params
from ..data_types import CameraModel, DetectionInput, Frustum

DEFAULTS = {
    'bbox_shrink_x': 0.10,     # fraksi lebar bbox yang dibuang di kiri DAN kanan
    'bbox_shrink_y': 0.05,     # fraksi tinggi bbox yang dibuang di atas DAN bawah
    'min_depth_m': 0.5,        # bidang dekat (Z optical), m
    'max_depth_m': 80.0,       # bidang jauh (Z optical), m
    'image_rectified': False,  # True bila bbox berasal dari gambar terektifikasi
}


@dataclass
class FrustumGeometry:
    """Isi Frustum.geometry yang dibaca frustum_point_selection."""

    u_min: float              # area pencarian, piksel (resolusi CameraInfo)
    v_min: float
    u_max: float
    v_max: float
    z_min: float              # m, bidang dekat (Z optical frame)
    z_max: float              # m, bidang jauh
    rectified: bool           # True: proyeksi dengan P; False: K + D
    max_norm_radius: float    # batas sqrt((X/Z)^2 + (Y/Z)^2) agar distorsi valid;
    #                           inf bila tanpa distorsi / gambar terektifikasi


def generate_frustum(detection: DetectionInput, camera: CameraModel,
                     params: Dict[str, Any]) -> Frustum:
    """
    Bentuk frustum 3D dari bounding box 2D sebagai area pencarian titik LiDAR.

    Input
        detection : DetectionInput; bbox dalam piksel pada gambar beresolusi
                    camera.width x camera.height (sudah divalidasi node).
        camera    : CameraModel (K, D, P, distortion_model, ukuran gambar).
        params    : dict dari parameter YAML 'frustum.*' (lihat DEFAULTS).

    Output
        Frustum di optical frame kamera: detection_id = detection.detection_id,
        frame_id = camera.frame_id, bbox = detection.bbox, geometry = FrustumGeometry.

    Langkah
        1. w = u_max - u_min, h = v_max - v_min.
        2. Perkecil: u_min += sx*w, u_max -= sx*w, v_min += sy*h, v_max -= sy*h.
        3. Potong ke batas gambar [0, width] x [0, height].
        4. Bidang dekat/jauh dari min_depth_m / max_depth_m.
        5. Hitung batas jari-jari ternormalisasi tempat distorsi masih monoton.

    Error (-> PROCESSING_FAILED): bbox tidak berhingga atau berukuran nol, bbox
    hilang setelah dipotong, atau parameter tidak valid.
    """
    cfg = read_params('frustum', params, DEFAULTS)
    sx, sy = cfg['bbox_shrink_x'], cfg['bbox_shrink_y']
    z_min, z_max = cfg['min_depth_m'], cfg['max_depth_m']
    if not (0.0 <= sx < 0.5 and 0.0 <= sy < 0.5):
        raise ValueError(f'bbox_shrink_x/y harus di [0, 0.5), didapat {sx}, {sy}')
    if not (0.0 < z_min < z_max):
        raise ValueError(f'harus 0 < min_depth_m < max_depth_m, didapat {z_min}, {z_max}')

    b = detection.bbox
    if not all(math.isfinite(v) for v in (b.u_min, b.v_min, b.u_max, b.v_max)):
        raise ValueError(f'bbox tidak berhingga: {b}')
    w, h = b.u_max - b.u_min, b.v_max - b.v_min
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f'bbox berukuran nol/negatif: {b}')

    u_min = max(b.u_min + sx * w, 0.0)
    u_max = min(b.u_max - sx * w, float(camera.width))
    v_min = max(b.v_min + sy * h, 0.0)
    v_max = min(b.v_max - sy * h, float(camera.height))
    if u_max <= u_min or v_max <= v_min:
        raise ValueError(f'bbox di luar gambar {camera.width}x{camera.height}: {b}')

    rectified = cfg['image_rectified']
    geometry = FrustumGeometry(
        u_min=u_min, v_min=v_min, u_max=u_max, v_max=v_max,
        z_min=z_min, z_max=z_max, rectified=rectified,
        max_norm_radius=float('inf') if rectified else max_monotonic_radius(camera))
    return Frustum(detection_id=detection.detection_id, frame_id=camera.frame_id,
                   bbox=detection.bbox, geometry=geometry)
