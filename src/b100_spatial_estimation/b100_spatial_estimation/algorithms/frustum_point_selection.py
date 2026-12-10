"""
Frustum-based point selection: titik LiDAR di dalam frustum.

Uji per titik (semua vektorisasi numpy):
    1. berhingga (bukan NaN/inf),
    2. z_min <= Z <= z_max (di depan kamera, di antara bidang dekat dan jauh),
    3. sqrt((X/Z)^2 + (Y/Z)^2) < max_norm_radius (di dalam daerah valid distorsi),
    4. proyeksi (u, v) berada di dalam area pencarian piksel frustum.
Langkah 1-3 murah dan menyaring sebagian besar cloud sebelum proyeksi.
"""
from typing import Any, Dict

import numpy as np

from .camera_projection import project_points
from .frustum_generation import FrustumGeometry
from .parameters import read_params
from ..data_types import CameraModel, Frustum, FrustumSelection

DEFAULTS: Dict[str, Any] = {}   # tahap ini tidak punya parameter sendiri


def select_points_in_frustum(points_optical: np.ndarray, frustum: Frustum,
                             camera: CameraModel,
                             params: Dict[str, Any]) -> FrustumSelection:
    """
    Pilih titik LiDAR yang berada di dalam frustum.

    Input
        points_optical : (N,3) float32, m, optical frame (keluaran
                         lidar_to_camera_optical; boleh berisi NaN).
        frustum        : Frustum dari generate_frustum (geometry = FrustumGeometry).
        camera         : CameraModel.
        params         : dict dari parameter YAML 'selection.*' (harus kosong).

    Output
        FrustumSelection:
            detection_id   = frustum.detection_id
            indices        : (M,) int64, indeks baris ke points_optical, urutan naik
            points_optical : (M,3) float32, m, optical frame
        M = 0 diperbolehkan (bukan error).
    """
    read_params('selection', params, DEFAULTS)
    g = frustum.geometry
    if not isinstance(g, FrustumGeometry):
        raise TypeError(f'frustum.geometry harus FrustumGeometry, didapat {type(g).__name__}')
    pts = np.asarray(points_optical, dtype=np.float32).reshape(-1, 3)

    z = pts[:, 2]
    with np.errstate(invalid='ignore'):
        candidate = np.all(np.isfinite(pts), axis=1) & (z >= g.z_min) & (z <= g.z_max)
    idx = np.flatnonzero(candidate)

    if idx.size:
        p = pts[idx].astype(np.float64)
        if np.isfinite(g.max_norm_radius):
            r = np.hypot(p[:, 0] / p[:, 2], p[:, 1] / p[:, 2])
            valid = r < g.max_norm_radius
            idx, p = idx[valid], p[valid]
        u, v = project_points(p, camera, g.rectified)
        inside = (u >= g.u_min) & (u <= g.u_max) & (v >= g.v_min) & (v <= g.v_max)
        idx = idx[inside]

    idx = idx.astype(np.int64)
    return FrustumSelection(detection_id=frustum.detection_id, indices=idx,
                            points_optical=np.ascontiguousarray(pts[idx], dtype=np.float32))
