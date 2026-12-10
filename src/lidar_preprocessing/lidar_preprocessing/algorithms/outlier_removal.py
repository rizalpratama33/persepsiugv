"""
Tahap 3 (opsional): Radius Outlier Removal (ROR).

Sebuah titik dipertahankan bila dalam bola berjari-jari radius_m di sekitarnya terdapat
paling sedikit min_neighbors titik LAIN (titik itu sendiri tidak dihitung; batas bola
inklusif, jarak <= radius_m). Jarak Euclidean 3D; rotasi frame tidak berpengaruh.

Pencarian tetangga memakai scipy.spatial.cKDTree: query_ball_point(return_length=True)
menghitung titik itu sendiri, sehingga syaratnya count >= min_neighbors + 1.

Keterbatasan: kerapatan titik LiDAR turun dengan jarak (jarak antar-ring ~ r * resolusi
vertikal). Objek jauh yang hanya terkena sedikit titik dapat ikut terbuang; karena itu
tahap ini opsional dan radius perlu disesuaikan dengan resolusi sensor.
"""
from typing import Any, Dict

import numpy as np
from scipy.spatial import cKDTree

OUTLIER_DEFAULTS: Dict[str, Any] = {
    'enabled': False,
    'radius_m': 0.5,
    'min_neighbors': 3,
}


def validate_outlier(cfg: Dict[str, Any]) -> None:
    """Periksa konsistensi blok outlier (ValueError bila tidak konsisten)."""
    if cfg['radius_m'] <= 0.0:
        raise ValueError(f'outlier.radius_m harus > 0, didapat {cfg["radius_m"]}')
    if cfg['min_neighbors'] < 0:
        raise ValueError(f'outlier.min_neighbors harus >= 0, didapat {cfg["min_neighbors"]}')


def radius_outlier_mask(xyz: np.ndarray, radius: float, min_neighbors: int) -> np.ndarray:
    """
    Mask titik yang DIPERTAHANKAN oleh ROR.

    Input  : xyz (K,3) berhingga, radius (m), min_neighbors (tanpa menghitung diri).
    Output : (K,) bool.
    """
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0 or min_neighbors <= 0:
        return np.ones(pts.shape[0], dtype=bool)
    tree = cKDTree(pts)
    counts = tree.query_ball_point(pts, r=float(radius), return_length=True, workers=-1)
    return np.asarray(counts) >= int(min_neighbors) + 1
