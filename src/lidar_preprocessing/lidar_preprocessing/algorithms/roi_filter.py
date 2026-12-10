"""
Tahap 1: Spatial ROI Filtering.

Frame yang dipakai
    LiDAR frame : frame_id point cloud (mis. lidar_link); titik masukan.
    Frame level : sumbu base_link, origin di pusat LiDAR:
                      p_level = R_base_from_lidar @ p_lidar
                  Bila base_link sejajar tanah datar (X depan, Y kiri, Z atas), Z frame
                  ini tegak lurus tanah sehingga tanah berada di z_level ~ -sensor_height.
                  Frame inilah yang diberikan ke Patchwork++ (tahap 2).
    base frame  : p_base = p_level + t_base_from_lidar; dipakai self-filter.

Urutan (setiap langkah hanya memproses titik yang lolos langkah sebelumnya)
    1. finite      : buang titik dengan x, y, z, atau intensity NaN/Inf.
    2. jarak       : jarak horizontal r = sqrt(x_level^2 + y_level^2) dari LiDAR;
                     simpan min_range_m < r <= max_range_m. Batas ini juga dipakai
                     sebagai min_range / max_range Patchwork++ (lihat
                     ground_segmentation.py), sehingga tidak ada titik yang otomatis
                     dilabeli non-ground hanya karena berada di luar zona CZM.
    3. tinggi      : (opsional, use_height_limits) h = z_level + sensor_height, yaitu
                     tinggi terhadap bidang tanah datar di bawah LiDAR;
                     simpan min_height_m <= h <= max_height_m.
    4. self-filter : buang titik di dalam kotak UGV di base frame (batas x/y/z
                     diperlebar margin_m di setiap sisi), yaitu pantulan dari bodi UGV.

Tidak ada ketergantungan ROS; hanya numpy.
"""
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

ROI_DEFAULTS: Dict[str, Any] = {
    'min_range_m': 0.3,
    'max_range_m': 80.0,
    'use_height_limits': False,
    'min_height_m': -1.0,
    'max_height_m': 4.0,
}

SELF_FILTER_DEFAULTS: Dict[str, Any] = {
    'enabled': True,
    'placeholder': True,
    'x_min_m': -0.6,
    'x_max_m': 0.6,
    'y_min_m': -0.45,
    'y_max_m': 0.45,
    'z_min_m': -0.5,
    'z_max_m': 1.2,
    'margin_m': 0.05,
}


def validate_roi(cfg: Dict[str, Any]) -> None:
    """Periksa konsistensi blok roi (ValueError bila tidak konsisten)."""
    if not (0.0 <= cfg['min_range_m'] < cfg['max_range_m']):
        raise ValueError(f'roi: harus 0 <= min_range_m < max_range_m, didapat '
                         f'{cfg["min_range_m"]} / {cfg["max_range_m"]}')
    if cfg['min_height_m'] >= cfg['max_height_m']:
        raise ValueError(f'roi: harus min_height_m < max_height_m, didapat '
                         f'{cfg["min_height_m"]} / {cfg["max_height_m"]}')


def validate_self_filter(cfg: Dict[str, Any]) -> None:
    """Periksa konsistensi blok self_filter (ValueError bila tidak konsisten)."""
    for axis in ('x', 'y', 'z'):
        lo, hi = cfg[f'{axis}_min_m'], cfg[f'{axis}_max_m']
        if lo >= hi:
            raise ValueError(f'self_filter: harus {axis}_min_m < {axis}_max_m, '
                             f'didapat {lo} / {hi}')
    if cfg['margin_m'] < 0.0:
        raise ValueError(f'self_filter.margin_m harus >= 0, didapat {cfg["margin_m"]}')


def horizontal_range(points_level: np.ndarray) -> np.ndarray:
    """
    Jarak horizontal sqrt(x^2 + y^2) di frame level, float64.

    Dihitung dari nilai float32 yang sama dengan yang diterima Patchwork++, dengan
    rumus yang sama (presisi double), agar batas jarak konsisten dengan zona CZM.
    """
    x = points_level[:, 0].astype(np.float64)
    y = points_level[:, 1].astype(np.float64)
    return np.sqrt(x * x + y * y)


@dataclass
class RoiResult:
    """Hasil tahap 1."""

    indices: np.ndarray        # (M,) int64, indeks titik lolos pada array masukan
    points_level: np.ndarray   # (M,3) float32, titik lolos di frame level
    counts: Dict[str, int] = field(default_factory=dict)  # sisa titik per langkah


def apply_roi(xyzi: np.ndarray, T_base_from_lidar: np.ndarray, sensor_height: float,
              roi: Dict[str, Any], self_filter: Dict[str, Any]) -> RoiResult:
    """
    Jalankan Spatial ROI Filtering.

    Input
        xyzi              : (N,4) float32 [x, y, z, intensity], LiDAR frame.
        T_base_from_lidar : (4,4) matriks homogen base <- LiDAR (identitas bila base
                            frame = LiDAR frame).
        sensor_height     : tinggi pusat LiDAR di atas tanah (m), untuk batas tinggi.
        roi, self_filter  : blok parameter tervalidasi.

    Output
        RoiResult; counts berisi kunci input, finite, range, height, self.
    """
    pts = np.asarray(xyzi, dtype=np.float32).reshape(-1, 4)
    T = np.asarray(T_base_from_lidar, dtype=np.float64)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError('T_base_from_lidar harus matriks (4,4) berhingga')
    R = T[:3, :3].astype(np.float32)
    t = T[:3, 3]

    counts = {'input': int(pts.shape[0])}
    idx = np.flatnonzero(np.isfinite(pts).all(axis=1))
    counts['finite'] = int(idx.size)

    level = pts[idx, :3] @ R.T                      # (M,3) float32
    r = horizontal_range(level)
    keep = (r > roi['min_range_m']) & (r <= roi['max_range_m'])
    idx, level = idx[keep], level[keep]
    counts['range'] = int(idx.size)

    if roi['use_height_limits']:
        h = level[:, 2].astype(np.float64) + float(sensor_height)
        keep = (h >= roi['min_height_m']) & (h <= roi['max_height_m'])
        idx, level = idx[keep], level[keep]
    counts['height'] = int(idx.size)

    if self_filter['enabled']:
        base = level.astype(np.float64) + t
        g = self_filter['margin_m']
        inside = np.ones(idx.size, dtype=bool)
        for axis, name in enumerate(('x', 'y', 'z')):
            inside &= ((base[:, axis] >= self_filter[f'{name}_min_m'] - g)
                       & (base[:, axis] <= self_filter[f'{name}_max_m'] + g))
        idx, level = idx[~inside], level[~inside]
    counts['self'] = int(idx.size)

    return RoiResult(indices=idx, points_level=np.ascontiguousarray(level),
                     counts=counts)
