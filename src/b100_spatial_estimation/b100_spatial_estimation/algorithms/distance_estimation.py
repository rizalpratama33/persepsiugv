"""
Distance estimation: titik representatif objek dan jarak.

Titik di dalam frustum tidak semuanya milik objek: ada latar belakang di
belakangnya (dinding, pohon), kadang tanah, dan derau. Metode baseline:
    1. Hitung jarak tiap titik dari pusat optik: r_i = ||p_i||.
    2. Klasterisasi 1D atas r: urutkan r, lalu pisahkan klaster di setiap celah
       r[k+1] - r[k] > cluster_gap_m (single-linkage satu dimensi).
    3. Buang klaster dengan anggota < min_cluster_points (derau).
    4. Pilih klaster objek: 'nearest' = klaster terdekat (default; objek berada
       DI DEPAN latar belakangnya), atau 'largest' = klaster dengan titik terbanyak.
    5. Titik representatif = median per sumbu (X, Y, Z) titik klaster terpilih.
       Median tahan terhadap pencilan dan menggambarkan permukaan objek yang
       terlihat LiDAR, bukan pusat volumenya.
    6. distance_camera_to_object = ||titik representatif||.
"""
from typing import Any, Dict

import numpy as np

from .parameters import read_params
from ..data_types import (
    CameraModel,
    DistanceEstimate,
    Frustum,
    FrustumSelection,
    STATUS_NO_LIDAR_POINTS,
    STATUS_VALID,
)

# Satu set kunci untuk kedua fungsi: pipeline mengirim dict 'distance' yang sama.
DEFAULTS = {
    'cluster_gap_m': 0.5,          # celah jarak (m) yang memisahkan dua klaster
    'min_cluster_points': 3,       # anggota minimum agar klaster dianggap objek
    'cluster_selection': 'nearest',  # 'nearest' | 'largest'
}
CLUSTER_SELECTIONS = ('nearest', 'largest')


def _read(params: Dict[str, Any]) -> Dict[str, Any]:
    cfg = read_params('distance', params, DEFAULTS)
    if cfg['cluster_gap_m'] <= 0.0:
        raise ValueError(f"cluster_gap_m harus > 0, didapat {cfg['cluster_gap_m']}")
    if cfg['min_cluster_points'] < 1:
        raise ValueError(f"min_cluster_points harus >= 1, didapat {cfg['min_cluster_points']}")
    if cfg['cluster_selection'] not in CLUSTER_SELECTIONS:
        raise ValueError(f'cluster_selection harus salah satu {CLUSTER_SELECTIONS}, '
                         f"didapat '{cfg['cluster_selection']}'")
    return cfg


def _no_points() -> DistanceEstimate:
    return DistanceEstimate(status=STATUS_NO_LIDAR_POINTS,
                            point_optical=np.full(3, np.nan, dtype=np.float64),
                            distance_camera_to_object=float('nan'), num_lidar_points=0)


def estimate_distance(selection: FrustumSelection, frustum: Frustum,
                      camera: CameraModel,
                      params: Dict[str, Any]) -> DistanceEstimate:
    """
    Estimasi titik representatif objek dan jarak kamera ke objek.

    Input
        selection : FrustumSelection (M titik terpilih, M boleh 0).
        frustum   : Frustum objek yang sama (tidak dipakai metode baseline).
        camera    : CameraModel (tidak dipakai metode baseline).
        params    : dict dari parameter YAML 'distance.*' (lihat DEFAULTS).

    Output
        DistanceEstimate:
            status                    : STATUS_VALID, atau STATUS_NO_LIDAR_POINTS bila
                                        tidak ada klaster dengan >= min_cluster_points
                                        titik (termasuk M = 0).
            point_optical             : (3,) float64, m, median titik klaster terpilih
                                        di optical frame.
            distance_camera_to_object : float, m, ||point_optical||.
            num_lidar_points          : int, jumlah titik klaster terpilih (titik yang
                                        dipakai menghitung median); 0 bila
                                        STATUS_NO_LIDAR_POINTS.
        Bila status != STATUS_VALID: point_optical dan distance_camera_to_object = NaN.
        STATUS_NO_LIDAR_POINTS berarti posisi tidak dapat diestimasi, BUKAN objek tidak ada.
    """
    cfg = _read(params)
    pts = np.asarray(selection.points_optical, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < cfg['min_cluster_points']:
        return _no_points()

    # Klasterisasi 1D atas jarak dari pusat optik.
    ranges = np.linalg.norm(pts, axis=1)
    order = np.argsort(ranges, kind='stable')
    breaks = np.flatnonzero(np.diff(ranges[order]) > cfg['cluster_gap_m']) + 1
    clusters = np.split(order, breaks)            # terurut dari terdekat ke terjauh
    clusters = [c for c in clusters if c.size >= cfg['min_cluster_points']]
    if not clusters:
        return _no_points()

    if cfg['cluster_selection'] == 'nearest':
        chosen = clusters[0]
    else:  # 'largest'; bila sama banyak, yang terdekat
        chosen = clusters[int(np.argmax([c.size for c in clusters]))]

    point = np.median(pts[chosen], axis=0)
    return DistanceEstimate(status=STATUS_VALID, point_optical=point,
                            distance_camera_to_object=float(np.linalg.norm(point)),
                            num_lidar_points=int(chosen.size))


def compute_distance_to_ugv(position_base: np.ndarray,
                            params: Dict[str, Any]) -> float:
    """
    Hitung jarak horizontal objek terhadap UGV.

    Input
        position_base : (3,) float64, m, base_link (X depan, Y kiri, Z atas).
        params        : dict dari parameter YAML 'distance.*' (diperiksa, tidak dipakai).

    Output
        distance_to_ugv : float, m = sqrt(x^2 + y^2) dari origin base_link (z diabaikan).

    Hanya dipanggil bila estimate_distance mengembalikan STATUS_VALID.
    """
    _read(params)
    p = np.asarray(position_base, dtype=np.float64).reshape(3)
    return float(np.hypot(p[0], p[1]))
