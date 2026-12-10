"""
Coordinate transformation: perpindahan titik antar-frame.

Matriks transformasi homogen (4,4) disediakan node dari lookup TF2:
    T_optical_from_lidar : dicari di stamp point cloud.
    T_base_from_optical  : dicari di stamp deteksi.
Konvensi: p_target = T_target_from_source @ [p_source, 1]
        = R @ p_source + t, dengan R = T[:3, :3] dan t = T[:3, 3].
"""
import numpy as np


def _check_transform(name: str, T: np.ndarray) -> np.ndarray:
    """Pastikan T berupa matriks homogen (4,4) berhingga; kembalikan sebagai float64."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f'{name} harus (4,4), didapat {T.shape}')
    if not np.all(np.isfinite(T)):
        raise ValueError(f'{name} berisi NaN/inf')
    if not np.allclose(T[3], (0.0, 0.0, 0.0, 1.0)):
        raise ValueError(f'{name} baris terakhir bukan [0, 0, 0, 1]: {T[3]}')
    return T


def lidar_to_camera_optical(points_lidar: np.ndarray,
                            T_optical_from_lidar: np.ndarray) -> np.ndarray:
    """
    Pindahkan point cloud dari LiDAR frame ke camera optical frame.

    Input
        points_lidar         : (N,3) float32, m, LiDAR frame. N boleh 0. Urutan sama
                               dengan PointCloud2, tanpa penyaringan (boleh berisi NaN).
        T_optical_from_lidar : (4,4) float64, transformasi homogen LiDAR -> optical,
                               hasil lookup TF2 di stamp point cloud.

    Output
        points_optical       : (N,3) float32, m, optical frame (Z depan, X kanan,
                               Y bawah). Urutan baris SAMA dengan input, sehingga
                               indeks tetap berlaku. Baris NaN tetap NaN.

    Metode: p_optical = R @ p_lidar + t untuk semua titik sekaligus
    (P_optical = P_lidar @ R^T + t). Dihitung dalam float64 lalu disimpan float32.
    """
    T = _check_transform('T_optical_from_lidar', T_optical_from_lidar)
    pts = np.asarray(points_lidar, dtype=np.float64).reshape(-1, 3)
    out = pts @ T[:3, :3].T + T[:3, 3]
    return np.ascontiguousarray(out, dtype=np.float32)


def camera_optical_to_base(point_optical: np.ndarray,
                           T_base_from_optical: np.ndarray) -> np.ndarray:
    """
    Pindahkan titik representatif objek dari optical frame ke base_link.

    Input
        point_optical       : (3,) float64, m, titik representatif objek di optical frame.
        T_base_from_optical : (4,4) float64, transformasi homogen optical -> base_link,
                              hasil lookup TF2 di stamp deteksi.

    Output
        position_base       : (3,) float64, m, base_link (X depan, Y kiri, Z atas).

    Metode: p_base = R @ p_optical + t.
    """
    T = _check_transform('T_base_from_optical', T_base_from_optical)
    p = np.asarray(point_optical, dtype=np.float64).reshape(3)
    return T[:3, :3] @ p + T[:3, 3]
