"""
Proyeksi titik optical frame ke piksel memakai model kamera dari CameraInfo.

Dipakai oleh frustum_generation dan frustum_point_selection. Tanpa rclpy.

Konvensi sama dengan OpenCV dan image_geometry ROS:
    x = X / Z, y = Y / Z                       koordinat ternormalisasi (Z > 0)
    (x_d, y_d) = distorsi(x, y; D)              sesuai CameraInfo.distortion_model
    u = fx * x_d + s * y_d + cx                 s = K[0,1] (skew, biasanya 0)
    v = fy * y_d + cy
Gambar terektifikasi (image_rect): u, v dihitung dari P tanpa distorsi.

Model distorsi yang didukung (urutan koefisien D sama dengan CameraInfo):
    plumb_bob            : k1, k2, p1, p2, k3
    rational_polynomial  : k1, k2, p1, p2, k3, k4, k5, k6
    equidistant (fisheye): k1, k2, k3, k4
D kosong atau semuanya nol berarti tanpa distorsi, apa pun nama modelnya.
"""
import numpy as np

from ..data_types import CameraModel

# Jumlah koefisien D yang dipakai tiap model.
_N_COEFFS = {'plumb_bob': 5, 'rational_polynomial': 8, 'equidistant': 4}
SUPPORTED_MODELS = tuple(_N_COEFFS)

# Batas pencarian jari-jari ternormalisasi untuk max_monotonic_radius
# (r = 20 setara sudut ~87 derajat dari sumbu optik).
_R_CAP = 20.0
_R_SAMPLES = 4000


def has_distortion(camera: CameraModel) -> bool:
    """Periksa apakah CameraModel.D berisi koefisien tidak nol."""
    d = np.asarray(camera.D, dtype=np.float64).ravel()
    return bool(d.size) and bool(np.any(d != 0.0))


def _coefficients(camera: CameraModel) -> np.ndarray:
    """
    Susun koefisien distorsi ke array 8 elemen.

    plumb_bob / rational_polynomial -> [k1, k2, p1, p2, k3, k4, k5, k6]
    equidistant                     -> [k1, k2, k3, k4, 0, 0, 0, 0]
    """
    model = camera.distortion_model
    if model not in _N_COEFFS:
        raise ValueError(f"distortion_model '{model}' tidak didukung "
                         f"(didukung: {', '.join(SUPPORTED_MODELS)})")
    d = np.asarray(camera.D, dtype=np.float64).ravel()
    n = _N_COEFFS[model]
    if d.size > n and np.any(d[n:] != 0.0):
        raise ValueError(f"D berisi {d.size} koefisien; '{model}' hanya memakai {n}, "
                         f'sisanya tidak nol: {d[n:]}')
    out = np.zeros(8, dtype=np.float64)
    out[:min(d.size, n)] = d[:n]
    return out


def _radial_scale(r2: np.ndarray, d: np.ndarray, model: str) -> np.ndarray:
    """Faktor skala radial: r_d = r * skala(r^2)."""
    if model == 'equidistant':
        r = np.sqrt(r2)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + d[0] * t2 + d[1] * t2 ** 2 + d[2] * t2 ** 3
                           + d[3] * t2 ** 4)
        safe_r = np.maximum(r, 1e-12)
        return np.where(r > 1e-12, theta_d / safe_r, 1.0)
    num = 1.0 + d[0] * r2 + d[1] * r2 ** 2 + d[4] * r2 ** 3
    den = 1.0 + d[5] * r2 + d[6] * r2 ** 2 + d[7] * r2 ** 3
    return num / den


def distort_normalized(x: np.ndarray, y: np.ndarray, camera: CameraModel):
    """
    Terapkan distorsi lensa pada koordinat ternormalisasi.

    Input : x, y (K,) float64 = X/Z, Y/Z.
    Output: (x_d, y_d) (K,) float64. Tanpa distorsi -> input dikembalikan apa adanya.
    """
    if not has_distortion(camera):
        return x, y
    d = _coefficients(camera)
    model = camera.distortion_model
    r2 = x * x + y * y
    s = _radial_scale(r2, d, model)
    xd = x * s
    yd = y * s
    if model != 'equidistant':
        p1, p2 = d[2], d[3]
        xd = xd + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = yd + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return xd, yd


def max_monotonic_radius(camera: CameraModel) -> float:
    """
    Jari-jari ternormalisasi terbesar tempat distorsi radial masih monoton naik.

    Polinomial distorsi hanya valid di dalam FOV yang dikalibrasi. Di luar itu
    kurvanya dapat berbalik (fold-back), sehingga titik jauh di luar FOV bisa
    terproyeksi ke dalam gambar. Titik dengan sqrt(x^2 + y^2) >= nilai ini harus
    dibuang sebelum proyeksi.

    Output: float. np.inf bila tanpa distorsi (proyeksi pinhole selalu monoton).
    """
    if not has_distortion(camera):
        return float('inf')
    d = _coefficients(camera)
    r = np.linspace(0.0, _R_CAP, _R_SAMPLES)
    with np.errstate(divide='ignore', invalid='ignore'):
        rd = r * _radial_scale(r * r, d, camera.distortion_model)
        bad = ~np.isfinite(rd[1:]) | (np.diff(rd) <= 0.0)
    first_bad = np.flatnonzero(bad)
    return float(r[first_bad[0]]) if first_bad.size else _R_CAP


def project_points(points_optical: np.ndarray, camera: CameraModel,
                   rectified: bool):
    """
    Proyeksikan titik optical frame ke piksel.

    Input
        points_optical : (K,3) float, m, optical frame; Z harus > 0 (disaring pemanggil).
        camera         : CameraModel.
        rectified      : True = gambar deteksi sudah terektifikasi (pakai P, tanpa D);
                         False = gambar mentah (pakai K dan D).

    Output
        (u, v) : dua array (K,) float64, piksel.
    """
    p = np.asarray(points_optical, dtype=np.float64).reshape(-1, 3)
    if rectified:
        P = np.asarray(camera.P, dtype=np.float64)
        if P[0, 0] <= 0.0 or P[1, 1] <= 0.0:
            raise ValueError('image_rectified=true tetapi CameraInfo P kosong')
        uvw = p @ P[:, :3].T + P[:, 3]
        return uvw[:, 0] / uvw[:, 2], uvw[:, 1] / uvw[:, 2]
    x = p[:, 0] / p[:, 2]
    y = p[:, 1] / p[:, 2]
    xd, yd = distort_normalized(x, y, camera)
    K = np.asarray(camera.K, dtype=np.float64)
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return u, v
