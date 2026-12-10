"""
BASELINE occupancy grid lokal 2D dari satu scan LiDAR non-ground. Tanpa rclpy.

Belum ada paket mapping di workspace; ini sumber peta sementara untuk GCS agar bisa
diganti oleh modul mapping yang sebenarnya (cukup terbitkan nav_msgs/OccupancyGrid di
perception.map_topic). BUKAN SLAM dan TIDAK mengakumulasi: setiap scan = peta baru.

Grid persegi berpusat di base_link (UGV di tengah), frame base_link, orientasi
identitas. data[row*n + col]: col sepanjang +X (depan), row sepanjang +Y (kiri).
Nilai: 100 terisi, 0 bebas, -1 tidak diketahui.

1. Titik non-ground (sudah tanpa tanah, dari lidar_preprocessing) di base_link, disaring
   tinggi [min_z_m, max_z_m] dan jarak horizontal dari sensor [min_range_m, max_range_m].
2. Sel TERISI bila memuat >= min_points_per_cell titik.
3. Ruang BEBAS (free_space): per sektor azimut (angle_resolution_deg, dari posisi
   sensor), jarak titik terdekat r_min; sel dengan jarak < r_min - resolusi/2 dianggap
   bebas. Sektor tanpa pantulan TIDAK dianggap bebas (tanah sudah dibuang, sehingga
   "tidak ada pantulan" tidak membuktikan ruang kosong) -> tetap tidak diketahui.
Keterbatasan: objek di bawah min_z / di luar jangkauan / terhalang tidak terlihat;
kualitas bergantung pada ground segmentation dan ekstrinsik LiDAR (masih placeholder).
"""
from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

OCCUPIED = 100
FREE = 0
UNKNOWN = -1


@dataclass
class GridParams:
    resolution_m: float = 0.2
    size_m: float = 40.0
    min_z_m: float = -10.0
    max_z_m: float = 10.0
    min_range_m: float = 0.5
    max_range_m: float = 0.0          # 0 = sampai tepi grid
    min_points_per_cell: int = 2
    angle_resolution_deg: float = 0.5
    free_space: bool = True

    def validate(self):
        if self.resolution_m <= 0 or self.size_m <= 0:
            raise ValueError('resolution_m dan size_m harus > 0')
        n = int(round(self.size_m / self.resolution_m))
        if not 2 <= n <= 4096:
            raise ValueError(f'size_m/resolution_m = {n} sel per sisi, harus 2..4096')
        if self.angle_resolution_deg <= 0 or self.min_points_per_cell < 1:
            raise ValueError('angle_resolution_deg > 0 dan min_points_per_cell >= 1')


def geometry(p: GridParams) -> Tuple[int, float]:
    """(n sel per sisi, origin xy) untuk grid persegi berpusat di (0, 0)."""
    n = int(round(p.size_m / p.resolution_m))
    return n, -n * p.resolution_m / 2.0


def build_grid(xyz: np.ndarray, sensor_xy, p: GridParams) -> np.ndarray:
    """Titik xyz (N, 3) di base_link -> int8 (n, n) [row = y, col = x]."""
    n, o = geometry(p)
    res = p.resolution_m
    grid = np.full((n, n), UNKNOWN, dtype=np.int8)
    pts = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts[(pts[:, 2] >= p.min_z_m) & (pts[:, 2] <= p.max_z_m)]
    sx, sy = float(sensor_xy[0]), float(sensor_xy[1])
    dx, dy = pts[:, 0] - sx, pts[:, 1] - sy
    r = np.hypot(dx, dy)
    keep = r >= p.min_range_m
    if p.max_range_m > 0:
        keep &= r <= p.max_range_m
    pts, dx, dy, r = pts[keep], dx[keep], dy[keep], r[keep]

    if p.free_space and len(r):
        nb = max(1, int(round(360.0 / p.angle_resolution_deg)))
        b = (np.floor((np.arctan2(dy, dx) + math.pi) / (2 * math.pi) * nb).astype(np.int64)
             % nb)
        rmin = np.full(nb, np.inf)
        np.minimum.at(rmin, b, r)
        c = o + (np.arange(n) + 0.5) * res
        cx, cy = np.meshgrid(c, c)            # cx[row, col] = x(col), cy[row, col] = y(row)
        cdx, cdy = cx - sx, cy - sy
        cr = np.hypot(cdx, cdy)
        cb = (np.floor((np.arctan2(cdy, cdx) + math.pi) / (2 * math.pi) * nb)
              .astype(np.int64) % nb)
        limit = rmin[cb]
        free = np.isfinite(limit) & (cr < limit - 0.5 * res) & (cr >= p.min_range_m)
        grid[free] = FREE

    ix = np.floor((pts[:, 0] - o) / res).astype(np.int64)
    iy = np.floor((pts[:, 1] - o) / res).astype(np.int64)
    inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    counts = np.bincount(iy[inside] * n + ix[inside], minlength=n * n).reshape(n, n)
    grid[counts >= p.min_points_per_cell] = OCCUPIED
    return grid
