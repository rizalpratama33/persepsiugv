"""
Occupancy grid -> gambar tampilan. Tanpa Qt (numpy murni, bisa diuji).

Tampilan peta: +X (depan UGV) ke ATAS layar, +Y (kiri UGV) ke KIRI layar, UGV di (0, 0).
Grid protokol: data[row*width + col], col sepanjang +X, row sepanjang +Y (nav_msgs).
Gambar tampilan = grid.T dibalik di kedua sumbu:
  baris tampilan  r = W-1-col  (atas = x terbesar)
  kolom tampilan  c = H-1-row  (kiri = y terbesar)
"""
from dataclasses import dataclass

import numpy as np

COLOR_UNKNOWN = (150, 156, 160)
COLOR_FREE = (236, 240, 236)
COLOR_OCCUPIED = (24, 30, 34)


@dataclass
class MapImage:
    rgb: np.ndarray          # (width, height, 3) uint8, sudah berorientasi tampilan
    resolution: float
    width: int               # sel sepanjang +X
    height: int              # sel sepanjang +Y
    origin_x: float
    origin_y: float
    stamp_ns: int
    occupied_cells: int
    free_cells: int
    unknown_cells: int

    @property
    def x_max(self) -> float:
        return self.origin_x + self.width * self.resolution

    @property
    def y_max(self) -> float:
        return self.origin_y + self.height * self.resolution


def to_display(grid: np.ndarray) -> np.ndarray:
    """Ubah grid (height, width) [row=y, col=x] -> (width, height) berorientasi tampilan."""
    return np.ascontiguousarray(grid.T[::-1, ::-1])


def colorize(disp: np.ndarray) -> np.ndarray:
    v = disp.astype(np.int16)
    rgb = np.empty(v.shape + (3,), dtype=np.uint8)
    free = np.array(COLOR_FREE, dtype=np.float32)
    occ = np.array(COLOR_OCCUPIED, dtype=np.float32)
    t = np.clip(v, 0, 100).astype(np.float32)[..., None] / 100.0
    rgb[:] = (free * (1.0 - t) + occ * t).astype(np.uint8)
    rgb[v < 0] = COLOR_UNKNOWN
    rgb[v > 100] = COLOR_UNKNOWN
    return rgb


def render(map_msg) -> MapImage:
    """Ubah protocol.MapMsg (data sudah didekompresi) -> MapImage."""
    grid = np.frombuffer(map_msg.data, dtype=np.int8).reshape(map_msg.height, map_msg.width)
    rgb = colorize(to_display(grid))
    return MapImage(rgb, map_msg.resolution, map_msg.width, map_msg.height, map_msg.origin_x,
                    map_msg.origin_y, map_msg.stamp_ns, int((grid >= 50).sum()),
                    int((grid == 0).sum()), int((grid < 0).sum()))
