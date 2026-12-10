"""
Deteksi rintangan di koridor depan UGV (BASELINE). Tanpa rclpy.

Masukan: titik non-ground (tanah sudah dibuang oleh lidar_preprocessing) yang sudah
ditransformasikan ke base_link (REP-103: X depan, Y kiri, Z atas), satuan meter.

Koridor = jejak UGV bila berjalan lurus ke depan:

    front_offset_m <= x <= max_distance_m
    |y|            <= ugv_width_m / 2 + lateral_margin_m
    min_z_m <= z   <= max_z_m                       (hanya bila use_height_limits)

Tahapan per scan:
  1. Seleksi koridor  : buang NaN/Inf, simpan titik di dalam kotak koridor.
  2. Clustering 2D    : titik koridor dipetakan ke grid XY bersel cell_size_m; sel terisi
                        yang bersentuhan (8 tetangga) = satu rintangan (scipy.ndimage.label).
                        Celah antar-titik sampai ~1 sel masih tergabung.
  3. Filter ukuran    : rintangan dengan < min_points titik dibuang (derau, titik nyasar).
  4. Jarak            : jarak rintangan = x terkecil titiknya, yaitu jarak longitudinal
                        dari origin base_link searah gerak maju. Rintangan diurutkan dari
                        yang terdekat.

Keterbatasan: satu scan = satu keputusan (tanpa akumulasi / tracking), koridor lurus
(tidak mengikuti belokan), dan "tidak ada titik" tidak membuktikan koridor kosong di zona
buta sensor atau bila ground segmentation salah melabeli rintangan rendah sebagai tanah.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage

from .parameters import read_params

CORRIDOR_DEFAULTS = {
    'ugv_width_m': 2.0,
    'lateral_margin_m': 0.0,
    'front_offset_m': 0.6,
    'max_distance_m': 12.0,
    'use_height_limits': False,
    'min_z_m': -2.0,
    'max_z_m': 1.0,
    'dimensions_placeholder': True,
}
CLUSTER_DEFAULTS = {
    'cell_size_m': 0.2,
    'min_points': 3,
}
BLOCK_DEFAULTS = {'corridor': CORRIDOR_DEFAULTS, 'cluster': CLUSTER_DEFAULTS}
MAX_CELLS_PER_AXIS = 100000


def _validate(cfg: Dict[str, Dict[str, Any]]) -> None:
    c, k = cfg['corridor'], cfg['cluster']
    if c['ugv_width_m'] <= 0.0:
        raise ValueError('corridor.ugv_width_m harus > 0')
    if c['lateral_margin_m'] < 0.0:
        raise ValueError('corridor.lateral_margin_m harus >= 0')
    if c['front_offset_m'] < 0.0:
        raise ValueError('corridor.front_offset_m harus >= 0')
    if c['max_distance_m'] <= c['front_offset_m']:
        raise ValueError('corridor.max_distance_m harus > corridor.front_offset_m')
    if c['use_height_limits'] and c['min_z_m'] >= c['max_z_m']:
        raise ValueError('corridor.min_z_m harus < corridor.max_z_m')
    if k['cell_size_m'] <= 0.0:
        raise ValueError('cluster.cell_size_m harus > 0')
    if k['min_points'] < 1:
        raise ValueError('cluster.min_points harus >= 1')
    nx, ny = grid_shape(cfg)
    if max(nx, ny) > MAX_CELLS_PER_AXIS:
        raise ValueError(f'grid clustering {nx}x{ny} sel terlalu besar; perbesar '
                         f'cluster.cell_size_m')


def read_config(blocks: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Baca dan validasi blok parameter 'corridor' dan 'cluster' (ValueError bila salah)."""
    unknown = set(blocks) - set(BLOCK_DEFAULTS)
    if unknown:
        raise ValueError(f'blok parameter tidak dikenal: {sorted(unknown)}')
    cfg = {name: read_params(name, blocks.get(name, {}), defaults)
           for name, defaults in BLOCK_DEFAULTS.items()}
    _validate(cfg)
    return cfg


def half_width(cfg: Dict[str, Dict[str, Any]]) -> float:
    """Setengah lebar koridor (m): ugv_width_m / 2 + lateral_margin_m."""
    c = cfg['corridor']
    return 0.5 * c['ugv_width_m'] + c['lateral_margin_m']


def grid_shape(cfg: Dict[str, Dict[str, Any]]) -> Tuple[int, int]:
    """(nx, ny) jumlah sel grid clustering sepanjang X dan Y koridor."""
    c, cell = cfg['corridor'], cfg['cluster']['cell_size_m']
    nx = int(math.floor((c['max_distance_m'] - c['front_offset_m']) / cell)) + 1
    ny = int(math.floor(2.0 * half_width(cfg) / cell)) + 1
    return nx, ny


def config_notes(cfg: Dict[str, Dict[str, Any]]) -> List[str]:
    """Peringatan konfigurasi untuk dicatat saat start."""
    c = cfg['corridor']
    notes = []
    if c['dimensions_placeholder']:
        notes.append(f'dimensi UGV BELUM hasil ukur: lebar {c["ugv_width_m"]:g} m (asumsi), '
                     f'front_offset_m {c["front_offset_m"]:g} m (placeholder, base_link -> '
                     f'ujung depan UGV)')
    if not c['use_height_limits']:
        notes.append('filter tinggi mati: benda yang menggantung di atas UGV (dahan, atap) '
                     'ikut dihitung rintangan; isi min_z_m / max_z_m setelah tinggi UGV dan '
                     'posisi base_link diukur')
    return notes


@dataclass
class Obstacle:
    """Satu rintangan (cluster titik) di dalam koridor, koordinat base_link."""

    nearest_point: np.ndarray        # (3,) titik dengan x terkecil
    min_bound: np.ndarray            # (3,) sudut bawah kotak pembatas (AABB)
    max_bound: np.ndarray            # (3,) sudut atas AABB
    num_points: int

    @property
    def distance_m(self) -> float:
        """Jarak longitudinal (x) dari origin base_link ke titik terdekat rintangan."""
        return float(self.nearest_point[0])


@dataclass
class CorridorResult:
    """Hasil satu scan."""

    obstacles: List[Obstacle]        # urut dari yang terdekat
    corridor_points: np.ndarray      # (K,3) semua titik di dalam koridor (debug)
    counts: Dict[str, int] = field(default_factory=dict)

    @property
    def nearest_distance_m(self) -> float:
        """Jarak x rintangan terdekat; +inf bila tidak ada rintangan."""
        return self.obstacles[0].distance_m if self.obstacles else math.inf


def corridor_mask(xyz: np.ndarray, cfg: Dict[str, Dict[str, Any]]) -> np.ndarray:
    """Mask (N,) titik yang berada di dalam koridor (NaN/Inf selalu di luar)."""
    c = cfg['corridor']
    hw = half_width(cfg)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    mask = np.isfinite(xyz).all(axis=1)
    mask &= (x >= c['front_offset_m']) & (x <= c['max_distance_m']) & (np.abs(y) <= hw)
    if c['use_height_limits']:
        mask &= (z >= c['min_z_m']) & (z <= c['max_z_m'])
    return mask


def cluster_labels(points: np.ndarray, cfg: Dict[str, Dict[str, Any]]) -> Tuple[np.ndarray,
                                                                                int]:
    """
    Label cluster per titik koridor.

    Input : points (K,3) di dalam koridor.
    Output: (labels (K,) int, 1..n; n jumlah cluster).
    """
    cell = cfg['cluster']['cell_size_m']
    nx, ny = grid_shape(cfg)
    ix = np.clip(np.floor((points[:, 0] - cfg['corridor']['front_offset_m']) / cell)
                 .astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((points[:, 1] + half_width(cfg)) / cell).astype(np.int64),
                 0, ny - 1)
    occupied = np.zeros((nx, ny), dtype=bool)
    occupied[ix, iy] = True
    grid_labels, n = ndimage.label(occupied, structure=np.ones((3, 3), dtype=bool))
    return grid_labels[ix, iy], int(n)


def detect(xyz_base: np.ndarray, cfg: Dict[str, Dict[str, Any]]) -> CorridorResult:
    """
    Deteksi rintangan di koridor depan untuk satu scan.

    Input
        xyz_base : (N,3) titik non-ground di base_link.
        cfg      : hasil read_config.
    Output
        CorridorResult. counts: input, corridor, clusters, obstacles, small_rejected
        (titik di cluster yang lebih kecil dari min_points).
    """
    xyz = np.asarray(xyz_base, dtype=np.float64).reshape(-1, 3)
    pts = xyz[corridor_mask(xyz, cfg)]
    counts = {'input': int(xyz.shape[0]), 'corridor': int(pts.shape[0]), 'clusters': 0,
              'obstacles': 0, 'small_rejected': 0}
    if pts.shape[0] == 0:
        return CorridorResult([], pts, counts)

    labels, n = cluster_labels(pts, cfg)
    sizes = np.bincount(labels, minlength=n + 1)
    keep = sizes >= cfg['cluster']['min_points']
    keep[0] = False
    obstacles = []
    for label in np.flatnonzero(keep):
        p = pts[labels == label]
        obstacles.append(Obstacle(nearest_point=p[np.argmin(p[:, 0])].copy(),
                                  min_bound=p.min(axis=0), max_bound=p.max(axis=0),
                                  num_points=int(p.shape[0])))
    obstacles.sort(key=lambda ob: ob.distance_m)
    counts['clusters'] = n
    counts['obstacles'] = len(obstacles)
    counts['small_rejected'] = int(sizes[1:][~keep[1:]].sum())
    return CorridorResult(obstacles, pts, counts)
