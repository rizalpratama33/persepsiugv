"""
Rangkaian LiDAR preprocessing tanpa ROS: ROI -> Patchwork++ -> ROR (opsional).

    xyzi (N,4) LiDAR frame
      | Tahap 1  Spatial ROI Filtering   (roi_filter.py)
      |          NaN/Inf, jarak horizontal, tinggi (opsional), self-filter UGV
      | Tahap 2  Ground Segmentation     (ground_segmentation.py, Patchwork++)
      |          ground dipisahkan; derau RNR dibuang (opsional)
      | Tahap 3  Radius Outlier Removal  (outlier_removal.py, opsional)
      v
    non-ground (K,4) LiDAR frame -> Object Spatial Estimation, Obstacle Detection

Keluaran selalu di LiDAR frame (koordinat asli, intensitas asli); frame level hanya
dipakai di dalam tahap 1-2.
"""
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List

import numpy as np

from .algorithms.ground_segmentation import (
    GROUND_DEFAULTS,
    PatchworkGroundSegmenter,
    validate_ground,
)
from .algorithms.outlier_removal import (
    OUTLIER_DEFAULTS,
    radius_outlier_mask,
    validate_outlier,
)
from .algorithms.parameters import read_params
from .algorithms.roi_filter import (
    apply_roi,
    ROI_DEFAULTS,
    SELF_FILTER_DEFAULTS,
    validate_roi,
    validate_self_filter,
)

BLOCK_DEFAULTS = {
    'roi': ROI_DEFAULTS,
    'self_filter': SELF_FILTER_DEFAULTS,
    'ground': GROUND_DEFAULTS,
    'outlier': OUTLIER_DEFAULTS,
}
_VALIDATORS = {
    'roi': validate_roi,
    'self_filter': validate_self_filter,
    'ground': validate_ground,
    'outlier': validate_outlier,
}


def read_config(blocks: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Baca dan validasi semua blok parameter (ValueError bila ada yang salah)."""
    unknown = set(blocks) - set(BLOCK_DEFAULTS)
    if unknown:
        raise ValueError(f'blok parameter tidak dikenal: {sorted(unknown)}')
    cfg = {}
    for name, defaults in BLOCK_DEFAULTS.items():
        cfg[name] = read_params(name, blocks.get(name, {}), defaults)
        _VALIDATORS[name](cfg[name])
    return cfg


def config_notes(cfg: Dict[str, Dict[str, Any]]) -> List[str]:
    """Peringatan konfigurasi untuk dicatat saat start (nilai placeholder, dsb.)."""
    notes = []
    if cfg['ground']['sensor_height_placeholder']:
        notes.append(f'ground.sensor_height_m = {cfg["ground"]["sensor_height_m"]} m masih '
                     f'PLACEHOLDER (belum hasil ukur); Patchwork++ bergantung pada nilai ini')
    if cfg['self_filter']['enabled'] and cfg['self_filter']['placeholder']:
        notes.append('dimensi kotak self_filter masih PLACEHOLDER (belum hasil ukur UGV)')
    if not cfg['self_filter']['enabled']:
        notes.append('self_filter dimatikan: pantulan bodi UGV ikut menjadi non-ground')
    if cfg['ground']['enable_rnr']:
        notes.append(f'RNR aktif: rnr_intensity_thr = {cfg["ground"]["rnr_intensity_thr"]} '
                     f'harus sesuai skala intensitas masukan (lihat intensity_scale di '
                     f'lidar_acquisition)')
    return notes


@dataclass
class PreprocessResult:
    """Hasil satu scan."""

    nonground: np.ndarray            # (K,4) float32, LiDAR frame -> keluaran utama
    ground: np.ndarray               # (G,4) float32, LiDAR frame (debug)
    roi: np.ndarray                  # (M,4) float32, LiDAR frame, lolos tahap 1 (debug)
    counts: Dict[str, int] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    diagnostics: Dict[str, int] = field(default_factory=dict)


class LidarPreprocessor:
    """Satu instans per node (Patchwork++ menyimpan keadaan antar-scan)."""

    def __init__(self, blocks: Dict[str, Dict[str, Any]]):
        """
        blocks: dict {'roi': {...}, 'self_filter': {...}, 'ground': {...}, 'outlier': {...}}.

        Raise ValueError (parameter salah) atau GroundSegmentationUnavailable
        (pypatchworkpp tidak terpasang).
        """
        self.cfg = read_config(blocks)
        self.notes = config_notes(self.cfg)
        roi = self.cfg['roi']
        self.ground = PatchworkGroundSegmenter(self.cfg['ground'], roi['min_range_m'],
                                               roi['max_range_m'])

    def process(self, xyzi: np.ndarray, T_base_from_lidar: np.ndarray) -> PreprocessResult:
        """
        Proses satu scan.

        Input
            xyzi              : (N,4) float32 [x, y, z, intensity], LiDAR frame.
            T_base_from_lidar : (4,4) base <- LiDAR.
        Output
            PreprocessResult. counts: input, finite, range, height, self (tahap 1),
            ground, rnr_noise, nonground (tahap 2), outlier_removed, output (tahap 3).
        """
        cfg = self.cfg
        pts = np.asarray(xyzi, dtype=np.float32).reshape(-1, 4)
        timings = {}

        t0 = time.perf_counter()
        roi = apply_roi(pts, T_base_from_lidar, cfg['ground']['sensor_height_m'],
                        cfg['roi'], cfg['self_filter'])
        roi_pts = pts[roi.indices]
        t1 = time.perf_counter()
        timings['roi'] = (t1 - t0) * 1000.0

        g = self.ground.segment(roi.points_level, roi_pts[:, 3])
        nonground_mask = ~g.ground_mask & ~g.rnr_noise_mask
        nonground = roi_pts[nonground_mask]
        t2 = time.perf_counter()
        timings['ground'] = (t2 - t1) * 1000.0

        counts = dict(roi.counts)
        counts['ground'] = int(np.count_nonzero(g.ground_mask))
        counts['rnr_noise'] = int(np.count_nonzero(g.rnr_noise_mask))
        counts['nonground'] = int(nonground.shape[0])

        if cfg['outlier']['enabled']:
            keep = radius_outlier_mask(nonground[:, :3], cfg['outlier']['radius_m'],
                                       cfg['outlier']['min_neighbors'])
            counts['outlier_removed'] = int(np.count_nonzero(~keep))
            nonground = nonground[keep]
            timings['outlier'] = (time.perf_counter() - t2) * 1000.0
        else:
            counts['outlier_removed'] = 0
        counts['output'] = int(nonground.shape[0])

        return PreprocessResult(
            nonground=np.ascontiguousarray(nonground),
            ground=np.ascontiguousarray(roi_pts[g.ground_mask]),
            roi=roi_pts, counts=counts, timings_ms=timings,
            diagnostics={'patchwork_unlabelled': g.num_unlabelled,
                         'patchwork_overlap': g.num_overlap})
