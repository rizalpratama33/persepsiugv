"""
Uji dengan pustaka Patchwork++ asli (pypatchworkpp); dilewati bila tidak terpasang.

Adegan sintetis (bidang tanah + kotak) hanya memeriksa integrasi binding dan
kebijakan label; ini BUKAN evaluasi kualitas pada data VLP-32C.
"""
from lidar_preprocessing.algorithms.ground_segmentation import (
    GROUND_DEFAULTS,
    PatchworkGroundSegmenter,
)
from lidar_preprocessing.algorithms.parameters import read_params
from lidar_preprocessing.pipeline import LidarPreprocessor
import numpy as np
import pytest

pypatchworkpp = pytest.importorskip('pypatchworkpp')

N_GROUND = 40000
N_BOX = 2000


def scene(seed=3):
    """Tanah datar z = -1.0 (r 0.6..30 m), kotak 1 x 1 x 1.5 m di x = 8 m, 1 titik RNR."""
    rng = np.random.default_rng(seed)
    r = np.sqrt(rng.uniform(0.6 ** 2, 30.0 ** 2, N_GROUND))
    th = rng.uniform(0.0, 2.0 * np.pi, N_GROUND)
    ground = np.c_[r * np.cos(th), r * np.sin(th), -1.0 + rng.normal(0, 0.01, N_GROUND),
                   np.full(N_GROUND, 0.5)]
    box = np.c_[rng.uniform(7.5, 8.5, N_BOX), rng.uniform(-0.5, 0.5, N_BOX),
                rng.uniform(-0.7, 0.8, N_BOX), np.full(N_BOX, 0.5)]
    rnr = np.array([[2.0, 0.0, -3.0, 0.05]])
    return np.vstack([ground, box, rnr]).astype(np.float32)


def test_binding_accepts_all_parameters():
    cfg = read_params('ground', {'sensor_height_m': 1.2,
                                 'num_sectors_each_zone': [8, 16, 32, 16],
                                 'num_rings_each_zone': [2, 3, 4, 4]}, GROUND_DEFAULTS)
    seg = PatchworkGroundSegmenter(cfg, 0.3, 40.0)
    assert seg.applied['num_sectors_each_zone'] == [8, 16, 32, 16]
    assert seg.applied['num_rings_each_zone'] == [2, 3, 4, 4]
    assert seg.applied['min_range'] == pytest.approx(0.3)
    assert seg.applied['max_range'] == pytest.approx(40.0)


def test_default_min_range_would_turn_near_ground_into_obstacles():
    """Alasan min_range Patchwork++ = batas ROI: default 2.7 m melabeli tanah dekat non-ground."""
    pts = scene()
    params = pypatchworkpp.Parameters()
    params.sensor_height = 1.0
    seg = pypatchworkpp.patchworkpp(params)
    seg.estimateGround(pts)
    ground = set(np.asarray(seg.getGroundIndices()).tolist())
    near = np.flatnonzero(np.hypot(pts[:N_GROUND, 0], pts[:N_GROUND, 1]) < 2.7)
    assert near.size > 100
    assert not any(int(i) in ground for i in near)


def test_pipeline_separates_ground_from_box():
    pre = LidarPreprocessor({'ground': {'sensor_height_m': 1.0},
                             'self_filter': {'enabled': False}})
    pts = scene()
    res = pre.process(pts, np.eye(4))
    assert res.diagnostics == {'patchwork_unlabelled': 0, 'patchwork_overlap': 0}
    assert res.counts['rnr_noise'] == 1
    out = {tuple(p) for p in np.round(res.nonground[:, :3], 4)}
    ground_in_out = sum(tuple(p) in out for p in np.round(pts[:N_GROUND, :3], 4))
    box_in_out = sum(tuple(p) in out for p in np.round(pts[N_GROUND:N_GROUND + N_BOX, :3], 4))
    assert ground_in_out <= 0.01 * N_GROUND        # termasuk tanah < 2.7 m dari LiDAR
    assert box_in_out >= 0.95 * N_BOX
    assert tuple(np.round(pts[-1, :3], 4)) not in out   # derau RNR dibuang
