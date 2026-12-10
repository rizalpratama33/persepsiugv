"""
Uji wrapper Patchwork++ dan pipeline dengan test double (fixture fake_patchwork).

Hanya menguji penanganan indeks, RNR, label, dan aliran data; kualitas segmentasi
diuji dengan pustaka asli di test_patchwork_real.py.
"""
import math
import sys

from lidar_preprocessing.algorithms.ground_segmentation import (
    GROUND_DEFAULTS,
    GroundSegmentationUnavailable,
    PatchworkGroundSegmenter,
    rnr_noise_mask,
)
from lidar_preprocessing.algorithms.parameters import read_params
from lidar_preprocessing.pipeline import LidarPreprocessor
import numpy as np
import pytest


def ground_cfg(**kw):
    return read_params('ground', kw, GROUND_DEFAULTS)


def test_ranges_from_roi_and_intensity_column(fake_patchwork):
    seg = PatchworkGroundSegmenter(ground_cfg(sensor_height_m=1.5), 0.3, 40.0)
    assert seg.applied['min_range'] == 0.3 and seg.applied['max_range'] == 40.0
    assert seg.applied['sensor_height'] == 1.5
    lvl = np.array([[5, 0, -1.5], [5, 1, 0.5]], np.float32)
    inten = np.array([7.0, 9.0], np.float32)
    assert seg.segment(lvl, inten).ground_mask.tolist() == [True, False]
    np.testing.assert_array_equal(fake_patchwork.last_cloud[:, 3], inten)


def test_rnr_noise_removed_and_conservative_labels(fake_patchwork):
    seg = PatchworkGroundSegmenter(ground_cfg(sensor_height_m=1.0), 0.3, 80.0)
    lvl = np.array([
        [5, 0, -1.0],    # ground
        [3, 0, -2.5],    # RNR: sudut -39.8 deg, z < -1.8, intensitas kecil
        [3, 0, -2.5],    # intensitas besar -> bukan RNR -> non-ground
        [5, 0, 0.3],     # rintangan
    ], np.float32)
    inten = np.array([1.0, 0.1, 50.0, 1.0], np.float32)
    g = seg.segment(lvl, inten)
    assert g.ground_mask.tolist() == [True, False, False, False]
    assert g.rnr_noise_mask.tolist() == [False, True, False, False]
    seg2 = PatchworkGroundSegmenter(ground_cfg(sensor_height_m=1.0, remove_rnr_noise=False),
                                    0.3, 80.0)
    assert not seg2.segment(lvl, inten).rnr_noise_mask.any()
    fake_patchwork.mode = 'drop_one'
    g = seg.segment(lvl, inten)
    assert g.num_unlabelled == 1 and g.ground_mask.tolist() == [True, False, False, False]
    fake_patchwork.mode = 'overlap_one'
    g = seg.segment(lvl, inten)
    assert g.num_overlap == 1 and not g.ground_mask[0]


def test_rnr_formula():
    lvl = np.array([[1.0, 0.0, -2.0], [10.0, 0.0, -2.0]], np.float32)
    assert rnr_noise_mask(lvl, np.zeros(2), 1.0, -15.0, 0.2).tolist() == [True, False]


def test_empty_cloud(fake_patchwork):
    seg = PatchworkGroundSegmenter(ground_cfg(), 0.3, 80.0)
    assert seg.segment(np.zeros((0, 3), np.float32), np.zeros(0, np.float32)).ground_mask.size == 0
    assert fake_patchwork.last_cloud is None    # Patchwork++ tidak dipanggil untuk cloud kosong


def test_pipeline_end_to_end_keeps_lidar_frame(fake_patchwork):
    pre = LidarPreprocessor({
        'roi': {'min_range_m': 0.5, 'max_range_m': 30.0},
        'self_filter': {'x_min_m': -1.0, 'x_max_m': 1.0, 'y_min_m': -0.5, 'y_max_m': 0.5,
                        'z_min_m': -0.3, 'z_max_m': 1.0, 'margin_m': 0.0},
        'ground': {'sensor_height_m': 1.0},
        'outlier': {'enabled': True, 'radius_m': 0.5, 'min_neighbors': 2},
    })
    a = math.radians(180.0)          # LiDAR menghadap belakang, 0.8 m di atas base_link
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    T[:3, 3] = [0.0, 0.0, 0.8]
    rng = np.random.default_rng(0)
    gx, gy = rng.uniform(-10, 10, 400), rng.uniform(-10, 10, 400)
    ground = np.c_[gx, gy, np.full(400, -1.0), np.full(400, 3.0)]
    person = np.c_[np.full(30, -6.0) + rng.normal(0, .05, 30), rng.normal(0, .1, 30),
                   rng.uniform(-0.8, 0.8, 30), np.full(30, 42.0)]
    body = np.array([[0.6, 0.3, -0.2, 5.0]])     # base (-0.6, -0.3, 0.6): bodi UGV
    lone = np.array([[-15.0, 8.0, 0.5, 1.0]])    # terisolasi -> ROR
    far = np.array([[-40.0, 0.0, 0.0, 1.0]])     # di luar max_range
    nan = np.array([[np.nan, 0.0, 0.0, 1.0]])
    pts = np.vstack([ground, person, body, lone, far, nan]).astype(np.float32)
    res = pre.process(pts, T)

    c = res.counts
    g32 = ground.astype(np.float32)
    in_range = np.hypot(g32[:, 0].astype(float), g32[:, 1].astype(float)) > 0.5
    inside = (np.abs(g32[:, 0]) <= 1.0) & (np.abs(g32[:, 1]) <= 0.5)
    assert c['input'] == 434 and c['finite'] == 433
    assert c['range'] == 433 - 1 - (~in_range).sum()
    assert c['self'] == c['range'] - 1 - (in_range & inside).sum()
    assert c['ground'] + c['nonground'] + c['rnr_noise'] == c['self']
    assert c['output'] == c['nonground'] - c['outlier_removed'] and c['outlier_removed'] >= 1
    out = {tuple(p) for p in np.round(res.nonground, 4)}
    for p in person.astype(np.float32):          # koordinat & intensitas ASLI (LiDAR frame)
        assert tuple(np.round(p, 4)) in out
    assert not np.any(res.nonground[:, 3] == 3.0)                       # tanpa titik tanah
    assert tuple(np.round(lone[0].astype(np.float32), 4)) not in out
    assert res.nonground.dtype == np.float32 and np.isfinite(res.nonground).all()


def test_missing_library_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pypatchworkpp', None)
    with pytest.raises(GroundSegmentationUnavailable, match='pip install'):
        LidarPreprocessor({})
