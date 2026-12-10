"""Uji tahap ROI, validasi parameter, dan Radius Outlier Removal (tanpa ROS)."""
import array
import math

from lidar_preprocessing.algorithms.ground_segmentation import GROUND_DEFAULTS
from lidar_preprocessing.algorithms.outlier_removal import radius_outlier_mask
from lidar_preprocessing.algorithms.parameters import read_params
from lidar_preprocessing.algorithms.roi_filter import (
    apply_roi,
    ROI_DEFAULTS,
    SELF_FILTER_DEFAULTS,
)
from lidar_preprocessing.pipeline import read_config
import numpy as np
import pytest


def rot_z(deg):
    a = math.radians(deg)
    T = np.eye(4)
    T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return T


def rot_y(deg):
    a = math.radians(deg)
    T = np.eye(4)
    T[0, 0], T[0, 2], T[2, 0], T[2, 2] = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    return T


def roi_cfg(**kw):
    return read_params('roi', kw, ROI_DEFAULTS)


def sf_cfg(**kw):
    return read_params('self_filter', kw, SELF_FILTER_DEFAULTS)


def test_params_reject_unknown_and_wrong_types():
    with pytest.raises(ValueError, match='tidak dikenal'):
        read_params('roi', {'max_rnage_m': 3.0}, ROI_DEFAULTS)
    with pytest.raises(ValueError, match='harus bool'):
        read_params('roi', {'use_height_limits': 1}, ROI_DEFAULTS)
    with pytest.raises(ValueError, match='bilangan bulat'):
        read_params('ground', {'num_iter': 3.0}, GROUND_DEFAULTS)
    with pytest.raises(ValueError, match='bilangan bulat'):
        read_params('ground', {'num_rings_each_zone': [1.0, 2, 3, 4]}, GROUND_DEFAULTS)


def test_params_int_to_float_and_rclpy_arrays():
    out = read_params('roi', {'max_range_m': 40}, ROI_DEFAULTS)
    assert out['max_range_m'] == 40.0 and isinstance(out['max_range_m'], float)
    out = read_params('ground', {'num_rings_each_zone': array.array('q', [1, 2, 3, 4])},
                      GROUND_DEFAULTS)
    assert out['num_rings_each_zone'] == [1, 2, 3, 4]


def test_config_consistency_checks():
    with pytest.raises(ValueError, match='4 bilangan'):
        read_config({'ground': {'num_rings_each_zone': [2, 4, 4]}})
    with pytest.raises(ValueError, match='min_range_m < max_range_m'):
        read_config({'roi': {'min_range_m': 5.0, 'max_range_m': 5.0}})
    with pytest.raises(ValueError, match='x_min_m < x_max_m'):
        read_config({'self_filter': {'x_min_m': 1.0, 'x_max_m': 0.5}})
    with pytest.raises(ValueError, match='blok parameter tidak dikenal'):
        read_config({'grond': {}})


def test_roi_removes_non_finite_and_limits_horizontal_range():
    pts = np.array([
        [5, 0, 0, 1],             # simpan
        [np.nan, 0, 0, 1],        # NaN
        [5, 0, np.inf, 1],        # Inf
        [5, 0, 0, np.nan],        # intensitas NaN
        [0.2, 0, 3, 1],           # r_xy 0.2 < min (walau jarak 3D > 3 m)
        [0.25, 0, 0, 1],          # r == min -> buang (r > min)
        [10, 0, 0, 1],            # r == max -> simpan (r <= max)
        [10.001, 0, 0, 1],        # > max
    ], np.float32)
    res = apply_roi(pts, np.eye(4), 1.0, roi_cfg(min_range_m=0.25, max_range_m=10.0),
                    sf_cfg(enabled=False))
    assert res.indices.tolist() == [0, 6]
    assert res.counts == {'input': 8, 'finite': 5, 'range': 2, 'height': 2, 'self': 2}


def test_roi_self_filter_uses_base_frame():
    # LiDAR 0.5 m di depan base_link, 1.0 m di atas, yaw 90 deg.
    T = rot_z(90.0)
    T[:3, 3] = [0.5, 0.0, 1.0]
    pts = np.array([
        [0.0, 0.5, -0.5, 1],    # base (0, 0, 0.5)   -> di dalam kotak
        [0.0, -3.0, -0.5, 1],   # base (3.5, 0, 0.5) -> di luar
        [2.0, 0.0, 0.0, 1],     # base (0.5, 2, 1)   -> di luar (y)
    ], np.float32)
    res = apply_roi(pts, T, 1.0, roi_cfg(min_range_m=0.1), sf_cfg(margin_m=0.05))
    assert res.indices.tolist() == [1, 2]
    np.testing.assert_allclose(res.points_level[0], [3.0, 0.0, -0.5], atol=1e-6)


def test_roi_self_filter_margin():
    sf = sf_cfg(x_min_m=-1.0, x_max_m=1.0, y_min_m=-1.0, y_max_m=1.0, z_min_m=-1.0,
                z_max_m=1.0, margin_m=0.25)
    pts = np.array([[1.2, 0.0, 0.0, 1], [1.3, 0.0, 0.0, 1]], np.float32)
    res = apply_roi(pts, np.eye(4), 1.0, roi_cfg(min_range_m=0.0), sf)
    assert res.indices.tolist() == [1]


def test_roi_leveling_puts_ground_at_minus_sensor_height():
    h = 1.2
    T = rot_y(10.0)   # LiDAR menunduk 10 deg
    ground_base = np.array([[d, 0.0, -h] for d in (3.0, 6.0, 12.0)])
    lidar = (np.linalg.inv(T[:3, :3]) @ ground_base.T).T
    pts = np.hstack([lidar, np.ones((3, 1))]).astype(np.float32)
    roi = roi_cfg(min_range_m=0.1, use_height_limits=True, min_height_m=-0.5,
                  max_height_m=2.0)
    res = apply_roi(pts, T, h, roi, sf_cfg(enabled=False))
    assert res.indices.tolist() == [0, 1, 2]
    np.testing.assert_allclose(res.points_level[:, 2], -h, atol=1e-5)
    # tanpa leveling, tanah jauh tampak lebih rendah dan terpotong batas tinggi
    assert apply_roi(pts, np.eye(4), h, roi, sf_cfg(enabled=False)).indices.size < 3


def test_ror_counts_neighbours_excluding_self():
    cluster = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], float)
    lone = np.array([[5, 5, 5]], float)
    pair = np.array([[9, 9, 9], [9.2, 9, 9]], float)
    pts = np.vstack([cluster, lone, pair])
    assert radius_outlier_mask(pts, 0.5, 3).tolist() == [True] * 4 + [False] * 3
    assert radius_outlier_mask(pts, 0.5, 1).tolist() == [True] * 4 + [False, True, True]
    assert radius_outlier_mask(np.array([[0, 0, 0], [0.5, 0, 0]], float), 0.5, 1).all()
    assert radius_outlier_mask(np.zeros((0, 3)), 0.5, 3).size == 0
