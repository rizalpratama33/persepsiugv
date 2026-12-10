"""Fixture bersama uji lidar_preprocessing: test double untuk pypatchworkpp."""
import sys
import types

import numpy as np
import pytest


class FakeParameters:
    """Atribut sama dengan pypatchworkpp.Parameters (nilai default upstream)."""

    def __init__(self):
        self.verbose = False
        self.enable_RNR = True
        self.enable_RVPF = True
        self.enable_TGR = True
        self.num_iter = 3
        self.num_lpr = 20
        self.num_min_pts = 10
        self.num_zones = 4
        self.RNR_ver_angle_thr = -15.0
        self.RNR_intensity_thr = 0.2
        self.sensor_height = 1.723
        self.th_seeds = 0.125
        self.th_dist = 0.125
        self.th_seeds_v = 0.25
        self.th_dist_v = 0.1
        self.max_range = 80.0
        self.min_range = 2.7
        self.uprightness_thr = 0.707
        self.adaptive_seed_selection_margin = -1.2
        self.num_sectors_each_zone = [16, 32, 54, 32]
        self.num_rings_each_zone = [2, 4, 4, 4]
        self.max_flatness_storage = 1000
        self.max_elevation_storage = 1000


class FakePatchwork:
    """
    Meniru SEMANTIK LABEL Patchwork++ 1.4.1, bukan algoritmanya.

    Jarak horizontal di luar (min_range, max_range] -> non-ground; RNR -> non-ground;
    sisanya ground bila |z + sensor_height| < th_dist. mode 'drop_one' / 'overlap_one'
    menyimulasikan indeks yang hilang / ganda.
    """

    mode = None
    last_cloud = None

    def __init__(self, params):
        self.p = params
        self.g = np.zeros(0, np.int32)
        self.ng = np.zeros(0, np.int32)

    def getHeight(self):
        return self.p.sensor_height

    def estimateGround(self, cloud):
        c = np.asarray(cloud, dtype=np.float32)
        assert c.ndim == 2 and c.shape[1] == 4
        FakePatchwork.last_cloud = c.copy()
        x, y, z, inten = (c[:, k].astype(np.float64) for k in range(4))
        r = np.sqrt(x * x + y * y)
        rnr = np.zeros(len(c), dtype=bool)
        if self.p.enable_RNR:
            angle = np.degrees(np.arctan2(z, r))
            rnr = ((angle < self.p.RNR_ver_angle_thr) & (z < -self.p.sensor_height - 0.8)
                   & (inten < self.p.RNR_intensity_thr))
        in_range = (r > self.p.min_range) & (r <= self.p.max_range) & ~rnr
        ground = in_range & (np.abs(z + self.p.sensor_height) < self.p.th_dist)
        g, ng = np.flatnonzero(ground), np.flatnonzero(~ground)
        if FakePatchwork.mode == 'drop_one' and ng.size:
            ng = ng[1:]
        if FakePatchwork.mode == 'overlap_one' and g.size:
            ng = np.concatenate([ng, g[:1]])
        self.g, self.ng = g.astype(np.int32), ng.astype(np.int32)

    def getGroundIndices(self):
        return self.g

    def getNongroundIndices(self):
        return self.ng


@pytest.fixture
def fake_patchwork(monkeypatch):
    """Ganti modul pypatchworkpp dengan FakePatchwork selama satu uji."""
    module = types.ModuleType('pypatchworkpp')
    module.Parameters = FakeParameters
    module.patchworkpp = FakePatchwork
    FakePatchwork.mode = None
    FakePatchwork.last_cloud = None
    monkeypatch.setitem(sys.modules, 'pypatchworkpp', module)
    return FakePatchwork
