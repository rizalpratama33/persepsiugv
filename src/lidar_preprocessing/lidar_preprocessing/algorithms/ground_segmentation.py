"""
Tahap 2: Ground Segmentation dengan Patchwork++ (pustaka pypatchworkpp).

Patchwork++ (Lee dkk., IROS 2022) membagi ruang di sekitar sensor menjadi Concentric
Zone Model (CZM: 4 zona -> cincin -> sektor). Per patch, bidang tanah diestimasi dengan
PCA dari seed titik terendah (R-GPF), struktur vertikal disisihkan (R-VPF), patch dinilai
dengan elevasi / kerataan / uprightness yang ambangnya beradaptasi (A-GLE), dan patch
yang salah ditolak dapat dipulihkan secara temporal (TGR). Masukan diasumsikan di frame
dengan origin di sensor dan Z tegak lurus tanah, sehingga tanah berada di
z ~ -sensor_height; modul ini menerima titik di frame level (lihat roi_filter.py).

Perilaku pypatchworkpp 1.4.1 yang ditangani di sini (diperiksa dari source upstream)
    - Titik dengan jarak horizontal di luar (min_range, max_range] tidak masuk CZM dan
      otomatis dilabeli NON-GROUND. Karena itu min_range / max_range Patchwork++ diisi
      batas jarak ROI (tahap 1 sudah membuang titik di luar batas itu) dan tidak dapat
      diatur terpisah di YAML.
    - RNR (Reflected Noise Removal, butuh kolom intensitas) melabeli titik pantulan
      palsu di bawah tanah sebagai NON-GROUND. Kondisinya (identik dengan upstream):
          sudut vertikal atan2(z, r) < rnr_ver_angle_thr (derajat)
          dan z < -sensor_height - 0.8
          dan intensity < rnr_intensity_thr
      Dengan remove_rnr_noise: true titik ini dibuang dari keluaran non-ground (derau,
      bukan rintangan) dan dihitung terpisah di statistik.
    - Indeks dari getGroundIndices() / getNongroundIndices() = nomor baris masukan,
      sehingga intensitas dan koordinat asli dapat diambil kembali.
    - Objek Patchwork++ menyimpan keadaan antar-scan (ambang adaptif, TGR); satu objek
      dipakai sepanjang umur node dan tidak boleh dipanggil paralel.

Kebijakan label
    Non-ground = semua titik yang TIDAK dilabeli ground oleh Patchwork++. Titik yang
    tidak muncul di kedua daftar indeks, atau muncul di keduanya, diperlakukan sebagai
    non-ground (aman bagi Obstacle Detection) dan dihitung di diagnostik.
"""
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

NUM_ZONES = 4   # konstruktor Patchwork++ menghitung tepat 4 batas zona CZM

GROUND_DEFAULTS: Dict[str, Any] = {
    'sensor_height_m': 1.0,
    'sensor_height_placeholder': True,
    'remove_rnr_noise': True,
    'verbose': False,
    'num_iter': 3,
    'num_lpr': 20,
    'num_min_pts': 10,
    'th_seeds': 0.125,
    'th_dist': 0.125,
    'th_seeds_v': 0.25,
    'th_dist_v': 0.1,
    'uprightness_thr': 0.707,
    'adaptive_seed_selection_margin': -1.2,
    'enable_rnr': True,
    'enable_rvpf': True,
    'enable_tgr': True,
    'rnr_ver_angle_thr': -15.0,
    'rnr_intensity_thr': 0.2,
    'num_sectors_each_zone': [16, 32, 54, 32],
    'num_rings_each_zone': [2, 4, 4, 4],
    'max_flatness_storage': 1000,
    'max_elevation_storage': 1000,
}

# Kunci YAML -> atribut pypatchworkpp.Parameters (nama upstream).
_PATCHWORK_ATTRS = {
    'sensor_height_m': 'sensor_height',
    'verbose': 'verbose',
    'num_iter': 'num_iter',
    'num_lpr': 'num_lpr',
    'num_min_pts': 'num_min_pts',
    'th_seeds': 'th_seeds',
    'th_dist': 'th_dist',
    'th_seeds_v': 'th_seeds_v',
    'th_dist_v': 'th_dist_v',
    'uprightness_thr': 'uprightness_thr',
    'adaptive_seed_selection_margin': 'adaptive_seed_selection_margin',
    'enable_rnr': 'enable_RNR',
    'enable_rvpf': 'enable_RVPF',
    'enable_tgr': 'enable_TGR',
    'rnr_ver_angle_thr': 'RNR_ver_angle_thr',
    'rnr_intensity_thr': 'RNR_intensity_thr',
    'num_sectors_each_zone': 'num_sectors_each_zone',
    'num_rings_each_zone': 'num_rings_each_zone',
    'max_flatness_storage': 'max_flatness_storage',
    'max_elevation_storage': 'max_elevation_storage',
}

INSTALL_HINT = (
    'pustaka Patchwork++ (modul Python pypatchworkpp) tidak ditemukan oleh python3 '
    'sistem. Pasang (Ubuntu 24.04 / Jazzy):\n'
    '    /usr/bin/python3 -m pip install --user --break-system-packages --no-deps '
    'pypatchworkpp==1.4.1\n'
    '(--no-deps: numpy apt sudah memenuhi; mencegah numpy 2.x masuk ~/.local dan '
    'merusak cv_bridge.)\n'
    'Ground segmentation tidak diganti metode lain secara diam-diam; node berhenti.')


class GroundSegmentationUnavailable(RuntimeError):
    """pypatchworkpp tidak dapat diimpor."""


def validate_ground(cfg: Dict[str, Any]) -> None:
    """Periksa konsistensi blok ground (ValueError bila tidak konsisten)."""
    if cfg['sensor_height_m'] <= 0.0:
        raise ValueError(f'ground.sensor_height_m harus > 0, didapat {cfg["sensor_height_m"]}')
    for key in ('num_sectors_each_zone', 'num_rings_each_zone'):
        values = cfg[key]
        if len(values) != NUM_ZONES or min(values) < 1:
            raise ValueError(f'ground.{key} harus {NUM_ZONES} bilangan bulat >= 1, '
                             f'didapat {values}')
    for key in ('num_iter', 'num_lpr', 'num_min_pts', 'max_flatness_storage',
                'max_elevation_storage'):
        if cfg[key] < 1:
            raise ValueError(f'ground.{key} harus >= 1, didapat {cfg[key]}')
    for key in ('th_seeds', 'th_dist', 'th_seeds_v', 'th_dist_v'):
        if cfg[key] <= 0.0:
            raise ValueError(f'ground.{key} harus > 0, didapat {cfg[key]}')
    if not (0.0 < cfg['uprightness_thr'] <= 1.0):
        raise ValueError(f'ground.uprightness_thr harus di (0, 1], didapat '
                         f'{cfg["uprightness_thr"]}')


def rnr_noise_mask(points_level: np.ndarray, intensity: np.ndarray, sensor_height: float,
                   ver_angle_thr_deg: float, intensity_thr: float) -> np.ndarray:
    """
    Tandai titik yang dilabeli derau pantulan oleh RNR Patchwork++.

    Rumus sama dengan PatchWorkpp::reflected_noise_removal (konstanta 0.8 m dari
    upstream). Output: (M,) bool.
    """
    x = points_level[:, 0].astype(np.float64)
    y = points_level[:, 1].astype(np.float64)
    z = points_level[:, 2].astype(np.float64)
    ver_angle_deg = np.degrees(np.arctan2(z, np.sqrt(x * x + y * y)))
    return ((ver_angle_deg < ver_angle_thr_deg) & (z < -sensor_height - 0.8)
            & (np.asarray(intensity, dtype=np.float64) < intensity_thr))


@dataclass
class GroundResult:
    """Hasil tahap 2 untuk M titik masukan."""

    ground_mask: np.ndarray      # (M,) bool, True = ground
    rnr_noise_mask: np.ndarray   # (M,) bool, True = derau RNR (selalu non-ground)
    num_unlabelled: int          # tidak muncul di kedua daftar indeks -> non-ground
    num_overlap: int             # muncul di kedua daftar -> non-ground


class PatchworkGroundSegmenter:
    """Pembungkus satu objek pypatchworkpp.patchworkpp (berkeadaan, satu per node)."""

    def __init__(self, cfg: Dict[str, Any], min_range: float, max_range: float):
        """
        Bangun Patchwork++.

        cfg        : blok ground tervalidasi (validate_ground).
        min_range,
        max_range  : batas jarak horizontal ROI (m); dipakai sebagai zona CZM.
        """
        try:
            import pypatchworkpp
        except ImportError as err:
            raise GroundSegmentationUnavailable(INSTALL_HINT) from err

        self.cfg = dict(cfg)
        params = pypatchworkpp.Parameters()
        for key, attr in _PATCHWORK_ATTRS.items():
            setattr(params, attr, cfg[key])
        params.min_range = float(min_range)
        params.max_range = float(max_range)
        self.applied: Dict[str, Any] = {
            attr: getattr(params, attr)
            for attr in list(_PATCHWORK_ATTRS.values()) + ['min_range', 'max_range']}
        self._pw = pypatchworkpp.patchworkpp(params)
        if abs(float(self._pw.getHeight()) - cfg['sensor_height_m']) > 1e-6:
            raise RuntimeError('sensor_height Patchwork++ tidak sesuai parameter')

    def segment(self, points_level: np.ndarray, intensity: np.ndarray) -> GroundResult:
        """
        Pisahkan ground / non-ground.

        Input
            points_level : (M,3) float32, frame level (origin LiDAR, Z tegak lurus tanah).
            intensity    : (M,) float32.
        Output
            GroundResult (mask untuk M titik, urutan sama dengan masukan).
        """
        m = int(points_level.shape[0])
        if m == 0:
            empty = np.zeros(0, dtype=bool)
            return GroundResult(empty, empty.copy(), 0, 0)

        cloud = np.empty((m, 4), dtype=np.float32)
        cloud[:, :3] = points_level
        cloud[:, 3] = intensity
        self._pw.estimateGround(cloud)
        g_idx = np.asarray(self._pw.getGroundIndices(), dtype=np.int64).ravel()
        ng_idx = np.asarray(self._pw.getNongroundIndices(), dtype=np.int64).ravel()
        for name, ids in (('ground', g_idx), ('nonground', ng_idx)):
            if ids.size and (ids.min() < 0 or ids.max() >= m):
                raise RuntimeError(f'indeks {name} Patchwork++ di luar [0, {m})')

        in_ground = np.zeros(m, dtype=bool)
        in_ground[g_idx] = True
        in_nonground = np.zeros(m, dtype=bool)
        in_nonground[ng_idx] = True
        overlap = in_ground & in_nonground
        ground = in_ground & ~overlap

        if self.cfg['enable_rnr'] and self.cfg['remove_rnr_noise']:
            rnr = rnr_noise_mask(points_level, intensity, self.cfg['sensor_height_m'],
                                 self.cfg['rnr_ver_angle_thr'],
                                 self.cfg['rnr_intensity_thr']) & ~ground
        else:
            rnr = np.zeros(m, dtype=bool)
        return GroundResult(ground_mask=ground, rnr_noise_mask=rnr,
                            num_unlabelled=int(np.count_nonzero(~in_ground & ~in_nonground)),
                            num_overlap=int(np.count_nonzero(overlap)))


def describe_ground_params(applied: Dict[str, Any]) -> List[str]:
    """Baris ringkas parameter Patchwork++ yang benar-benar diterapkan (untuk log)."""
    return [f'{k}={v}' for k, v in applied.items()]
