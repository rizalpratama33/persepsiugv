"""
Patokan ketajaman mode video (ImageQualityAssessor(video=True)).

Masalah yang diuji (ditemukan 2026-12-08 pada kamera C50): patokan dulu hanya
diperbarui oleh frame yang tajam terhadap patokan itu sendiri. Bila frame awal
gelap/ber-noise (Laplacian/var tinggi), patokan terkunci tinggi dan SEMUA frame
berikutnya dinilai BLUR_BERAT (is_reliable False) selamanya, sehingga
object_classification membekukan label (semua 'uncertain').
"""

from camera_preprocessing.preprocessing import ImageQualityAssessor
import cv2
import numpy as np


def _scene(seed, sigma):
    """Tekstur halus (noise di-blur sigma) dengan mean 120 dan std 50, BGR uint8."""
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(0.0, 1.0, (480, 640)), (0, 0), sigma)
    g = 120.0 + 50.0 * g / g.std()
    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _dark_noisy(seed):
    """Frame awal kamera: gelap dan ber-noise (Laplacian/var tinggi)."""
    rng = np.random.default_rng(seed)
    g = np.clip(rng.normal(40.0, 15.0, (480, 640)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def test_noisy_start_does_not_latch_reference():
    iqa = ImageQualityAssessor(video=True)
    for i in range(5):
        iqa.assess(_dark_noisy(i))
    normal = _scene(10, 3.0)
    reports = [iqa.assess(normal) for _ in range(30)]
    for r in reports[-10:]:
        assert 'BLUR_BERAT' not in r.flags
        assert r.andal


def test_sudden_blur_still_detected():
    iqa = ImageQualityAssessor(video=True)
    normal = _scene(11, 1.5)
    for _ in range(30):
        assert iqa.assess(normal).andal
    blurred = cv2.GaussianBlur(normal, (0, 0), 8.0)
    r = iqa.assess(blurred)
    assert 'BLUR_BERAT' in r.flags
    assert not r.andal


def test_reference_follows_persistent_scene_change():
    iqa = ImageQualityAssessor(video=True)
    for _ in range(30):
        iqa.assess(_scene(12, 1.0))
    smooth = _scene(13, 4.0)
    assert 'BLUR_BERAT' in iqa.assess(smooth).flags     # perubahan mendadak: ditandai
    reports = [iqa.assess(smooth) for _ in range(60)]
    for r in reports[-10:]:
        assert r.andal                                   # setelah bertahan: patokan ikut


def test_history_is_bounded():
    iqa = ImageQualityAssessor(video=True)
    frame = _scene(14, 2.0)
    for _ in range(3 * iqa.cfg.riwayat):
        iqa.assess(frame)
    assert len(iqa._riwayat) == iqa.cfg.riwayat
