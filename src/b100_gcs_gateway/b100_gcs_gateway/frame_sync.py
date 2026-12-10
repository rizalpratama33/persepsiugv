"""
Pemasangan frame kamera dengan DetectionArray ber-stamp SAMA. Tanpa rclpy.

object_classification menyalin header gambar ke DetectionArray, sehingga deteksi
untuk frame S selalu ber-stamp S. Frame ditahan sampai salah satu terjadi:
  1. deteksi ber-stamp sama tiba            -> frame dikirim DENGAN overlay;
  2. deteksi untuk frame yang LEBIH BARU tiba -> frame ini dilewati classifier,
                                               dikirim TANPA overlay (segera);
  3. menunggu > max_wait_s                  -> dikirim TANPA overlay;
  4. tidak ada deteksi sama sekali selama bypass_s -> frame tidak ditahan.
Overlay tidak pernah memakai deteksi dari frame lain (tidak ada kotak kedaluwarsa).
Konsekuensi: latensi video bertambah kira-kira sebesar latensi deteksi (terukur
~110 ms pada 2026-12-06) selama deteksi berjalan.
Frame keluar selalu berurutan stamp.

OutputPacer menurunkan laju frame KELUARAN ke video.fps (berdasarkan stamp) dan
mendahulukan frame yang punya deteksinya sendiri, sehingga cakupan kotak mendekati
min(laju classifier, fps) / fps tanpa memakai kotak dari frame lain.
"""
from collections import deque
from typing import Any, List, Optional, Tuple


class FrameDetectionSync:

    STAT_KEYS = ('frames', 'matched', 'skipped_by_classifier', 'timeout', 'bypass',
                 'queue_overflow', 'out_of_order')

    def __init__(self, max_wait_s: float = 0.25, bypass_s: float = 2.0,
                 queue_max: int = 15, det_cache: int = 60):
        self.max_wait_s = float(max_wait_s)
        self.bypass_s = float(bypass_s)
        self.queue_max = int(queue_max)
        self.det_cache = int(det_cache)
        self.frames = deque()            # (stamp_ns, frame, rx_time)
        self.dets = {}                   # stamp_ns -> DetectionArray
        self.newest_det_stamp: Optional[int] = None
        self.last_det_rx: Optional[float] = None
        self.last_out_stamp: Optional[int] = None
        self.stats = {k: 0 for k in self.STAT_KEYS}

    def add_frame(self, stamp_ns: int, frame: Any, now: float):
        last_in = self.frames[-1][0] if self.frames else self.last_out_stamp
        if last_in is not None and stamp_ns <= last_in:
            self.stats['out_of_order'] += 1
            return
        self.frames.append((stamp_ns, frame, now))
        self.stats['frames'] += 1

    def add_detections(self, stamp_ns: int, dets: Any, now: float):
        self.dets[stamp_ns] = dets
        self.last_det_rx = now
        if self.newest_det_stamp is None or stamp_ns > self.newest_det_stamp:
            self.newest_det_stamp = stamp_ns
        if len(self.dets) > self.det_cache:
            for s in sorted(self.dets)[:len(self.dets) - self.det_cache]:
                del self.dets[s]

    def detections_active(self, now: float) -> bool:
        return self.last_det_rx is not None and now - self.last_det_rx <= self.bypass_s

    def pop_ready(self, now: float) -> List[Tuple[int, Any, Optional[Any]]]:
        """Frame yang siap dikirim: (stamp_ns, frame, DetectionArray atau None)."""
        out = []
        active = self.detections_active(now)
        while self.frames:
            stamp, frame, rx = self.frames[0]
            reason = None
            if stamp in self.dets:
                reason = 'matched'
            elif not active:
                reason = 'bypass'
            elif self.newest_det_stamp is not None and self.newest_det_stamp > stamp:
                reason = 'skipped_by_classifier'
            elif now - rx >= self.max_wait_s:
                reason = 'timeout'
            elif len(self.frames) > self.queue_max:
                reason = 'queue_overflow'
            if reason is None:
                break
            self.frames.popleft()
            self.stats[reason] += 1
            out.append((stamp, frame, self.dets.pop(stamp) if reason == 'matched' else None))
            self.last_out_stamp = stamp
        for s in [s for s in self.dets if self.last_out_stamp is not None
                  and s <= self.last_out_stamp]:
            del self.dets[s]
        return out


class OutputPacer:
    """
    Token bucket berbasis stamp: rata-rata keluaran = fps, frame ber-deteksi didahulukan.

    Token bertambah (selisih stamp / periode) per frame, maksimum CAPACITY.
    - Frame "diutamakan" (punya deteksi sendiri, atau deteksi sedang tidak aktif)
      dikirim bila token >= 1.
    - Frame lain dikirim hanya bila token >= 1 DAN token akan meluap sebelum frame
      berikutnya (slot itu hilang bila tidak dipakai), sehingga fps tetap tercapai.
    Aturan lama "kirim bila >= 0.85 periode sejak frame terakhir" memberi 15 fps dari
    kamera 30 fps pada target 20 fps, dan 13.5 fps dari kamera 25 fps.
    """

    CAPACITY = 3.0

    def __init__(self, fps: float):
        if fps <= 0:
            raise ValueError('fps harus > 0')
        self.period_ns = 1e9 / float(fps)
        self.tokens = 1.0
        self.last_stamp: Optional[int] = None
        self.input_dt_ns = self.period_ns       # perkiraan selang frame masukan (EMA)

    def offer(self, stamp_ns: int, preferred: bool) -> bool:
        """Putuskan frame ini dikirim (True) atau tidak; panggil untuk SETIAP frame, urut stamp."""
        if self.last_stamp is not None:
            dt = stamp_ns - self.last_stamp
            if dt > 0:
                self.tokens = min(self.CAPACITY, self.tokens + dt / self.period_ns)
                self.input_dt_ns += 0.2 * (min(dt, 4 * self.period_ns) - self.input_dt_ns)
        self.last_stamp = stamp_ns
        if self.tokens < 1.0:
            return False
        if not preferred and \
                self.tokens + self.input_dt_ns / self.period_ns <= self.CAPACITY:
            return False
        self.tokens -= 1.0
        return True
