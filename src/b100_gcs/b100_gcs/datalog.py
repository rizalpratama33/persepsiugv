"""
Log data GCS: peristiwa objek terdeteksi dan rintangan di depan UGV. Tanpa Qt.

Log mencatat PERISTIWA, bukan setiap pesan (objek datang 5 Hz), agar tetap terbaca:

Objek (kunci = camera_id + ID track):
  terdeteksi     sekali per track, saat kelasnya sudah pasti (bukan uncertain/unknown)
                 atau setelah object_confirm_s walau masih uncertain. Track yang hilang
                 sebelum itu tidak dicatat (biasanya deteksi sesaat).
  kelas berubah  kelas pasti berganti (mis. civilian -> soldier). Perubahan ke uncertain
                 tidak dicatat.
  hilang         track tidak terlihat selama object_lost_s. Hanya dihitung selama data
                 objek SEGAR: saat link/perception timeout, track tidak dianggap hilang.
Rintangan (keluaran obstacle_ahead lewat gateway, MSG_OBSTACLE):
  terdeteksi     koridor depan berubah dari bersih/tidak diketahui menjadi ada rintangan.
  jarak berubah  selama ada rintangan, jarak terdekat berubah >= obstacle_step_m dari
                 jarak yang terakhir dicatat.
  bersih         tidak ada rintangan selama obstacle_clear_s (mencatat jarak terdekat
                 selama kejadian).
  tidak ada data obstacle_ahead tanpa data valid, gateway tidak menerima keluarannya, atau
                 GCS tidak menerima MSG_OBSTACLE. TIDAK sama dengan bersih.

Waktu di log = jam laptop saat peristiwa dicatat. Setiap peristiwa juga dapat ditulis ke
file CSV (CsvLog).
"""
import csv
from dataclasses import dataclass
from datetime import datetime
import math
import os
from typing import Dict, List, Optional, Tuple

from . import protocol as proto

KIND_OBJECT = 'OBJEK'
KIND_OBSTACLE = 'RINTANGAN'
LEVEL_INFO, LEVEL_ALERT, LEVEL_MUTED = 'info', 'alert', 'muted'
UNSETTLED = frozenset({'uncertain', 'unknown', ''})
OBST_UNKNOWN = 'unknown'          # keadaan log untuk NO_DATA / STALE / timeout GCS
CSV_COLUMNS = ('waktu_laptop', 'jenis', 'peristiwa', 'kamera', 'id', 'kelas', 'confidence',
               'x_m', 'y_m', 'jarak_m', 'keterangan')


@dataclass
class LogEntry:
    wall: float                       # time.time() laptop saat dicatat
    kind: str                         # KIND_*
    event: str
    camera_id: str = ''
    obj_id: Optional[int] = None
    cls: str = ''
    confidence: float = math.nan
    x: float = math.nan
    y: float = math.nan
    distance: float = math.nan
    note: str = ''
    level: str = LEVEL_INFO

    def time_text(self) -> str:
        return datetime.fromtimestamp(self.wall).strftime('%H:%M:%S')


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    obj: proto.ObjectInfo
    logged: bool = False
    logged_cls: str = ''


def _obj_entry(wall, event, o: proto.ObjectInfo, note='', level=LEVEL_INFO) -> LogEntry:
    return LogEntry(wall, KIND_OBJECT, event, o.camera_id, o.id, o.cls, o.confidence,
                    o.x if o.position_valid else math.nan,
                    o.y if o.position_valid else math.nan,
                    o.distance if o.position_valid else math.nan, note, level)


class DataLog:
    """Pengubah aliran data (objek, rintangan) menjadi peristiwa log."""

    def __init__(self, cfg: dict):
        self.confirm_s = float(cfg['object_confirm_s'])
        self.lost_s = float(cfg['object_lost_s'])
        self.step_m = float(cfg['obstacle_step_m'])
        self.clear_s = float(cfg['obstacle_clear_s'])
        self.tracks: Dict[Tuple[str, int], _Track] = {}
        self._objects_fresh = False
        self.obst_state: Optional[str] = None      # None | 'clear' | 'obstacle' | unknown
        self.obst_logged_dist = math.nan
        self.obst_min = math.nan
        self.obst_clear_since: Optional[float] = None
        self.obst_reasons = set()                 # penyebab 'tidak ada data' episode ini

    # ---------------------------------------------------------------- objek
    def update_objects(self, objects: List[proto.ObjectInfo], fresh: bool, now: float,
                       wall: float) -> List[LogEntry]:
        """Panggil berkala (mis. tiap refresh UI) dengan objek terbaru dan kesegarannya."""
        out: List[LogEntry] = []
        if not fresh:
            self._objects_fresh = False
            return out
        if not self._objects_fresh:
            # Data kembali segar setelah timeout: jangan anggap track hilang karena jeda.
            for tr in self.tracks.values():
                tr.last_seen = now
            self._objects_fresh = True
        for o in objects:
            key = (o.camera_id, int(o.id))
            tr = self.tracks.get(key)
            if tr is None:
                tr = self.tracks[key] = _Track(now, now, o)
            tr.last_seen, tr.obj = now, o
            settled = o.cls not in UNSETTLED
            if not tr.logged:
                if settled or now - tr.first_seen >= self.confirm_s:
                    tr.logged, tr.logged_cls = True, o.cls
                    out.append(_obj_entry(wall, 'terdeteksi', o,
                                          level=LEVEL_ALERT if o.cls == 'soldier'
                                          else LEVEL_INFO))
            elif settled and o.cls != tr.logged_cls:
                out.append(_obj_entry(wall, 'kelas berubah', o,
                                      note=f'{tr.logged_cls} -> {o.cls}',
                                      level=LEVEL_ALERT if o.cls == 'soldier' else LEVEL_INFO))
                tr.logged_cls = o.cls
        for key in [k for k, tr in self.tracks.items() if now - tr.last_seen > self.lost_s]:
            tr = self.tracks.pop(key)
            if tr.logged:
                out.append(_obj_entry(wall, 'hilang', tr.obj,
                                      note=f'tidak terlihat {self.lost_s:g} s; data terakhir',
                                      level=LEVEL_MUTED))
        return out

    # ---------------------------------------------------------------- rintangan
    def on_obstacle(self, msg: proto.ObstacleMsg, now: float, wall: float) -> List[LogEntry]:
        """Panggil untuk setiap MSG_OBSTACLE yang diterima."""
        if msg.state == proto.OBST_OBSTACLE:
            return self._obstacle(msg.distance, wall)
        if msg.state == proto.OBST_CLEAR:
            return self._clear(now, wall)
        reason = ('obstacle_ahead tidak punya data valid (LiDAR / TF)'
                  if msg.state == proto.OBST_NO_DATA
                  else 'gateway tidak menerima keluaran obstacle_ahead (node mati?)')
        return self._unknown(reason, wall)

    def on_obstacle_timeout(self, wall: float) -> List[LogEntry]:
        """Panggil bila GCS tidak menerima MSG_OBSTACLE dalam batas waktu."""
        return self._unknown('tidak ada pesan rintangan dari UGV (link / gateway)', wall)

    def _entry(self, wall, event, distance=math.nan, note='', level=LEVEL_INFO):
        return LogEntry(wall, KIND_OBSTACLE, event, distance=distance, note=note,
                        level=level)

    def _obstacle(self, dist, wall):
        self.obst_clear_since = None
        if self.obst_state != 'obstacle':
            self.obst_state = 'obstacle'
            self.obst_reasons = set()
            self.obst_logged_dist = self.obst_min = dist
            return [self._entry(wall, 'terdeteksi', dist, 'di koridor depan', LEVEL_ALERT)]
        if math.isfinite(dist):
            if not math.isfinite(self.obst_min) or dist < self.obst_min:
                self.obst_min = dist
            if (not math.isfinite(self.obst_logged_dist)
                    or abs(dist - self.obst_logged_dist) >= self.step_m):
                trend = ('' if not math.isfinite(self.obst_logged_dist) else
                         'mendekat' if dist < self.obst_logged_dist else 'menjauh')
                self.obst_logged_dist = dist
                return [self._entry(wall, 'jarak berubah', dist, trend, LEVEL_ALERT)]
        return []

    def _clear(self, now, wall):
        if self.obst_state == 'clear':
            return []
        if self.obst_state is None:
            self.obst_state = 'clear'
            return [self._entry(wall, 'bersih', note='obstacle detection aktif')]
        # Setelah rintangan ATAU setelah 'tidak ada data': harus CLEAR terus-menerus
        # selama clear_s. Data yang putus-sambung tetap satu episode 'tidak ada data'
        # (tidak membanjiri log dengan pasangan 'tidak ada data' / 'bersih').
        if self.obst_clear_since is None:
            self.obst_clear_since = now
        if now - self.obst_clear_since < self.clear_s:
            return []
        if self.obst_state == 'obstacle':
            note = (f'jarak terdekat selama kejadian {self.obst_min:.2f} m'
                    if math.isfinite(self.obst_min) else '')
        else:
            note = 'data kembali'
        self.obst_state, self.obst_clear_since, self.obst_reasons = 'clear', None, set()
        return [self._entry(wall, 'bersih', note=note)]

    def _unknown(self, reason, wall):
        self.obst_clear_since = None
        if self.obst_state == OBST_UNKNOWN and reason in self.obst_reasons:
            return []
        self.obst_state = OBST_UNKNOWN
        self.obst_reasons.add(reason)
        return [self._entry(wall, 'tidak ada data', note=f'{reason}; JANGAN dianggap bersih',
                            level=LEVEL_MUTED)]


class CsvLog:
    """Menulis LogEntry ke file CSV (satu file per sesi dashboard), dibuka saat pertama dipakai."""

    def __init__(self, directory: str):
        self.directory = os.path.expanduser(directory) if directory else ''
        self.path = ''
        self.error = ''
        self._file = None
        self._writer = None
        self._closed = False

    @property
    def enabled(self) -> bool:
        return bool(self.directory) and not self.error and not self._closed

    def write(self, entries: List[LogEntry]):
        if not entries or not self.enabled:
            return
        try:
            if self._file is None:
                os.makedirs(self.directory, exist_ok=True)
                name = datetime.now().strftime('gcs_log_%Y%m%d_%H%M%S.csv')
                self.path = os.path.join(self.directory, name)
                self._file = open(self.path, 'w', newline='', encoding='utf-8')
                self._writer = csv.writer(self._file)
                self._writer.writerow(CSV_COLUMNS)
            for e in entries:
                self._writer.writerow((
                    datetime.fromtimestamp(e.wall).isoformat(timespec='milliseconds'),
                    e.kind, e.event, e.camera_id, '' if e.obj_id is None else e.obj_id,
                    e.cls, _num(e.confidence, 3), _num(e.x), _num(e.y), _num(e.distance),
                    e.note))
            self._file.flush()
        except OSError as err:
            self.error = f'CSV tidak bisa ditulis ({self.directory}): {err}'
            self.close()

    def close(self):
        """Tutup file; penulisan berikutnya diabaikan (tidak membuka file baru)."""
        self._closed = True
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
        self._file = self._writer = None


def _num(v, nd=2) -> str:
    return f'{v:.{nd}f}' if v is not None and math.isfinite(v) else ''
