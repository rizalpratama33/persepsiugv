"""
State dashboard dan aturan peringatan. Tanpa Qt.

Semua timeout memakai waktu TERIMA lokal (monotonic laptop). Stamp UGV hanya
ditampilkan, tidak pernah dikurangkan dengan jam laptop (jam keduanya tidak disinkronkan).
"""
from collections import deque
import math
from typing import Dict, List, Optional, Tuple

from . import protocol as proto

ERROR, WARN, INFO = 'error', 'warn', 'info'
QUALITY_WINDOW_S = 10.0
RECENT_KEYS = ('crc_error', 'decode_errors', 'version_mismatch')


class GcsState:

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.t = cfg['timeouts']
        self.disp = cfg['display']
        self.cam_cfg = {c['camera_id']: c for c in cfg['cameras']}
        self.objects: Optional[proto.ObjectsMsg] = None
        self.objects_rx = None
        self.map = None
        self.map_rx = None
        self.status: Optional[proto.StatusMsg] = None
        self.status_rx = None
        self.status_stamp_ns = None
        self.obstacle: Optional[proto.ObstacleMsg] = None
        self.obstacle_rx = None
        self.stream_info: Dict[str, Tuple[proto.StreamInfoMsg, float]] = {}
        self.last_rx = None
        self.first_rx = None
        self._hist = deque()      # (t, {stat: nilai kumulatif}) untuk jendela QUALITY_WINDOW_S

    def on_message(self, msg_type: int, obj, rx: float, stamp_ns: int):
        self.last_rx = rx
        if self.first_rx is None:
            self.first_rx = rx
        if msg_type == proto.MSG_OBJECTS:
            self.objects, self.objects_rx = obj, rx
        elif msg_type == proto.MSG_MAP:
            self.map, self.map_rx = obj, rx
        elif msg_type == proto.MSG_STATUS:
            self.status, self.status_rx, self.status_stamp_ns = obj, rx, stamp_ns
        elif msg_type == proto.MSG_STREAM_INFO:
            self.stream_info[obj.camera_id] = (obj, rx)
        elif msg_type == proto.MSG_OBSTACLE:
            self.obstacle, self.obstacle_rx = obj, rx

    # ---------------------------------------------------------------- turunan
    @staticmethod
    def _age(rx, now):
        return math.inf if rx is None else now - rx

    def link_up(self, now: float) -> bool:
        return self._age(self.last_rx, now) <= self.t['link_s']

    def objects_fresh(self, now) -> bool:
        return self._age(self.objects_rx, now) <= self.t['perception_s']

    def map_fresh(self, now) -> bool:
        return self._age(self.map_rx, now) <= self.t['map_s']

    def obstacle_fresh(self, now) -> bool:
        return self._age(self.obstacle_rx, now) <= self.t['obstacle_s']

    def status_fresh(self, now) -> bool:
        return self._age(self.status_rx, now) <= self.t['status_s']

    def stream_info_fresh(self, cam: str, now) -> Optional[proto.StreamInfoMsg]:
        entry = self.stream_info.get(cam)
        if entry is None or now - entry[1] > self.t['stream_info_s']:
            return None
        return entry[0]

    def link_quality(self, stats: dict, now: float) -> dict:
        """
        Kualitas link dalam QUALITY_WINDOW_S terakhir (bukan kumulatif sejak start).

        loss_percent: pesan hilang (dari celah seq) / (diterima + hilang), None bila kosong.
        crc_error, decode_errors, version_mismatch: jumlah kejadian dalam jendela.
        """
        keys = ('messages', 'lost') + RECENT_KEYS
        self._hist.append((now, {k: stats.get(k, 0) for k in keys}))
        while self._hist and now - self._hist[0][0] > QUALITY_WINDOW_S:
            self._hist.popleft()
        first = self._hist[0][1]
        d = {k: stats.get(k, 0) - first[k] for k in keys}
        total = d['messages'] + d['lost']
        out = {k: d[k] for k in RECENT_KEYS}
        out['loss_percent'] = None if total <= 0 else 100.0 * d['lost'] / total
        return out

    # ---------------------------------------------------------------- peringatan
    def warnings(self, now: float, net: dict, video: Dict[str, dict],
                 quality: dict) -> List[Tuple[str, str]]:
        """
        Daftar (level, teks) yang sedang aktif.

        net     = DataReceiver.stats() (+ 'error' bila socket gagal)
        video   = camera_id -> {'error': str, 'last_frame_age': detik atau inf}
        quality = link_quality(): kejadian dalam jendela waktu terakhir
        """
        loss_percent = quality.get('loss_percent')
        win = f'{QUALITY_WINDOW_S:g} s terakhir'
        out = []
        port = self.cfg['network']['data_port']
        if net.get('error'):
            out.append((ERROR, f'Penerima data tidak jalan: {net["error"]}'))
        if self.last_rx is None:
            out.append((ERROR, f'Belum ada data dari UGV (UDP port {port}). Periksa IP '
                               'tujuan gateway, jaringan, dan firewall laptop.'))
        elif not self.link_up(now):
            out.append((ERROR, f'Koneksi UGV terputus: tidak ada data selama '
                               f'{now - self.last_rx:.1f} s'))
        if quality.get('version_mismatch'):
            out.append((ERROR, f'Versi protokol tidak cocok: UGV v{net.get("last_version_seen")}'
                               f', GCS v{proto.VERSION}; data UGV diabaikan'))
        if quality.get('crc_error') or quality.get('decode_errors'):
            last = f' ({net["last_decode_error"]})' if quality.get('decode_errors') else ''
            out.append((WARN, f'Data rusak/tidak valid dibuang ({win}): CRC '
                              f'{quality.get("crc_error", 0)}, decode '
                              f'{quality.get("decode_errors", 0)}{last}'))
        if loss_percent is not None and loss_percent >= self.disp['packet_loss_warn_percent']:
            out.append((WARN, f'Kehilangan paket data {loss_percent:.1f} % ({win})'))

        if self.last_rx is not None:
            if not self.objects_fresh(now):
                out.append((WARN, 'Data perception (objek) timeout: '
                                  f'{self._fmt_age(self.objects_rx, now)}'))
            if not self.disp.get('occupancy_grid', False):
                pass                                  # grid sengaja mati: tidak diperingatkan
            elif self.map_rx is None:
                out.append((INFO, 'Peta lokal belum pernah diterima'))
            elif not self.map_fresh(now):
                out.append((WARN, f'Peta lokal timeout: {self._fmt_age(self.map_rx, now)}'))
            if not self.status_fresh(now):
                out.append((WARN, f'Status UGV timeout: {self._fmt_age(self.status_rx, now)}'))
        out.extend(self._status_warnings(now))
        out.extend(self._camera_warnings(now, video))
        return out

    @staticmethod
    def _fmt_age(rx, now):
        return 'belum pernah diterima' if rx is None else f'{now - rx:.1f} s lalu'

    def _status_warnings(self, now):
        out = []
        st = self.status
        if st is None or not self.status_fresh(now):
            return out
        if st.mode == proto.MODE_ESTOP:
            out.append((ERROR, 'E-STOP aktif'))
        elif st.mode == proto.MODE_UNKNOWN:
            out.append((WARN, 'Mode UGV tidak diketahui (sumber mode tidak mengirim data)'))
        bad = [s for s in st.sensors if not s.ok]
        for s in bad:
            age = 'belum pernah ada data' if s.age_ms == proto.AGE_UNKNOWN else \
                f'data terakhir {s.age_ms / 1000:.1f} s lalu'
            out.append((ERROR, f'Sensor tidak normal: {s.name} ({age})'))
        if not st.sensors:
            out.append((WARN, 'Tidak ada sensor yang dipantau gateway'))
        if not math.isfinite(st.battery_percent):
            out.append((INFO, 'Persentase baterai tidak diketahui'))
        elif st.battery_percent <= self.disp['battery_warn_percent']:
            out.append((WARN, f'Baterai rendah: {st.battery_percent:.0f} %'))
        return out

    def _camera_warnings(self, now, video):
        out = []
        if self.objects is not None and self.objects_fresh(now):
            for c in self.objects.cameras:
                if c.state == proto.CAM_DETECTIONS_ONLY:
                    out.append((WARN, f'{c.camera_id}: posisi objek tidak tersedia '
                                      '(spatial estimation / LiDAR tidak mengirim)'))
                elif c.state == proto.CAM_STALE:
                    out.append((WARN, f'{c.camera_id}: data deteksi tidak tersedia'))
            n_bad = sum(1 for o in self.objects.objects if not o.position_valid)
            if n_bad:
                out.append((INFO, f'{n_bad} objek tanpa posisi valid'))
        errors = {}          # error video yang sama (mis. decoder tidak ada) digabung
        for cam, cc in self.cam_cfg.items():
            v = video.get(cam, {})
            info = self.stream_info_fresh(cam, now)
            if v.get('error'):
                errors.setdefault(v['error'], []).append(cam)
                continue
            if info is not None and proto.CODEC_NAMES.get(info.codec) != cc['codec']:
                out.append((ERROR, f'{cam}: UGV mengirim {proto.CODEC_NAMES.get(info.codec)}, '
                                   f'GCS dikonfigurasi {cc["codec"]}'))
            frame_age = v.get('last_frame_age', math.inf)
            if info is not None and frame_age > self.cfg['video']['frame_timeout_s']:
                out.append((ERROR, f'{cam}: UGV mengirim video tetapi tidak ada frame '
                                   'terdekode (jaringan/firewall/port?)'))
            elif info is None and math.isfinite(frame_age) and \
                    frame_age > self.cfg['video']['frame_timeout_s']:
                out.append((WARN, f'{cam}: video terhenti ({frame_age:.1f} s)'))
        for err, cams in errors.items():
            out.append((ERROR, f'{", ".join(cams)}: video tidak bisa diterima: {err}'))
        return out
