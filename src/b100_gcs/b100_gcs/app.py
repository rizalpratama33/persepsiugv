"""
Dashboard GCS (PySide6) tampilan sederhana.

  kiri atas   video kamera dengan bounding box (overlay dari UGV)
  kanan atas  peta lokal 2D; objek = simbol warna kelas + jarak
  bawah       log data: objek terdeteksi + rintangan di depan UGV (peristiwa, juga CSV)
  baris bawah koneksi, mode, baterai, sensor, peringatan terberat (tooltip: semua)

Thread:
  GUI (utama)         menggambar; timer UI (display.ui_refresh_hz) memperbarui panel
  gcs-data-rx         UDP data: reassembly, decode, dekompresi + render peta
  GStreamer (per cam) udpsrc -> jitterbuffer -> depay -> decoder -> appsink
Data dari thread lain masuk lewat sinyal Qt (queued), sehingga GUI tidak pernah
menunggu jaringan atau decoder.

Pemakaian:
  ros2 run b100_gcs gcs_dashboard [--config path/gcs.yaml]
  ros2 launch b100_gcs gcs.launch.py
Tidak membutuhkan rclpy / DDS: semua data datang lewat UDP dari b100_gcs_gateway.
"""
import argparse
import math
import sys
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QMainWindow, QSplitter

from . import protocol as proto
from .config import ConfigError, load_config
from .datalog import CsvLog, DataLog
from .net_receiver import DataReceiver
from .state import GcsState
from .video_receiver import VideoReceiver
from .widgets import CLASS_COLORS, DataLogPanel, MapView, StatusLine, VideoPanel


class MainWindow(QMainWindow):

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.state = GcsState(cfg)
        disp, net, vid = cfg['display'], cfg['network'], cfg['video']
        self.setWindowTitle(disp['window_title'])
        cams = [c['camera_id'] for c in cfg['cameras']]
        self.video = VideoPanel(cams, disp['default_camera'])
        self.map = MapView(disp['map_range_m'], disp['occupancy_grid'])
        lg = cfg['logging']
        self.datalog = DataLog(lg)
        self.csv = CsvLog(lg['csv_dir'])
        self.logview = DataLogPanel(lg['max_rows'])
        self.statusline = StatusLine()
        self.statusBar().addWidget(self.statusline, 1)

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.video)
        top.addWidget(self.map)
        top.setSizes([900, 560])
        root = QSplitter(Qt.Orientation.Vertical)
        root.addWidget(top)
        root.addWidget(self.logview)
        root.setSizes([600, 280])
        self.setCentralWidget(root)

        self.net_error = ''
        self.data = DataReceiver(net['bind_address'], net['data_port'],
                                 net['recv_buffer_bytes'], net['reassembly_timeout_s'])
        self.data.message.connect(self._on_message)
        self.data.failed.connect(self._on_net_failed)
        try:
            self.data.start()
        except OSError as err:
            self.net_error = f'tidak bisa membuka UDP {net["bind_address"]}:' \
                             f'{net["data_port"]}: {err}'
        self.receivers = {}
        for c in cfg['cameras']:
            rx = VideoReceiver(c['camera_id'], c['port'], c['codec'], vid['decoder'],
                               net['bind_address'], vid['jitter_latency_ms'],
                               vid['restart_backoff_s'])
            rx.frame.connect(self.video.set_frame)
            rx.start()
            self.receivers[c['camera_id']] = rx

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self.refresh)
        self.ui_timer.start(int(1000 / disp['ui_refresh_hz']))
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll_video)
        self.poll_timer.start(500)
        self.refresh()

    # ---------------------------------------------------------------- data masuk
    def _on_message(self, msg_type, obj, rx, stamp_ns):
        self.state.on_message(msg_type, obj, rx, stamp_ns)
        if msg_type == proto.MSG_MAP and self.cfg['display']['occupancy_grid']:
            self.map.set_map(obj)
        elif msg_type == proto.MSG_OBSTACLE:
            self._log(self.datalog.on_obstacle(obj, rx, time.time()))

    def _log(self, entries):
        if entries:
            self.logview.add(entries)
            self.csv.write(entries)

    def _on_net_failed(self, why):
        self.net_error = why

    def _poll_video(self):
        for rx in self.receivers.values():
            rx.poll()

    # ---------------------------------------------------------------- tampilan
    def refresh(self):
        now = time.monotonic()
        st = self.state
        net = self.data.stats()
        net['error'] = self.net_error
        quality = st.link_quality(net, now)
        loss = quality['loss_percent']
        video = {}
        for cam, rx in self.receivers.items():
            age = math.inf if rx.last_frame is None else now - rx.last_frame
            fps = rx.fps(now)
            live = age <= self.cfg['video']['frame_timeout_s']
            info = st.stream_info_fresh(cam, now)
            w, h = rx.size
            parts = [cam, f'{fps:.1f} fps' if live else 'tidak ada frame']
            if live:
                parts.append(f'{w}x{h}')
            if info is not None:
                parts.append(f'UGV {info.encoder}/{proto.CODEC_NAMES.get(info.codec, "?")} '
                             f'{info.fps:g} fps')
            if rx.error:
                parts.append('decoder error')
            self.video.set_status(cam, '  |  '.join(parts), live)
            video[cam] = {'error': rx.error, 'last_frame_age': age}
        n_live = sum(1 for v in video.values() if v['last_frame_age'] <=
                     self.cfg['video']['frame_timeout_s'])
        self.video.conn.setText(f'video aktif: {n_live}/{len(video)}')

        up = st.link_up(now)
        last = 'belum ada data' if st.last_rx is None else f'data {now - st.last_rx:.1f} s lalu'
        loss_txt = '' if loss is None else f', paket hilang {loss:.1f} %'
        self.statusline.update_line(up, last + loss_txt, st.status, st.status_fresh(now),
                                    st.warnings(now, net, video, quality))

        wall = time.time()
        fresh = st.objects is not None and st.objects_fresh(now)
        objs = st.objects.objects if fresh else []
        self._log(self.datalog.update_objects(objs, fresh, now, wall))
        if st.obstacle_rx is not None and not st.obstacle_fresh(now):
            self._log(self.datalog.on_obstacle_timeout(wall))
        elif st.obstacle_rx is None and st.first_rx is not None \
                and now - st.first_rx > self.cfg['timeouts']['obstacle_s']:
            self._log(self.datalog.on_obstacle_timeout(wall))
        self.logview.set_summary(self._summary(st, objs, fresh, now))
        if self.csv.error:
            self.logview.set_footer(self.csv.error, error=True)
        elif self.csv.path:
            self.logview.set_footer(f'CSV: {self.csv.path}')
        elif not self.csv.directory:
            self.logview.set_footer('CSV mati (logging.csv_dir kosong); log hanya di layar')
        else:
            self.logview.set_footer(f'CSV akan ditulis ke {self.csv.directory} saat ada '
                                    'peristiwa pertama')

        m = st.map
        if not self.cfg['display']['occupancy_grid']:
            n_pos = sum(1 for o in objs if o.position_valid)
            map_note, map_ok = f'Posisi objek: {n_pos} (occupancy grid mati)', True
        elif m is None:
            map_note, map_ok = 'Peta belum diterima', False
        else:
            map_ok = st.map_fresh(now)
            map_note = (f'Peta {m.width}x{m.height} sel @ {m.resolution:g} m, '
                        f'{now - st.map_rx:.1f} s lalu'
                        + ('' if map_ok else ' (TIMEOUT, peta lama dipudarkan)'))
        self.map.set_state(objs, map_ok, map_note)

    def _summary(self, st, objs, fresh, now) -> str:
        if st.objects is None:
            obj_txt = 'objek: belum ada data'
        elif not fresh:
            obj_txt = '<span style="color:#e0a030">objek: data timeout</span>'
        else:
            counts = {}
            for o in objs:
                counts[o.cls] = counts.get(o.cls, 0) + 1
            parts = [f'<span style="color:{_class_hex(c)}">{c} {n}</span>'
                     for c, n in sorted(counts.items())]
            obj_txt = f'objek: {len(objs)}' + (f' ({", ".join(parts)})' if parts else '')
        ob = st.obstacle
        if ob is None or not st.obstacle_fresh(now):
            obst_txt = '<span style="color:#9aa4ad">rintangan depan: tidak ada data</span>'
        elif ob.state == proto.OBST_OBSTACLE:
            d = f'{ob.distance:.1f} m' if math.isfinite(ob.distance) else 'jarak ?'
            obst_txt = f'<b style="color:#ff6e6e">rintangan depan: {d}</b>'
        elif ob.state == proto.OBST_CLEAR:
            obst_txt = '<span style="color:#4cc070">rintangan depan: bersih</span>'
        else:
            obst_txt = '<span style="color:#9aa4ad">rintangan depan: tidak ada data</span>'
        return f'Saat ini: {obj_txt}&nbsp;&nbsp;|&nbsp;&nbsp;{obst_txt}'

    def closeEvent(self, ev):
        self.ui_timer.stop()
        self.poll_timer.stop()
        for rx in self.receivers.values():
            rx.stop()
        self.data.stop()
        self.csv.close()
        super().closeEvent(ev)


def _class_hex(cls: str) -> str:
    return CLASS_COLORS[cls].name() if cls in CLASS_COLORS else '#cccccc'


def _dark_palette(app: QApplication):
    app.setStyle('Fusion')
    pal = QPalette()
    base, text = QColor(30, 33, 36), QColor(225, 228, 230)
    for role, color in ((QPalette.ColorRole.Window, QColor(37, 40, 44)),
                        (QPalette.ColorRole.WindowText, text),
                        (QPalette.ColorRole.Base, base),
                        (QPalette.ColorRole.AlternateBase, QColor(42, 46, 50)),
                        (QPalette.ColorRole.Text, text),
                        (QPalette.ColorRole.Button, QColor(50, 54, 58)),
                        (QPalette.ColorRole.ButtonText, text),
                        (QPalette.ColorRole.Highlight, QColor(40, 120, 220)),
                        (QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))):
        pal.setColor(role, color)
    app.setPalette(pal)


def main(argv=None):
    parser = argparse.ArgumentParser(description='B100 Ground Control Station dashboard')
    parser.add_argument('--config', default='', help='path gcs.yaml (default: share b100_gcs)')
    parser.add_argument('--screenshot', default='', help='simpan tangkapan jendela (PNG) saat '
                                                         'keluar; untuk uji tanpa layar')
    parser.add_argument('--run-seconds', type=float, default=0.0,
                        help='keluar otomatis setelah N detik (0 = tidak)')
    args, _ros_args = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    try:
        cfg = load_config(args.config)
    except ConfigError as err:
        print(f'[gcs_dashboard] konfigurasi tidak valid: {err}', file=sys.stderr)
        return 1
    app = QApplication(sys.argv[:1])
    _dark_palette(app)
    win = MainWindow(cfg)
    win.resize(1500, 940)
    win.show()
    if args.run_seconds > 0:
        def _finish():
            if args.screenshot:
                win.grab().save(args.screenshot)
            win.close()
        QTimer.singleShot(int(args.run_seconds * 1000), _finish)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
