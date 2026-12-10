"""Widget dashboard GCS (PySide6). Hanya menggambar; data datang dari app.py."""
import math
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QPushButton, QSizePolicy, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from . import protocol as proto
from .datalog import KIND_OBSTACLE, LEVEL_ALERT, LEVEL_MUTED, LogEntry

CLASS_COLORS = {'soldier': QColor(230, 40, 40), 'civilian': QColor(60, 180, 70),
                'uncertain': QColor(255, 190, 0)}
DEFAULT_CLASS_COLOR = QColor(200, 200, 200)
LEVEL_COLORS = {'error': QColor(220, 60, 60), 'warn': QColor(235, 170, 30),
                'info': QColor(120, 170, 220)}
MODE_STYLE = {proto.MODE_MANUAL: ('MANUAL', '#2f7fd8'), proto.MODE_AUTO: ('AUTO', '#2fa860'),
              proto.MODE_ESTOP: ('E-STOP', '#d83030'),
              proto.MODE_UNKNOWN: ('TIDAK DIKETAHUI', '#7a7f85')}


def _fmt(v, nd=2):
    return '-' if v is None or not math.isfinite(v) else f'{v:.{nd}f}'


def rgb_to_qimage(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    arr = np.ascontiguousarray(rgb)
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


# ---------------------------------------------------------------- video
class VideoView(QWidget):
    clicked = Signal(str)

    def __init__(self, camera_id: str):
        super().__init__()
        self.camera_id = camera_id
        self.image: Optional[QImage] = None
        self.caption = camera_id
        self.live = False
        self.setMinimumSize(240, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, rgb: np.ndarray):
        self.image = rgb_to_qimage(rgb)
        self.update()

    def set_caption(self, text: str, live: bool):
        if text != self.caption or live != self.live:
            self.caption, self.live = text, live
            self.update()

    def mouseDoubleClickEvent(self, _ev):
        self.clicked.emit(self.camera_id)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(12, 14, 16))
        if self.image is not None:
            iw, ih = self.image.width(), self.image.height()
            s = min(self.width() / iw, self.height() / ih)
            w, h = iw * s, ih * s
            target = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(target, self.image)
            if not self.live:
                p.fillRect(target, QColor(0, 0, 0, 150))
        if not self.live:
            p.setPen(QColor(235, 90, 90))
            f = QFont()
            f.setPointSize(16)
            f.setBold(True)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'TIDAK ADA SINYAL')
        f = QFont()
        f.setPointSize(10)
        p.setFont(f)
        # Pojok kiri BAWAH: pojok kiri atas frame sudah berisi teks overlay dari UGV.
        tw = p.fontMetrics().horizontalAdvance(self.caption) + 12
        y0 = self.height() - 28
        p.fillRect(QRectF(6, y0, tw, 22), QColor(0, 0, 0, 170))
        p.setPen(QColor(120, 220, 140) if self.live else QColor(235, 120, 120))
        p.drawText(QRectF(12, y0, tw, 22), Qt.AlignmentFlag.AlignVCenter, self.caption)
        p.end()


class VideoPanel(QWidget):
    """Pemilihan kamera + tampilan tunggal atau 2x2."""

    def __init__(self, camera_ids: List[str], default_camera: str):
        super().__init__()
        self.views: Dict[str, VideoView] = {c: VideoView(c) for c in camera_ids}
        self.current = default_camera if default_camera in self.views else camera_ids[0]
        self.grid_mode = False
        bar = QHBoxLayout()
        bar.addWidget(QLabel('Kamera:'))
        self.group = QButtonGroup(self)
        self.buttons = {}
        for cam in camera_ids:
            b = QPushButton(cam)
            b.setCheckable(True)
            b.setMinimumHeight(30)
            b.clicked.connect(lambda _c=False, c=cam: self.select(c))
            self.group.addButton(b)
            self.buttons[cam] = b
            bar.addWidget(b)
        self.grid_btn = QPushButton('Semua (2x2)')
        self.grid_btn.setCheckable(True)
        self.grid_btn.setMinimumHeight(30)
        self.grid_btn.clicked.connect(lambda _c=False: self.select(None))
        self.group.addButton(self.grid_btn)
        bar.addWidget(self.grid_btn)
        bar.addStretch(1)
        self.conn = QLabel('')
        bar.addWidget(self.conn)
        self.grid = QGridLayout()
        self.grid.setSpacing(4)
        for i, cam in enumerate(camera_ids):
            self.grid.addWidget(self.views[cam], i // 2, i % 2)
            self.views[cam].clicked.connect(self.select)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(bar)
        lay.addLayout(self.grid, 1)
        self.select(self.current)

    def select(self, cam: Optional[str]):
        self.grid_mode = cam is None
        if cam is not None:
            self.current = cam
            self.buttons[cam].setChecked(True)
        else:
            self.grid_btn.setChecked(True)
        for c, v in self.views.items():
            v.setVisible(self.grid_mode or c == self.current)

    def set_frame(self, cam: str, rgb):
        v = self.views.get(cam)
        if v is not None and v.isVisible():
            v.set_frame(rgb)
        elif v is not None:
            v.image = None      # tidak tampil: buang frame, tampilkan frame baru saat dipilih

    def set_status(self, cam: str, caption: str, live: bool):
        self.views[cam].set_caption(caption, live)


# ---------------------------------------------------------------- peta
class MapView(QWidget):
    """
    Peta lokal: +X depan ke atas, +Y kiri ke kiri, UGV di tengah (0, 0).

    Objek digambar hanya sebagai simbol berwarna kelas + jarak (tanpa ID/kelas/kamera
    dalam teks); rincian objek ada di log data. Rintangan koridor depan tidak digambar di
    peta (hanya di log data). grid_enabled=False: hanya posisi objek, tanpa occupancy grid.
    """

    def __init__(self, range_m: float = 20.0, grid_enabled: bool = True):
        super().__init__()
        self.range_m = float(range_m)
        self.grid_enabled = bool(grid_enabled)
        self.map = None
        self.map_img: Optional[QImage] = None
        self.map_note = 'Peta belum diterima'
        self.map_ok = False
        self.objects: List[proto.ObjectInfo] = []
        self.setMinimumSize(300, 300)
        self.setToolTip('Gulir mouse untuk zoom; klik ganda untuk kembali ke jangkauan awal')
        self._default_range = self.range_m

    def set_map(self, m):
        self.map = m
        self.map_img = rgb_to_qimage(m.rgb)
        self.update()

    def set_state(self, objects, map_ok: bool, map_note: str):
        self.objects, self.map_ok, self.map_note = objects, map_ok, map_note
        self.update()

    def wheelEvent(self, ev):
        f = 0.85 if ev.angleDelta().y() > 0 else 1 / 0.85
        self.range_m = min(max(self.range_m * f, 3.0), 150.0)
        self.update()

    def mouseDoubleClickEvent(self, _ev):
        self.range_m = self._default_range
        self.update()

    def _to_screen(self, x, y, cx, cy, s):
        return QPointF(cx - y * s, cy - x * s)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor(40, 44, 48))
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        s = min(w, h) / (2.0 * self.range_m)
        if self.grid_enabled and self.map is not None and self.map_img is not None:
            m = self.map
            target = QRectF(cx - m.y_max * s, cy - m.x_max * s, m.height * m.resolution * s,
                            m.width * m.resolution * s)
            p.setOpacity(1.0 if self.map_ok else 0.35)
            p.drawImage(target, self.map_img)
            p.setOpacity(1.0)
        step = 5.0 if self.range_m <= 30 else (10.0 if self.range_m <= 80 else 25.0)
        p.setPen(QPen(QColor(35, 110, 210, 220), 1, Qt.PenStyle.DashLine))
        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        r = step
        while r <= self.range_m * 1.5:
            p.drawEllipse(QPointF(cx, cy), r * s, r * s)
            p.drawText(QPointF(cx + 3, cy - r * s - 3), f'{r:g} m')
            r += step
        p.setPen(QPen(QColor(35, 110, 210, 240), 1))
        p.drawLine(QPointF(cx, cy), QPointF(cx, 4))
        p.drawLine(QPointF(cx, cy), QPointF(4, cy))
        p.drawText(QPointF(cx + 4, 14), '+X depan')
        p.drawText(QPointF(6, cy - 4), '+Y kiri')
        tri = QPolygonF([QPointF(cx, cy - 11), QPointF(cx - 7, cy + 7), QPointF(cx + 7, cy + 7)])
        p.setPen(QPen(QColor(255, 255, 255), 1.5))
        p.setBrush(QBrush(QColor(40, 140, 255)))
        p.drawPolygon(tri)
        f.setPointSize(9)
        p.setFont(f)
        for o in self.objects:
            if not o.position_valid:
                continue
            pt = self._to_screen(o.x, o.y, cx, cy, s)
            color = CLASS_COLORS.get(o.cls, DEFAULT_CLASS_COLOR)
            p.setPen(QPen(QColor(0, 0, 0), 1.5))
            p.setBrush(QBrush(color))
            p.drawRect(QRectF(pt.x() - 6, pt.y() - 6, 12, 12))
            label = f'{o.distance:.1f} m'
            tw = p.fontMetrics().horizontalAdvance(label) + 8
            box = QRectF(pt.x() + 9, pt.y() - 9, tw, 18)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(0, 0, 0, 150)))
            p.drawRect(box)
            p.setPen(QColor(235, 235, 235))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
        f.setPointSize(8)
        p.setFont(f)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(0, 0, 0, 160)))
        p.drawRoundedRect(QRectF(4, 4, 84, 50), 4, 4)
        for i, name in enumerate(('soldier', 'civilian', 'uncertain')):
            y0 = 8 + 15 * i
            p.setPen(QPen(QColor(0, 0, 0), 1))
            p.setBrush(QBrush(CLASS_COLORS[name]))
            p.drawRect(QRectF(8, y0, 10, 10))
            p.setPen(QColor(220, 220, 220))
            p.drawText(QPointF(23, y0 + 9), name)
        p.setPen(QColor(230, 230, 230) if self.map_ok else QColor(240, 170, 60))
        p.drawText(QRectF(8, h - 40, w - 16, 18), Qt.AlignmentFlag.AlignLeft, self.map_note)
        x0 = 8
        grid_legend = (('bebas', QColor(236, 240, 236)), ('terisi', QColor(24, 30, 34)),
                       ('tidak diketahui', QColor(150, 156, 160)))
        for name, col in (grid_legend if self.grid_enabled else ()):
            p.fillRect(QRectF(x0, h - 18, 12, 12), col)
            p.setPen(QColor(220, 220, 220))
            p.drawText(QPointF(x0 + 16, h - 8), name)
            x0 += 22 + p.fontMetrics().horizontalAdvance(name)
        p.drawText(QRectF(0, h - 18, w - 8, 14), Qt.AlignmentFlag.AlignRight,
                   f'jangkauan {self.range_m:.0f} m (gulir untuk zoom)')
        p.end()


# ---------------------------------------------------------------- log data
class DataLogPanel(QWidget):
    """Log peristiwa: objek terdeteksi + rintangan di depan UGV (terbaru di atas)."""

    HEADERS = ('Waktu', 'Jenis', 'Peristiwa', 'Kamera', 'ID', 'Kelas', 'Conf', 'Jarak (m)',
               'Keterangan')

    def __init__(self, max_rows: int = 500):
        super().__init__()
        self.max_rows = int(max_rows)
        self.title = QLabel('Log data')
        self.title.setStyleSheet('font-weight: bold')
        self.summary = QLabel('-')
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.table = QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(22)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        head = self.table.horizontalHeader()
        for i in range(len(self.HEADERS) - 1):
            head.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(len(self.HEADERS) - 1, QHeaderView.ResizeMode.Stretch)
        self.footer = QLabel('')
        self.footer.setStyleSheet('color: #9aa4ad')
        top = QHBoxLayout()
        top.addWidget(self.title)
        top.addSpacing(12)
        top.addWidget(self.summary, 1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(top)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.footer)

    def set_summary(self, html: str):
        if html != self.summary.text():
            self.summary.setText(html)

    def set_footer(self, text: str, error: bool = False):
        self.footer.setText(text)
        self.footer.setStyleSheet(f'color: {"#e05050" if error else "#9aa4ad"}')

    def add(self, entries: List[LogEntry]):
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for e in entries:
            self.table.insertRow(0)
            cells = (e.time_text(), e.kind, e.event, e.camera_id,
                     '' if e.obj_id is None else str(e.obj_id), e.cls,
                     '' if not math.isfinite(e.confidence) else f'{e.confidence:.2f}',
                     _fmt(e.distance), e.note)
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (4, 6, 7):
                    item.setTextAlignment(right)
                if e.level == LEVEL_MUTED:
                    item.setForeground(QColor(140, 146, 152))
                elif c == 5 and e.cls:
                    item.setForeground(CLASS_COLORS.get(e.cls, DEFAULT_CLASS_COLOR))
                elif c in (1, 2) and e.level == LEVEL_ALERT:
                    item.setForeground(QColor(255, 110, 110) if e.kind == KIND_OBSTACLE
                                       else CLASS_COLORS['soldier'])
                self.table.setItem(0, c, item)
        while self.table.rowCount() > self.max_rows:
            self.table.removeRow(self.table.rowCount() - 1)


# ---------------------------------------------------------------- baris status
class StatusLine(QLabel):
    """Satu baris: koneksi, mode, baterai, sensor, dan peringatan terberat (tooltip: semua)."""

    ORDER = {'error': 0, 'warn': 1, 'info': 2}

    def __init__(self):
        super().__init__('-')
        self.setTextFormat(Qt.TextFormat.RichText)
        self._last = None

    def update_line(self, link_up: bool, link_detail: str, st: Optional[proto.StatusMsg],
                    status_fresh: bool, warnings):
        parts = [f'<b style="color:{"#4cc070" if link_up else "#e05050"}">'
                 f'{"TERHUBUNG" if link_up else "TERPUTUS"}</b> ({link_detail})']
        if st is None or not status_fresh:
            parts.append('status UGV: tidak ada data')
        else:
            text, color = MODE_STYLE.get(st.mode, MODE_STYLE[proto.MODE_UNKNOWN])
            batt = (f'{st.battery_percent:.0f} %' if math.isfinite(st.battery_percent)
                    else 'tidak diketahui')
            sens = ('<span style="color:#4cc070">OK</span>' if st.sensors_ok
                    else '<span style="color:#e05050">TIDAK NORMAL</span>')
            parts.append(f'mode <b style="color:{color}">{text}</b>')
            parts.append(f'baterai {batt}')
            parts.append(f'sensor {sens}')
        items = sorted(warnings, key=lambda it: self.ORDER.get(it[0], 3))
        if items:
            level, text = items[0]
            col = LEVEL_COLORS.get(level, QColor(220, 220, 220)).name()
            more = f' (+{len(items) - 1} lainnya)' if len(items) > 1 else ''
            parts.append(f'<span style="color:{col}">&#9888; {_esc(text)}</span>{more}')
        else:
            parts.append('tidak ada peringatan')
        html = '&nbsp;&nbsp;|&nbsp;&nbsp;'.join(parts)
        if (html, items) == self._last:
            return
        self._last = (html, items)
        self.setText(html)
        self.setToolTip('\n'.join(f'[{lv.upper()}] {t}' for lv, t in items)
                        or 'Tidak ada peringatan')


def _esc(text: str) -> str:
    return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
