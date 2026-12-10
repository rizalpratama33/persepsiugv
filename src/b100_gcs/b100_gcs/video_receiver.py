"""
Penerima video per kamera: RTP H.264/H.265 di UDP -> decode -> frame RGB.

Pipeline GStreamer berjalan di thread streaming-nya sendiri; appsink menyimpan hanya
frame terbaru (drop=true, max-buffers=1) sehingga GUI yang lambat tidak menumpuk
latensi. rtpjitterbuffer membuang paket terlambat; decoder pulih pada IDR berikutnya
setelah paket hilang. GCS TIDAK menggambar ulang deteksi: overlay sudah di video.
"""
import threading
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QObject, Signal

_GST = None

DEPAY = {'h264': ('H264', 'rtph264depay', 'h264parse'),
         'h265': ('H265', 'rtph265depay', 'h265parse')}
DECODERS = {'nvcodec': {'h264': 'nvh264dec', 'h265': 'nvh265dec'},
            'libav': {'h264': 'avdec_h264', 'h265': 'avdec_h265'}}
AUTO_ORDER = ('nvcodec', 'libav')
INSTALL_HINT = ('decoder H.264/H.265 GStreamer tidak ditemukan; pasang: sudo apt install '
                'gstreamer1.0-libav gstreamer1.0-plugins-bad')


def gst():
    global _GST
    if _GST is None:
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        _GST = Gst
    return _GST


def resolve_decoder(codec: str, decoder: str) -> str:
    """Nama elemen decoder; ValueError berisi petunjuk instalasi bila tidak ada."""
    g = gst()
    names = AUTO_ORDER if decoder == 'auto' else (decoder,)
    base = ['udpsrc', 'rtpjitterbuffer', DEPAY[codec][1], DEPAY[codec][2], 'videoconvert',
            'appsink']
    missing_all = []
    for name in names:
        elems = base + [DECODERS[name][codec]]
        missing = [e for e in elems if g.ElementFactory.find(e) is None]
        if not missing:
            return DECODERS[name][codec]
        missing_all.append(f'{name}: {missing}')
    raise ValueError(f'{INSTALL_HINT} ({"; ".join(missing_all)})')


def build_pipeline(codec: str, dec_elem: str, bind_address: str, port: int,
                   latency_ms: int) -> str:
    enc, depay, parse = DEPAY[codec]
    return (f'udpsrc address={bind_address} port={int(port)} buffer-size=2097152 '
            f'caps="application/x-rtp,media=video,clock-rate=90000,encoding-name={enc},'
            f'payload=96" ! rtpjitterbuffer latency={int(latency_ms)} drop-on-latency=true ! '
            f'{depay} ! {parse} ! {dec_elem} ! videoconvert ! video/x-raw,format=RGB ! '
            f'appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false')


class VideoReceiver(QObject):
    frame = Signal(str, object)        # camera_id, np.ndarray (H, W, 3) RGB

    def __init__(self, camera_id: str, port: int, codec: str, decoder: str,
                 bind_address: str = '0.0.0.0', latency_ms: int = 50,
                 restart_backoff_s: float = 2.0):
        super().__init__()
        self.camera_id, self.port, self.codec = camera_id, int(port), codec
        self.decoder_cfg = decoder
        self.bind_address = bind_address
        self.latency_ms = int(latency_ms)
        self.backoff = float(restart_backoff_s)
        self.pipeline = None
        self.dec_elem = ''
        self.error = ''                 # error terakhir (decoder tidak ada, pipeline gagal)
        self.retry_at = 0.0
        self._lock = threading.Lock()
        self._times = []                # waktu frame (monotonic) untuk FPS
        self.last_frame: Optional[float] = None
        self.frames_total = 0
        self.size = (0, 0)

    def start(self):
        try:
            self.dec_elem = resolve_decoder(self.codec, self.decoder_cfg)
        except ValueError as err:
            self.error = str(err)
            return
        g = gst()
        try:
            self.pipeline = g.parse_launch(build_pipeline(self.codec, self.dec_elem,
                                                          self.bind_address, self.port,
                                                          self.latency_ms))
        except Exception as err:  # noqa: BLE001  (GLib.Error)
            self._fail(f'pipeline: {err}')
            return
        sink = self.pipeline.get_by_name('sink')
        sink.connect('new-sample', self._on_sample)
        if self.pipeline.set_state(g.State.PLAYING) == g.StateChangeReturn.FAILURE:
            self._fail(f'pipeline tidak bisa PLAYING (port {self.port} terpakai?)')
            return
        self.error = ''

    def _fail(self, why: str):
        self.error = why
        self.stop()
        self.retry_at = time.monotonic() + self.backoff

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.set_state(gst().State.NULL)
        self.pipeline = None

    def poll(self):
        """Dipanggil timer GUI: periksa error bus, restart setelah backoff."""
        g = gst() if (self.pipeline is not None or self.dec_elem) else None
        if self.pipeline is not None:
            bus = self.pipeline.get_bus()
            msg = bus.pop_filtered(g.MessageType.ERROR)
            if msg is not None:
                err, _dbg = msg.parse_error()
                self._fail(f'{err.message}')
        elif self.dec_elem and time.monotonic() >= self.retry_at:
            self.start()

    def _on_sample(self, sink):
        g = gst()
        sample = sink.emit('pull-sample')
        if sample is None:
            return g.FlowReturn.OK
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value('width'), caps.get_value('height')
        buf = sample.get_buffer()
        ok, info = buf.map(g.MapFlags.READ)
        if not ok:
            return g.FlowReturn.OK
        try:
            data = np.frombuffer(info.data, dtype=np.uint8)
            stride = len(data) // h if h else 0
            if stride < w * 3:
                return g.FlowReturn.OK
            img = data[:stride * h].reshape(h, stride)[:, :w * 3].reshape(h, w, 3).copy()
        finally:
            buf.unmap(info)
        now = time.monotonic()
        with self._lock:
            self._times.append(now)
            self._times = [t for t in self._times if now - t <= 2.0]
            self.last_frame = now
            self.frames_total += 1
            self.size = (w, h)
        self.frame.emit(self.camera_id, img)
        return g.FlowReturn.OK

    def fps(self, now: float) -> float:
        with self._lock:
            times = [t for t in self._times if now - t <= 2.0]
        if len(times) < 2:
            return 0.0
        return (len(times) - 1) / max(times[-1] - times[0], 1e-6)
