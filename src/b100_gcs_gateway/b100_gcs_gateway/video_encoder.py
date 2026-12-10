"""
Encoder + pengirim video: appsrc (BGR) -> H.264/H.265 low-latency -> RTP -> UDP.

Tanpa rclpy. Elemen GStreamer diperiksa saat start (encoder='auto' memilih yang
pertama tersedia), sehingga node yang sama jalan di Jetson AGX Orin (nvv4l2*) dan di
PC uji (nvcodec / x264). Pipeline dibuat ulang bila ukuran frame berubah atau terjadi
error (dengan jeda restart_backoff_s).

Setelan low-latency di semua encoder: tanpa B-frame, IDR tiap keyframe_interval frame,
SPS/PPS diulang tiap IDR (GCS bisa bergabung / pulih di tengah stream), appsrc membuang
frame lama bila encoder tertinggal (leaky downstream), udpsink sync=false.
"""
import time
from typing import Callable, List, Optional

import numpy as np

_GST = None

_CODEC = {
    'h264': {'parse': 'h264parse', 'pay': 'rtph264pay'},
    'h265': {'parse': 'h265parse', 'pay': 'rtph265pay'},
}

# encoder -> codec -> (elemen wajib, string konversi+encoder). {kbps}, {bps}, {gop}.
_ENCODERS = {
    'nvv4l2': {   # Jetson (JetPack): NVENC lewat V4L2
        'h264': (['nvvidconv', 'nvv4l2h264enc'],
                 'videoconvert ! video/x-raw,format=BGRx ! nvvidconv ! '
                 'video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc bitrate={bps} '
                 'control-rate=1 iframeinterval={gop} idrinterval={gop} insert-sps-pps=true '
                 'preset-level=1 maxperf-enable=true poc-type=2'),
        'h265': (['nvvidconv', 'nvv4l2h265enc'],
                 'videoconvert ! video/x-raw,format=BGRx ! nvvidconv ! '
                 'video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h265enc bitrate={bps} '
                 'control-rate=1 iframeinterval={gop} idrinterval={gop} insert-sps-pps=true '
                 'preset-level=1 maxperf-enable=true'),
    },
    'nvcodec': {  # PC dengan GPU NVIDIA (gst-plugins-bad nvcodec)
        'h264': (['nvh264enc'],
                 'videoconvert ! video/x-raw,format=NV12 ! nvh264enc bitrate={kbps} '
                 'gop-size={gop} rc-mode=cbr zerolatency=true bframes=0'),
        'h265': (['nvh265enc'],
                 'videoconvert ! video/x-raw,format=NV12 ! nvh265enc bitrate={kbps} '
                 'gop-size={gop} rc-mode=cbr zerolatency=true bframes=0'),
    },
    'x264': {     # CPU (gst-plugins-ugly)
        'h264': (['x264enc'],
                 'videoconvert ! video/x-raw,format=I420 ! x264enc tune=zerolatency '
                 'speed-preset=ultrafast bitrate={kbps} key-int-max={gop} bframes=0'),
    },
    'x265': {     # CPU (gst-plugins-bad)
        'h265': (['x265enc'],
                 'videoconvert ! video/x-raw,format=I420 ! x265enc tune=zerolatency '
                 'speed-preset=ultrafast bitrate={kbps} key-int-max={gop}'),
    },
}
AUTO_ORDER = ('nvv4l2', 'nvcodec', 'x264', 'x265')
INSTALL_HINT = ('Encoder H.264/H.265 GStreamer tidak ditemukan. PC Ubuntu: sudo apt install '
                'gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly; Jetson: plugin nvv4l2 '
                'bawaan JetPack (nvidia-l4t-gstreamer).')


def gst():
    """Import GStreamer saat dibutuhkan (gi.require_version harus sebelum import)."""
    global _GST
    if _GST is None:
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        _GST = Gst
    return _GST


def missing_elements(names: List[str]) -> List[str]:
    g = gst()
    return [n for n in names if g.ElementFactory.find(n) is None]


def resolve_encoder(codec: str, encoder: str) -> str:
    """Kembalikan nama encoder yang dipakai; ValueError + petunjuk bila tidak tersedia."""
    if codec not in _CODEC:
        raise ValueError(f'codec tidak dikenal: {codec}')
    candidates = AUTO_ORDER if encoder == 'auto' else (encoder,)
    problems = []
    for name in candidates:
        spec = _ENCODERS.get(name, {}).get(codec)
        if spec is None:
            problems.append(f'{name}: tidak mendukung {codec}')
            continue
        missing = missing_elements(spec[0] + [_CODEC[codec]['parse'], _CODEC[codec]['pay'],
                                              'appsrc', 'videoconvert', 'udpsink'])
        if not missing:
            return name
        problems.append(f'{name}: elemen tidak ada {missing}')
    raise ValueError(f'{INSTALL_HINT} ({"; ".join(problems)})')


def packed_bgr_bytes(frame: np.ndarray) -> bytes:
    """
    Frame BGR (H, W, 3) -> bytes dengan tata letak default GStreamer video/x-raw BGR.

    GStreamer mensyaratkan stride baris kelipatan 4 byte untuk format RGB/BGR packed.
    Bila W*3 bukan kelipatan 4 (mis. lebar 642), setiap baris diberi padding; tanpa
    ini encoder membaca baris bergeser dan menghasilkan gambar rusak (hijau).
    """
    h, w = frame.shape[:2]
    row = w * 3
    stride = (row + 3) & ~3
    if stride == row:
        return np.ascontiguousarray(frame).tobytes()
    padded = np.zeros((h, stride), dtype=np.uint8)
    padded[:, :row] = frame.reshape(h, row)
    return padded.tobytes()


def build_pipeline(codec: str, encoder: str, width: int, height: int, fps: float,
                   bitrate_kbps: int, gop: int, host: str, port: int, mtu: int) -> str:
    enc = _ENCODERS[encoder][codec][1].format(kbps=int(bitrate_kbps),
                                              bps=int(bitrate_kbps) * 1000, gop=int(gop))
    c = _CODEC[codec]
    fps_n = max(1, int(round(fps)))
    return (f'appsrc name=src is-live=true format=time do-timestamp=false block=false '
            f'max-buffers=2 leaky-type=downstream '
            f'caps=video/x-raw,format=BGR,width={width},height={height},'
            f'framerate={fps_n}/1 ! {enc} ! {c["parse"]} config-interval=-1 ! '
            f'{c["pay"]} pt=96 config-interval=1 mtu={int(mtu)} ! '
            f'udpsink host={host} port={int(port)} sync=false async=false')


class VideoEncoder:
    """Satu stream: frame BGR -> RTP/UDP ke host:port."""

    def __init__(self, codec: str, encoder: str, host: str, port: int, fps: float,
                 bitrate_kbps: int, keyframe_interval: int, mtu: int = 1200,
                 restart_backoff_s: float = 2.0, log: Optional[Callable[[str], None]] = None):
        self.codec = codec
        self.encoder = resolve_encoder(codec, encoder)
        self.host, self.port = host, int(port)
        self.fps, self.bitrate_kbps, self.gop = float(fps), int(bitrate_kbps), int(
            keyframe_interval)
        self.mtu = int(mtu)
        self.backoff = float(restart_backoff_s)
        self.log = log or (lambda s: None)
        self.pipeline = None
        self.src = None
        self.size = None
        self.t0 = None
        self.retry_at = 0.0
        self.stats = {'pushed': 0, 'push_errors': 0, 'starts': 0, 'errors': 0}
        self.last_error = ''

    def _start(self, width: int, height: int):
        g = gst()
        desc = build_pipeline(self.codec, self.encoder, width, height, self.fps,
                              self.bitrate_kbps, self.gop, self.host, self.port, self.mtu)
        self.pipeline = g.parse_launch(desc)
        self.src = self.pipeline.get_by_name('src')
        if self.pipeline.set_state(g.State.PLAYING) == g.StateChangeReturn.FAILURE:
            self._fail('pipeline gagal ke PLAYING')
            return
        self.size = (width, height)
        self.t0 = time.monotonic()
        self.stats['starts'] += 1        # 1 = start awal; > 1 = pernah dibuat ulang
        self.log(f'pipeline video aktif ({self.encoder}/{self.codec}, {width}x{height}, '
                 f'{self.fps:g} fps, {self.bitrate_kbps} kbps) -> {self.host}:{self.port}')

    def _fail(self, why: str):
        self.stats['errors'] += 1
        self.last_error = why
        self.log(f'error pipeline video: {why}; coba lagi dalam {self.backoff:g} s')
        self.stop()
        self.retry_at = time.monotonic() + self.backoff

    def poll_bus(self):
        if self.pipeline is None:
            return
        g = gst()
        bus = self.pipeline.get_bus()
        while True:
            msg = bus.pop_filtered(g.MessageType.ERROR | g.MessageType.EOS)
            if msg is None:
                return
            if msg.type == g.MessageType.ERROR:
                err, dbg = msg.parse_error()
                self._fail(f'{err.message} ({dbg})')
            else:
                self._fail('EOS tak terduga')
            return

    def push(self, frame: np.ndarray) -> bool:
        """Kirim satu frame BGR (H, W, 3) uint8. False bila pipeline belum siap/gagal."""
        h, w = frame.shape[:2]
        if self.pipeline is not None and self.size != (w, h):
            self.log(f'ukuran frame berubah {self.size} -> {(w, h)}; pipeline dibuat ulang')
            self.stop()
        if self.pipeline is None:
            if time.monotonic() < self.retry_at:
                return False
            try:
                self._start(w, h)
            except Exception as err:  # noqa: BLE001  (GLib.Error dari parse_launch)
                self._fail(str(err))
                return False
            if self.pipeline is None:
                return False
        g = gst()
        buf = g.Buffer.new_wrapped(packed_bgr_bytes(frame))
        buf.pts = int((time.monotonic() - self.t0) * 1e9)
        buf.duration = int(1e9 / self.fps)
        ret = self.src.emit('push-buffer', buf)
        if ret != g.FlowReturn.OK:
            self.stats['push_errors'] += 1
            self._fail(f'push-buffer: {ret.value_nick}')
            return False
        self.stats['pushed'] += 1
        self.poll_bus()
        return True

    def stop(self):
        if self.pipeline is not None:
            g = gst()
            try:
                self.src.emit('end-of-stream')
            except Exception:  # noqa: BLE001
                pass
            self.pipeline.set_state(g.State.NULL)
        self.pipeline = None
        self.src = None
        self.size = None
