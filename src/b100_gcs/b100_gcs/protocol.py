"""
Protokol UDP UGV -> GCS, versi 2 (b100_gcs_gateway -> b100_gcs).

Versi 2 (2026-12-10): menambah MSG_OBSTACLE. Format pesan lain sama dengan versi 1.

File ini disalin IDENTIK di b100_gcs_gateway/protocol.py dan b100_gcs/protocol.py agar
laptop GCS tidak perlu membangun package gateway. Ubah keduanya bersamaan dan naikkan
VERSION bila format berubah; penerima menolak datagram dengan versi lain.

Video TIDAK lewat protokol ini: video dikirim sebagai RTP H.264/H.265 di port per kamera.
Protokol ini membawa data objek, peta lokal, status UGV, info stream video, dan status
rintangan di koridor depan UGV.

Datagram = HEADER (34 byte, network byte order) + potongan payload.

  off  fmt  field
   0   4s   magic       b'B1GC'
   4   B    version     VERSION
   5   B    msg_type    MSG_*
   6   H    session     acak per proses pengirim; berubah = pengirim restart
   8   I    seq         nomor pesan per (msg_type, session), naik 1 per pesan
  12   H    frag_idx    0 .. frag_count-1
  14   H    frag_count  >= 1
  16   i    stamp_sec   waktu UGV saat pesan dikemas (jam UGV; jam GCS TIDAK disinkronkan)
  20   I    stamp_nsec
  24   I    total_len   panjang payload pesan utuh (byte)
  28   H    frag_len    panjang potongan payload di datagram ini
  30   I    crc32       zlib.crc32(header[0:30] + potongan payload)

Pesan yang lebih besar dari satu datagram dipotong (fragmentasi tingkat aplikasi,
default <= 1200 byte per datagram, di bawah MTU 1500). Bila satu potongan hilang, pesan
dibuang utuh; pembaruan berikutnya (full update) menggantikannya.

Payload (network byte order; str = B panjang + UTF-8, maksimal 255 byte):

MSG_OBJECTS (perception, 5 Hz)
  H n_cameras; per kamera: str camera_id, B state (CAM_*), H age_ms
  H n_objects; per objek:
    str camera_id, H id (track ID & 0xFFFF; sama dengan ID di video), str class,
    f confidence, B position_valid, f x, f y, f distance
    (meter, base_link: +X depan, +Y kiri, UGV = (0, 0); NaN bila position_valid = 0),
    H age_ms (umur deteksi terhadap stamp pesan; 65535 = tidak diketahui)
MSG_MAP (perception, 5 Hz, full update)
  i,I map_stamp; f resolution (m/cell); H width; H height; f origin_x; f origin_y (m);
  I raw_len (= width*height); sisa = zlib(int8[raw_len]). Susunan sama dengan
  nav_msgs/OccupancyGrid: data[row*width + col], col sepanjang +X, row sepanjang +Y,
  -1 = tidak diketahui, 0 = bebas, 100 = terisi.
MSG_STATUS (1 Hz)
  B mode (MODE_*), B sensors_ok, f battery_percent (0..100, NaN = tidak diketahui),
  B n_sensors; per sensor: str name, B ok, H age_ms (65535 = belum pernah diterima)
MSG_STREAM_INFO (1 Hz per kamera, dari node video)
  str camera_id, H port, B codec (CODEC_*), H width, H height, f fps,
  I frames_sent, I frames_with_overlay, str encoder
MSG_OBSTACLE (perception, 5 Hz; dari obstacle_detection/obstacle_ahead lewat gateway)
  B state (OBST_*), f distance (m, x rintangan terdekat di base_link; NaN bila state
  bukan OBST_OBSTACLE), f range_min, f range_max (batas koridor sepanjang +X, m; NaN bila
  tidak diketahui), H age_ms (umur keluaran obstacle terakhir; 65535 = tidak diketahui).
  Dalam satu periode kirim, gateway melaporkan keadaan terburuk: OBSTACLE (jarak
  terkecil) > NO_DATA > CLEAR.
"""
from dataclasses import dataclass, field
import math
import os
import struct
from typing import Dict, List, Optional, Tuple
import zlib

MAGIC = b'B1GC'
VERSION = 2
HEADER = struct.Struct('!4sBBHIHHiIIHI')
HEADER_SIZE = HEADER.size              # 34
CRC_COVERED = 30                       # byte header yang ikut dihitung CRC
MAX_MESSAGE_BYTES = 8 * 1024 * 1024    # batas payload utuh yang diterima
MAX_MAP_CELLS = 4096 * 4096

MSG_OBJECTS = 1
MSG_MAP = 2
MSG_STATUS = 3
MSG_STREAM_INFO = 4
MSG_OBSTACLE = 5
MSG_NAMES = {MSG_OBJECTS: 'objects', MSG_MAP: 'map', MSG_STATUS: 'status',
             MSG_STREAM_INFO: 'stream_info', MSG_OBSTACLE: 'obstacle'}

MODE_MANUAL = 0
MODE_AUTO = 1
MODE_ESTOP = 2
MODE_UNKNOWN = 255
MODE_NAMES = {MODE_MANUAL: 'manual', MODE_AUTO: 'auto', MODE_ESTOP: 'estop',
              MODE_UNKNOWN: 'unknown'}

CAM_STALE = 0              # tidak ada deteksi segar dari kamera ini
CAM_DETECTIONS_ONLY = 1    # deteksi segar, hasil spatial tidak ada -> posisi tidak valid
CAM_SPATIAL = 2            # deteksi + spatial estimation

CODEC_H264 = 0
CODEC_H265 = 1
CODEC_NAMES = {CODEC_H264: 'h264', CODEC_H265: 'h265'}

OBST_CLEAR = 0             # koridor depan bersih
OBST_OBSTACLE = 1          # ada rintangan di koridor depan
OBST_NO_DATA = 2           # node obstacle berjalan tetapi tidak punya data valid (LiDAR/TF)
OBST_STALE = 3             # gateway tidak menerima keluaran node obstacle (node mati?)
OBST_NAMES = {OBST_CLEAR: 'clear', OBST_OBSTACLE: 'obstacle', OBST_NO_DATA: 'no_data',
              OBST_STALE: 'stale'}

AGE_UNKNOWN = 0xFFFF


class ProtocolError(ValueError):
    """Datagram atau payload tidak valid."""


@dataclass
class ObjectInfo:
    camera_id: str
    id: int          # noqa: A003  (nama field sesuai struktur data yang disepakati)
    cls: str
    confidence: float
    position_valid: bool
    x: float
    y: float
    distance: float
    age_ms: int = AGE_UNKNOWN


@dataclass
class CameraState:
    camera_id: str
    state: int
    age_ms: int = AGE_UNKNOWN


@dataclass
class ObjectsMsg:
    cameras: List[CameraState] = field(default_factory=list)
    objects: List[ObjectInfo] = field(default_factory=list)


@dataclass
class MapMsg:
    stamp_ns: int
    resolution: float
    width: int
    height: int
    origin_x: float
    origin_y: float
    data: bytes          # int8[width*height] (belum/ sudah didekompresi, lihat fungsi)


@dataclass
class SensorState:
    name: str
    ok: bool
    age_ms: int = AGE_UNKNOWN


@dataclass
class StatusMsg:
    mode: int
    sensors_ok: bool
    battery_percent: float
    sensors: List[SensorState] = field(default_factory=list)


@dataclass
class StreamInfoMsg:
    camera_id: str
    port: int
    codec: int
    width: int
    height: int
    fps: float
    frames_sent: int
    frames_with_overlay: int
    encoder: str


@dataclass
class ObstacleMsg:
    state: int                       # OBST_*
    distance: float                  # NaN bila state != OBST_OBSTACLE
    range_min: float = math.nan
    range_max: float = math.nan
    age_ms: int = AGE_UNKNOWN


# ---------------------------------------------------------------- pembantu biner
def _f32(v) -> float:
    v = float(v)
    if math.isfinite(v) and abs(v) > 3.4e38:
        return math.copysign(math.inf, v)
    return v


def clamp_u16(v) -> int:
    """Bilangan bulat 0..65535; None / NaN -> AGE_UNKNOWN."""
    if v is None:
        return AGE_UNKNOWN
    v = float(v)
    if not math.isfinite(v):
        return AGE_UNKNOWN
    return int(min(max(round(v), 0), 0xFFFF))


class _Writer:

    def __init__(self):
        self.parts = []

    def pack(self, fmt, *values):
        self.parts.append(struct.pack('!' + fmt, *values))

    def string(self, s):
        raw = str(s).encode('utf-8')[:255]
        raw = raw.decode('utf-8', 'ignore').encode('utf-8')   # jangan potong di tengah huruf
        self.parts.append(struct.pack('!B', len(raw)) + raw)

    def raw(self, b):
        self.parts.append(bytes(b))

    def getvalue(self) -> bytes:
        return b''.join(self.parts)


class _Reader:

    def __init__(self, data: bytes):
        self.data = data
        self.off = 0

    def unpack(self, fmt):
        st = struct.Struct('!' + fmt)
        if self.off + st.size > len(self.data):
            raise ProtocolError('payload terpotong')
        values = st.unpack_from(self.data, self.off)
        self.off += st.size
        return values if len(values) > 1 else values[0]

    def string(self) -> str:
        n = self.unpack('B')
        if self.off + n > len(self.data):
            raise ProtocolError('string terpotong')
        raw = self.data[self.off:self.off + n]
        self.off += n
        try:
            return raw.decode('utf-8')
        except UnicodeDecodeError as err:
            raise ProtocolError('string bukan UTF-8') from err

    def rest(self) -> bytes:
        out = self.data[self.off:]
        self.off = len(self.data)
        return out

    def end(self):
        if self.off != len(self.data):
            raise ProtocolError(f'{len(self.data) - self.off} byte sisa di akhir payload')


# ---------------------------------------------------------------- payload
def encode_objects(msg: ObjectsMsg) -> bytes:
    w = _Writer()
    w.pack('H', min(len(msg.cameras), 0xFFFF))
    for c in msg.cameras[:0xFFFF]:
        w.string(c.camera_id)
        w.pack('BH', int(c.state) & 0xFF, clamp_u16(c.age_ms))
    w.pack('H', min(len(msg.objects), 0xFFFF))
    for o in msg.objects[:0xFFFF]:
        w.string(o.camera_id)
        w.pack('H', int(o.id) & 0xFFFF)
        w.string(o.cls)
        w.pack('fBfffH', _f32(o.confidence), 1 if o.position_valid else 0,
               _f32(o.x), _f32(o.y), _f32(o.distance), clamp_u16(o.age_ms))
    return w.getvalue()


def decode_objects(payload: bytes) -> ObjectsMsg:
    r = _Reader(payload)
    msg = ObjectsMsg()
    for _ in range(r.unpack('H')):
        cam = r.string()
        state, age = r.unpack('BH')
        msg.cameras.append(CameraState(cam, state, age))
    for _ in range(r.unpack('H')):
        cam = r.string()
        oid = r.unpack('H')
        cls = r.string()
        conf, valid, x, y, dist, age = r.unpack('fBfffH')
        valid = bool(valid) and all(math.isfinite(v) for v in (x, y, dist))
        if not valid:
            x = y = dist = math.nan
        msg.objects.append(ObjectInfo(cam, oid, cls, conf, valid, x, y, dist, age))
    r.end()
    return msg


def encode_map(msg: MapMsg, zlib_level: int = 6) -> bytes:
    """msg.data = int8 mentah (width*height byte); dikompresi zlib di sini."""
    raw_len = int(msg.width) * int(msg.height)
    if len(msg.data) != raw_len:
        raise ProtocolError(f'data peta {len(msg.data)} byte != width*height {raw_len}')
    w = _Writer()
    sec, nsec = divmod(int(msg.stamp_ns), 1_000_000_000)
    w.pack('iIfHHffI', sec, nsec, _f32(msg.resolution), int(msg.width), int(msg.height),
           _f32(msg.origin_x), _f32(msg.origin_y), raw_len)
    w.raw(zlib.compress(bytes(msg.data), int(zlib_level)))
    return w.getvalue()


def decode_map(payload: bytes) -> MapMsg:
    """Dekompresi zlib dengan batas ukuran; data hasil = int8 mentah."""
    r = _Reader(payload)
    sec, nsec, res, width, height, ox, oy, raw_len = r.unpack('iIfHHffI')
    if raw_len != width * height or raw_len > MAX_MAP_CELLS:
        raise ProtocolError(f'ukuran peta tidak valid: {width}x{height}, raw_len {raw_len}')
    if not (math.isfinite(res) and res > 0 and math.isfinite(ox) and math.isfinite(oy)):
        raise ProtocolError('resolusi/origin peta tidak valid')
    blob = r.rest()
    d = zlib.decompressobj()
    try:
        data = d.decompress(blob, raw_len + 1)
    except zlib.error as err:
        raise ProtocolError(f'zlib: {err}') from err
    if len(data) != raw_len or d.unconsumed_tail or not d.eof:
        raise ProtocolError('isi zlib peta tidak sesuai raw_len')
    return MapMsg(sec * 1_000_000_000 + nsec, res, width, height, ox, oy, data)


def encode_status(msg: StatusMsg) -> bytes:
    w = _Writer()
    w.pack('BBfB', int(msg.mode) & 0xFF, 1 if msg.sensors_ok else 0,
           _f32(msg.battery_percent), min(len(msg.sensors), 255))
    for s in msg.sensors[:255]:
        w.string(s.name)
        w.pack('BH', 1 if s.ok else 0, clamp_u16(s.age_ms))
    return w.getvalue()


def decode_status(payload: bytes) -> StatusMsg:
    r = _Reader(payload)
    mode, ok, batt, n = r.unpack('BBfB')
    msg = StatusMsg(mode, bool(ok), batt)
    for _ in range(n):
        name = r.string()
        s_ok, age = r.unpack('BH')
        msg.sensors.append(SensorState(name, bool(s_ok), age))
    r.end()
    return msg


def encode_stream_info(msg: StreamInfoMsg) -> bytes:
    w = _Writer()
    w.string(msg.camera_id)
    w.pack('HBHHfII', int(msg.port) & 0xFFFF, int(msg.codec) & 0xFF,
           int(msg.width) & 0xFFFF, int(msg.height) & 0xFFFF, _f32(msg.fps),
           int(msg.frames_sent) & 0xFFFFFFFF, int(msg.frames_with_overlay) & 0xFFFFFFFF)
    w.string(msg.encoder)
    return w.getvalue()


def decode_stream_info(payload: bytes) -> StreamInfoMsg:
    r = _Reader(payload)
    cam = r.string()
    port, codec, width, height, fps, sent, overlay = r.unpack('HBHHfII')
    enc = r.string()
    r.end()
    return StreamInfoMsg(cam, port, codec, width, height, fps, sent, overlay, enc)


def encode_obstacle(msg: ObstacleMsg) -> bytes:
    w = _Writer()
    dist = msg.distance if int(msg.state) == OBST_OBSTACLE else math.nan
    w.pack('BfffH', int(msg.state) & 0xFF, _f32(dist), _f32(msg.range_min),
           _f32(msg.range_max), clamp_u16(msg.age_ms))
    return w.getvalue()


def decode_obstacle(payload: bytes) -> ObstacleMsg:
    r = _Reader(payload)
    state, dist, rmin, rmax, age = r.unpack('BfffH')
    r.end()
    if state not in OBST_NAMES:
        raise ProtocolError(f'state rintangan tidak dikenal: {state}')
    if state != OBST_OBSTACLE or not math.isfinite(dist):
        dist = math.nan
    return ObstacleMsg(state, dist, rmin, rmax, age)


DECODERS = {MSG_OBJECTS: decode_objects, MSG_MAP: decode_map, MSG_STATUS: decode_status,
            MSG_STREAM_INFO: decode_stream_info, MSG_OBSTACLE: decode_obstacle}


# ---------------------------------------------------------------- fragmentasi
def new_session() -> int:
    return int.from_bytes(os.urandom(2), 'big')


def packetize(msg_type: int, session: int, seq: int, stamp_ns: int, payload: bytes,
              max_datagram: int = 1200) -> List[bytes]:
    """Potong satu pesan menjadi datagram berheader."""
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ProtocolError(f'payload {len(payload)} byte melebihi batas {MAX_MESSAGE_BYTES}')
    chunk = int(max_datagram) - HEADER_SIZE
    if chunk < 64:
        raise ProtocolError(f'max_datagram {max_datagram} terlalu kecil')
    count = max(1, math.ceil(len(payload) / chunk))
    if count > 0xFFFF:
        raise ProtocolError('terlalu banyak fragmen')
    sec, nsec = divmod(int(stamp_ns), 1_000_000_000)
    out = []
    for idx in range(count):
        part = payload[idx * chunk:(idx + 1) * chunk]
        head = HEADER.pack(MAGIC, VERSION, msg_type, session & 0xFFFF, seq & 0xFFFFFFFF,
                           idx, count, sec, nsec, len(payload), len(part), 0)
        crc = zlib.crc32(head[:CRC_COVERED] + part) & 0xFFFFFFFF
        out.append(head[:CRC_COVERED] + struct.pack('!I', crc) + part)
    return out


@dataclass
class ReceivedMessage:
    msg_type: int
    session: int
    seq: int
    stamp_ns: int
    payload: bytes
    rx_time: float


class Reassembler:
    """
    Menyusun ulang pesan dari datagram, mendeteksi kerusakan dan kehilangan.

    Kehilangan dihitung dari celah seq per (msg_type, session). Pesan yang lebih tua
    dari yang terakhir diserahkan dibuang (stale). Fragmen yang tidak lengkap setelah
    timeout_s dibuang.
    """

    STAT_KEYS = ('datagrams', 'bad_header', 'bad_magic', 'version_mismatch', 'crc_error',
                 'messages', 'lost', 'stale', 'duplicate', 'incomplete', 'sender_restart')

    def __init__(self, timeout_s: float = 0.5, max_pending: int = 256):
        self.timeout_s = float(timeout_s)
        self.max_pending = int(max_pending)
        self.pending: Dict[Tuple[int, int, int], dict] = {}
        self.last_seq: Dict[Tuple[int, int], int] = {}
        self.sessions: Dict[int, int] = {}
        self.stats = {k: 0 for k in self.STAT_KEYS}
        self.last_version_seen: Optional[int] = None

    def feed(self, datagram: bytes, now: float) -> Optional[ReceivedMessage]:
        self.stats['datagrams'] += 1
        if len(datagram) < HEADER_SIZE:
            self.stats['bad_header'] += 1
            return None
        (magic, version, msg_type, session, seq, idx, count, sec, nsec, total, flen,
         crc) = HEADER.unpack_from(datagram, 0)
        if magic != MAGIC:
            self.stats['bad_magic'] += 1
            return None
        if version != VERSION:
            self.stats['version_mismatch'] += 1
            self.last_version_seen = version
            return None
        part = datagram[HEADER_SIZE:]
        if zlib.crc32(datagram[:CRC_COVERED] + part) & 0xFFFFFFFF != crc:
            self.stats['crc_error'] += 1
            return None
        if (count == 0 or idx >= count or flen != len(part) or total > MAX_MESSAGE_BYTES
                or msg_type not in MSG_NAMES):
            self.stats['bad_header'] += 1
            return None
        stamp_ns = sec * 1_000_000_000 + nsec
        if count == 1:
            if total != flen:
                self.stats['bad_header'] += 1
                return None
            return self._deliver(msg_type, session, seq, stamp_ns, part, now)
        key = (msg_type, session, seq)
        entry = self.pending.get(key)
        if entry is None:
            if len(self.pending) >= self.max_pending:
                self.expire(now, force_oldest=True)
            entry = {'count': count, 'total': total, 'parts': {}, 'first': now}
            self.pending[key] = entry
        if entry['count'] != count or entry['total'] != total:
            self.stats['bad_header'] += 1
            return None
        entry['parts'][idx] = part
        if len(entry['parts']) < count:
            return None
        del self.pending[key]
        payload = b''.join(entry['parts'][i] for i in range(count))
        if len(payload) != total:
            self.stats['bad_header'] += 1
            return None
        return self._deliver(msg_type, session, seq, stamp_ns, payload, now)

    def _deliver(self, msg_type, session, seq, stamp_ns, payload, now):
        prev_session = self.sessions.get(msg_type)
        self.sessions[msg_type] = session
        key = (msg_type, session)
        last = self.last_seq.get(key)
        if last is None and prev_session is not None and prev_session != session \
                and msg_type != MSG_STREAM_INFO:
            self.stats['sender_restart'] += 1
        if last is not None:
            d = (seq - last) & 0xFFFFFFFF
            if d == 0:
                self.stats['duplicate'] += 1
                return None
            if d >= 0x80000000:
                self.stats['stale'] += 1
                return None
            self.stats['lost'] += d - 1
        self.last_seq[key] = seq
        self.stats['messages'] += 1
        return ReceivedMessage(msg_type, session, seq, stamp_ns, payload, now)

    def expire(self, now: float, force_oldest: bool = False):
        old = [k for k, e in self.pending.items() if now - e['first'] > self.timeout_s]
        if force_oldest and not old and self.pending:
            old = [min(self.pending, key=lambda k: self.pending[k]['first'])]
        for k in old:
            del self.pending[k]
            self.stats['incomplete'] += 1
