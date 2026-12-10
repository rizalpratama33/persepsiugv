"""
Konfigurasi gateway: satu file YAML (config/gcs_link.yaml) dibaca semua node gateway.

Kunci yang tidak dikenal DITOLAK (node berhenti dengan pesan), agar salah ketik tidak
diam-diam memakai default. Nilai yang tidak ditulis memakai DEFAULTS di bawah.
"""
import copy
import ipaddress

import yaml

DEFAULTS = {
    'network': {
        'gcs_host': '127.0.0.1',          # IP laptop GCS (unicast)
        'data_port': 5610,                # objek, peta, status, info stream
        'max_datagram_bytes': 1200,       # header + potongan payload, < MTU
        'socket_sndbuf_bytes': 1048576,
    },
    'video': {
        'codec': 'h264',                  # h264 | h265
        'encoder': 'auto',                # auto | nvv4l2 | nvcodec | x264 | x265
        'fps': 20.0,                      # 15..30
        'bitrate_kbps': 2000,
        'keyframe_interval': 20,          # frame antar IDR (GCS bisa bergabung/ pulih)
        'max_width': 0,                   # 0 = resolusi asli; >0 = perkecil (rasio tetap)
        'rtp_mtu': 1200,
        'image_qos_depth': 2,             # RELIABLE (gambar besar; BEST_EFFORT banyak hilang)
        'detections_qos_reliability': 'best_effort',
        'detections_qos_depth': 5,
        'overlay_max_wait_s': 0.25,       # tunggu deteksi ber-stamp sama, lalu kirim polos
        'detection_bypass_s': 2.0,        # tanpa deteksi selama ini -> jangan menunggu
        'frame_queue_max': 15,
        'confidence_source': 'fine',      # fine (skor kelas) | coarse (skor detektor)
        'info_period_s': 1.0,
        'restart_backoff_s': 2.0,
    },
    'cameras': [],
    'perception': {
        'rate_hz': 5.0,
        'spatial_topic': '/perception/spatial_objects',
        'map_topic': '/perception/local_map',
        'qos_reliability': 'best_effort',
        'qos_depth': 1,
        'detection_cache': 30,            # DetectionArray terakhir per kamera (join stamp)
        'object_timeout_s': 0.6,          # deteksi/spatial lebih tua -> tidak dikirim
        'map_timeout_s': 1.0,
        'obstacle_topic': '/perception/obstacle_ahead/range',   # '' = tidak dikirim
        'obstacle_timeout_s': 0.6,        # tanpa Range selama ini -> OBST_STALE
        'confidence_source': 'fine',
        'base_frame': 'base_link',
        'zlib_level': 6,
    },
    'status': {
        'rate_hz': 1.0,
        'mode_topic': '/ugv/mode',        # std_msgs/UInt8: 0 manual, 1 auto, 2 estop
        'mode_timeout_s': 3.0,            # lebih tua -> mode tidak diketahui
        'battery_topic': '/ugv/battery',  # sensor_msgs/BatteryState
        'battery_timeout_s': 5.0,
        'qos_reliability': 'reliable',
        'qos_depth': 10,
        'sensors': [],
    },
}

CAMERA_KEYS = {'camera_id': str, 'enabled': bool, 'image_topic': str,
               'detections_topic': str, 'port': int}
SENSOR_KEYS = {'name': str, 'topic': str, 'type': str, 'timeout_s': float}
CHOICES = {
    ('video', 'codec'): ('h264', 'h265'),
    ('video', 'encoder'): ('auto', 'nvv4l2', 'nvcodec', 'x264', 'x265'),
    ('video', 'detections_qos_reliability'): ('reliable', 'best_effort'),
    ('video', 'confidence_source'): ('fine', 'coarse'),
    ('perception', 'qos_reliability'): ('reliable', 'best_effort'),
    ('perception', 'confidence_source'): ('fine', 'coarse'),
    ('status', 'qos_reliability'): ('reliable', 'best_effort'),
}


class ConfigError(ValueError):
    pass


def _typed(value, default, where):
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f'{where}: harus true/false, didapat {value!r}')
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f'{where}: harus bilangan bulat, didapat {value!r}')
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f'{where}: harus angka, didapat {value!r}')
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f'{where}: harus string, didapat {value!r}')
        return value
    return value


def _entries(items, keys, where, required):
    if not isinstance(items, list):
        raise ConfigError(f'{where}: harus list')
    out = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ConfigError(f'{where}[{i}]: harus mapping')
        unknown = set(item) - set(keys)
        if unknown:
            raise ConfigError(f'{where}[{i}]: kunci tidak dikenal {sorted(unknown)}')
        missing = [k for k in required if k not in item]
        if missing:
            raise ConfigError(f'{where}[{i}]: kunci wajib tidak ada {missing}')
        entry = {}
        for k, typ in keys.items():
            if k in item:
                entry[k] = _typed(item[k], typ(), f'{where}[{i}].{k}')
        out.append(entry)
    return out


def validate(raw: dict) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError('isi file konfigurasi harus mapping')
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ConfigError(f'blok tidak dikenal: {sorted(unknown)}')
    cfg = copy.deepcopy(DEFAULTS)
    for block, defaults in DEFAULTS.items():
        if block == 'cameras' or block not in raw:
            continue
        values = raw[block] or {}
        if not isinstance(values, dict):
            raise ConfigError(f'{block}: harus mapping')
        unknown = set(values) - set(defaults)
        if unknown:
            raise ConfigError(f'{block}: kunci tidak dikenal {sorted(unknown)}')
        for key, value in values.items():
            if key == 'sensors':
                cfg[block][key] = _entries(value, SENSOR_KEYS, f'{block}.sensors',
                                           ('name', 'topic', 'type'))
                continue
            cfg[block][key] = _typed(value, defaults[key], f'{block}.{key}')
    cams = _entries(raw.get('cameras', []), CAMERA_KEYS, 'cameras',
                    ('camera_id', 'image_topic', 'port'))
    seen_ids, seen_ports = set(), {cfg['network']['data_port']}
    for c in cams:
        c.setdefault('enabled', True)
        c.setdefault('detections_topic', f'/{c["camera_id"]}/detections')
        if c['camera_id'] in seen_ids:
            raise ConfigError(f'camera_id ganda: {c["camera_id"]}')
        if c['port'] in seen_ports:
            raise ConfigError(f'port ganda: {c["port"]} ({c["camera_id"]})')
        seen_ids.add(c['camera_id'])
        seen_ports.add(c['port'])
    cfg['cameras'] = cams
    for s in cfg['status']['sensors']:
        s.setdefault('timeout_s', 1.0)
    for (block, key), choices in CHOICES.items():
        if cfg[block][key] not in choices:
            raise ConfigError(f'{block}.{key} harus salah satu dari {choices}, '
                              f'didapat {cfg[block][key]!r}')
    _check_ranges(cfg)
    return cfg


def _check_ranges(cfg):
    net, vid = cfg['network'], cfg['video']
    for port in [net['data_port']] + [c['port'] for c in cfg['cameras']]:
        if not 1 <= port <= 65535:
            raise ConfigError(f'port di luar 1..65535: {port}')
    if not 256 <= net['max_datagram_bytes'] <= 65000:
        raise ConfigError('network.max_datagram_bytes harus 256..65000')
    if not 1.0 <= vid['fps'] <= 60.0:
        raise ConfigError('video.fps harus 1..60')
    if vid['keyframe_interval'] < 1 or vid['bitrate_kbps'] < 64:
        raise ConfigError('video.keyframe_interval >= 1 dan video.bitrate_kbps >= 64')
    for block in ('perception', 'status'):
        if cfg[block]['rate_hz'] <= 0:
            raise ConfigError(f'{block}.rate_hz harus > 0')
    if cfg['perception']['obstacle_timeout_s'] <= 0:
        raise ConfigError('perception.obstacle_timeout_s harus > 0')
    check_unicast(net['gcs_host'])


def check_unicast(host: str):
    """Tolak alamat broadcast/multicast/unspecified: link GCS adalah unicast."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return  # nama host; diselesaikan saat socket dibuat
    if ip.is_multicast or ip.is_unspecified or str(ip).endswith('.255'):
        raise ConfigError(f'network.gcs_host {host} bukan alamat unicast')


def load_config(path: str, gcs_host_override: str = '') -> dict:
    try:
        with open(path, 'r') as f:
            raw = yaml.safe_load(f)
    except OSError as err:
        raise ConfigError(f'tidak bisa membaca {path}: {err}') from err
    except yaml.YAMLError as err:
        raise ConfigError(f'YAML tidak valid di {path}: {err}') from err
    cfg = validate(raw)
    if gcs_host_override:
        check_unicast(gcs_host_override)
        cfg['network']['gcs_host'] = gcs_host_override
    return cfg


def camera_entry(cfg: dict, camera_id: str) -> dict:
    for c in cfg['cameras']:
        if c['camera_id'] == camera_id:
            return c
    raise ConfigError(f'camera_id {camera_id!r} tidak ada di blok cameras')
