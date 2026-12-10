"""
Konfigurasi dashboard GCS (config/gcs.yaml). Tanpa ROS.

Kunci yang tidak dikenal DITOLAK. Port harus sama dengan b100_gcs_gateway/config/gcs_link.yaml.
"""
import copy
import os

import yaml

DEFAULTS = {
    'network': {
        'bind_address': '0.0.0.0',     # antarmuka penerima di laptop GCS
        'data_port': 5610,
        'recv_buffer_bytes': 4194304,
        'reassembly_timeout_s': 0.5,
    },
    'video': {
        'decoder': 'auto',             # auto | nvcodec | libav
        'jitter_latency_ms': 50,
        'frame_timeout_s': 2.0,
        'restart_backoff_s': 2.0,
    },
    'cameras': [],
    'timeouts': {
        'link_s': 3.0,                 # tidak ada data sama sekali -> koneksi terputus
        'perception_s': 1.0,
        'map_s': 2.0,
        'status_s': 3.0,
        'stream_info_s': 3.0,
        'obstacle_s': 1.0,             # MSG_OBSTACLE dikirim 5 Hz
    },
    'display': {
        'window_title': 'B100 Ground Control Station',
        'default_camera': 'cam1',
        'map_range_m': 20.0,
        'occupancy_grid': False,      # False: peta 2D hanya posisi objek (grid diabaikan)
        'battery_warn_percent': 20.0,
        'packet_loss_warn_percent': 5.0,
        'ui_refresh_hz': 10.0,
    },
    'logging': {
        'csv_dir': '~/b100_gcs_logs',  # '' = log hanya di layar, tidak ditulis ke file
        'max_rows': 500,               # baris log di layar (yang lama dibuang dari layar)
        'object_confirm_s': 1.0,       # catat objek uncertain setelah terlihat selama ini
        'object_lost_s': 2.0,          # objek tidak terlihat selama ini -> "hilang"
        'obstacle_step_m': 1.0,        # catat perubahan jarak rintangan >= ini
        'obstacle_clear_s': 1.0,       # rintangan dianggap hilang setelah bersih selama ini
    },
}
CAMERA_KEYS = {'camera_id': str, 'port': int, 'codec': str}


class ConfigError(ValueError):
    pass


def _typed(value, default, where):
    if isinstance(default, bool):
        ok = isinstance(value, bool)
    elif isinstance(default, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(default, float):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        value = float(value) if ok else value
    else:
        ok = isinstance(value, str)
    if not ok:
        raise ConfigError(f'{where}: tipe tidak valid ({value!r})')
    return value


def validate(raw) -> dict:
    raw = raw or {}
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
        for k, v in values.items():
            cfg[block][k] = _typed(v, defaults[k], f'{block}.{k}')
    cams, ids, ports = [], set(), {cfg['network']['data_port']}
    for i, c in enumerate(raw.get('cameras', []) or []):
        if not isinstance(c, dict) or set(c) - set(CAMERA_KEYS):
            raise ConfigError(f'cameras[{i}]: harus mapping dengan kunci {sorted(CAMERA_KEYS)}')
        for k, typ in CAMERA_KEYS.items():
            if k not in c and k != 'codec':
                raise ConfigError(f'cameras[{i}]: kunci wajib {k} tidak ada')
        entry = {'codec': 'h264'}
        entry.update({k: _typed(v, CAMERA_KEYS[k](), f'cameras[{i}].{k}') for k, v in c.items()})
        if entry['codec'] not in ('h264', 'h265'):
            raise ConfigError(f'cameras[{i}].codec harus h264 atau h265')
        if entry['camera_id'] in ids or entry['port'] in ports:
            raise ConfigError(f'cameras[{i}]: camera_id/port ganda')
        ids.add(entry['camera_id'])
        ports.add(entry['port'])
        cams.append(entry)
    if not cams:
        raise ConfigError('blok cameras kosong')
    if cfg['video']['decoder'] not in ('auto', 'nvcodec', 'libav'):
        raise ConfigError('video.decoder harus auto, nvcodec, atau libav')
    if cfg['display']['ui_refresh_hz'] <= 0:
        raise ConfigError('display.ui_refresh_hz harus > 0')
    lg = cfg['logging']
    if lg['max_rows'] < 10:
        raise ConfigError('logging.max_rows harus >= 10')
    for k in ('object_confirm_s', 'object_lost_s', 'obstacle_step_m', 'obstacle_clear_s'):
        if lg[k] < 0:
            raise ConfigError(f'logging.{k} harus >= 0')
    cfg['cameras'] = cams
    return cfg


def default_config_path() -> str:
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('b100_gcs'), 'config', 'gcs.yaml')
    except Exception:  # noqa: BLE001  (tanpa lingkungan ROS: pakai salinan sumber)
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'config', 'gcs.yaml')


def load_config(path: str = '') -> dict:
    path = path or default_config_path()
    try:
        with open(path, 'r') as f:
            raw = yaml.safe_load(f)
    except OSError as err:
        raise ConfigError(f'tidak bisa membaca {path}: {err}') from err
    except yaml.YAMLError as err:
        raise ConfigError(f'YAML tidak valid di {path}: {err}') from err
    cfg = validate(raw)
    cfg['_path'] = path
    return cfg
