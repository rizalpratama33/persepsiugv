"""
Node lidar_acquisition: PointCloud2 driver (Velodyne VLP-32C) -> point cloud kanonik XYZI.

Masukan
    input_topic    sensor_msgs/PointCloud2  keluaran driver LiDAR (model apa pun) atau
                                            rosbag; wajib punya field x, y, z dan field
                                            intensitas (nama: intensity_field)
Keluaran
    output_topic   sensor_msgs/PointCloud2  x, y, z, intensity FLOAT32 (lihat
                                            cloud_format.py), QoS RELIABLE

Kebijakan
    - stamp TIDAK diubah (tidak di-restamp dengan waktu terima), agar sinkronisasi
      dengan kamera tetap memakai waktu pengukuran. Selisih (waktu terima - stamp)
      dilaporkan di log statistik.
    - Titik TIDAK disaring (NaN/Inf ikut); jumlah, urutan, dan organisasi cloud sama.
    - frame_id diganti dengan parameter frame_id bila diisi (mis. driver menerbitkan
      'velodyne' sedangkan TF memakai 'lidar_link'); kosong = frame_id driver dipakai.
    - Pesan dengan stamp 0, frame_id kosong, atau format tidak didukung DIBUANG dengan
      peringatan (tidak diteruskan dengan nilai tebakan).
"""
from collections import Counter
from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header

from .cloud_format import pointcloud2_to_xyzi, xyzi_to_pointcloud2

DEFAULTS = {
    'input_topic': '/lidar/driver/points',
    'input_qos_reliability': 'reliable',      # velodyne_transform_node: RELIABLE
    'input_qos_depth': 2,
    'output_topic': '/lidar/points_raw',
    'output_qos_depth': 2,
    'frame_id': 'lidar_link',                 # '' = pakai frame_id dari driver
    'intensity_field': 'intensity',
    'intensity_scale': 1.0 / 255.0,           # VLP-32C 0..255 -> 0..1
    'max_stamp_age_s': 0.5,
    'stats_period_s': 10.0,
}
WARN_PERIOD_S = 5.0
# Parameter bawaan rclpy (Jazzy) yang selalu ada di setiap node.
ROS_BUILTIN_PARAMS = ('use_sim_time', 'start_type_description_service')


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


@dataclass
class AcquisitionStats:
    """Statistik satu periode log."""

    received: int = 0
    published: int = 0
    dropped: Counter = field(default_factory=Counter)
    points: List[int] = field(default_factory=list)
    finite_frac: List[float] = field(default_factory=list)
    age_ms: List[float] = field(default_factory=list)          # waktu terima - stamp
    stamp_dt_ms: List[float] = field(default_factory=list)     # selisih stamp berurutan
    stamp_backwards: int = 0
    proc_ms: List[float] = field(default_factory=list)


class LidarAcquisition(Node):
    """Normalisasi PointCloud2 driver ke format kanonik XYZI."""

    def __init__(self):
        super().__init__('lidar_acquisition',
                         automatically_declare_parameters_from_overrides=True)
        for name, default in DEFAULTS.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, default)
        # Salah ketik di YAML ditolak, tidak diam-diam diabaikan.
        unknown = sorted(n for n in self.list_parameters([], 0).names
                         if n not in DEFAULTS and n not in ROS_BUILTIN_PARAMS
                         and not n.startswith('qos_overrides.'))
        if unknown:
            raise ValueError(f'parameter tidak dikenal: {unknown} '
                             f'(yang dikenal: {sorted(DEFAULTS)})')

        def p(name):
            return self.get_parameter(name).value

        self.input_topic = str(p('input_topic'))
        self.frame_id = str(p('frame_id'))
        self.intensity_field = str(p('intensity_field'))
        self.intensity_scale = float(p('intensity_scale'))
        self.max_stamp_age_s = float(p('max_stamp_age_s'))
        self.stats_period_s = float(p('stats_period_s'))
        reliability = str(p('input_qos_reliability')).lower()

        if reliability not in ('reliable', 'best_effort'):
            raise ValueError("input_qos_reliability harus 'reliable' atau 'best_effort'")
        if not self.intensity_field:
            raise ValueError('intensity_field tidak boleh kosong')
        if not (math.isfinite(self.intensity_scale) and self.intensity_scale > 0.0):
            raise ValueError(f'intensity_scale harus > 0, didapat {self.intensity_scale}')
        if self.stats_period_s <= 0.0:
            raise ValueError('stats_period_s harus > 0')
        for name in ('input_qos_depth', 'output_qos_depth'):
            if int(p(name)) < 1:
                raise ValueError(f'{name} harus >= 1')

        in_qos = QoSProfile(
            reliability=(ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                         else ReliabilityPolicy.BEST_EFFORT),
            history=HistoryPolicy.KEEP_LAST, depth=int(p('input_qos_depth')))
        # Publisher RELIABLE: tersambung ke subscriber RELIABLE maupun BEST_EFFORT.
        out_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST,
                             depth=int(p('output_qos_depth')))

        self.pub = self.create_publisher(PointCloud2, str(p('output_topic')), out_qos)
        self.sub = self.create_subscription(PointCloud2, self.input_topic, self._on_cloud,
                                            in_qos)

        self.stats = AcquisitionStats()
        self._last_stamp_ns: Optional[int] = None
        self._last_warn: Dict[str, float] = {}
        self._frame_note_done = False
        self.create_timer(self.stats_period_s, self._log_stats)

        self.get_logger().info(
            f'lidar_acquisition aktif | input: {self.input_topic} ({reliability}) | '
            f'output: {p("output_topic")} (XYZI float32, RELIABLE) | frame_id: '
            f'{self.frame_id or "(dari driver)"} | intensitas: field '
            f'"{self.intensity_field}" x {self.intensity_scale:g}')

    # ------------------------------------------------------------------ callback
    def _on_cloud(self, msg: PointCloud2):
        t0 = time.perf_counter()
        st = self.stats
        st.received += 1
        stamp_ns = _stamp_ns(msg.header.stamp)

        if stamp_ns == 0:
            self._drop('stamp_nol', 'stamp PointCloud2 = 0 (driver tidak mengisi waktu); '
                                    'pesan dibuang')
            return
        frame_id = self.frame_id or msg.header.frame_id
        if not frame_id:
            self._drop('frame_id_kosong', 'frame_id driver kosong dan parameter frame_id '
                                          'kosong; pesan dibuang')
            return
        try:
            xyzi = pointcloud2_to_xyzi(msg, self.intensity_field, self.intensity_scale)
        except ValueError as err:
            self._drop('format', f'format PointCloud2 tidak didukung: {err}')
            return

        if (self.frame_id and msg.header.frame_id != self.frame_id
                and not self._frame_note_done):
            self._frame_note_done = True
            self.get_logger().info(
                f'frame_id driver "{msg.header.frame_id}" diganti "{self.frame_id}" '
                f'(pastikan keduanya frame fisik yang sama)')

        out = xyzi_to_pointcloud2(xyzi, Header(stamp=msg.header.stamp, frame_id=frame_id),
                                  height=msg.height, width=msg.width)
        self.pub.publish(out)
        st.published += 1

        # Statistik.
        now_ns = self.get_clock().now().nanoseconds
        age_s = (now_ns - stamp_ns) / 1e9
        st.age_ms.append(age_s * 1000.0)
        if abs(age_s) > self.max_stamp_age_s:
            self._warn_throttled(
                'age', f'selisih waktu terima - stamp = {age_s * 1000.0:+.0f} ms '
                       f'(> {self.max_stamp_age_s * 1000.0:.0f} ms): periksa jam driver/'
                       f'sinkronisasi waktu LiDAR, atau use_sim_time saat memutar rosbag')
        if self._last_stamp_ns is not None:
            dt_ns = stamp_ns - self._last_stamp_ns
            if dt_ns <= 0:
                st.stamp_backwards += 1
            else:
                st.stamp_dt_ms.append(dt_ns / 1e6)
        self._last_stamp_ns = stamp_ns
        n = xyzi.shape[0]
        st.points.append(n)
        if n:
            st.finite_frac.append(float(np.isfinite(xyzi).all(axis=1).mean()))
        st.proc_ms.append((time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------ bantuan
    def _drop(self, key: str, msg: str):
        self.stats.dropped[key] += 1
        self._warn_throttled(f'drop:{key}', msg)

    def _warn_throttled(self, key: str, msg: str, period: float = WARN_PERIOD_S):
        now = time.monotonic()
        if now - self._last_warn.get(key, -1e18) >= period:
            self._last_warn[key] = now
            self.get_logger().warning(msg)

    def _log_stats(self):
        """Log statistik satu periode, lalu reset."""
        st = self.stats
        if st.received == 0:
            self.get_logger().warning(
                f'{self.stats_period_s:.0f}s: tidak ada PointCloud2 di {self.input_topic} '
                f'(driver berjalan? nama topic / QoS cocok?)')
        else:
            parts = [f'{self.stats_period_s:.0f}s: diterima {st.received}, '
                     f'terbit {st.published}']
            if st.dropped:
                parts.append(f'dibuang {dict(st.dropped)}')
            if st.stamp_dt_ms:
                parts.append(f'laju stamp {1000.0 / np.mean(st.stamp_dt_ms):.1f} Hz')
            if st.stamp_backwards:
                parts.append(f'stamp mundur/berulang {st.stamp_backwards}')
            if st.points:
                parts.append(f'titik/scan rata-rata {np.mean(st.points):.0f}')
            if st.finite_frac:
                parts.append(f'titik berhingga {100.0 * np.mean(st.finite_frac):.1f}%')
            if st.age_ms:
                age = np.asarray(st.age_ms)
                parts.append(f'terima-stamp rata-rata {age.mean():+.1f} ms, '
                             f'|maks| {np.abs(age).max():.1f} ms')
            if st.proc_ms:
                parts.append(f'proses rata-rata {np.mean(st.proc_ms):.2f} ms')
            self.get_logger().info(' | '.join(parts))
        self.stats = AcquisitionStats()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = LidarAcquisition()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except ValueError as err:   # konfigurasi tidak valid: berhenti dengan pesan jelas
        rclpy.logging.get_logger('lidar_acquisition').fatal(f'konfigurasi: {err}')
        raise SystemExit(1)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
