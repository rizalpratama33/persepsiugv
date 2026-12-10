"""
Node lidar_preprocessing: point cloud XYZI -> point cloud 3D non-ground.

Masukan
    input_topic         sensor_msgs/PointCloud2  x, y, z, intensity (lidar_acquisition,
                                                 atau langsung dari driver/rosbag)
    /tf_static, /tf     TF2                      base_frame <- frame_id cloud
Keluaran
    output_topic        sensor_msgs/PointCloud2  non-ground x, y, z, intensity, RELIABLE,
                                                 frame_id & stamp SAMA dengan masukan
    roi_debug_topic     sensor_msgs/PointCloud2  (opsional) lolos tahap 1
    ground_debug_topic  sensor_msgs/PointCloud2  (opsional) titik ground

Tahapan: lihat pipeline.py. Konsumen output_topic: Object Spatial Estimation
(b100_spatial_estimation, lidar_topic) dan Obstacle Detection.

Kebijakan TF2: lookup base_frame <- frame cloud di stamp cloud (tidak pernah TF
terbaru). Ekstrinsik LiDAR statis (/tf_static) tersedia di semua waktu. Bila lookup
gagal, scan DIBUANG dengan peringatan; scan tidak pernah diterbitkan tanpa self-filter
atau dengan tanah yang belum dipisahkan. base_frame kosong / sama dengan frame cloud:
tanpa TF (kotak self-filter dan tinggi diartikan di frame LiDAR, LiDAR dianggap datar).
"""
from collections import Counter
from dataclasses import dataclass, field
import time
from typing import Dict, List

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

from . import cloud_conversions as conv
from .algorithms.ground_segmentation import (
    describe_ground_params,
    GroundSegmentationUnavailable,
)
from .pipeline import BLOCK_DEFAULTS, LidarPreprocessor

DEFAULTS = {
    'input_topic': '/lidar/points_raw',
    'input_qos_reliability': 'reliable',      # 'reliable' | 'best_effort'
    'input_qos_depth': 2,
    'output_topic': '/lidar/points',
    'output_qos_depth': 2,
    'intensity_field': 'intensity',
    'base_frame': 'base_link',
    'tf_timeout_s': 0.05,
    'publish_debug_clouds': False,
    'roi_debug_topic': '/lidar/debug/roi',
    'ground_debug_topic': '/lidar/debug/ground',
    'stats_period_s': 10.0,
}
COUNT_KEYS = ('input', 'finite', 'range', 'height', 'self', 'ground', 'rnr_noise',
              'nonground', 'outlier_removed', 'output')
WARN_PERIOD_S = 5.0
# Parameter bawaan rclpy (Jazzy) yang selalu ada di setiap node.
ROS_BUILTIN_PARAMS = ('use_sim_time', 'start_type_description_service')


@dataclass
class PreprocessStats:
    """Statistik satu periode log."""

    received: int = 0
    published: int = 0
    dropped: Counter = field(default_factory=Counter)
    counts: Dict[str, List[int]] = field(default_factory=dict)
    timings_ms: Dict[str, List[float]] = field(default_factory=dict)
    diagnostics: Counter = field(default_factory=Counter)
    total_ms: List[float] = field(default_factory=list)


class LidarPreprocessing(Node):
    """Kerangka ROS: parameter, TF2, subscriber, publisher, statistik."""

    def __init__(self):
        super().__init__('lidar_preprocessing',
                         automatically_declare_parameters_from_overrides=True)
        for name, default in DEFAULTS.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, default)
        self._reject_unknown_parameters()

        def p(name):
            return self.get_parameter(name).value

        self.base_frame = str(p('base_frame'))
        self.intensity_field = str(p('intensity_field'))
        self.tf_timeout = Duration(seconds=float(p('tf_timeout_s')))
        self.publish_debug = bool(p('publish_debug_clouds'))
        self.stats_period_s = float(p('stats_period_s'))
        reliability = str(p('input_qos_reliability')).lower()
        if reliability not in ('reliable', 'best_effort'):
            raise ValueError("input_qos_reliability harus 'reliable' atau 'best_effort'")
        if self.stats_period_s <= 0.0:
            raise ValueError('stats_period_s harus > 0')
        for name in ('input_qos_depth', 'output_qos_depth'):
            if int(p(name)) < 1:
                raise ValueError(f'{name} harus >= 1')

        # Pipeline (validasi semua blok + konstruksi Patchwork++).
        blocks = {block: {k: v.value for k, v in self.get_parameters_by_prefix(block).items()}
                  for block in BLOCK_DEFAULTS}
        self.pre = LidarPreprocessor(blocks)

        # TF2: subscriber /tf dan /tf_static berada di ReentrantCallbackGroup milik
        # TransformListener; dengan MultiThreadedExecutor (main) TF tetap masuk selama
        # callback cloud berjalan. Callback cloud memakai grup default node (mutually
        # exclusive), sehingga Patchwork++ (berkeadaan) tidak dipanggil paralel.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        in_qos = QoSProfile(
            reliability=(ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                         else ReliabilityPolicy.BEST_EFFORT),
            history=HistoryPolicy.KEEP_LAST, depth=int(p('input_qos_depth')))
        # RELIABLE: wajib agar tersambung ke subscriber RELIABLE b100_spatial_estimation.
        out_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST,
                             depth=int(p('output_qos_depth')))
        self.pub = self.create_publisher(PointCloud2, str(p('output_topic')), out_qos)
        self.pub_roi = (self.create_publisher(PointCloud2, str(p('roi_debug_topic')), 1)
                        if self.publish_debug else None)
        self.pub_ground = (self.create_publisher(PointCloud2, str(p('ground_debug_topic')), 1)
                           if self.publish_debug else None)
        self.input_topic = str(p('input_topic'))
        self.sub = self.create_subscription(PointCloud2, self.input_topic, self._on_cloud,
                                            in_qos)

        self.stats = PreprocessStats()
        self._last_warn: Dict[str, float] = {}
        self.create_timer(self.stats_period_s, self._log_stats)

        cfg = self.pre.cfg
        self.get_logger().info(
            f'lidar_preprocessing aktif | input: {self.input_topic} ({reliability}) | '
            f'output non-ground: {p("output_topic")} (RELIABLE) | base_frame: '
            f'{self.base_frame or "(frame LiDAR, tanpa TF)"} | ROI r_xy '
            f'({cfg["roi"]["min_range_m"]}, {cfg["roi"]["max_range_m"]}] m, tinggi '
            f'{"aktif" if cfg["roi"]["use_height_limits"] else "mati"} | self-filter '
            f'{"aktif" if cfg["self_filter"]["enabled"] else "mati"} | ROR '
            f'{"aktif" if cfg["outlier"]["enabled"] else "mati"}')
        self.get_logger().info('Patchwork++: ' + ', '.join(
            describe_ground_params(self.pre.ground.applied)))
        for note in self.pre.notes:
            self.get_logger().warning(note)

    # ------------------------------------------------------------------ parameter
    def _reject_unknown_parameters(self):
        prefixes = tuple(f'{block}.' for block in BLOCK_DEFAULTS)
        unknown = sorted(
            n for n in self.list_parameters([], 0).names
            if n not in DEFAULTS and n not in ROS_BUILTIN_PARAMS
            and not n.startswith('qos_overrides.') and not n.startswith(prefixes))
        if unknown:
            raise ValueError(f'parameter tidak dikenal: {unknown} (yang dikenal: '
                             f'{sorted(DEFAULTS)} dan blok {sorted(BLOCK_DEFAULTS)})')

    # ------------------------------------------------------------------ callback
    def _on_cloud(self, msg: PointCloud2):
        t0 = time.perf_counter()
        st = self.stats
        st.received += 1
        frame_id = msg.header.frame_id
        if conv.stamp_to_ns(msg.header.stamp) == 0:
            self._drop('stamp_nol', 'stamp cloud = 0 (tf2 akan memakai TF terbaru); '
                                    'scan dibuang')
            return
        if not frame_id:
            self._drop('frame_id_kosong', 'frame_id cloud kosong; scan dibuang')
            return

        try:
            T_base_from_lidar = self._lookup_base_from_lidar(frame_id, msg.header.stamp)
        except (TransformException, ValueError) as err:
            self._drop('tf', f'lookup TF {self.base_frame} <- {frame_id} gagal: '
                             f'{type(err).__name__}: {err}; scan dibuang')
            return
        try:
            xyzi = conv.pointcloud2_to_xyzi(msg, self.intensity_field)
        except ValueError as err:
            self._drop('format', f'format PointCloud2 tidak didukung: {err}')
            return
        try:
            result = self.pre.process(xyzi, T_base_from_lidar)
        except Exception as err:  # noqa: BLE001 - error tahap mana pun: buang scan
            self._drop('proses', f'preprocessing gagal: {type(err).__name__}: {err}; '
                                 f'scan dibuang')
            return

        header = Header(stamp=msg.header.stamp, frame_id=frame_id)
        self.pub.publish(conv.xyzi_to_pointcloud2(result.nonground, header))
        st.published += 1
        if self.pub_roi is not None and self.pub_roi.get_subscription_count() > 0:
            self.pub_roi.publish(conv.xyzi_to_pointcloud2(result.roi, header))
        if self.pub_ground is not None and self.pub_ground.get_subscription_count() > 0:
            self.pub_ground.publish(conv.xyzi_to_pointcloud2(result.ground, header))

        for key, value in result.counts.items():
            st.counts.setdefault(key, []).append(value)
        for key, value in result.timings_ms.items():
            st.timings_ms.setdefault(key, []).append(value)
        st.diagnostics.update({k: v for k, v in result.diagnostics.items() if v})
        st.total_ms.append((time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------ bantuan
    def _lookup_base_from_lidar(self, frame_id: str, stamp) -> np.ndarray:
        """T_base_from_lidar (4,4) di stamp cloud; identitas bila tanpa base_frame."""
        if not self.base_frame or self.base_frame == frame_id:
            return np.eye(4)
        tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time.from_msg(stamp),
                                             timeout=self.tf_timeout)
        return conv.transform_to_matrix(tf)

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
                f'(lidar_acquisition berjalan? QoS cocok?)')
        else:
            parts = [f'{self.stats_period_s:.0f}s: diterima {st.received}, '
                     f'terbit {st.published}']
            if st.dropped:
                parts.append(f'dibuang {dict(st.dropped)}')
            if st.counts:
                parts.append('titik rata-rata ' + ' -> '.join(
                    f'{k} {np.mean(st.counts[k]):.0f}' for k in COUNT_KEYS
                    if k in st.counts))
            if st.timings_ms:
                parts.append('waktu rata-rata ' + ', '.join(
                    f'{k} {np.mean(v):.1f} ms' for k, v in st.timings_ms.items()))
            if st.total_ms:
                parts.append(f'total {np.mean(st.total_ms):.1f} ms '
                             f'(maks {np.max(st.total_ms):.1f})')
            if st.diagnostics:
                parts.append(f'diagnostik Patchwork++ (diperlakukan non-ground) '
                             f'{dict(st.diagnostics)}')
            self.get_logger().info(' | '.join(parts))
        self.stats = PreprocessStats()


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = None
    try:
        node = LidarPreprocessing()
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (ValueError, GroundSegmentationUnavailable) as err:
        rclpy.logging.get_logger('lidar_preprocessing').fatal(f'tidak dapat start: {err}')
        raise SystemExit(1)
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
