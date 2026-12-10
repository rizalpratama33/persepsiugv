"""
Node obstacle_ahead: rintangan di koridor depan UGV dari point cloud non-ground.

Masukan
    input_topic    sensor_msgs/PointCloud2  non-ground (lidar_preprocessing, /lidar/points)
    /tf_static     TF2                      base_frame <- frame_id cloud
Keluaran (semua tipe standar ROS)
    status_topic   std_msgs/UInt8           0 CLEAR, 1 OBSTACLE, 2 NO_DATA
    range_topic    sensor_msgs/Range        x rintangan terdekat di koridor (base_frame)
                                            +Inf = koridor bersih, NaN = tidak ada data valid
    markers_topic  visualization_msgs/MarkerArray  koridor + kotak rintangan (RViz)
    points_topic   sensor_msgs/PointCloud2  (opsional) titik di dalam koridor, base_frame

Metode: lihat algorithms/corridor.py. Satu scan = satu keputusan (tanpa akumulasi).

Kebijakan data tidak valid: TF base_frame <- frame cloud dicari di stamp cloud; bila gagal
(atau cloud rusak), scan dibuang dan NO_DATA diterbitkan. Watchdog menerbitkan NO_DATA
berulang bila tidak ada scan yang berhasil diproses selama stale_timeout_s. NO_DATA
TIDAK BOLEH dianggap aman; hanya CLEAR yang berarti koridor bersih.
"""
from collections import Counter
from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional

from geometry_msgs.msg import Point
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, Range
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA, Header, UInt8
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .algorithms.corridor import (
    BLOCK_DEFAULTS,
    config_notes,
    CorridorResult,
    detect,
    half_width,
    read_config,
)

STATUS_CLEAR = 0
STATUS_OBSTACLE = 1
STATUS_NO_DATA = 2
STATUS_NAMES = {STATUS_CLEAR: 'CLEAR', STATUS_OBSTACLE: 'OBSTACLE', STATUS_NO_DATA: 'NO_DATA'}

DEFAULTS = {
    'input_topic': '/lidar/points',
    'input_qos_reliability': 'reliable',      # 'reliable' | 'best_effort'
    'input_qos_depth': 2,
    'base_frame': 'base_link',
    'tf_timeout_s': 0.05,
    'status_topic': '/perception/obstacle_ahead/status',
    'range_topic': '/perception/obstacle_ahead/range',
    'markers_topic': '/perception/obstacle_ahead/markers',
    'publish_corridor_points': False,
    'points_topic': '/perception/obstacle_ahead/points',
    'stale_timeout_s': 0.5,
    'watchdog_period_s': 0.1,
    'stats_period_s': 10.0,
}
WARN_PERIOD_S = 5.0
# Parameter bawaan rclpy (Jazzy) yang selalu ada di setiap node.
ROS_BUILTIN_PARAMS = ('use_sim_time', 'start_type_description_service')

COLOR = {
    STATUS_CLEAR: ColorRGBA(r=0.1, g=0.8, b=0.2, a=1.0),
    STATUS_OBSTACLE: ColorRGBA(r=0.9, g=0.1, b=0.1, a=1.0),
    STATUS_NO_DATA: ColorRGBA(r=1.0, g=0.75, b=0.0, a=1.0),
}
COLOR_OBSTACLE_BOX = ColorRGBA(r=0.9, g=0.1, b=0.1, a=0.5)
COLOR_TEXT = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)


@dataclass
class AheadStats:
    """Statistik satu periode log."""

    received: int = 0
    status: Counter = field(default_factory=Counter)
    no_data: Counter = field(default_factory=Counter)
    corridor_points: List[int] = field(default_factory=list)
    nearest_m: List[float] = field(default_factory=list)
    total_ms: List[float] = field(default_factory=list)


def quat_to_matrix(q) -> np.ndarray:
    """geometry_msgs/Quaternion -> matriks rotasi (3,3)."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def cloud_to_xyz(msg: PointCloud2) -> np.ndarray:
    """PointCloud2 (layout apa pun yang punya x, y, z) -> (N,3) float64, NaN dibuang."""
    names = [f.name for f in msg.fields]
    missing = [n for n in ('x', 'y', 'z') if n not in names]
    if missing:
        raise ValueError(f'PointCloud2 tidak punya field {missing} (tersedia: {names})')
    pts = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True)
    return np.column_stack([pts['x'], pts['y'], pts['z']]).astype(np.float64)


class ObstacleAhead(Node):
    """Kerangka ROS: parameter, TF2, subscriber, publisher, watchdog, statistik."""

    def __init__(self):
        super().__init__('obstacle_ahead', automatically_declare_parameters_from_overrides=True)
        for name, default in DEFAULTS.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, default)
        self._reject_unknown_parameters()

        def p(name):
            return self.get_parameter(name).value

        blocks = {block: {k: v.value for k, v in self.get_parameters_by_prefix(block).items()}
                  for block in BLOCK_DEFAULTS}
        self.cfg = read_config(blocks)
        self.base_frame = str(p('base_frame'))
        self.tf_timeout = Duration(seconds=float(p('tf_timeout_s')))
        self.stale_timeout_s = float(p('stale_timeout_s'))
        self.stats_period_s = float(p('stats_period_s'))
        self.publish_points = bool(p('publish_corridor_points'))
        reliability = str(p('input_qos_reliability')).lower()
        if reliability not in ('reliable', 'best_effort'):
            raise ValueError("input_qos_reliability harus 'reliable' atau 'best_effort'")
        if not self.base_frame:
            raise ValueError('base_frame tidak boleh kosong (koridor didefinisikan di frame '
                             'bodi UGV)')
        for name in ('stale_timeout_s', 'watchdog_period_s', 'stats_period_s', 'tf_timeout_s'):
            if float(p(name)) <= 0.0:
                raise ValueError(f'{name} harus > 0')
        if int(p('input_qos_depth')) < 1:
            raise ValueError('input_qos_depth harus >= 1')

        c = self.cfg['corridor']
        self.hw = half_width(self.cfg)
        self.x_min = c['front_offset_m']
        self.x_max = c['max_distance_m']
        # Range mengasumsikan kerucut; koridor berbentuk kotak. field_of_view = sudut yang
        # dibentuk lebar koridor di ujung jauhnya (pendekatan, hanya informasi).
        self.fov = 2.0 * math.atan2(self.hw, self.x_max)

        # TF2: subscriber /tf dan /tf_static di ReentrantCallbackGroup milik
        # TransformListener; callback cloud dan watchdog memakai grup default node
        # (mutually exclusive), sehingga keadaan node tidak diakses paralel.
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        out_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        self.pub_status = self.create_publisher(UInt8, str(p('status_topic')), out_qos)
        self.pub_range = self.create_publisher(Range, str(p('range_topic')), out_qos)
        self.pub_markers = self.create_publisher(MarkerArray, str(p('markers_topic')), 1)
        self.pub_points = (self.create_publisher(PointCloud2, str(p('points_topic')), 1)
                           if self.publish_points else None)
        in_qos = QoSProfile(
            reliability=(ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                         else ReliabilityPolicy.BEST_EFFORT),
            history=HistoryPolicy.KEEP_LAST, depth=int(p('input_qos_depth')))
        self.input_topic = str(p('input_topic'))
        self.create_subscription(PointCloud2, self.input_topic, self._on_cloud, in_qos)

        self.last_ok_mono: Optional[float] = None
        self.start_mono = time.monotonic()
        self.stats = AheadStats()
        self._last_warn: Dict[str, float] = {}
        self.create_timer(float(p('watchdog_period_s')), self._watchdog)
        self.create_timer(self.stats_period_s, self._log_stats)

        k = self.cfg['cluster']
        self.get_logger().info(
            f'obstacle_ahead (BASELINE, per scan) aktif | {self.input_topic} ({reliability}) '
            f'-> {p("status_topic")}, {p("range_topic")} | koridor di {self.base_frame}: '
            f'x {self.x_min:g}..{self.x_max:g} m (dari origin {self.base_frame}), '
            f'|y| <= {self.hw:g} m (lebar UGV {c["ugv_width_m"]:g} m + margin '
            f'{c["lateral_margin_m"]:g} m/sisi) | cluster sel {k["cell_size_m"]:g} m, '
            f'min {k["min_points"]} titik | stale {self.stale_timeout_s:g} s')
        for note in config_notes(self.cfg):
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
        self.stats.received += 1
        stamp = msg.header.stamp
        frame_id = msg.header.frame_id
        if stamp.sec == 0 and stamp.nanosec == 0:
            self._no_data('stamp_nol', 'stamp cloud = 0; scan dibuang')
            return
        if not frame_id:
            self._no_data('frame_id_kosong', 'frame_id cloud kosong; scan dibuang')
            return
        try:
            rot, trans = self._lookup(frame_id, stamp)
        except TransformException as err:
            self._no_data('tf', f'TF {self.base_frame} <- {frame_id} gagal: {err}; scan '
                                f'dibuang', stamp)
            return
        try:
            xyz = cloud_to_xyz(msg)
        except (ValueError, KeyError) as err:
            self._no_data('format', f'format PointCloud2 tidak didukung: {err}', stamp)
            return
        try:
            result = detect(xyz @ rot.T + trans, self.cfg)
        except Exception as err:  # noqa: BLE001 - error apa pun: jangan klaim bersih
            self._no_data('proses', f'deteksi gagal: {type(err).__name__}: {err}', stamp)
            return

        status = STATUS_OBSTACLE if result.obstacles else STATUS_CLEAR
        header = Header(stamp=stamp, frame_id=self.base_frame)
        self._publish(status, header, result)
        self.last_ok_mono = time.monotonic()

        st = self.stats
        st.status[status] += 1
        st.corridor_points.append(result.counts['corridor'])
        if result.obstacles:
            st.nearest_m.append(result.nearest_distance_m)
        st.total_ms.append((time.perf_counter() - t0) * 1000.0)

    def _watchdog(self):
        now = time.monotonic()
        if self.last_ok_mono is None:
            age = now - self.start_mono
            if age > self.stale_timeout_s:
                self._no_data('belum_ada_scan', f'belum ada scan valid di {self.input_topic} '
                                                f'sejak start ({age:.1f} s)', count=False)
        elif now - self.last_ok_mono > self.stale_timeout_s:
            self._no_data('basi', f'tidak ada scan valid selama {now - self.last_ok_mono:.2f} s',
                          count=False)

    # ------------------------------------------------------------------ keluaran
    def _no_data(self, key: str, reason: str, stamp=None, count: bool = True):
        if count:
            self.stats.no_data[key] += 1
        else:
            self.stats.no_data[f'watchdog:{key}'] += 1
        self._warn_throttled(key, f'NO_DATA: {reason}')
        header = Header(stamp=stamp if stamp is not None else self.get_clock().now().to_msg(),
                        frame_id=self.base_frame)
        self._publish(STATUS_NO_DATA, header, None, reason)

    def _publish(self, status: int, header: Header, result: Optional[CorridorResult],
                 reason: str = ''):
        self.pub_status.publish(UInt8(data=status))
        if status == STATUS_OBSTACLE:
            value = result.nearest_distance_m
        elif status == STATUS_CLEAR:
            value = math.inf
        else:
            value = math.nan
        self.pub_range.publish(Range(
            header=header, radiation_type=Range.INFRARED, field_of_view=float(self.fov),
            min_range=float(self.x_min), max_range=float(self.x_max), range=float(value),
            variance=0.0))
        if self.pub_markers.get_subscription_count() > 0:
            self.pub_markers.publish(self._markers(status, header, result, reason))
        if (result is not None and self.pub_points is not None
                and self.pub_points.get_subscription_count() > 0):
            self.pub_points.publish(point_cloud2.create_cloud_xyz32(
                header, result.corridor_points.astype(np.float32)))

    def _markers(self, status: int, header: Header, result: Optional[CorridorResult],
                 reason: str) -> MarkerArray:
        out = MarkerArray()
        out.markers.append(Marker(header=header, action=Marker.DELETEALL))

        outline = Marker(header=header, ns='corridor', id=0, type=Marker.LINE_STRIP,
                         action=Marker.ADD, color=COLOR[status])
        outline.pose.orientation.w = 1.0
        outline.scale.x = 0.05
        outline.points = [Point(x=float(x), y=float(y), z=0.0) for x, y in (
            (self.x_min, -self.hw), (self.x_max, -self.hw), (self.x_max, self.hw),
            (self.x_min, self.hw), (self.x_min, -self.hw))]
        out.markers.append(outline)

        if status == STATUS_OBSTACLE:
            text = f'RINTANGAN {result.nearest_distance_m:.2f} m'
        elif status == STATUS_CLEAR:
            text = 'BERSIH'
        else:
            text = f'NO DATA: {reason}'
        label = Marker(header=header, ns='status', id=0, type=Marker.TEXT_VIEW_FACING,
                       action=Marker.ADD, color=COLOR_TEXT, text=text)
        label.pose.position.x = float(self.x_min)
        label.pose.position.z = 1.0
        label.pose.orientation.w = 1.0
        label.scale.z = 0.4
        out.markers.append(label)

        if result is not None:
            for i, ob in enumerate(result.obstacles):
                box = Marker(header=header, ns='obstacles', id=i, type=Marker.CUBE,
                             action=Marker.ADD, color=COLOR_OBSTACLE_BOX)
                center = 0.5 * (ob.min_bound + ob.max_bound)
                size = np.maximum(ob.max_bound - ob.min_bound, 0.05)
                box.pose.position = Point(x=float(center[0]), y=float(center[1]),
                                          z=float(center[2]))
                box.pose.orientation.w = 1.0
                box.scale.x, box.scale.y, box.scale.z = (float(v) for v in size)
                out.markers.append(box)
        return out

    # ------------------------------------------------------------------ bantuan
    def _lookup(self, frame_id: str, stamp):
        """(R (3,3), t (3,)) base_frame <- frame_id di stamp cloud; identitas bila sama."""
        if frame_id == self.base_frame:
            return np.eye(3), np.zeros(3)
        tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time.from_msg(stamp),
                                             timeout=self.tf_timeout)
        t = tf.transform.translation
        return quat_to_matrix(tf.transform.rotation), np.array([t.x, t.y, t.z])

    def _warn_throttled(self, key: str, msg: str, period: float = WARN_PERIOD_S):
        now = time.monotonic()
        if now - self._last_warn.get(key, -1e18) >= period:
            self._last_warn[key] = now
            self.get_logger().warning(msg)

    def _log_stats(self):
        """Log statistik satu periode, lalu reset."""
        st = self.stats
        parts = [f'{self.stats_period_s:.0f}s: scan diterima {st.received}']
        if st.status:
            parts.append('status ' + ', '.join(f'{STATUS_NAMES[s]} {n}'
                                               for s, n in sorted(st.status.items())))
        if st.no_data:
            parts.append(f'NO_DATA {dict(st.no_data)}')
        if st.corridor_points:
            parts.append(f'titik koridor rata-rata {np.mean(st.corridor_points):.0f}')
        if st.nearest_m:
            parts.append(f'rintangan terdekat min {np.min(st.nearest_m):.2f} m / median '
                         f'{np.median(st.nearest_m):.2f} m')
        if st.total_ms:
            parts.append(f'waktu {np.mean(st.total_ms):.1f} ms (maks {np.max(st.total_ms):.1f})')
        log = self.get_logger().info if st.status else self.get_logger().warning
        log(' | '.join(parts))
        self.stats = AheadStats()


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = None
    try:
        node = ObstacleAhead()
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except ValueError as err:
        rclpy.logging.get_logger('obstacle_ahead').fatal(f'tidak dapat start: {err}')
        raise SystemExit(1)
    except Exception:  # noqa: BLE001
        # Ctrl-C saat executor membuat wait set: konteks sudah di-shutdown oleh handler
        # sinyal rclpy dan spin melempar RCLError. Itu keluar normal; error saat node
        # masih berjalan (rclpy.ok()) tetap dilempar.
        if rclpy.ok():
            raise
    finally:
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
