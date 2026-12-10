"""
Node object_spatial_estimation (Frustum-Based Point Selection).

Masukan
    /{camera}/detections   b100_interfaces/DetectionArray  (bbox, skor, stamp, optical frame)
    lidar_topic            sensor_msgs/PointCloud2         (hasil LiDAR Processing)
    /{camera}/camera_info  sensor_msgs/CameraInfo          (intrinsik, nilai terakhir)
    /tf_static, /tf        TF2                             (ekstrinsik sensor)
Keluaran
    output_topic           b100_interfaces/SpatialObjectArray (frame base_link)
    markers_topic          visualization_msgs/MarkerArray      (opsional, objek VALID)
    frustum_points_topic   sensor_msgs/PointCloud2              (opsional, debug seleksi)

Sinkronisasi: ApproximateTimeSynchronizer per kamera ([detections, lidar]); satu
SpatialObjectArray per pasangan yang berhasil disinkronkan.

Kebijakan TF2: lookup SELALU di stamp data, tidak pernah Time(0) (TF terbaru).
    T_optical_from_lidar : lookup(optical_frame, lidar_frame, stamp cloud)
    T_base_from_optical  : lookup(base_frame, optical_frame, stamp deteksi)
Transformasi statis (dudukan sensor, /tf_static) berlaku di semua waktu, sehingga
lookup berbasis stamp langsung berhasil; transformasi dinamis (/tf) diinterpolasi
tepat di stamp tersebut dan ditunggu paling lama tf_timeout_s. Gerak UGV di antara
stamp gambar dan stamp cloud TIDAK dikompensasi (butuh lookup_transform_full + odom).
"""
from collections import Counter
from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional

from b100_interfaces.msg import DetectionArray, SpatialObjectArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import MarkerArray

from . import ros_conversions as conv
from .data_types import (
    AlgorithmParams,
    FrameInput,
    StageFailure,
    STATUS_NO_LIDAR_POINTS,
    STATUS_PROCESSING_FAILED,
    STATUS_VALID,
)
from .pipeline import make_failed_results, process_frame

DEFAULTS = {
    'base_frame': 'base_link',
    'cameras': ['cam1'],
    'detections_topic': '/{camera}/detections',
    'camera_info_topic': '/{camera}/camera_info',
    'lidar_topic': '/lidar/points',
    'lidar_qos_reliability': 'reliable',      # 'reliable' | 'best_effort' (samakan publisher)
    'lidar_qos_depth': 2,
    'sync_slop_s': 0.05,
    'sync_queue_size': 10,
    'tf_timeout_s': 0.05,
    'output_topic': '/perception/spatial_objects',
    'publish_markers': True,
    'markers_topic': '/perception/spatial_objects/markers',
    'marker_lifetime_s': 0.5,
    'publish_frustum_points': False,
    'frustum_points_topic': '/perception/frustum_points',
    'stats_period_s': 10.0,
}
ALGO_PREFIXES = ('frustum', 'selection', 'distance')
WARN_PERIOD_S = 5.0


@dataclass
class CameraStats:
    """Statistik per kamera dalam satu periode log."""

    detections: int = 0
    pairs: int = 0
    dt_ms: List[float] = field(default_factory=list)     # stamp deteksi - stamp cloud
    proc_ms: List[float] = field(default_factory=list)
    statuses: Counter = field(default_factory=Counter)
    frame_failures: Counter = field(default_factory=Counter)
    stage_failures: Counter = field(default_factory=Counter)
    last_det_ns: Optional[int] = None


class ObjectSpatialEstimation(Node):
    """Kerangka ROS: parameter, subscriber, sinkronisasi, TF2, callback, publisher."""

    def __init__(self):
        super().__init__('object_spatial_estimation',
                         automatically_declare_parameters_from_overrides=True)
        for name, default in DEFAULTS.items():
            if not self.has_parameter(name):
                self.declare_parameter(name, default)

        def p(name):
            return self.get_parameter(name).value

        self.base_frame = str(p('base_frame'))
        self.cameras = [str(c) for c in p('cameras')]
        self.slop_s = float(p('sync_slop_s'))
        self.tf_timeout = Duration(seconds=float(p('tf_timeout_s')))
        self.publish_markers = bool(p('publish_markers'))
        self.marker_lifetime_s = float(p('marker_lifetime_s'))
        self.publish_frustum_points = bool(p('publish_frustum_points'))
        self.stats_period_s = float(p('stats_period_s'))
        self.algo_params = AlgorithmParams(**{
            prefix: {k: v.value for k, v in self.get_parameters_by_prefix(prefix).items()}
            for prefix in ALGO_PREFIXES})

        reliability = str(p('lidar_qos_reliability')).lower()
        if reliability not in ('reliable', 'best_effort'):
            raise ValueError("lidar_qos_reliability harus 'reliable' atau 'best_effort'")
        lidar_qos = QoSProfile(
            reliability=(ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                         else ReliabilityPolicy.BEST_EFFORT),
            history=HistoryPolicy.KEEP_LAST, depth=int(p('lidar_qos_depth')))
        det_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST, depth=10)

        # TF2. Subscriber /tf dan /tf_static berada di ReentrantCallbackGroup milik
        # TransformListener; dengan MultiThreadedExecutor (lihat main) TF tetap masuk
        # selama callback sinkronisasi menunggu lookup (tf_timeout_s).
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Publisher.
        self.pub_objects = self.create_publisher(SpatialObjectArray, p('output_topic'), 10)
        self.pub_markers = (self.create_publisher(MarkerArray, p('markers_topic'), 10)
                            if self.publish_markers else None)
        self.pub_points = (self.create_publisher(PointCloud2, p('frustum_points_topic'), 2)
                           if self.publish_frustum_points else None)

        # Subscriber + sinkronisasi. Satu subscriber LiDAR dipakai bersama semua kamera.
        self.camera_models: Dict[str, object] = {}
        self.stats = {cam: CameraStats() for cam in self.cameras}
        self.cloud_count = 0
        self.last_cloud_ns: Optional[int] = None
        self._last_warn: Dict[str, float] = {}
        self._keep = []

        self.lidar_sub = Subscriber(self, PointCloud2, p('lidar_topic'), qos_profile=lidar_qos)
        self.lidar_sub.registerCallback(self._on_cloud_received)
        for cam in self.cameras:
            det_topic = str(p('detections_topic')).format(camera=cam)
            info_topic = str(p('camera_info_topic')).format(camera=cam)
            det_sub = Subscriber(self, DetectionArray, det_topic, qos_profile=det_qos)
            det_sub.registerCallback(self._on_detections_received, cam)
            sync = ApproximateTimeSynchronizer([det_sub, self.lidar_sub],
                                               int(p('sync_queue_size')), self.slop_s)
            sync.registerCallback(self._on_synced, cam)
            # CameraInfo: BEST_EFFORT agar cocok dengan publisher RELIABLE maupun BEST_EFFORT.
            info_sub = self.create_subscription(
                CameraInfo, info_topic,
                lambda msg, c=cam: self._on_camera_info(msg, c), qos_profile_sensor_data)
            self._keep += [det_sub, sync, info_sub]
            self.get_logger().info(f'[{cam}] deteksi: {det_topic} | camera_info: {info_topic}')

        self.create_timer(self.stats_period_s, self._log_stats)
        self.get_logger().info(
            f'object_spatial_estimation aktif | lidar: {p("lidar_topic")} ({reliability}) | '
            f'output: {p("output_topic")} (frame {self.base_frame}) | slop {self.slop_s}s | '
            f'TF: lookup di stamp data (cloud untuk LiDAR->optical, deteksi untuk '
            f'optical->{self.base_frame}), tf_timeout {p("tf_timeout_s")}s | '
            f'param algoritma: ' + ', '.join(
                f'{k}={len(getattr(self.algo_params, k))}' for k in ALGO_PREFIXES))

    # ------------------------------------------------------------------ callback
    def _on_cloud_received(self, msg: PointCloud2):
        self.cloud_count += 1
        self.last_cloud_ns = conv.stamp_to_ns(msg.header.stamp)

    def _on_detections_received(self, msg: DetectionArray, cam: str):
        st = self.stats[cam]
        st.detections += 1
        st.last_det_ns = conv.stamp_to_ns(msg.header.stamp)

    def _on_camera_info(self, msg: CameraInfo, cam: str):
        first = cam not in self.camera_models
        self.camera_models[cam] = conv.camera_info_to_model(msg, cam)
        if first:
            m = self.camera_models[cam]
            note = 'K = 0 (kamera belum dikalibrasi)' if not np.any(m.K) else 'K terisi'
            self.get_logger().info(f'[{cam}] CameraInfo diterima: {m.width}x{m.height}, '
                                   f'frame {m.frame_id}, {note}')

    def _on_synced(self, det_msg: DetectionArray, cloud_msg: PointCloud2, cam: str):
        t0 = time.perf_counter()
        st = self.stats[cam]
        det_ns = conv.stamp_to_ns(det_msg.header.stamp)
        cloud_ns = conv.stamp_to_ns(cloud_msg.header.stamp)
        st.pairs += 1
        st.dt_ms.append((det_ns - cloud_ns) / 1e6)

        detections = conv.detection_array_to_inputs(det_msg, cam)
        results, selections = [], []
        if detections:
            frame, key, reason = self._build_frame(cam, det_msg, cloud_msg, detections)
            if frame is None:
                st.frame_failures[key] += 1
                self._warn_throttled(f'{cam}:{key}',
                                     f'[{cam}] semua objek PROCESSING_FAILED: {reason}')
                results = make_failed_results(detections)
            else:
                out = process_frame(frame, self.algo_params)
                results, selections = out.results, out.selections
                for failure in out.failures:
                    self._report_stage_failure(cam, failure)

        self._publish(cam, det_msg, cloud_msg, results, selections)
        st.statuses.update(r.status for r in results)
        st.proc_ms.append((time.perf_counter() - t0) * 1000.0)

    # ------------------------------------------------------------------ bantuan
    def _build_frame(self, cam, det_msg, cloud_msg, detections):
        """Susun FrameInput. Output: (FrameInput, None, None) atau (None, kunci, alasan)."""
        optical_frame = det_msg.header.frame_id
        lidar_frame = cloud_msg.header.frame_id
        camera = self.camera_models.get(cam)

        problem = conv.camera_model_problem(camera, optical_frame, det_msg.image_width,
                                            det_msg.image_height)
        if problem:
            return None, 'camera_info', problem
        if not lidar_frame:
            return None, 'pointcloud', 'frame_id PointCloud2 kosong'
        # Stamp 0 berarti "TF terbaru" bagi tf2; ditolak agar tidak terjadi diam-diam.
        if conv.stamp_to_ns(det_msg.header.stamp) == 0 or \
                conv.stamp_to_ns(cloud_msg.header.stamp) == 0:
            return None, 'stamp', 'stamp deteksi/cloud = 0 (tf2 akan memakai TF terbaru)'

        try:
            T_optical_from_lidar = self._lookup(optical_frame, lidar_frame,
                                                cloud_msg.header.stamp)
            T_base_from_optical = self._lookup(self.base_frame, optical_frame,
                                               det_msg.header.stamp)
        except (TransformException, ValueError) as err:
            return None, 'tf', f'lookup TF gagal: {type(err).__name__}: {err}'

        try:
            points_lidar = conv.pointcloud2_to_xyz(cloud_msg)
        except Exception as err:  # noqa: BLE001
            return None, 'pointcloud', f'konversi PointCloud2 gagal: {err}'

        frame = FrameInput(
            camera_id=cam, stamp_ns=conv.stamp_to_ns(det_msg.header.stamp),
            cloud_stamp_ns=conv.stamp_to_ns(cloud_msg.header.stamp),
            detections=detections, points_lidar=points_lidar, lidar_frame=lidar_frame,
            camera=camera, base_frame=self.base_frame,
            T_optical_from_lidar=T_optical_from_lidar,
            T_base_from_optical=T_base_from_optical)
        return frame, None, None

    def _lookup(self, target: str, source: str, stamp) -> np.ndarray:
        """Lookup TF2 di stamp data (bukan Time(0)) -> matriks T_target_from_source (4,4)."""
        tf = self.tf_buffer.lookup_transform(target, source, Time.from_msg(stamp),
                                             timeout=self.tf_timeout)
        return conv.transform_to_matrix(tf)

    def _publish(self, cam, det_msg, cloud_msg, results, selections):
        stamp, cloud_stamp = det_msg.header.stamp, cloud_msg.header.stamp
        self.pub_objects.publish(
            conv.results_to_msg(results, stamp, self.base_frame, cam, cloud_stamp))
        if self.pub_markers is not None and self.pub_markers.get_subscription_count() > 0:
            self.pub_markers.publish(conv.results_to_markers(
                results, stamp, self.base_frame, cam, self.marker_lifetime_s))
        if (self.pub_points is not None and selections
                and self.pub_points.get_subscription_count() > 0):
            pts = np.concatenate([np.asarray(s.points_optical, np.float32).reshape(-1, 3)
                                  for s in selections])
            self.pub_points.publish(conv.points_to_cloud(pts, det_msg.header.frame_id, stamp))

    def _report_stage_failure(self, cam: str, failure: StageFailure):
        self.stats[cam].stage_failures[failure.stage] += 1
        if failure.not_implemented:
            self._warn_throttled(
                f'ni:{failure.stage}',
                f'belum diimplementasikan: {failure.stage} -> objek PROCESSING_FAILED',
                period=self.stats_period_s)
        else:
            where = ('frame' if failure.detection_id is None
                     else f'deteksi {failure.detection_id}')
            self._warn_throttled(f'err:{cam}:{failure.stage}',
                                 f'[{cam}] {failure.stage} gagal ({where}): {failure.error}')

    def _warn_throttled(self, key: str, msg: str, period: float = WARN_PERIOD_S):
        now = time.monotonic()
        if now - self._last_warn.get(key, -1e18) >= period:
            self._last_warn[key] = now
            self.get_logger().warning(msg)

    def _log_stats(self):
        """Log statistik sinkronisasi per kamera, lalu reset penghitung."""
        for cam, st in self.stats.items():
            parts = [f'[{cam}] {self.stats_period_s:.0f}s: deteksi {st.detections}, '
                     f'cloud {self.cloud_count}, pasangan tersinkron {st.pairs}']
            if st.dt_ms:
                dt = np.asarray(st.dt_ms)
                parts.append(f'dt(deteksi-cloud) rata-rata {dt.mean():+.1f} ms, '
                             f'|maks| {np.abs(dt).max():.1f} ms')
            if st.last_det_ns is not None and self.last_cloud_ns is not None:
                parts.append(f'selisih stamp terakhir diterima (deteksi-cloud) '
                             f'{(st.last_det_ns - self.last_cloud_ns) / 1e6:+.1f} ms')
            if st.pairs == 0 and st.detections > 0 and self.cloud_count > 0:
                parts.append(f'TIDAK ADA PASANGAN dalam slop {self.slop_s}s '
                             f'(periksa timestamp kamera/LiDAR)')
            if st.statuses:
                parts.append(f'objek VALID {st.statuses[STATUS_VALID]}, '
                             f'NO_LIDAR_POINTS {st.statuses[STATUS_NO_LIDAR_POINTS]}, '
                             f'PROCESSING_FAILED {st.statuses[STATUS_PROCESSING_FAILED]}')
            if st.frame_failures:
                parts.append(f'gagal tingkat frame {dict(st.frame_failures)}')
            if st.stage_failures:
                parts.append(f'gagal per tahap {dict(st.stage_failures)}')
            if st.proc_ms:
                parts.append(f'proses rata-rata {np.mean(st.proc_ms):.1f} ms')
            self.get_logger().info(' | '.join(parts))
            self.stats[cam] = CameraStats(last_det_ns=st.last_det_ns)
        self.cloud_count = 0


def main(args=None):
    rclpy.init(args=args)
    node = ObjectSpatialEstimation()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
