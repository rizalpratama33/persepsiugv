"""
Node gcs_perception_bridge: objek, peta lokal, rintangan -> GCS (5 Hz).

Pesan: MSG_OBJECTS, MSG_MAP, MSG_OBSTACLE.

Masukan (QoS perception.qos_reliability/qos_depth; default best-effort, keep-last 1)
  <camera>.detections_topic   b100_interfaces/DetectionArray   (per kamera aktif)
  perception.spatial_topic    b100_interfaces/SpatialObjectArray
  perception.map_topic        nav_msgs/OccupancyGrid  (frame base_link, orientasi identitas)
  perception.obstacle_topic   sensor_msgs/Range (obstacle_ahead; RELIABLE depth 10, terpisah
                              dari QoS di atas). '' = tidak dipakai, MSG_OBSTACLE tidak dikirim.

Per kamera, setiap tick:
  - SpatialObjectArray segar -> objek dengan posisi (CAM_SPATIAL); kelas/confidence dari
    DetectionArray ber-stamp sama;
  - hanya DetectionArray segar (LiDAR/spatial tidak jalan) -> objek dengan
    position_valid = false (CAM_DETECTIONS_ONLY);
  - tidak ada yang segar (> object_timeout_s) -> tidak ada objek (CAM_STALE).
Data lama tidak pernah dikirim ulang sebagai data baru. MSG_OBJECTS tetap dikirim walau
kosong (GCS memakainya untuk mendeteksi timeout perception).

Rintangan: semua Range yang masuk dalam satu periode digabung menjadi keadaan terburuk
(aggregate_obstacle); tanpa Range selama obstacle_timeout_s -> OBST_STALE.
"""
from collections import deque
import time

from b100_interfaces.msg import DetectionArray, SpatialObjectArray
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Range

from . import protocol as proto
from .config import ConfigError, load_config
from .perception_packer import aggregate_obstacle, check_grid, map_from_grid, \
    objects_from_detections, objects_from_spatial, obstacle_sample
from .udp_sender import UdpSender


def _stamp_ns(header) -> int:
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class PerceptionBridgeNode(Node):

    def __init__(self):
        super().__init__('gcs_perception_bridge')
        self.declare_parameter('config_file', '')
        self.declare_parameter('gcs_host', '')
        cfg = load_config(self.get_parameter('config_file').value,
                          self.get_parameter('gcs_host').value)
        net, per = cfg['network'], cfg['perception']
        self.per = per
        self.cameras = [c['camera_id'] for c in cfg['cameras'] if c['enabled']]
        self.sender = UdpSender(net['gcs_host'], net['data_port'], net['max_datagram_bytes'],
                                net['socket_sndbuf_bytes'])
        qos = QoSProfile(reliability=(ReliabilityPolicy.RELIABLE
                                      if per['qos_reliability'] == 'reliable'
                                      else ReliabilityPolicy.BEST_EFFORT),
                         history=HistoryPolicy.KEEP_LAST, depth=per['qos_depth'])
        self.det_cache = {c: deque(maxlen=per['detection_cache']) for c in self.cameras}
        self.spatial = {}          # camera_id -> (stamp_ns, msg, rx_mono)
        self.grid = None           # (msg, rx_mono)
        self.last_map_bytes = 0
        self.obst_samples = []     # (state, jarak) sejak tick sebelumnya
        self.obst_last = None      # (state, jarak) terakhir
        self.obst_last_rx = None   # monotonic
        self.obst_last_stamp = None
        self.obst_range = (float('nan'), float('nan'))
        self.counts = {'objects_msgs': 0, 'map_msgs': 0, 'map_rejected': 0,
                       'spatial_unknown_camera': 0, 'spatial_without_dets': 0,
                       'obstacle_msgs': 0, 'obstacle_state': {}}
        for cam in cfg['cameras']:
            if cam['enabled']:
                self.create_subscription(
                    DetectionArray, cam['detections_topic'],
                    lambda m, c=cam['camera_id']: self._on_dets(m, c), qos)
        self.create_subscription(SpatialObjectArray, per['spatial_topic'], self._on_spatial,
                                 qos)
        if per['map_topic']:
            self.create_subscription(OccupancyGrid, per['map_topic'], self._on_grid, qos)
        self.obstacle_topic = per['obstacle_topic']
        if self.obstacle_topic:
            obst_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                  history=HistoryPolicy.KEEP_LAST, depth=10)
            self.create_subscription(Range, self.obstacle_topic, self._on_obstacle, obst_qos)
        self.create_timer(1.0 / per['rate_hz'], self._tick)
        self.create_timer(10.0, self._log_stats)
        self.get_logger().info(
            f'gcs_perception_bridge aktif | kamera {self.cameras} | spatial '
            f'{per["spatial_topic"]} | peta {per["map_topic"] or "(mati)"} | rintangan '
            f'{self.obstacle_topic or "(mati)"} | {per["qos_reliability"]} '
            f'depth {per["qos_depth"]} | {per["rate_hz"]:g} Hz -> '
            f'{net["gcs_host"]}:{net["data_port"]}')

    def _on_dets(self, msg, camera_id):
        self.det_cache[camera_id].append((_stamp_ns(msg.header), msg, time.monotonic()))

    def _on_spatial(self, msg):
        if msg.camera_id not in self.det_cache:
            self.counts['spatial_unknown_camera'] += 1
            return
        self.spatial[msg.camera_id] = (_stamp_ns(msg.header), msg, time.monotonic())

    def _on_grid(self, msg):
        self.grid = (msg, time.monotonic())

    def _on_obstacle(self, msg):
        sample = obstacle_sample(msg)
        self.obst_samples.append(sample)
        self.obst_last = sample
        self.obst_last_rx = time.monotonic()
        self.obst_last_stamp = _stamp_ns(msg.header)
        self.obst_range = (float(msg.min_range), float(msg.max_range))

    def _dets_at(self, camera_id, stamp_ns):
        for s, m, _ in reversed(self.det_cache[camera_id]):
            if s == stamp_ns:
                return m
        return None

    def _tick(self):
        now = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds
        timeout = self.per['object_timeout_s']
        src = self.per['confidence_source']
        msg = proto.ObjectsMsg()
        for cam in self.cameras:
            sp = self.spatial.get(cam)
            cache = self.det_cache[cam]
            latest = cache[-1] if cache else None
            if sp is not None and now - sp[2] <= timeout:
                dets = self._dets_at(cam, sp[0])
                if dets is None:
                    self.counts['spatial_without_dets'] += 1
                objs, state, stamp = objects_from_spatial(sp[1], dets, src), \
                    proto.CAM_SPATIAL, sp[0]
            elif latest is not None and now - latest[2] <= timeout:
                objs, state, stamp = objects_from_detections(latest[1], src), \
                    proto.CAM_DETECTIONS_ONLY, latest[0]
            else:
                msg.cameras.append(proto.CameraState(cam, proto.CAM_STALE))
                continue
            age_ms = proto.clamp_u16((now_ns - stamp) / 1e6)
            for o in objs:
                o.age_ms = age_ms
            msg.objects.extend(objs)
            msg.cameras.append(proto.CameraState(cam, state, age_ms))
        if self.sender.send(proto.MSG_OBJECTS, proto.encode_objects(msg), now_ns):
            self.counts['objects_msgs'] += 1
        self._send_map(now, now_ns)
        if self.obstacle_topic:
            self._send_obstacle(now, now_ns)

    def _send_obstacle(self, now, now_ns):
        state, dist = aggregate_obstacle(self.obst_samples, self.obst_last, self.obst_last_rx,
                                         now, self.per['obstacle_timeout_s'])
        self.obst_samples = []
        age = None if self.obst_last_stamp is None else (now_ns - self.obst_last_stamp) / 1e6
        msg = proto.ObstacleMsg(state, dist, self.obst_range[0], self.obst_range[1],
                                proto.clamp_u16(age))
        if self.sender.send(proto.MSG_OBSTACLE, proto.encode_obstacle(msg), now_ns):
            self.counts['obstacle_msgs'] += 1
            name = proto.OBST_NAMES[state]
            self.counts['obstacle_state'][name] = self.counts['obstacle_state'].get(name, 0) + 1

    def _send_map(self, now, now_ns):
        if self.grid is None or now - self.grid[1] > self.per['map_timeout_s']:
            return
        grid = self.grid[0]
        reason = check_grid(grid, self.per['base_frame'])
        if reason is not None:
            self.counts['map_rejected'] += 1
            self.get_logger().warning(f'peta tidak dikirim: {reason}',
                                      throttle_duration_sec=5.0)
            return
        payload = proto.encode_map(map_from_grid(grid), self.per['zlib_level'])
        if self.sender.send(proto.MSG_MAP, payload, now_ns):
            self.counts['map_msgs'] += 1
            self.last_map_bytes = len(payload)

    def _log_stats(self):
        c, s = self.counts, self.sender.stats
        self.get_logger().info(
            f'objek {c["objects_msgs"]} pesan, peta {c["map_msgs"]} (ditolak '
            f'{c["map_rejected"]}) | spatial tanpa deteksi cocok {c["spatial_without_dets"]}, '
            f'kamera tak dikenal {c["spatial_unknown_camera"]} | rintangan '
            f'{c["obstacle_msgs"]} pesan {c["obstacle_state"]} | UDP error '
            f'{s["send_errors"]} | peta terakhir {self.last_map_bytes} B')
        for k in c:
            c[k] = {} if k == 'obstacle_state' else 0


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PerceptionBridgeNode()
        rclpy.spin(node)
    except (ConfigError, OSError) as err:
        print(f'[gcs_perception_bridge] tidak bisa start: {err}', flush=True)
        raise SystemExit(1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001
        # Ctrl-C saat executor sedang membuat wait set: konteks sudah di-shutdown oleh
        # handler sinyal rclpy dan spin melempar RCLError. Itu keluar normal; error saat
        # node masih berjalan (rclpy.ok()) tetap dilempar.
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
