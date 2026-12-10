"""
Node gcs_video (satu proses per kamera).

Frame kamera + DetectionArray -> overlay burned-in -> H.264/H.265 -> RTP/UDP ke GCS.

Masukan  (dari blok cameras di config_file, entri camera_id)
  image_topic       sensor_msgs/Image (rgb8/bgr8/mono8), RELIABLE depth video.image_qos_depth
  detections_topic  b100_interfaces/DetectionArray (stamp = stamp gambar)
Keluaran
  RTP video di network.gcs_host:<port kamera>
  MSG_STREAM_INFO (protocol.py) tiap video.info_period_s di network.data_port

Laju: semua frame masuk sinkronisasi; OutputPacer menurunkan keluaran ke video.fps
(berdasarkan stamp) dan mendahulukan frame yang punya deteksi sendiri. Konversi
cv_bridge hanya untuk frame yang dikirim. Video tetap dikirim walau tidak ada
deteksi/objek. Overlay hanya memakai DetectionArray ber-stamp sama (frame_sync.py).
"""
import time

from b100_interfaces.msg import DetectionArray
import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from . import protocol as proto
from .config import camera_entry, ConfigError, load_config
from .frame_sync import FrameDetectionSync, OutputPacer
from .overlay import boxes_from_detections, draw_overlay
from .udp_sender import UdpSender
from .video_encoder import VideoEncoder


def _stamp_ns(header) -> int:
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def _qos(reliability: str, depth: int) -> QoSProfile:
    return QoSProfile(reliability=(ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                                   else ReliabilityPolicy.BEST_EFFORT),
                      history=HistoryPolicy.KEEP_LAST, depth=int(depth))


class VideoGatewayNode(Node):

    def __init__(self):
        super().__init__('gcs_video')
        self.declare_parameter('config_file', '')
        self.declare_parameter('camera_id', 'cam1')
        self.declare_parameter('gcs_host', '')
        cfg = load_config(self.get_parameter('config_file').value,
                          self.get_parameter('gcs_host').value)
        self.camera_id = self.get_parameter('camera_id').value
        cam = camera_entry(cfg, self.camera_id)
        net, vid = cfg['network'], cfg['video']
        self.vid = vid
        self.port = cam['port']
        self.pacer = OutputPacer(vid['fps'])
        self.max_width = int(vid['max_width'])
        self.bridge = CvBridge()
        self.sync = FrameDetectionSync(vid['overlay_max_wait_s'], vid['detection_bypass_s'],
                                       vid['frame_queue_max'])
        self.encoder = VideoEncoder(vid['codec'], vid['encoder'], net['gcs_host'], self.port,
                                    vid['fps'], vid['bitrate_kbps'], vid['keyframe_interval'],
                                    vid['rtp_mtu'], vid['restart_backoff_s'],
                                    log=self.get_logger().info)
        self.info_sender = UdpSender(net['gcs_host'], net['data_port'],
                                     net['max_datagram_bytes'], net['socket_sndbuf_bytes'])
        self.frame_size = (0, 0)
        self.counts = {'images': 0, 'decimated': 0, 'convert_errors': 0, 'sent': 0,
                       'overlay': 0, 'detections': 0}
        self.total_sent = 0
        self.total_overlay = 0
        self.create_subscription(Image, cam['image_topic'], self._on_image,
                                 _qos('reliable', vid['image_qos_depth']))
        self.create_subscription(DetectionArray, cam['detections_topic'], self._on_dets,
                                 _qos(vid['detections_qos_reliability'],
                                      vid['detections_qos_depth']))
        self.create_timer(0.01, self._flush)
        self.create_timer(vid['info_period_s'], self._send_info)
        self.create_timer(10.0, self._log_stats)
        self.get_logger().info(
            f'gcs_video aktif | {self.camera_id}: {cam["image_topic"]} + '
            f'{cam["detections_topic"]} -> {net["gcs_host"]}:{self.port} '
            f'({self.encoder.encoder}/{vid["codec"]}, {vid["fps"]:g} fps) | overlay tunggu '
            f'maks {vid["overlay_max_wait_s"]:g} s')

    # ---------------------------------------------------------------- callback
    def _on_image(self, msg: Image):
        self.counts['images'] += 1
        self.sync.add_frame(_stamp_ns(msg.header), msg, time.monotonic())
        self._flush()

    def _to_frame(self, msg: Image):
        """Image -> BGR (H, W, 3) siap encode; None bila konversi gagal."""
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as err:
            self.counts['convert_errors'] += 1
            self.get_logger().warning(f'konversi gambar gagal ({msg.encoding}): {err}',
                                      throttle_duration_sec=5.0)
            return None
        if self.max_width and frame.shape[1] > self.max_width:
            h = int(round(frame.shape[0] * self.max_width / frame.shape[1]))
            frame = cv2.resize(frame, (self.max_width, h), interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()       # cv_bridge bisa berbagi memori dengan pesan
        h, w = frame.shape[:2]
        if h % 2 or w % 2:                         # I420/NV12 butuh dimensi genap
            frame = np.ascontiguousarray(frame[:h - h % 2, :w - w % 2])
        return frame

    def _on_dets(self, msg: DetectionArray):
        self.counts['detections'] += 1
        self.sync.add_detections(_stamp_ns(msg.header), msg, time.monotonic())
        self._flush()

    def _flush(self):
        now = time.monotonic()
        for stamp, msg, dets in self.sync.pop_ready(now):
            preferred = dets is not None or not self.sync.detections_active(now)
            if not self.pacer.offer(stamp, preferred):
                self.counts['decimated'] += 1
                continue
            frame = self._to_frame(msg)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            boxes = (boxes_from_detections(dets, w, h, self.vid['confidence_source'])
                     if dets is not None else None)
            draw_overlay(frame, boxes, self.camera_id, stamp)
            if self.encoder.push(frame):
                self.counts['sent'] += 1
                self.counts['overlay'] += boxes is not None
                self.total_sent += 1
                self.total_overlay += boxes is not None
                self.frame_size = (w, h)
        self.encoder.poll_bus()

    def _send_info(self):
        w, h = self.frame_size
        info = proto.StreamInfoMsg(
            self.camera_id, self.port,
            proto.CODEC_H265 if self.vid['codec'] == 'h265' else proto.CODEC_H264,
            w, h, self.vid['fps'], self.total_sent, self.total_overlay,
            self.encoder.encoder)
        self.info_sender.send(proto.MSG_STREAM_INFO, proto.encode_stream_info(info),
                              self.get_clock().now().nanoseconds)

    def _log_stats(self):
        c, s = self.counts, self.sync.stats
        self.get_logger().info(
            f'[{self.camera_id}] gambar {c["images"]} (diturunkan {c["decimated"]}) | '
            f'terkirim {c["sent"]} (overlay {c["overlay"]}) | sinkron: cocok {s["matched"]}, '
            f'dilewati classifier {s["skipped_by_classifier"]}, timeout {s["timeout"]}, '
            f'bypass {s["bypass"]}, luapan {s["queue_overflow"]} | encoder restart '
            f'{max(0, self.encoder.stats["starts"] - 1)}, error {self.encoder.stats["errors"]}')
        for k in c:
            c[k] = 0
        for k in s:
            s[k] = 0

    def destroy_node(self):
        self.encoder.stop()
        self.info_sender.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VideoGatewayNode()
        rclpy.spin(node)
    except (ConfigError, ValueError, OSError) as err:
        print(f'[gcs_video] tidak bisa start: {err}', flush=True)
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
