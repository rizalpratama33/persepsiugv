"""
Node gcs_status_bridge: mode, baterai, dan kondisi sensor -> MSG_STATUS (1 Hz) ke GCS.

Masukan (QoS status.qos_reliability, default RELIABLE)
  status.mode_topic     std_msgs/UInt8         0 manual, 1 auto, 2 estop
  status.battery_topic  sensor_msgs/BatteryState  percentage 0..1 (NaN = tidak diketahui)
  status.sensors[]      topic apa pun (type ditulis di config); hanya waktu terima yang
                        dipakai (subscription raw, tanpa deserialisasi)

Nilai yang tidak diterima / kedaluwarsa dikirim sebagai TIDAK DIKETAHUI
(mode = MODE_UNKNOWN, battery = NaN), tidak pernah sebagai nilai default yang tampak sah.
sensors_ok = true hanya bila ada sensor terdaftar dan semuanya segar (< timeout_s).
"""
import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import BatteryState
from std_msgs.msg import UInt8

from . import protocol as proto
from .config import ConfigError, load_config
from .udp_sender import UdpSender

VALID_MODES = (proto.MODE_MANUAL, proto.MODE_AUTO, proto.MODE_ESTOP)


class StatusBridgeNode(Node):

    def __init__(self):
        super().__init__('gcs_status_bridge')
        self.declare_parameter('config_file', '')
        self.declare_parameter('gcs_host', '')
        cfg = load_config(self.get_parameter('config_file').value,
                          self.get_parameter('gcs_host').value)
        net, st = cfg['network'], cfg['status']
        self.st = st
        self.sender = UdpSender(net['gcs_host'], net['data_port'], net['max_datagram_bytes'],
                                net['socket_sndbuf_bytes'])
        qos = QoSProfile(reliability=(ReliabilityPolicy.RELIABLE
                                      if st['qos_reliability'] == 'reliable'
                                      else ReliabilityPolicy.BEST_EFFORT),
                         history=HistoryPolicy.KEEP_LAST, depth=st['qos_depth'])
        monitor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                 history=HistoryPolicy.KEEP_LAST, depth=1)
        self.mode = None           # (value, rx_mono)
        self.battery = None        # (percent 0..100 atau NaN, rx_mono)
        self.sensors = []          # [name, timeout_s, last_rx_mono]
        self.create_subscription(UInt8, st['mode_topic'], self._on_mode, qos)
        self.create_subscription(BatteryState, st['battery_topic'], self._on_battery, qos)
        for s in st['sensors']:
            try:
                msg_type = get_message(s['type'])
            except (AttributeError, ModuleNotFoundError, ValueError) as err:
                raise ConfigError(f'status.sensors {s["name"]}: tipe {s["type"]!r} '
                                  f'tidak dikenal ({err})') from err
            entry = [s['name'], float(s['timeout_s']), None]
            self.sensors.append(entry)
            self.create_subscription(msg_type, s['topic'],
                                     lambda _m, e=entry: e.__setitem__(2, time.monotonic()),
                                     monitor_qos, raw=True)
        self.create_timer(1.0 / st['rate_hz'], self._tick)
        self.get_logger().info(
            f'gcs_status_bridge aktif | mode {st["mode_topic"]} | baterai '
            f'{st["battery_topic"]} | sensor {[s["name"] for s in st["sensors"]]} | '
            f'{st["rate_hz"]:g} Hz -> {net["gcs_host"]}:{net["data_port"]}')

    def _on_mode(self, msg):
        if msg.data not in VALID_MODES:
            self.get_logger().warning(f'mode {msg.data} tidak dikenal (0 manual, 1 auto, '
                                      '2 estop); dikirim sebagai tidak diketahui',
                                      throttle_duration_sec=5.0)
            self.mode = (proto.MODE_UNKNOWN, time.monotonic())
            return
        self.mode = (int(msg.data), time.monotonic())

    def _on_battery(self, msg):
        pct = float(msg.percentage)
        if math.isfinite(pct) and 0.0 <= pct <= 1.0:
            value = pct * 100.0
        else:
            value = math.nan
            if math.isfinite(pct):
                self.get_logger().warning(f'BatteryState.percentage {pct} di luar 0..1; '
                                          'dikirim sebagai tidak diketahui',
                                          throttle_duration_sec=10.0)
        self.battery = (value, time.monotonic())

    def _tick(self):
        now = time.monotonic()
        mode = proto.MODE_UNKNOWN
        if self.mode is not None and now - self.mode[1] <= self.st['mode_timeout_s']:
            mode = self.mode[0]
        battery = math.nan
        if self.battery is not None and now - self.battery[1] <= self.st['battery_timeout_s']:
            battery = self.battery[0]
        sensors = []
        for name, timeout, last in self.sensors:
            age = None if last is None else (now - last) * 1000.0
            sensors.append(proto.SensorState(name, last is not None and now - last <= timeout,
                                             proto.clamp_u16(age)))
        msg = proto.StatusMsg(mode, bool(sensors) and all(s.ok for s in sensors), battery,
                              sensors)
        self.sender.send(proto.MSG_STATUS, proto.encode_status(msg),
                         self.get_clock().now().nanoseconds)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = StatusBridgeNode()
        rclpy.spin(node)
    except (ConfigError, OSError) as err:
        print(f'[gcs_status_bridge] tidak bisa start: {err}', flush=True)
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
