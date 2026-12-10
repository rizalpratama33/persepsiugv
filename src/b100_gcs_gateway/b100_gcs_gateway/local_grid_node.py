"""
Node local_grid (BASELINE, opsional): /lidar/points -> nav_msgs/OccupancyGrid lokal.

Lihat local_grid.py untuk metode dan keterbatasannya. Satu scan = satu peta (full
update, tanpa akumulasi). Frame keluaran = base_frame (default base_link), orientasi
identitas, UGV di tengah grid. Laju dibatasi rate_hz berdasarkan stamp cloud.
TF base_frame <- frame cloud dicari di stamp cloud; tanpa TF, scan dibuang dengan
peringatan (tidak pernah dianggap identitas diam-diam).
"""
import array

from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener

from .local_grid import build_grid, geometry, GridParams

PARAMS = {
    'input_topic': '/lidar/points',
    'input_qos_reliability': 'reliable',
    'input_qos_depth': 2,
    'output_topic': '/perception/local_map',
    'base_frame': 'base_link',
    'tf_timeout_s': 0.05,
    'rate_hz': 5.0,
}


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class LocalGridNode(Node):

    def __init__(self):
        super().__init__('local_grid')
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        defaults = GridParams()
        for k, v in vars(defaults).items():
            self.declare_parameter(k, v)
        g = self.get_parameter
        self.p = GridParams(**{k: type(v)(g(k).value) for k, v in vars(defaults).items()})
        self.p.validate()
        self.base_frame = g('base_frame').value
        self.tf_timeout = Duration(seconds=float(g('tf_timeout_s').value))
        self.period_ns = int(1e9 / float(g('rate_hz').value))
        self.last_stamp = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        qos = QoSProfile(reliability=(ReliabilityPolicy.RELIABLE
                                      if g('input_qos_reliability').value == 'reliable'
                                      else ReliabilityPolicy.BEST_EFFORT),
                         history=HistoryPolicy.KEEP_LAST, depth=int(g('input_qos_depth').value))
        self.pub = self.create_publisher(OccupancyGrid, g('output_topic').value, 2)
        self.create_subscription(PointCloud2, g('input_topic').value, self._on_cloud, qos)
        n, o = geometry(self.p)
        self.get_logger().info(
            f'local_grid (BASELINE, per scan, tanpa akumulasi) aktif | '
            f'{g("input_topic").value} -> {g("output_topic").value} | {n}x{n} sel '
            f'@ {self.p.resolution_m:g} m, origin ({o:g}, {o:g}) di {self.base_frame}')

    def _on_cloud(self, msg: PointCloud2):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if self.last_stamp is not None and stamp - self.last_stamp < 0.9 * self.period_ns:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp),
                                                 self.tf_timeout)
        except TransformException as err:
            self.get_logger().warning(f'TF {self.base_frame} <- {msg.header.frame_id} '
                                      f'tidak ada: {err}; scan dibuang',
                                      throttle_duration_sec=5.0)
            return
        self.last_stamp = stamp
        xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'),
                                             skip_nans=True).astype(np.float64)
        t = tf.transform.translation
        rot = quat_to_matrix(tf.transform.rotation)
        trans = np.array([t.x, t.y, t.z])
        xyz_b = xyz @ rot.T + trans
        grid = build_grid(xyz_b, trans[:2], self.p)
        n, o = geometry(self.p)
        out = OccupancyGrid()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.base_frame
        out.info.map_load_time = msg.header.stamp
        out.info.resolution = float(self.p.resolution_m)
        out.info.width = n
        out.info.height = n
        out.info.origin.position.x = o
        out.info.origin.position.y = o
        out.info.origin.orientation.w = 1.0
        out.data = array.array('b', grid.tobytes())
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = LocalGridNode()
        rclpy.spin(node)
    except ValueError as err:
        print(f'[local_grid] parameter tidak valid: {err}', flush=True)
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
