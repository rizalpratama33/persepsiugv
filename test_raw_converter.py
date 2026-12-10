
import rclpy
import numpy as np
import cv2

from rclpy.node import Node
from sensor_msgs.msg import Image


class RawConverter(Node):

    def __init__(self):
        super().__init__('raw_converter')

        self.sub = self.create_subscription(
            Image,
            '/image_raw',
            self.callback,
            10
        )

        self.pub = self.create_publisher(
            Image,
            '/image_raw_bgr',
            10
        )

        self.get_logger().info('Raw converter aktif')

    def callback(self, msg):

        try:
            if msg.encoding == 'yuv422_yuy2':

                yuy2 = np.frombuffer(
                    msg.data,
                    dtype=np.uint8
                ).reshape(msg.height, msg.width, 2)

                bgr = cv2.cvtColor(
                    yuy2,
                    cv2.COLOR_YUV2BGR_YUY2
                )

            else:
                self.get_logger().error(
                    f'Encoding tidak didukung: {msg.encoding}'
                )
                return

            output = Image()
            output.header = msg.header
            output.height = msg.height
            output.width = msg.width
            output.encoding = 'bgr8'
            output.is_bigendian = 0
            output.step = msg.width * 3
            output.data = bgr.tobytes()

            self.pub.publish(output)

        except Exception as e:
            self.get_logger().error(str(e))


def main():
    rclpy.init()
    node = RawConverter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
