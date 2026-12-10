
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy
)

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from b100_interfaces.msg import FrameQuality

from .preprocessing import (
    ImageQualityAssessor,
    AdaptivePreprocessor
)


class CameraPreprocessing(Node):

    def __init__(self):
        super().__init__('camera_preprocessing')

        # Bridge ROS Image <-> OpenCV
        self.bridge = CvBridge()

        # Parameter
        self.declare_parameter('camera_id', 'cam1')
        self.declare_parameter('preprocessing_level', 'frame')

        self.camera_id = self.get_parameter(
            'camera_id'
        ).value

        self.level = self.get_parameter(
            'preprocessing_level'
        ).value

        # Validasi level
        if self.level not in ('frame', 'crop'):
            raise ValueError(
                "preprocessing_level harus 'frame' atau 'crop'"
            )

        # Algoritma preprocessing
        self.iqa = ImageQualityAssessor(video=True)
        self.preprocessor = AdaptivePreprocessor()

        # QoS untuk gambar: RELIABLE, bukan BEST_EFFORT. image_raw ~900 KB/frame;
        # dengan BEST_EFFORT fragmen yang hilang tidak dikirim ulang sehingga hanya
        # ~20 dari 30 frame/s yang sampai (terukur) -> video patah-patah.
        # KEEP_LAST depth 1 tetap membuang frame lama bila node lebih lambat.
        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Subscriber
        self.image_sub = self.create_subscription(
            Image,
            'image_raw',
            self.image_callback,
            image_qos
        )

        # Publisher gambar hasil preprocessing
        self.image_pub = self.create_publisher(
            Image,
            'image_proc',
            10
        )

        # Publisher informasi kualitas gambar
        self.quality_pub = self.create_publisher(
            FrameQuality,
            'quality',
            10
        )

        self.get_logger().info(
            f'Camera preprocessing aktif | '
            f'Camera: {self.camera_id} | '
            f'Level: {self.level}'
        )

    def image_callback(self, msg):

        start_time = time.perf_counter()

        try:
            # 1. Konversi ROS Image ke OpenCV
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )

            # 2. Image Quality Assessment
            report = self.iqa.assess(
                frame,
                level=self.level
            )

            # 3. Adaptive Preprocessing
            processed, operations = self.preprocessor.apply(
                frame,
                report,
                level=self.level
            )

            # 4. Hitung waktu pemrosesan
            processing_time_ms = (
                time.perf_counter() - start_time
            ) * 1000.0

            # 5. Publish gambar hasil preprocessing
            output_image = self.bridge.cv2_to_imgmsg(
                processed,
                encoding='bgr8'
            )

            # Pertahankan timestamp dan frame_id kamera asli
            output_image.header = msg.header

            self.image_pub.publish(output_image)

            # 6. Buat pesan kualitas gambar
            quality_msg = FrameQuality()

            quality_msg.header = msg.header
            quality_msg.camera_id = self.camera_id

            quality_msg.quality_score = float(report.skor)
            quality_msg.is_reliable = bool(report.andal)

            quality_msg.brightness = float(report.kecerahan)
            quality_msg.contrast = float(report.kontras)

            quality_msg.sharpness = float(
                report.skor_tajam
            )

            quality_msg.processing_time_ms = float(
                processing_time_ms
            )

            # 7. Publish informasi kualitas
            self.quality_pub.publish(quality_msg)

        except Exception as error:
            self.get_logger().error(
                f'Preprocessing error: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = CameraPreprocessing()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
