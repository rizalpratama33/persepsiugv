"""Node ROS 2: deteksi person + klasifikasi soldier/civilian (DetectCivilianSoldier).

Alur per frame (sama seperti Pipeline.video_frame di soldier_civilian.py):
  image_proc + quality  (dari camera_preprocessing, dipasangkan per stamp)
    -> deteksi person (YOLO, opsional SAHI)
    -> ByteTrack (ID tetap)
    -> crop + IQA/preprocessing tingkat crop -> best.pt (soldier / civilian)
    -> voting label per ID (histeresis, bobot dari kualitas crop)

Tahap 2-3 (IQA + preprocessing tingkat frame) sudah dikerjakan camera_preprocessing,
jadi di sini tidak diulang: frame yang masuk adalah image_proc, dan status
"andal" frame diambil dari quality.is_reliable (IQA atas frame mentah).

Topic (relatif terhadap namespace, mis. /cam1):
  sub  image_proc        sensor_msgs/Image (bgr8)
  sub  quality           b100_interfaces/FrameQuality
  pub  detections        b100_interfaces/DetectionArray
  pub  image_detections  sensor_msgs/Image (bgr8, anotasi kotak + label)

Isi Detection:
  id            = ID ByteTrack (tetap selama orang terlacak)
  coarse_class  = "person", coarse_score = skor detektor (0 bila kotak hanya
                  prediksi tracker tanpa deteksi yang cocok di frame ini)
  fine_class    = "soldier" | "civilian" | "uncertain" (belum cukup bukti)
  fine_score    = skor voting label
  pixels_on_target = tinggi bbox (px)
"""

import os
import time
from types import SimpleNamespace

from b100_interfaces.msg import Detection, DetectionArray, FrameQuality
from camera_preprocessing.preprocessing import QualityReport
import cv2
from cv_bridge import CvBridge
from message_filters import Subscriber, TimeSynchronizer
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

from .soldier_civilian import gambar_hasil, iou, Pipeline

FINE_LABEL = {'soldier': 'soldier', 'civilian': 'civilian', 'unknown': 'uncertain'}


class RosPipeline(Pipeline):
    """Pipeline milik skrip, tetapi tahap 2-3 diambil dari topic quality."""

    def __init__(self, args, max_crop_side=0):
        super().__init__(args, video=True)
        self.max_crop_side = int(max_crop_side)
        self.quality = None
        self.last_persons = []
        deteksi_asli = self.detector.detect

        def detect_simpan(frame):
            self.last_persons = deteksi_asli(frame)
            return self.last_persons

        self.detector.detect = detect_simpan

    def blok_preprocessing(self, frame):
        q = self.quality
        andal = bool(q.is_reliable)
        rep = QualityReport(
            'frame', 0.0, float(q.sharpness), float(q.brightness), 0.0,
            float(q.contrast), 0.0, 0.0, frame.shape[0],
            skor=float(q.quality_score), andal=andal,
            flags=[] if andal else ['TIDAK_ANDAL'])
        self.frame_proc = frame
        return frame, rep, []

    def prep_crop(self, crop):
        # Crop besar (orang dekat) diperkecil dulu: best.pt toh mengubah input ke
        # cls_imgsz, sedangkan denoise NL-means tingkat crop pada crop 480x400
        # bisa >500 ms (terukur) dan menjatuhkan rate node ke ~4 Hz.
        # CropClassifier.classify sudah menskalakan kotak target bila ukuran berubah.
        s = self.max_crop_side
        if s > 0 and max(crop.shape[:2]) > s:
            f = s / max(crop.shape[:2])
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * f)),
                                     max(1, round(crop.shape[0] * f))),
                              interpolation=cv2.INTER_AREA)
        return super().prep_crop(crop)

    def coarse_score(self, box):
        best = 0.0
        for p in self.last_persons:
            if iou(box, p[:4]) > 0.5:
                best = max(best, p[4])
        return best


class ObjectClassification(Node):

    def __init__(self):
        super().__init__('object_classification')
        P = self.declare_parameter
        P('camera_id', 'cam1')
        P('classifier', '~/b100_models/best.pt')
        P('detector', ['~/b100_models/yolo26m.pt'])
        P('person_conf', 0.25)
        P('use_sahi', False)
        P('slice_size', 640)
        P('overlap', 0.2)
        P('imgsz', 1280)
        P('cls_conf', 0.2)
        P('cls_imgsz', 320)
        P('pad', 0.15)
        P('tta', False)
        P('preproc_crop', True)
        P('max_crop_side', 320)    # 0 = crop tidak diperkecil sebelum preprocessing
        P('fp16', True)            # inferensi FP16 di GPU (detektor imgsz 1280: ~2x lebih cepat)
        P('frame_rate', 25)
        P('track_buffer', 60)
        P('min_votes', 3)
        P('vote_alpha', 0.3)
        P('cls_every', 1)
        # Kotak dengan skor detektor person < ambang ini tidak diterbitkan/digambar
        # (tracking & voting tetap jalan). 0 = semua diterbitkan.
        P('min_coarse_score', 0.0)
        P('publish_image', True)
        # image_detections/compressed (JPEG): untuk viewer. rqt_image_view memakai
        # BEST_EFFORT; gambar mentah ~900 KB banyak hilang (terukur 3.9 dari 28 fps),
        # JPEG ~50 KB tidak.
        P('publish_compressed', True)
        P('jpeg_quality', 80)
        P('stats_period_s', 10.0)
        g = lambda n: self.get_parameter(n).value  # noqa: E731

        self.camera_id = g('camera_id')
        self.fps = int(g('frame_rate'))
        self.publish_image = bool(g('publish_image'))
        self.min_coarse = float(g('min_coarse_score'))
        self.publish_compressed = bool(g('publish_compressed'))
        self.jpeg_quality = int(g('jpeg_quality'))

        model = os.path.expanduser(g('classifier'))
        detector = [os.path.expanduser(w) for w in g('detector')]
        for path in [model, *detector]:
            if not os.path.isfile(path):
                raise FileNotFoundError(f'Model tidak ditemukan: {path}')

        args = SimpleNamespace(
            model=model, detector=detector,
            person_conf=g('person_conf'), no_slice=not g('use_sahi'),
            slice=g('slice_size'), overlap=g('overlap'), imgsz=g('imgsz'),
            cls_conf=g('cls_conf'), cls_imgsz=g('cls_imgsz'), pad=g('pad'), tta=g('tta'),
            preproc='crop' if g('preproc_crop') else 'off',
            track_buffer=g('track_buffer'), min_votes=g('min_votes'),
            vote_alpha=g('vote_alpha'), cls_every=g('cls_every'))
        self.pipe = RosPipeline(args, max_crop_side=g('max_crop_side'))
        self.fp16 = bool(g('fp16')) and self.pipe.detector.device == 'cuda'
        if self.fp16:
            # overrides model ikut dipakai setiap predict() -> tanpa mengubah skrip
            for m in (self.pipe.detector.yolo, self.pipe.classifier.yolo):
                m.overrides['quantize'] = 16
        self._warmup()

        self.bridge = CvBridge()
        # RELIABLE (bukan BEST_EFFORT): image_proc ~900 KB/frame; dengan BEST_EFFORT
        # fragmen yang hilang tidak dikirim ulang -> hanya ~9 dari 25 frame/s yang
        # sampai (terukur). KEEP_LAST depth 2 tetap membuang frame lama bila node
        # lebih lambat dari kamera, jadi latensi tidak menumpuk.
        qos_in = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                            history=HistoryPolicy.KEEP_LAST, depth=2)
        self.pub_det = self.create_publisher(DetectionArray, 'detections', 10)
        self.pub_img = self.create_publisher(Image, 'image_detections', 2)
        self.pub_jpg = self.create_publisher(CompressedImage, 'image_detections/compressed', 2)
        self.sub_img = Subscriber(self, Image, 'image_proc', qos_profile=qos_in)
        self.sub_q = Subscriber(self, FrameQuality, 'quality', qos_profile=qos_in)
        self.sync = TimeSynchronizer([self.sub_img, self.sub_q], 10)
        self.sync.registerCallback(self.on_frame)

        self.n_frames = 0
        self.t_proc = []
        self.t_stats = time.monotonic()
        self.create_timer(float(g('stats_period_s')), self.log_stats)
        self.get_logger().info(
            f'object_classification aktif | camera: {self.camera_id} | '
            f'classifier: {model} | detector: {detector[0]} | '
            f'SAHI: {"on" if g("use_sahi") else "off"} (imgsz {g("imgsz")}) | '
            f'preproc crop: {args.preproc} | FP16: {self.fp16}')

    def _warmup(self):
        dummy = np.zeros((480, 640, 3), np.uint8)
        t = time.perf_counter()
        self.pipe.detector.yolo.predict(dummy, classes=[0], imgsz=self.pipe.args.imgsz,
                                        device=self.pipe.detector.device, verbose=False)
        self.pipe.classifier.yolo.predict(dummy[:320, :160], imgsz=self.pipe.args.cls_imgsz,
                                          device=self.pipe.classifier.device, verbose=False)
        self.get_logger().info(f'Warm-up model selesai ({time.perf_counter() - t:.1f} s)')

    def on_frame(self, img_msg, q_msg):
        t0 = time.perf_counter()
        try:
            frame = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
            self.pipe.quality = q_msg
            dets = self.pipe.video_frame(frame, self.fps)
        except Exception as e:  # jangan matikan node karena satu frame gagal
            self.get_logger().error(f'Klasifikasi gagal: {e}')
            return

        out = DetectionArray()
        out.header = img_msg.header
        out.camera_id = self.camera_id
        out.image_width = frame.shape[1]
        out.image_height = frame.shape[0]
        tampil = []
        for det in dets:
            x1, y1, x2, y2, label, score, tid, _ditahan = det
            coarse = float(self.pipe.coarse_score((x1, y1, x2, y2)))
            if coarse < self.min_coarse:
                continue
            tampil.append(det)
            d = Detection()
            d.id = int(tid)
            d.camera_id = self.camera_id
            d.u_min, d.v_min, d.u_max, d.v_max = float(x1), float(y1), float(x2), float(y2)
            d.coarse_class = 'person'
            d.coarse_score = coarse
            d.fine_class = FINE_LABEL.get(label, 'uncertain')
            d.fine_score = float(score)
            d.pixels_on_target = float(y2 - y1)
            out.detections.append(d)
        self.pub_det.publish(out)

        # Gambar anotasi hanya dibuat bila ada yang subscribe (hemat CPU).
        kirim_raw = self.publish_image and self.pub_img.get_subscription_count() > 0
        kirim_jpg = self.publish_compressed and self.pub_jpg.get_subscription_count() > 0
        if kirim_raw or kirim_jpg:
            kanvas, _ = gambar_hasil(frame.copy(), tampil, info=self.pipe.info)
        if kirim_raw:
            msg = self.bridge.cv2_to_imgmsg(kanvas, encoding='bgr8')
            msg.header = img_msg.header
            self.pub_img.publish(msg)
        if kirim_jpg:
            ok, buf = cv2.imencode('.jpg', kanvas, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                cmsg = CompressedImage()
                cmsg.header = img_msg.header
                cmsg.format = 'bgr8; jpeg compressed bgr8'
                cmsg.data = buf.tobytes()
                self.pub_jpg.publish(cmsg)

        self.n_frames += 1
        self.t_proc.append((time.perf_counter() - t0) * 1000.0)

    def log_stats(self):
        now = time.monotonic()
        dt = now - self.t_stats
        if self.t_proc:
            t = np.array(self.t_proc)
            self.get_logger().info(
                f'{self.n_frames / dt:.1f} Hz | proses mean {t.mean():.1f} ms, '
                f'p95 {np.percentile(t, 95):.1f} ms | track aktif: '
                f'{len(self.pipe.voter.state)}')
        else:
            self.get_logger().warn(
                'Belum ada frame: pastikan camera_preprocessing jalan '
                f'({self.resolve_topic_name("image_proc")} + quality)')
        self.n_frames, self.t_proc, self.t_stats = 0, [], now


def main(args=None):
    rclpy.init(args=args)
    node = ObjectClassification()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
