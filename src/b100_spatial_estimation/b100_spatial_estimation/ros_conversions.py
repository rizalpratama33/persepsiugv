"""
Konversi data ROS <-> numpy/dataclass.

Hanya konversi format; tidak ada penyaringan, proyeksi, atau transformasi titik.
"""
import math
from typing import List, Optional

from b100_interfaces.msg import DetectionArray, SpatialObject, SpatialObjectArray
from builtin_interfaces.msg import Duration as DurationMsg
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point, TransformStamped
import numpy as np
from sensor_msgs.msg import CameraInfo, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

from .data_types import (
    BoundingBox2D,
    CameraModel,
    DetectionInput,
    SpatialObjectResult,
    STATUS_VALID,
)


def stamp_to_ns(stamp: TimeMsg) -> int:
    """builtin_interfaces/Time -> nanodetik (int)."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def pointcloud2_to_xyz(msg: PointCloud2) -> np.ndarray:
    """
    Ambil field x, y, z dari PointCloud2.

    Output: (N,3) float32, m, di frame msg.header.frame_id. N = width * height
    (cloud terorganisasi diratakan baris demi baris). Urutan sama dengan pesan;
    tidak ada penyaringan, sehingga titik NaN/inf tetap ikut.
    """
    names = {f.name for f in msg.fields}
    missing = {'x', 'y', 'z'} - names
    if missing:
        raise ValueError(f'PointCloud2 tidak punya field {sorted(missing)}')
    if msg.width * msg.height == 0:
        return np.zeros((0, 3), dtype=np.float32)
    xyz = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'),
                                         skip_nans=False)
    return np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float32)


def camera_info_to_model(msg: CameraInfo, camera_id: str) -> CameraModel:
    """sensor_msgs/CameraInfo -> CameraModel (tanpa validasi)."""
    return CameraModel(
        camera_id=camera_id, frame_id=msg.header.frame_id,
        width=int(msg.width), height=int(msg.height),
        K=np.array(msg.k, dtype=np.float64).reshape(3, 3),
        D=np.array(msg.d, dtype=np.float64),
        distortion_model=msg.distortion_model,
        P=np.array(msg.p, dtype=np.float64).reshape(3, 4))


def camera_model_problem(model: Optional[CameraModel], det_frame_id: str,
                         det_width: int, det_height: int) -> Optional[str]:
    """
    Periksa kelayakan CameraModel untuk satu DetectionArray.

    Output: None bila layak, atau kalimat penyebab bila tidak layak.
    """
    if model is None:
        return 'CameraInfo belum diterima'
    if not np.any(model.K):
        return 'CameraInfo K = 0 (kamera belum dikalibrasi)'
    if model.K[0, 0] <= 0.0 or model.K[1, 1] <= 0.0:
        return f'CameraInfo fx/fy tidak positif (fx={model.K[0, 0]}, fy={model.K[1, 1]})'
    if not det_frame_id:
        return 'frame_id DetectionArray kosong'
    if model.frame_id and model.frame_id != det_frame_id:
        return (f'frame_id CameraInfo ({model.frame_id}) != frame_id deteksi '
                f'({det_frame_id})')
    if (model.width, model.height) != (int(det_width), int(det_height)):
        return (f'resolusi CameraInfo {model.width}x{model.height} != resolusi deteksi '
                f'{det_width}x{det_height}')
    return None


def transform_to_matrix(tf: TransformStamped) -> np.ndarray:
    """
    geometry_msgs/TransformStamped -> matriks homogen (4,4) float64.

    Matriks memetakan titik dari tf.child_frame_id ke tf.header.frame_id
    (konvensi tf2: lookup_transform(target, source) -> T_target_from_source).
    """
    q = tf.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError('kuaternion TF bernorma nol')
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    t = tf.transform.translation
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), t.x],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), t.y],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), t.z],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def detection_array_to_inputs(msg: DetectionArray, camera_id: str) -> List[DetectionInput]:
    """b100_interfaces/DetectionArray -> list DetectionInput (urutan dipertahankan)."""
    stamp = stamp_to_ns(msg.header.stamp)
    return [
        DetectionInput(
            detection_id=int(d.id), camera_id=camera_id,
            bbox=BoundingBox2D(float(d.u_min), float(d.v_min),
                               float(d.u_max), float(d.v_max)),
            confidence=float(d.coarse_score), stamp_ns=stamp)
        for d in msg.detections
    ]


def results_to_msg(results: List[SpatialObjectResult], stamp: TimeMsg, base_frame: str,
                   camera_id: str, cloud_stamp: TimeMsg) -> SpatialObjectArray:
    """List SpatialObjectResult -> b100_interfaces/SpatialObjectArray."""
    header = Header(stamp=stamp, frame_id=base_frame)
    out = SpatialObjectArray(header=header, camera_id=camera_id, cloud_stamp=cloud_stamp)
    for r in results:
        p = np.asarray(r.position_base, dtype=np.float64)
        out.objects.append(SpatialObject(
            header=header, detection_id=int(r.detection_id), camera_id=r.camera_id,
            status=int(r.status),
            position=Point(x=float(p[0]), y=float(p[1]), z=float(p[2])),
            distance_to_ugv=float(r.distance_to_ugv),
            distance_camera_to_object=float(r.distance_camera_to_object),
            num_lidar_points=int(r.num_lidar_points),
            detection_confidence=float(r.detection_confidence),
            u_min=float(r.bbox.u_min), v_min=float(r.bbox.v_min),
            u_max=float(r.bbox.u_max), v_max=float(r.bbox.v_max),
            cloud_stamp=cloud_stamp))
    return out


def results_to_markers(results: List[SpatialObjectResult], stamp: TimeMsg,
                       base_frame: str, camera_id: str,
                       lifetime_s: float) -> MarkerArray:
    """Marker RViz untuk objek STATUS_VALID saja (bola + teks id/jarak)."""
    sec = int(lifetime_s)
    life = DurationMsg(sec=sec, nanosec=int((lifetime_s - sec) * 1e9))
    header = Header(stamp=stamp, frame_id=base_frame)
    out = MarkerArray()
    for r in results:
        if r.status != STATUS_VALID:
            continue
        p = Point(x=float(r.position_base[0]), y=float(r.position_base[1]),
                  z=float(r.position_base[2]))
        mid = (int(r.detection_id) % (1 << 29)) * 2
        sphere = Marker(header=header, ns=camera_id, id=mid, type=Marker.SPHERE,
                        action=Marker.ADD, lifetime=life)
        sphere.pose.position = p
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.3
        sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 1.0, 0.5, 0.0, 0.9
        text = Marker(header=header, ns=camera_id, id=mid + 1,
                      type=Marker.TEXT_VIEW_FACING, action=Marker.ADD, lifetime=life,
                      text=f'id {r.detection_id}\n{r.distance_to_ugv:.1f} m')
        text.pose.position = Point(x=p.x, y=p.y, z=p.z + 0.4)
        text.pose.orientation.w = 1.0
        text.scale.z = 0.25
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        out.markers.extend([sphere, text])
    return out


def points_to_cloud(points: np.ndarray, frame_id: str, stamp: TimeMsg) -> PointCloud2:
    """(M,3) float32 -> PointCloud2 xyz (untuk topic debug frustum_points)."""
    header = Header(stamp=stamp, frame_id=frame_id)
    return point_cloud2.create_cloud_xyz32(header, np.asarray(points, dtype=np.float32))
