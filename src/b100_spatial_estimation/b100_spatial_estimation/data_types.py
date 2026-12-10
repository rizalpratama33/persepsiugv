"""
Kontrak data antar-tahap Object Spatial Estimation.

Modul ini hanya berisi struktur data dan konstanta, tanpa logika pemrosesan dan
tanpa ketergantungan ROS (rclpy), sehingga modul ``algorithms`` dapat diuji offline
dengan numpy saja.

Konvensi frame
    LiDAR frame    : frame_id point cloud (mis. ``lidar_link``).
    Optical frame  : frame_id deteksi kamera (mis. ``cam1_optical_frame``),
                     Z = depan, X = kanan, Y = bawah; origin = pusat optik kamera.
    base_link      : frame keluaran (REP-103), X = depan, Y = kiri, Z = atas.
Satuan: meter, piksel untuk koordinat gambar, nanodetik untuk stamp.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# Nilai status, identik dengan konstanta di b100_interfaces/msg/SpatialObject.msg.
STATUS_VALID = 0              # posisi dan jarak berhasil diestimasi
STATUS_NO_LIDAR_POINTS = 1    # tidak ada titik LiDAR yang sesuai; BUKAN berarti objek tidak ada
STATUS_PROCESSING_FAILED = 2  # pemrosesan gagal (input, TF, atau tahap algoritma)

VALID_STATUSES = (STATUS_VALID, STATUS_NO_LIDAR_POINTS, STATUS_PROCESSING_FAILED)


@dataclass
class CameraModel:
    """Parameter intrinsik kamera, dari sensor_msgs/CameraInfo."""

    camera_id: str
    frame_id: str            # optical frame, mis. 'cam1_optical_frame'
    width: int               # piksel
    height: int              # piksel
    K: np.ndarray            # (3,3) float64, matriks intrinsik
    D: np.ndarray            # (k,) float64, koefisien distorsi
    distortion_model: str    # mis. 'plumb_bob'
    P: np.ndarray            # (3,4) float64, matriks proyeksi


@dataclass
class BoundingBox2D:
    """Bounding box 2D dalam piksel, pada gambar beresolusi CameraInfo."""

    u_min: float
    v_min: float
    u_max: float
    v_max: float


@dataclass
class DetectionInput:
    """Satu b100_interfaces/Detection dari DetectionArray."""

    detection_id: int        # = Detection.id (ID track per kamera)
    camera_id: str
    bbox: BoundingBox2D
    confidence: float        # = Detection.coarse_score
    stamp_ns: int            # stamp DetectionArray (waktu gambar)


@dataclass
class Frustum:
    """
    Frustum 3D satu deteksi; dibuat frustum_generation, dibaca frustum_point_selection.

    Pipeline tidak membaca isi ``geometry``; objek ini hanya diteruskan dari tahap
    pembentukan ke tahap seleksi. Field boleh diubah atau ditambah bebas.
    """

    detection_id: int
    frame_id: str                # optical frame kamera
    bbox: BoundingBox2D          # bbox sumber
    geometry: Any = None         # representasi frustum (ditentukan implementasi)


@dataclass
class FrustumSelection:
    """Hasil frustum_point_selection untuk satu deteksi."""

    detection_id: int
    indices: np.ndarray          # (M,) int64, indeks baris ke points_optical; M boleh 0
    points_optical: np.ndarray   # (M,3) float32, m, optical frame


@dataclass
class DistanceEstimate:
    """Hasil estimate_distance untuk satu deteksi."""

    status: int                       # STATUS_*
    point_optical: np.ndarray         # (3,) float64, m: titik representatif objek di optical
    #                                   frame. NaN bila status != STATUS_VALID
    distance_camera_to_object: float  # m: jarak Euclidean 3D dari pusat optik (origin optical
    #                                   frame) ke point_optical. NaN bila status != STATUS_VALID
    num_lidar_points: int             # jumlah titik LiDAR yang dipakai estimasi


@dataclass
class AlgorithmParams:
    """Parameter algoritma dari YAML (``frustum.*``, ``selection.*``, ``distance.*``)."""

    frustum: Dict[str, Any] = field(default_factory=dict)
    selection: Dict[str, Any] = field(default_factory=dict)
    distance: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FrameInput:
    """Satu pasangan kamera-LiDAR tersinkron, disusun oleh node."""

    camera_id: str
    stamp_ns: int                     # stamp deteksi (waktu gambar)
    cloud_stamp_ns: int               # stamp point cloud
    detections: List[DetectionInput]
    points_lidar: np.ndarray          # (N,3) float32, m, LiDAR frame; urutan sama dengan
    #                                   PointCloud2, tanpa penyaringan (boleh berisi NaN)
    lidar_frame: str
    camera: CameraModel
    base_frame: str                   # 'base_link'
    T_optical_from_lidar: np.ndarray  # (4,4) float64, lookup TF2 di cloud_stamp_ns
    T_base_from_optical: np.ndarray   # (4,4) float64, lookup TF2 di stamp_ns


@dataclass
class SpatialObjectResult:
    """Cermin b100_interfaces/SpatialObject (tanpa header)."""

    detection_id: int
    camera_id: str
    status: int
    position_base: np.ndarray         # (3,) m, base_link; NaN bila status != STATUS_VALID
    distance_to_ugv: float            # m, sqrt(x^2 + y^2); NaN bila status != STATUS_VALID
    distance_camera_to_object: float  # m; NaN bila status != STATUS_VALID
    num_lidar_points: int
    detection_confidence: float       # diteruskan dari deteksi
    bbox: BoundingBox2D               # diteruskan dari deteksi


@dataclass
class StageFailure:
    """Catatan kegagalan satu tahap, untuk log node."""

    stage: str                        # nama fungsi, mis. 'generate_frustum'
    detection_id: Optional[int]       # None = kegagalan tingkat frame
    error: str
    not_implemented: bool = False


@dataclass
class FrameOutput:
    """Keluaran pipeline untuk satu FrameInput."""

    results: List[SpatialObjectResult] = field(default_factory=list)  # satu per deteksi
    selections: List[FrustumSelection] = field(default_factory=list)  # untuk topic debug
    failures: List[StageFailure] = field(default_factory=list)
