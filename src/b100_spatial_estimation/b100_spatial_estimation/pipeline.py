"""
Urutan pemanggilan tahap algoritma untuk satu frame kamera-LiDAR tersinkron.

Modul ini tidak berisi metode pemrosesan: tidak ada ambang, aturan jumlah titik,
atau penyaringan. Tugasnya hanya:
  * memanggil fungsi di ``algorithms`` sesuai urutan,
  * memeriksa bentuk keluaran terhadap kontrak ``data_types`` (ContractError),
  * menangkap exception dan menandai objek terkait STATUS_PROCESSING_FAILED,
  * meneruskan status yang dikembalikan estimate_distance apa adanya.

Fungsi algoritma dipanggil lewat atribut modul (``ct.lidar_to_camera_optical``),
sehingga perubahan di file algoritma langsung berlaku.
"""
import math
from typing import List

import numpy as np

from .algorithms import coordinate_transformation as ct
from .algorithms import distance_estimation as de
from .algorithms import frustum_generation as fg
from .algorithms import frustum_point_selection as fps
from .data_types import (
    AlgorithmParams,
    DetectionInput,
    FrameInput,
    FrameOutput,
    SpatialObjectResult,
    StageFailure,
    STATUS_PROCESSING_FAILED,
    STATUS_VALID,
    VALID_STATUSES,
)


class ContractError(ValueError):
    """Keluaran tahap algoritma tidak sesuai kontrak di data_types."""


def _nan3() -> np.ndarray:
    return np.full(3, np.nan, dtype=np.float64)


def failed_result(det: DetectionInput) -> SpatialObjectResult:
    """Buat hasil STATUS_PROCESSING_FAILED untuk satu deteksi (posisi/jarak NaN)."""
    return SpatialObjectResult(
        detection_id=det.detection_id, camera_id=det.camera_id,
        status=STATUS_PROCESSING_FAILED, position_base=_nan3(),
        distance_to_ugv=math.nan, distance_camera_to_object=math.nan,
        num_lidar_points=0, detection_confidence=det.confidence, bbox=det.bbox)


def make_failed_results(detections: List[DetectionInput]) -> List[SpatialObjectResult]:
    """Tandai semua deteksi STATUS_PROCESSING_FAILED (kegagalan tingkat frame)."""
    return [failed_result(d) for d in detections]


def _failure(stage, det_id, err) -> StageFailure:
    return StageFailure(stage=stage, detection_id=det_id,
                        error=f'{type(err).__name__}: {err}',
                        not_implemented=isinstance(err, NotImplementedError))


def _check_points(stage, arr, n_rows=None):
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[1] != 3:
        raise ContractError(f'{stage}: harus ndarray (N,3), didapat '
                            f'{getattr(arr, "shape", type(arr).__name__)}')
    if n_rows is not None and arr.shape[0] != n_rows:
        raise ContractError(f'{stage}: jumlah baris {arr.shape[0]} != masukan {n_rows}')


def _check_vec3(stage, arr):
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ContractError(f'{stage}: harus (3,) berhingga untuk STATUS_VALID, '
                            f'didapat {a.shape} {a}')
    return a


def _check_finite(stage, value):
    v = float(value)
    if not math.isfinite(v):
        raise ContractError(f'{stage}: harus berhingga untuk STATUS_VALID, didapat {v}')
    return v


def process_frame(frame: FrameInput, params: AlgorithmParams) -> FrameOutput:
    """
    Jalankan tahap algoritma untuk semua deteksi dalam satu frame.

    Input
        frame  : FrameInput (deteksi, point cloud LiDAR frame, CameraModel, dan
                 matriks TF yang sudah dicari node pada stamp masing-masing).
        params : AlgorithmParams dari YAML.

    Output
        FrameOutput: tepat satu SpatialObjectResult per deteksi (urutan sama
        dengan frame.detections), FrustumSelection untuk topic debug, dan
        daftar StageFailure untuk log.
    """
    out = FrameOutput()
    n = frame.points_lidar.shape[0]

    # Tahap 1 (sekali per frame): point cloud -> optical frame.
    try:
        points_optical = ct.lidar_to_camera_optical(frame.points_lidar,
                                                    frame.T_optical_from_lidar)
        _check_points('lidar_to_camera_optical', points_optical, n)
    except Exception as err:  # noqa: BLE001  semua kegagalan -> PROCESSING_FAILED
        out.failures.append(_failure('lidar_to_camera_optical', None, err))
        out.results = make_failed_results(frame.detections)
        return out

    # Tahap 2-6 per deteksi.
    for det in frame.detections:
        stage = 'generate_frustum'
        try:
            frustum = fg.generate_frustum(det, frame.camera, params.frustum)

            stage = 'select_points_in_frustum'
            selection = fps.select_points_in_frustum(points_optical, frustum,
                                                     frame.camera, params.selection)
            idx = np.asarray(selection.indices)
            _check_points(stage, selection.points_optical)
            if idx.ndim != 1 or idx.shape[0] != selection.points_optical.shape[0]:
                raise ContractError(f'{stage}: indices {idx.shape} tidak sesuai '
                                    f'points_optical {selection.points_optical.shape}')
            out.selections.append(selection)

            stage = 'estimate_distance'
            est = de.estimate_distance(selection, frustum, frame.camera, params.distance)
            if est.status not in VALID_STATUSES:
                raise ContractError(f'{stage}: status {est.status} tidak dikenal')
            num_points = int(est.num_lidar_points)

            if est.status == STATUS_VALID:
                point_optical = _check_vec3(stage + '.point_optical', est.point_optical)
                d_cam = _check_finite(stage + '.distance_camera_to_object',
                                      est.distance_camera_to_object)

                stage = 'camera_optical_to_base'
                position_base = _check_vec3(stage, ct.camera_optical_to_base(
                    point_optical, frame.T_base_from_optical))

                stage = 'compute_distance_to_ugv'
                d_ugv = _check_finite(stage, de.compute_distance_to_ugv(
                    position_base, params.distance))

                result = SpatialObjectResult(
                    detection_id=det.detection_id, camera_id=det.camera_id,
                    status=STATUS_VALID, position_base=position_base,
                    distance_to_ugv=d_ugv, distance_camera_to_object=d_cam,
                    num_lidar_points=num_points,
                    detection_confidence=det.confidence, bbox=det.bbox)
            else:
                # NO_LIDAR_POINTS / PROCESSING_FAILED dari fungsi estimasi: status
                # diteruskan apa adanya; posisi dan jarak NaN sesuai kontrak message.
                result = SpatialObjectResult(
                    detection_id=det.detection_id, camera_id=det.camera_id,
                    status=int(est.status), position_base=_nan3(),
                    distance_to_ugv=math.nan, distance_camera_to_object=math.nan,
                    num_lidar_points=num_points,
                    detection_confidence=det.confidence, bbox=det.bbox)
        except Exception as err:  # noqa: BLE001  semua kegagalan -> PROCESSING_FAILED
            out.failures.append(_failure(stage, det.detection_id, err))
            result = failed_result(det)
        out.results.append(result)
    return out
