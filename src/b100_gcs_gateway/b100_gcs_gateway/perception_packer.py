"""
Pengemasan data perception ke struktur protokol. Tanpa rclpy (duck-typing pesan ROS).

Objek = hasil spatial estimation (SpatialObjectArray) yang digabung dengan
DetectionArray ber-stamp sama dari kamera yang sama, dengan kunci
SpatialObject.detection_id == Detection.id. Dari Detection diambil kelas dan
confidence (aturan yang sama dengan overlay video, objects.py); dari SpatialObject
posisi base_link dan jarak.

Rintangan = sensor_msgs/Range dari obstacle_detection/obstacle_ahead. Nilai range
menyandikan keadaan: berhingga = OBSTACLE (x rintangan terdekat), +Inf = CLEAR,
NaN = NO_DATA.
"""
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import protocol as proto
from .objects import class_name, confidence, wire_id

SPATIAL_STATUS_VALID = 0   # b100_interfaces/SpatialObject.STATUS_VALID


def objects_from_spatial(spatial, dets, confidence_source: str = 'fine'
                         ) -> List[proto.ObjectInfo]:
    """Ubah SpatialObjectArray (+ DetectionArray ber-stamp sama, boleh None) -> ObjectInfo."""
    by_id = {int(d.id): d for d in dets.detections} if dets is not None else {}
    out = []
    for so in spatial.objects:
        d = by_id.get(int(so.detection_id))
        x, y = float(so.position.x), float(so.position.y)
        dist = float(so.distance_to_ugv)
        valid = (int(so.status) == SPATIAL_STATUS_VALID
                 and all(math.isfinite(v) for v in (x, y, dist)))
        if not valid:
            x = y = dist = math.nan
        out.append(proto.ObjectInfo(
            camera_id=str(so.camera_id or spatial.camera_id),
            id=wire_id(so.detection_id),
            cls=class_name(d) if d is not None else 'unknown',
            confidence=confidence(d, confidence_source) if d is not None else math.nan,
            position_valid=valid, x=x, y=y, distance=dist))
    return out


def objects_from_detections(dets, confidence_source: str = 'fine'
                            ) -> List[proto.ObjectInfo]:
    """Ubah DetectionArray tanpa hasil spatial: objek ada, posisinya TIDAK valid."""
    return [proto.ObjectInfo(camera_id=str(d.camera_id or dets.camera_id), id=wire_id(d.id),
                             cls=class_name(d), confidence=confidence(d, confidence_source),
                             position_valid=False, x=math.nan, y=math.nan,
                             distance=math.nan)
            for d in dets.detections]


def obstacle_sample(range_msg) -> Tuple[int, float]:
    """sensor_msgs/Range dari obstacle_ahead -> (OBST_*, jarak; NaN bila bukan OBSTACLE)."""
    v = float(range_msg.range)
    if math.isfinite(v):
        return proto.OBST_OBSTACLE, v
    if v == math.inf:
        return proto.OBST_CLEAR, math.nan
    return proto.OBST_NO_DATA, math.nan     # NaN (atau -Inf): tidak ada data valid


def aggregate_obstacle(samples: Sequence[Tuple[int, float]],
                       last: Optional[Tuple[int, float]], last_rx: Optional[float],
                       now: float, timeout_s: float) -> Tuple[int, float]:
    """
    Keadaan rintangan untuk satu periode kirim.

    samples : (state, jarak) yang diterima sejak periode sebelumnya.
    last    : sampel terakhir yang pernah diterima (dipakai bila samples kosong).
    last_rx : waktu terima (monotonic) sampel terakhir; None = belum pernah.
    Output  : keadaan TERBURUK: OBSTACLE (jarak terkecil) > NO_DATA > CLEAR. OBST_STALE
              bila tidak ada keluaran obstacle selama timeout_s (node mati / topic salah).
    """
    if last_rx is None or now - last_rx > timeout_s:
        return proto.OBST_STALE, math.nan
    pool = list(samples) or ([last] if last is not None else [])
    dists = [d for s, d in pool if s == proto.OBST_OBSTACLE]
    if dists:
        finite = [d for d in dists if math.isfinite(d)]
        return proto.OBST_OBSTACLE, (min(finite) if finite else math.nan)
    if any(s != proto.OBST_CLEAR for s, _ in pool) or not pool:
        return proto.OBST_NO_DATA, math.nan
    return proto.OBST_CLEAR, math.nan


def check_grid(grid, base_frame: str) -> Optional[str]:
    """Alasan nav_msgs/OccupancyGrid tidak bisa dikirim, atau None bila valid."""
    info = grid.info
    if grid.header.frame_id != base_frame:
        return f'frame_id peta {grid.header.frame_id!r} != {base_frame!r}'
    q = info.origin.orientation
    if abs(q.x) > 1e-3 or abs(q.y) > 1e-3 or abs(q.z) > 1e-3 or abs(abs(q.w) - 1.0) > 1e-3:
        return 'orientasi origin peta bukan identitas (protokol tidak membawa yaw)'
    if not (math.isfinite(info.resolution) and info.resolution > 0):
        return f'resolusi peta tidak valid: {info.resolution}'
    if not (0 < info.width <= 0xFFFF and 0 < info.height <= 0xFFFF):
        return f'ukuran peta di luar uint16: {info.width}x{info.height}'
    if len(grid.data) != info.width * info.height:
        return f'panjang data {len(grid.data)} != width*height {info.width * info.height}'
    return None


def map_from_grid(grid) -> proto.MapMsg:
    """Ubah nav_msgs/OccupancyGrid (sudah lolos check_grid) -> MapMsg berisi int8 mentah."""
    info = grid.info
    stamp_ns = grid.header.stamp.sec * 1_000_000_000 + grid.header.stamp.nanosec
    data = np.asarray(grid.data, dtype=np.int8).tobytes()
    return proto.MapMsg(stamp_ns, float(info.resolution), int(info.width), int(info.height),
                        float(info.origin.position.x), float(info.origin.position.y), data)
