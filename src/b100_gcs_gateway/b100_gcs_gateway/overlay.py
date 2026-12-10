"""
Overlay burned-in pada frame video.

Bounding box, kelas, confidence, ID track, dan camera_id digambar permanen ke frame BGR
sebelum encoding. Tanpa rclpy.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np

from .objects import class_name, confidence, wire_id

CLASS_COLORS_BGR = {
    'soldier': (40, 40, 230),
    'civilian': (70, 180, 60),
    'uncertain': (0, 190, 255),
}
DEFAULT_COLOR_BGR = (200, 200, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class OverlayBox:
    camera_id: str
    track_id: int
    cls: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def boxes_from_detections(det_array, frame_w: int, frame_h: int,
                          confidence_source: str = 'fine') -> List[OverlayBox]:
    """Ubah DetectionArray -> kotak di piksel frame (diskalakan dari image_width/height)."""
    src_w = float(det_array.image_width) or float(frame_w)
    src_h = float(det_array.image_height) or float(frame_h)
    sx, sy = frame_w / src_w, frame_h / src_h
    out = []
    for d in det_array.detections:
        cam = str(d.camera_id or det_array.camera_id)
        out.append(OverlayBox(cam, wire_id(d.id), class_name(d),
                              confidence(d, confidence_source),
                              d.u_min * sx, d.v_min * sy, d.u_max * sx, d.v_max * sy))
    return out


def label_text(b: OverlayBox) -> str:
    conf = f'{b.confidence:.2f}' if np.isfinite(b.confidence) else '-'
    return f'{b.camera_id} #{b.track_id} {b.cls} {conf}'


def _text_box(img, text, x, y, color, scale, thick):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    h, w = img.shape[:2]
    x = int(min(max(x, 0), max(w - tw - 4, 0)))
    y = int(min(max(y, th + base + 4), h - 1))
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 4, y), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    ink = (0, 0, 0) if lum > 140 else (255, 255, 255)
    cv2.putText(img, text, (x + 2, y - base - 2), FONT, scale, ink, thick, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, boxes: Optional[List[OverlayBox]], camera_id: str,
                 stamp_ns: int) -> np.ndarray:
    """
    Gambar overlay ke frame (in-place) dan kembalikan frame.

    boxes = None  -> deteksi untuk frame ini TIDAK tersedia: tidak ada kotak yang
                     digambar (tidak memakai deteksi lama), header menulis 'det: -'.
    boxes = []    -> deteksi tersedia, tidak ada objek.
    """
    h, w = frame.shape[:2]
    scale = max(0.4, min(w, h) / 900.0)
    thick = 1 if scale < 0.7 else 2
    for b in boxes or []:
        color = CLASS_COLORS_BGR.get(b.cls, DEFAULT_COLOR_BGR)
        p1 = (int(round(b.x1)), int(round(b.y1)))
        p2 = (int(round(b.x2)), int(round(b.y2)))
        cv2.rectangle(frame, p1, p2, color, max(2, thick + 1))
        _text_box(frame, label_text(b), p1[0], p1[1], color, scale, thick)
    t = datetime.fromtimestamp(stamp_ns / 1e9).strftime('%H:%M:%S.%f')[:-3]
    det = 'det: -' if boxes is None else f'det: {len(boxes)}'
    _text_box(frame, f'{camera_id}  {t}  {det}', 4, int(24 * scale) + 6, (30, 30, 30),
              scale, thick)
    return frame
