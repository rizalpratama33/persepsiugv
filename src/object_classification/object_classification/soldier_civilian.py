"""
Deteksi Soldier vs Civilian 2 Tahap (untuk objek jarak jauh)
============================================================
Alur sistem:
  1. Input                : gambar / video / webcam
  2. Image Quality Assessment (preprocessing.py)
                          : ukur ketajaman, kecerahan, kontras, noise, kabut
  3. Adaptive Preprocessing Selection (preprocessing.py)
                          : pilih perbaikan sesuai hasil IQA (denoise, dehaze,
                            gamma, CLAHE, upscale, sharpen). Gambar baik tidak diubah.
  4. Deteksi person       : model jadi (YOLO26 / YOLO11 pretrained COCO, kelas 0)
                            + SAHI sliced inference -> orang jauh/kecil tetap terdeteksi
  5. Crop                 : setiap orang dipotong (dengan padding konteks),
                            lalu IQA + preprocessing adaptif tingkat crop
  6. Klasifikasi          : crop masuk ke model Anda (best.pt) -> soldier / civilian
  7. Stabilisasi (video)  : ByteTrack (ID tetap) + voting label per ID; suara dari
                            crop/frame berkualitas buruk diberi bobot kecil / ditahan.

Hasil:
  SOLDIER  -> kotak MERAH + banner peringatan
  CIVILIAN -> kotak HIJAU
  CEK...   -> kotak ABU-ABU (belum cukup bukti)
  Bilah bawah: skor kualitas frame (IQA) + preprocessing yang dipakai

Struktur file (satu folder):
  DetectCivilianSoldier.py   <- file ini
  preprocessing.py           <- blok IQA + Adaptive Preprocessing Selection
  augmentasi_blur.py         <- augmentasi dataset untuk latih ulang best.pt

Instalasi:
  pip install -U ultralytics sahi lap opencv-python

Pemakaian:
  python DetectCivilianSoldier.py                         (tombol Run -> pilih file)
  python DetectCivilianSoldier.py --source foto.jpg --show
  python DetectCivilianSoldier.py --source video.mp4 --output hasil.mp4 --iqa-log iqa.csv
  python DetectCivilianSoldier.py --source video.mp4 --preproc off   (tanpa preprocessing)
"""

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml
import ultralytics
from ultralytics import YOLO

# Di package ROS object_classification: pakai preprocessing.py milik package
# camera_preprocessing (versi dengan perbaikan urutan warna & dehaze netral).
# Salinan dari ~/Downloads/DetectCivilianSoldier.py; hanya import ini yang diubah.
# Jalankan versi CLI dengan: python3 -m object_classification.soldier_civilian --source ...
from camera_preprocessing.preprocessing import (  # noqa: E402
    AdaptivePreprocessor, ImageQualityAssessor, IQAConfig)

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
# Model klasifikasi milik Anda
MODEL_DEFAULT = r"D:\File Rizal\Kuliah\Semester 7\Proposal Tugas Akhir\Gawe\Civilian Soldier Detection\best.pt"

# Detektor person siap pakai (diunduh otomatis saat pertama dipakai).
# Dicoba berurutan: jika YOLO26 belum didukung versi ultralytics Anda -> YOLO11.
# Ukuran: n (cepat) < s < m < l < x (paling akurat, paling lambat)
DETEKTOR_DEFAULT = ["yolo26m.pt", "yolo11m.pt"]

# Nama kelas di best.pt -> label yang ditampilkan
CLASS_MAP = {
    "person": "civilian",
    "civilian": "civilian",
    "soldier": "soldier",
}

MERAH = (0, 0, 255)      # BGR
HIJAU = (0, 200, 0)
ABU = (160, 160, 160)
ORANYE = (0, 140, 255)
PUTIH = (255, 255, 255)
WARNA = {"soldier": MERAH, "civilian": HIJAU, "unknown": ABU}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# --------------------------------------------------------------------------
# Tahap 4: detektor person (model jadi + SAHI)
# --------------------------------------------------------------------------
class PersonDetector:
    def __init__(self, weights, device, conf, imgsz, use_slice, slice_size, overlap):
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.slice_size = slice_size
        self.overlap = overlap

        self.yolo = None
        for w in weights:
            try:
                self.yolo = YOLO(w)
                print(f"[INFO] Detektor person: {w}")
                break
            except Exception as e:  # versi ultralytics lama / gagal unduh
                print(f"[WARN] Gagal memuat {w}: {e}")
        if self.yolo is None:
            sys.exit("[ERROR] Tidak ada detektor person yang bisa dimuat. "
                     "Coba: pip install -U ultralytics")

        self.sahi = None
        if use_slice:
            try:
                from sahi import AutoDetectionModel
                self.sahi = AutoDetectionModel.from_pretrained(
                    model_type="ultralytics",
                    model_path=str(self.yolo.ckpt_path),
                    confidence_threshold=conf,
                    device="cuda:0" if device == "cuda" else "cpu",
                )
                print(f"[INFO] SAHI aktif (tile {slice_size}px, overlap {overlap})")
            except ImportError:
                print("[WARN] Paket 'sahi' belum terpasang -> tanpa slicing. "
                      "Pasang dengan: pip install sahi")

    def detect(self, frame):
        """Return list of (x1, y1, x2, y2, score) untuk kelas person."""
        h, w = frame.shape[:2]
        boxes = []
        if self.sahi is not None:
            from sahi.predict import get_sliced_prediction
            res = get_sliced_prediction(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), self.sahi,
                slice_height=self.slice_size, slice_width=self.slice_size,
                overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
                verbose=0,
            )
            for p in res.object_prediction_list:
                if p.category.id != 0:          # 0 = person (COCO)
                    continue
                b = p.bbox
                boxes.append((int(b.minx), int(b.miny), int(b.maxx), int(b.maxy),
                              float(p.score.value)))
        else:
            r = self.yolo.predict(frame, classes=[0], conf=self.conf, imgsz=self.imgsz,
                                  device=self.device, verbose=False)[0]
            for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                boxes.append((*map(int, b), float(s)))

        # potong ke batas gambar & buang kotak terlalu kecil
        out = []
        for x1, y1, x2, y2, s in boxes:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 >= 4 and y2 - y1 >= 8:
                out.append((x1, y1, x2, y2, s))
        return out


# --------------------------------------------------------------------------
# Tahap 5 & 6: crop (+ IQA/preprocessing crop) + klasifikasi dengan best.pt
# --------------------------------------------------------------------------
class CropClassifier:
    def __init__(self, path, device, conf, imgsz, pad, tta=False):
        if Path(path).is_dir():
            path = str(Path(path) / "best.pt")
        if not Path(path).exists():
            sys.exit(f"[ERROR] Model tidak ditemukan: {path}")
        self.yolo = YOLO(path)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.pad = pad
        self.tta = tta
        print(f"[INFO] Model klasifikasi: {path}  kelas: {self.yolo.names}")

    def crop(self, frame, box):
        """Potong orang + padding agar model melihat konteks (seragam, senjata, dll.)."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box[:4]
        pw, ph = int((x2 - x1) * self.pad), int((y2 - y1) * self.pad)
        cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
        cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
        # posisi orang target di dalam crop (untuk memilih deteksi yang tepat)
        target = (x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1)
        return frame[cy1:cy2, cx1:cx2], target

    def classify(self, frame, person_boxes, batch=16, prep=None):
        """Return list of (label, score, laporan_iqa_crop) sejajar dengan person_boxes.
        prep: fungsi crop -> (crop_hasil, laporan) dari blok preprocessing."""
        crops, targets, reps = [], [], []
        for b in person_boxes:
            c, t = self.crop(frame, b)
            rep = None
            if prep is not None:
                c2, rep = prep(c)
                if c2.shape[:2] != c.shape[:2]:      # crop di-upscale -> skala target
                    sy, sx = c2.shape[0] / c.shape[0], c2.shape[1] / c.shape[1]
                    t = (t[0] * sx, t[1] * sy, t[2] * sx, t[3] * sy)
                c = c2
            crops.append(c)
            targets.append(t)
            reps.append(rep)

        hasil = []
        for i in range(0, len(crops), batch):
            rs = self.yolo.predict(crops[i:i + batch], conf=self.conf, imgsz=self.imgsz,
                                   device=self.device, augment=self.tta, verbose=False)
            for r, t in zip(rs, targets[i:i + batch]):
                best, best_score = ("unknown", 0.0), 0.0
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                   r.boxes.cls.tolist()):
                    # pilih deteksi yang paling cocok dengan orang target
                    # (crop bisa memuat orang lain di sebelahnya)
                    name = str(r.names[int(c)]).lower()
                    if name not in CLASS_MAP:       # abaikan kelas lain
                        continue
                    skor = s * iou(b, t)
                    if skor > best_score:
                        best, best_score = (CLASS_MAP[name], s), skor
                hasil.append(best)
        return [(lab, sc, rep) for (lab, sc), rep in zip(hasil, reps)]


# --------------------------------------------------------------------------
# Tahap 7: stabilisasi video: tracking (ByteTrack) + voting label per ID
# --------------------------------------------------------------------------
class _Deteksi:
    """Wadah deteksi berbentuk numpy yang dibaca oleh BYTETracker ultralytics."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.concatenate([self.xyxy[:, :2] + wh / 2, wh], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return _Deteksi(self.xyxy[idx], self.conf[idx])


class PersonTracker:
    def __init__(self, fps, track_buffer):
        from ultralytics.utils.checks import check_requirements
        check_requirements("lap>=0.5.12")       # dipasang otomatis bila belum ada
        from ultralytics.trackers.byte_tracker import BYTETracker

        cfg = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
        with open(cfg, encoding="utf-8") as f:
            args = SimpleNamespace(**yaml.safe_load(f))
        args.track_buffer = track_buffer
        try:                                    # ultralytics versi lama
            self.tracker = BYTETracker(args, frame_rate=int(fps))
        except TypeError:                       # ultralytics versi baru
            self.tracker = BYTETracker(args)

    def update(self, persons, frame):
        """persons: list (x1,y1,x2,y2,score) -> list (x1,y1,x2,y2,track_id)."""
        if persons:
            det = _Deteksi([p[:4] for p in persons], [p[4] for p in persons])
        else:
            det = _Deteksi(np.zeros((0, 4)), np.zeros(0))
        out = self.tracker.update(det, frame)
        h, w = frame.shape[:2]
        hasil = []
        for row in out:
            x1, y1, x2, y2 = (int(v) for v in row[:4])
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 - x1 >= 4 and y2 - y1 >= 8:
                hasil.append((x1, y1, x2, y2, int(row[4])))
        return hasil


class LabelVoter:
    """Menyimpan 'skor soldier' per ID (rata-rata bergerak eksponensial).

    soldier conf c  -> bukti 0.5 + c/2  (mendorong ke 1)
    civilian conf c -> bukti 0.5 - c/2  (mendorong ke 0)
    Label berubah hanya jika skor melewati ambang (histeresis), sehingga
    satu-dua frame yang salah tidak membuat label berkedip.

    bobot (0-1) berasal dari IQA: crop yang blur dibanding crop terbaik orang
    yang sama memberi suara lebih kecil; bobot 0 -> suara diabaikan (label ditahan).
    """

    def __init__(self, alpha=0.3, on=0.6, off=0.4, min_votes=3):
        self.alpha, self.on, self.off, self.min_votes = alpha, on, off, min_votes
        self.state = {}   # id -> dict(ema, votes, label, last, ditahan)

    def update(self, tid, label, conf, frame_idx, bobot=1.0):
        s = self.state.setdefault(tid, {"ema": 0.5, "votes": 0, "label": "unknown",
                                        "last": frame_idx, "ditahan": False})
        s["last"] = frame_idx
        s["ditahan"] = False
        if label in ("soldier", "civilian"):
            if bobot <= 0:
                s["ditahan"] = True             # kualitas buruk -> suara diabaikan
            else:
                bukti = 0.5 + conf / 2 if label == "soldier" else 0.5 - conf / 2
                a = self.alpha * bobot
                s["ema"] = bukti if s["votes"] == 0 else (1 - a) * s["ema"] + a * bukti
                s["votes"] += 1

        if s["votes"] >= self.min_votes:
            if s["ema"] >= self.on:
                s["label"] = "soldier"
            elif s["ema"] <= self.off:
                s["label"] = "civilian"
            elif s["label"] == "unknown":       # pertama kali, di zona ragu
                s["label"] = "soldier" if s["ema"] >= 0.5 else "civilian"

        skor = s["ema"] if s["label"] == "soldier" else 1 - s["ema"]
        return s["label"], skor

    def bersihkan(self, frame_idx, umur=300):
        hapus = [t for t, s in self.state.items() if frame_idx - s["last"] > umur]
        for tid in hapus:
            del self.state[tid]
        return hapus


# --------------------------------------------------------------------------
# Visualisasi
# --------------------------------------------------------------------------
def gambar_hasil(frame, detections, info=None):
    """info = (laporan_iqa_frame, daftar_operasi, label_ditahan) untuk bilah bawah."""
    n = {"soldier": 0, "civilian": 0, "unknown": 0}
    tebal_dasar = max(1, round(min(frame.shape[:2]) / 500))
    skala = max(0.4, min(frame.shape[:2]) / 1200)

    for det in detections:
        x1, y1, x2, y2, label, score = det[:6]
        tid = det[6] if len(det) > 6 else None
        ditahan = det[7] if len(det) > 7 else False
        n[label] = n.get(label, 0) + 1
        warna = WARNA.get(label, ABU)
        tebal = tebal_dasar + (1 if label == "soldier" else 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, tebal)

        teks = f"{label.upper()} {score:.2f}" if label != "unknown" else "CEK..."
        if tid is not None:
            teks = f"#{tid} {teks}"
        if ditahan:
            teks += " [Q-RENDAH]"       # label ditahan dari frame berkualitas baik
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 4, ty), warna, -1)
        cv2.putText(frame, teks, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    skala, PUTIH, 1, cv2.LINE_AA)

    if n["soldier"] > 0:
        bh = int(40 * skala / 0.6)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], bh), MERAH, -1)
        cv2.putText(frame, f"PERINGATAN: {n['soldier']} SOLDIER TERDETEKSI",
                    (10, int(bh * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, skala * 1.2,
                    PUTIH, 2, cv2.LINE_AA)

    # Bilah bawah: hasil IQA + preprocessing adaptif yang dipilih
    if info is not None:
        rep, ops, tahan = info
        teks = f"IQA {rep.ringkas()}"
        if ops:
            teks += "  ->  " + ", ".join(ops)
        if tahan:
            teks += "  |  label ditahan"
        bh = int(30 * skala / 0.6)
        H = frame.shape[0]
        warna = (40, 40, 40) if not rep.flags else (ORANYE if rep.andal else MERAH)
        cv2.rectangle(frame, (0, H - bh), (frame.shape[1], H), warna, -1)
        cv2.putText(frame, teks, (8, H - int(bh * 0.3)), cv2.FONT_HERSHEY_SIMPLEX,
                    skala * 0.8, PUTIH, 1, cv2.LINE_AA)
    return frame, n


# --------------------------------------------------------------------------
# Log IQA ke CSV (untuk analisis / bab hasil tugas akhir)
# --------------------------------------------------------------------------
class IQALogger:
    KOLOM = ["frame", "skor", "andal", "flags", "ketajaman", "skor_tajam", "kecerahan",
             "frac_jenuh", "kontras", "noise", "kabut", "preprocessing",
             "n_person", "n_soldier", "n_civilian", "n_cek"]

    def __init__(self, path):
        self.f = open(path, "w", newline="", encoding="utf-8") if path else None
        self.w = csv.DictWriter(self.f, fieldnames=self.KOLOM) if self.f else None
        if self.w:
            self.w.writeheader()
            print(f"[INFO] Log IQA -> {path}")

    def tulis(self, idx, rep, ops, n):
        if not self.w:
            return
        d = rep.as_dict()
        baris = {k: d[k] for k in self.KOLOM if k in d}
        for k, v in baris.items():
            if isinstance(v, float):
                baris[k] = round(v, 4)
        baris.update(frame=idx, preprocessing=";".join(ops),
                     n_person=sum(n.values()), n_soldier=n.get("soldier", 0),
                     n_civilian=n.get("civilian", 0), n_cek=n.get("unknown", 0))
        self.w.writerow(baris)

    def tutup(self):
        if self.f:
            self.f.close()


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
class Pipeline:
    def __init__(self, args, video=False):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Device: {device}")
        # Video: deteksi skor rendah juga diambil, ByteTrack memakainya untuk
        # menyambung jejak orang yang skornya sempat turun (tidak hilang-muncul).
        det_conf = min(args.person_conf, 0.1) if video else args.person_conf
        self.detector = PersonDetector(args.detector, device, det_conf,
                                       args.imgsz, not args.no_slice,
                                       args.slice, args.overlap)
        self.classifier = CropClassifier(args.model, device, args.cls_conf,
                                         args.cls_imgsz, args.pad, tta=args.tta)
        self.args = args
        self.tracker = None
        self.voter = LabelVoter(alpha=args.vote_alpha, min_votes=args.min_votes)
        self.frame_idx = 0

        # Blok 2 & 3: IQA + Adaptive Preprocessing Selection
        self.iqa_cfg = IQAConfig()
        self.iqa_frame = ImageQualityAssessor(self.iqa_cfg, video=video)
        self.iqa_crop = ImageQualityAssessor(self.iqa_cfg)
        self.prep = AdaptivePreprocessor(iqa_cfg=self.iqa_cfg)
        self.mode_pre = args.preproc
        self.ref_tajam = {}          # ID -> ketajaman crop terbaik orang tsb
        self.info = None             # (laporan frame, operasi, label_ditahan)
        self.frame_proc = None       # frame setelah preprocessing (untuk ditampilkan)
        print(f"[INFO] Preprocessing adaptif: {self.mode_pre}")

    # ---------------- Blok 2 & 3 ----------------
    def blok_preprocessing(self, frame):
        """Blok 2 (IQA) + Blok 3 (Adaptive Preprocessing) tingkat frame."""
        rep = self.iqa_frame.assess(frame, "frame")
        ops = []
        if self.mode_pre in ("frame", "both"):
            frame, ops = self.prep.apply(frame, rep, "frame")
        self.frame_proc = frame
        return frame, rep, ops

    def prep_crop(self, crop):
        """Blok 2 + 3 tingkat crop (dipanggil untuk tiap orang sebelum best.pt)."""
        rep = self.iqa_crop.assess(crop, "crop")
        if self.mode_pre in ("crop", "both"):
            crop, ops = self.prep.apply(crop, rep, "crop")
            rep.ops = ops
        return crop, rep

    def bobot_suara(self, tid, rep):
        """Bobot voting dari ketajaman crop relatif thd crop terbaik orang yang sama."""
        if rep is None:
            return 1.0
        ref = max(self.ref_tajam.get(tid, 0.0) * 0.99, rep.ketajaman)  # meluruh pelan
        self.ref_tajam[tid] = ref
        if ref <= 0:
            return 1.0
        rasio = rep.ketajaman / ref
        c = self.iqa_cfg
        if rasio < c.blur_rel * c.blur_berat:      # jauh lebih blur dari biasanya
            return 0.0
        return min(1.0, rasio / c.blur_rel)

    # ---------------- Gambar ----------------
    def __call__(self, frame):
        """Satu gambar (tanpa tracking)."""
        frame_p, rep, ops = self.blok_preprocessing(frame)
        self.info = (rep, ops, False)
        persons = self.detector.detect(frame_p)
        hasil = self.classifier.classify(frame_p, persons, prep=self.prep_crop)
        self.crop_reports = [r for _, _, r in hasil]
        return [(*p[:4], lab, sc) for p, (lab, sc, _) in zip(persons, hasil)]

    # ---------------- Video ----------------
    def video_frame(self, frame, fps):
        """Satu frame: IQA -> preprocessing -> deteksi -> tracking -> klasifikasi -> voting."""
        if self.tracker is None:
            self.tracker = PersonTracker(fps, self.args.track_buffer)
            t = self.tracker.tracker.args
            t.track_high_thresh = t.new_track_thresh = self.args.person_conf

        frame_p, rep, ops = self.blok_preprocessing(frame)
        # Frame tidak andal (mis. kamera goyang berat): tracking tetap jalan,
        # tetapi hasil klasifikasi tidak dipakai untuk mengubah label.
        tahan = not rep.andal

        persons = self.detector.detect(frame_p)
        tracks = self.tracker.update(persons, frame_p)

        # klasifikasi ulang tiap N frame per ID (hemat waktu), ID baru selalu
        k = self.args.cls_every
        if tahan:
            perlu = [t for t in tracks if t[4] not in self.voter.state]
        else:
            perlu = [t for t in tracks
                     if t[4] not in self.voter.state or (self.frame_idx + t[4]) % k == 0]
        hasil_cls = self.classifier.classify(frame_p, perlu, prep=self.prep_crop)
        labels = {t[4]: h for t, h in zip(perlu, hasil_cls)}

        hasil = []
        for x1, y1, x2, y2, tid in tracks:
            lab, sc, crep = labels.get(tid, (None, 0.0, None))
            bobot = self.bobot_suara(tid, crep)
            if tahan and tid in self.voter.state:
                lab = None
            lab, sc = self.voter.update(tid, lab, sc, self.frame_idx, bobot)
            ditahan = tahan or self.voter.state[tid]["ditahan"]
            hasil.append((x1, y1, x2, y2, lab, sc, tid, ditahan))

        for tid in self.voter.bersihkan(self.frame_idx):
            self.ref_tajam.pop(tid, None)
        self.info = (rep, ops, tahan)
        self.frame_idx += 1
        return hasil


def tampilkan(nama, frame):
    h, w = frame.shape[:2]
    s = min(1.0, 1280 / max(h, w))  # perkecil tampilan untuk gambar besar
    cv2.imshow(nama, cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame)


def proses_gambar(pipe, path, output, show, log, tampil_preproc):
    frame = cv2.imread(str(path))
    if frame is None:
        sys.exit(f"[ERROR] Tidak bisa membaca gambar: {path}")
    dets = pipe(frame)
    rep, ops, _ = pipe.info
    print(f"[IQA] {rep.ringkas()}  ketajaman={rep.ketajaman:.3f} kecerahan={rep.kecerahan:.0f} "
          f"kontras={rep.kontras:.1f} noise={rep.noise:.1f} kabut={rep.kabut:.2f}")
    print(f"[PREPROCESSING] {', '.join(ops) if ops else 'tidak ada (kualitas baik)'}")
    if not rep.andal:
        print("[WARN] Kualitas gambar rendah, hasil klasifikasi kurang dapat dipercaya.")

    kanvas = pipe.frame_proc.copy() if tampil_preproc else frame
    kanvas, n = gambar_hasil(kanvas, dets, info=pipe.info)
    log.tulis(0, rep, ops, n)

    out = output or str(Path(path).with_name(f"{Path(path).stem}_hasil.jpg"))
    cv2.imwrite(out, kanvas)
    print(f"[HASIL] Soldier: {n['soldier']} | Civilian: {n['civilian']} | "
          f"Unknown: {n['unknown']} -> {out}")
    for (x1, y1, x2, y2, label, s, *_), crep in zip(dets, pipe.crop_reports):
        q = f" crop {crep.ringkas()}" if crep else ""
        ops_c = getattr(crep, "ops", None)
        if ops_c:
            q += " -> " + ", ".join(ops_c)
        print(f"   {label:8s} conf={s:.2f} box=({x1},{y1},{x2},{y2}) "
              f"ukuran={x2 - x1}x{y2 - y1}px{q}")

    if show:
        tampilkan("Soldier vs Civilian", kanvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def proses_video(pipe, source, output, show, log, tampil_preproc):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Tidak bisa membuka sumber video: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = (cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
              if output else None)

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = pipe.video_frame(frame, fps)
        kanvas = pipe.frame_proc.copy() if tampil_preproc else frame
        kanvas, n = gambar_hasil(kanvas, dets, info=pipe.info)
        log.tulis(i, pipe.info[0], pipe.info[1], n)
        if n["soldier"]:
            print(f"[FRAME {i}] {n['soldier']} soldier terdeteksi")
        if writer:
            writer.write(kanvas)
        if show:
            tampilkan("Soldier vs Civilian (q = keluar)", kanvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        i += 1

    cap.release()
    if writer:
        writer.release()
        print(f"[INFO] Video hasil disimpan ke {output}")
    cv2.destroyAllWindows()


def pilih_file():
    """Jendela pilih file (untuk tombol Run di VS Code). Batal -> webcam."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Pilih gambar atau video (Batal = webcam)",
        filetypes=[("Gambar/Video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"),
                   ("Semua file", "*.*")],
    )
    root.destroy()
    if not path:
        print("[INFO] Tidak ada file dipilih -> memakai webcam (tekan q untuk keluar)")
        return "1"
    print(f"[INFO] File dipilih: {path}")
    return path


def main():
    p = argparse.ArgumentParser(description="Deteksi Soldier vs Civilian 2 tahap")
    p.add_argument("--source", default=None,
                   help="gambar, video, atau 0 untuk webcam (kosong = pilih file)")
    p.add_argument("--model", default=MODEL_DEFAULT, help="best.pt Anda (atau foldernya)")
    p.add_argument("--detector", nargs="+", default=DETEKTOR_DEFAULT,
                   help="bobot detektor person, mis. yolo26x.pt untuk paling akurat")
    p.add_argument("--output", default=None, help="file output")
    p.add_argument("--show", action="store_true", help="tampilkan jendela hasil")

    g = p.add_argument_group("Blok 2 & 3 - IQA + Adaptive Preprocessing")
    g.add_argument("--preproc", default="both", choices=["both", "frame", "crop", "off"],
                   help="tingkat preprocessing adaptif (IQA tetap berjalan pada 'off')")
    g.add_argument("--iqa-log", default=None, help="simpan hasil IQA per frame ke CSV")
    g.add_argument("--tampil-preproc", action="store_true",
                   help="tampilkan/simpan frame SETELAH preprocessing")

    g = p.add_argument_group("Tahap 4 - deteksi person")
    g.add_argument("--person-conf", type=float, default=0.25, help="confidence person")
    g.add_argument("--no-slice", action="store_true", help="matikan SAHI (lebih cepat)")
    g.add_argument("--slice", type=int, default=640, help="ukuran tile SAHI (px)")
    g.add_argument("--overlap", type=float, default=0.2, help="overlap antar tile")
    g.add_argument("--imgsz", type=int, default=1280,
                   help="resolusi input jika --no-slice (besar = objek jauh lebih terlihat)")

    g = p.add_argument_group("Tahap 5/6 - crop & klasifikasi best.pt")
    g.add_argument("--cls-conf", type=float, default=0.2, help="confidence best.pt")
    g.add_argument("--cls-imgsz", type=int, default=320, help="resolusi input crop")
    g.add_argument("--pad", type=float, default=0.15, help="padding crop (rasio)")
    g.add_argument("--tta", action="store_true",
                   help="test-time augmentation (lebih stabil, ~3x lebih lambat)")

    g = p.add_argument_group("Tahap 7 - stabilisasi video")
    g.add_argument("--track-buffer", type=int, default=60,
                   help="berapa frame ID dipertahankan saat orang hilang sesaat")
    g.add_argument("--min-votes", type=int, default=3,
                   help="jumlah frame sebelum label ditetapkan")
    g.add_argument("--vote-alpha", type=float, default=0.3,
                   help="bobot frame terbaru (kecil = lebih stabil, lebih lambat berubah)")
    g.add_argument("--cls-every", type=int, default=1,
                   help="klasifikasi ulang tiap N frame per orang (besar = lebih cepat)")
    args = p.parse_args()

    if args.source is None:
        args.source = pilih_file()
        args.show = True

    is_video = Path(args.source).suffix.lower() not in IMG_EXT
    pipe = Pipeline(args, video=is_video)
    log = IQALogger(args.iqa_log)
    try:
        if is_video:
            proses_video(pipe, args.source, args.output, args.show, log, args.tampil_preproc)
        else:
            proses_gambar(pipe, args.source, args.output, args.show, log, args.tampil_preproc)
    finally:
        log.tutup()


if __name__ == "__main__":
    main()
