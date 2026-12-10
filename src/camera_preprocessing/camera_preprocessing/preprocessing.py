"""
Blok Preprocessing: Image Quality Assessment (IQA) + Adaptive Preprocessing
==========================================================================
URUTAN WARNA
  Semua fungsi menerima gambar 3 kanal uint8 dalam urutan BGR (default OpenCV)
  ATAU RGB. Pilih dengan argumen urutan_warna="bgr" / "rgb" pada
  ImageQualityAssessor dan AdaptivePreprocessor. Urutan keluaran SAMA dengan
  masukan (masuk RGB -> keluar RGB). Fungsi tidak pernah menukar kanal.

  Di node ROS B100 gambar selalu diambil dengan
      bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
  sehingga urutan_warna="bgr" (default). Pakai "rgb" hanya bila Anda sendiri
  mengambil gambar sebagai RGB (mis. desired_encoding="rgb8").

  Dehaze memakai cahaya atmosfer NETRAL (sama di ketiga kanal) agar tidak
  menimbulkan semburat warna (mis. kulit menjadi keunguan).
"""

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class IQAConfig:
    max_side: int = 640
    crop_height: int = 128

    blur_frame: float = 0.12
    blur_crop: float = 0.40
    blur_rel: float = 0.5
    blur_berat: float = 0.5

    gelap: float = 70.0
    terang: float = 190.0
    frac_jenuh: float = 0.25

    kontras: float = 35.0
    noise: float = 8.0
    kabut: float = 0.45

    res_min: int = 64
    min_kualitas: float = 0.35
    riwayat: int = 60


@dataclass
class PreprocConfig:
    gamma_target: float = 0.45
    clahe_tile: int = 8
    upscale_tinggi: int = 128
    sharpen_sigma: float = 2.0
    dehaze_t0: float = 0.1


BOBOT_SKOR = {
    "tajam": 0.35,
    "cerah": 0.20,
    "kontras": 0.15,
    "noise": 0.10,
    "kabut": 0.10,
    "resolusi": 0.10
}


# ============================================================
# 2. QUALITY REPORT
# ============================================================

@dataclass
class QualityReport:
    level: str
    ketajaman: float
    skor_tajam: float
    kecerahan: float
    frac_jenuh: float
    kontras: float
    noise: float
    kabut: float
    tinggi: int

    skor: float = 1.0
    andal: bool = True

    flags: list = field(default_factory=list)
    sub_skor: dict = field(default_factory=dict)

    def ringkas(self):
        return f"q={self.skor:.2f} [{', '.join(self.flags) if self.flags else 'BAIK'}]"

    def as_dict(self):
        d = asdict(self)
        d["flags"] = "|".join(self.flags)
        d.pop("sub_skor")
        return d


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


URUTAN_VALID = ("bgr", "rgb")


def _cek_urutan(urutan_warna):
    u = str(urutan_warna).lower()
    if u not in URUTAN_VALID:
        raise ValueError(f"urutan_warna harus 'bgr' atau 'rgb', bukan '{urutan_warna}'")
    return u


def ke_gray(img, urutan_warna="bgr"):
    kode = cv2.COLOR_RGB2GRAY if urutan_warna == "rgb" else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(img, kode)


def ke_lab(img, urutan_warna="bgr"):
    kode = cv2.COLOR_RGB2LAB if urutan_warna == "rgb" else cv2.COLOR_BGR2LAB
    return cv2.cvtColor(img, kode)


def dari_lab(lab, urutan_warna="bgr"):
    kode = cv2.COLOR_LAB2RGB if urutan_warna == "rgb" else cv2.COLOR_LAB2BGR
    return cv2.cvtColor(lab, kode)


# ============================================================
# 3. IMAGE QUALITY METRICS
# ============================================================

def ukur_ketajaman(gray):

    var = float(gray.var())

    if var < 25:
        return None

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    ) / var


def ukur_noise(gray):

    h, w = gray.shape

    if h < 3 or w < 3:
        return 0.0

    kernel = np.array(
        [
            [1, -2, 1],
            [-2, 4, -2],
            [1, -2, 1]
        ],
        np.float64
    )

    conv = cv2.filter2D(
        gray.astype(np.float64),
        -1,
        kernel
    )[1:-1, 1:-1]

    return float(
        math.sqrt(math.pi / 2)
        * np.abs(conv).sum()
        / (6 * (w - 2) * (h - 2))
    )


def dark_channel(img_float, patch):
    """Min dari 3 kanal lalu erosi: tidak bergantung urutan BGR/RGB."""

    # np.minimum berantai: hasil identik dengan img_float.min(axis=2), tetapi
    # ~12x lebih cepat (640x480: 1.2 ms vs 14.4 ms) karena numpy lambat mereduksi
    # sumbu terakhir yang sangat pendek (3 kanal).
    if img_float.ndim == 3 and img_float.shape[2] == 3:
        dc = np.minimum(np.minimum(img_float[..., 0], img_float[..., 1]),
                        img_float[..., 2])
    else:
        dc = img_float.min(axis=2)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (patch, patch)
    )

    return cv2.erode(dc, kernel)


# ============================================================
# 4. IMAGE QUALITY ASSESSMENT
# ============================================================

class ImageQualityAssessor:

    def __init__(self, cfg=None, video=False, urutan_warna="bgr"):

        self.cfg = cfg or IQAConfig()
        self.video = video
        self.urutan_warna = _cek_urutan(urutan_warna)
        self._riwayat = []

    def assess(self, img, level="frame", ref_ketajaman=None):

        c = self.cfg

        if img is None or img.size == 0:

            return QualityReport(
                level, 0, 0, 0, 0, 0, 0, 0, 0,
                skor=0.0,
                andal=False,
                flags=["KOSONG"]
            )

        tinggi_asli = img.shape[0]

        if level == "frame":

            s = min(
                1.0,
                c.max_side / max(img.shape[:2])
            )

            patch = 15

        else:

            s = c.crop_height / img.shape[0]
            patch = 7

        kecil = cv2.resize(
            img,
            (
                max(3, int(img.shape[1] * s)),
                max(3, int(img.shape[0] * s))
            ),
            interpolation=(
                cv2.INTER_AREA if s < 1
                else cv2.INTER_LINEAR
            )
        )

        gray = ke_gray(kecil, self.urutan_warna)

        # Metrics
        tajam = ukur_ketajaman(gray)

        cerah = float(gray.mean())
        jenuh = float((gray >= 250).mean())
        kontras = float(gray.std())

        g_asli = ke_gray(img, self.urutan_warna)

        if max(g_asli.shape) > 1920:

            f = 1920 / max(g_asli.shape)

            g_asli = cv2.resize(
                g_asli,
                None,
                fx=f,
                fy=f,
                interpolation=cv2.INTER_NEAREST
            )

        noise = ukur_noise(g_asli)

        kabut = float(
            dark_channel(
                kecil.astype(np.float32) / 255.0,
                patch
            ).mean()
        )

        # Sharpness score
        ambang = (
            c.blur_frame if level == "frame"
            else c.blur_crop
        )

        if level == "frame" and self.video:

            ref = (
                float(np.median(self._riwayat))
                if len(self._riwayat) >= 5
                else None
            )

        else:

            ref = ref_ketajaman

        if tajam is None:

            tajam = 0.0
            skor_tajam = 1.0

        elif ref:

            skor_tajam = _clip01(
                (tajam / ref) / c.blur_rel
            )

        else:

            skor_tajam = _clip01(
                tajam / ambang
            )

        if level == "frame" and self.video and tajam > 0:

            # Patokan = median bergulir SEMUA frame terakhir (riwayat). Dulu hanya
            # frame dengan skor_tajam >= 1.0 yang masuk: bila frame awal gelap /
            # ber-noise (Laplacian/var tinggi), patokan terkunci tinggi dan semua
            # frame berikutnya dinilai BLUR_BERAT selamanya (C50, 2026-12-08).
            # Median tetap menandai blur mendadak selama < separuh riwayat frame.
            self._riwayat = (
                self._riwayat + [tajam]
            )[-c.riwayat:]

        # Quality flags
        flags = []

        if skor_tajam < c.blur_berat:

            flags.append("BLUR_BERAT")

        elif skor_tajam < 1.0:

            flags.append("BLUR")

        if cerah < c.gelap:

            flags.append("GELAP")

        elif cerah > c.terang or jenuh > c.frac_jenuh:

            flags.append("TERANG")

        if kontras < c.kontras:

            flags.append("KONTRAS_RENDAH")

        if noise > c.noise:

            flags.append("NOISE")

        if (
            kabut > c.kabut
            and kontras < c.kontras * 1.5
        ):

            flags.append("KABUT")

        if level == "crop" and tinggi_asli < c.res_min:

            flags.append("RESOLUSI_RENDAH")

        # Subscores
        if cerah < c.gelap:

            s_cerah = cerah / c.gelap

        elif cerah > c.terang:

            s_cerah = (
                (255 - cerah)
                / (255 - c.terang)
            )

        else:

            s_cerah = 1.0

        sub = {

            "tajam": skor_tajam,

            "cerah": _clip01(
                s_cerah - max(0.0, jenuh - c.frac_jenuh)
            ),

            "kontras": _clip01(
                kontras / c.kontras
            ),

            "noise": _clip01(
                1 - max(0.0, noise - c.noise)
                / (2 * c.noise)
            ),

            "kabut": _clip01(
                1 - max(0.0, kabut - c.kabut) / 0.3
            )
        }

        if level == "crop":

            sub["resolusi"] = _clip01(
                tinggi_asli / c.res_min
            )

        total_bobot = sum(
            BOBOT_SKOR[k] for k in sub
        )

        skor = sum(
            BOBOT_SKOR[k] * v
            for k, v in sub.items()
        ) / total_bobot

        andal = (
            skor_tajam >= c.blur_berat
            and cerah >= 20
            and skor >= c.min_kualitas
        )

        return QualityReport(
            level,
            tajam,
            skor_tajam,
            cerah,
            jenuh,
            kontras,
            noise,
            kabut,
            tinggi_asli,
            skor=float(skor),
            andal=bool(andal),
            flags=flags,
            sub_skor=sub
        )


# ============================================================
# 5. ADAPTIVE PREPROCESSING OPERATIONS
# ============================================================

def _lut_gamma(g):

    return np.array(
        [
            ((i / 255.0) ** g) * 255
            for i in range(256)
        ],
        np.uint8
    )


def koreksi_gamma(img, gamma):

    return cv2.LUT(
        img,
        _lut_gamma(gamma)
    )


def clahe(img, clip, tile=8, urutan_warna="bgr"):
    """CLAHE hanya pada kanal L (kecerahan); warna (a, b) tidak diubah."""

    lab = ke_lab(img, urutan_warna)

    l, a, b = cv2.split(lab)

    l = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=(tile, tile)
    ).apply(l)

    return dari_lab(cv2.merge([l, a, b]), urutan_warna)


def denoise(img, sigma, level, urutan_warna="bgr"):

    if level == "frame":

        return cv2.bilateralFilter(
            img,
            5,
            sigmaColor=2.5 * sigma,
            sigmaSpace=5
        )

    h = float(
        np.clip(0.8 * sigma, 3, 15)
    )

    # fastNlMeansDenoisingColored mengubah gambar ke CIELAB dengan ANGGAPAN BGR.
    # Gambar RGB ditukar dulu ke BGR lalu dikembalikan, agar warnanya tidak bergeser.
    if urutan_warna == "rgb":
        img = img[:, :, ::-1]

    out = cv2.fastNlMeansDenoisingColored(
        np.ascontiguousarray(img),
        None,
        h,
        h,
        7,
        21
    )

    return out[:, :, ::-1].copy() if urutan_warna == "rgb" else out


def _guided_filter(guide, src, r, eps):

    mean = lambda x: cv2.boxFilter(
        x,
        -1,
        (r, r)
    )

    mI = mean(guide)
    mp = mean(src)

    cov = mean(guide * src) - mI * mp
    var = mean(guide * guide) - mI * mI

    a = cov / (var + eps)
    b = mp - a * mI

    return mean(a) * guide + mean(b)


def dehaze(img, omega=0.85, t0=0.1, patch=15, urutan_warna="bgr"):
    """Dark Channel Prior (He dkk., 2009) + guided filter.
    Cahaya atmosfer A dibuat NETRAL (sama di 3 kanal) agar tidak ada semburat warna."""

    I = img.astype(np.float32) / 255.0

    dc = dark_channel(I, patch)

    n = max(1, int(dc.size * 0.001))

    idx = np.argpartition(
        dc.ravel(),
        -n
    )[-n:]

    # cahaya atmosfer netral (abu-abu): rata-rata 3 kanal, sama untuk semua kanal
    A = np.full(3, I.reshape(-1, 3)[idx].max(axis=0).mean(), np.float32)
    A = np.maximum(A, 1e-3)

    t = 1 - omega * dark_channel(
        I / A,
        patch
    )

    gray = ke_gray(img, urutan_warna).astype(np.float32) / 255.0

    t = _guided_filter(
        gray,
        t,
        r=max(8, patch * 4),
        eps=1e-3
    )

    t = np.maximum(t, t0)[..., None]

    J = (I - A) / t + A

    return np.clip(
        J * 255,
        0,
        255
    ).astype(np.uint8)


def upscale(img, tinggi):

    s = tinggi / img.shape[0]

    return cv2.resize(
        img,
        (
            int(img.shape[1] * s),
            tinggi
        ),
        interpolation=cv2.INTER_CUBIC
    )


def unsharp(img, amount, sigma=2.0):

    halus = cv2.GaussianBlur(
        img,
        (0, 0),
        sigma
    )

    return cv2.addWeighted(
        img,
        1 + amount,
        halus,
        -amount,
        0
    )


OPS_FRAME = (
    "denoise",
    "dehaze",
    "gamma",
    "clahe"
)

OPS_CROP = (
    "denoise",
    "dehaze",
    "gamma",
    "clahe",
    "upscale",
    "sharpen"
)


# ============================================================
# 6. ADAPTIVE PREPROCESSOR
# ============================================================

class AdaptivePreprocessor:

    def __init__(self, cfg=None, iqa_cfg=None, urutan_warna="bgr"):

        self.cfg = cfg or PreprocConfig()

        self.iqa = iqa_cfg or IQAConfig()

        self.urutan_warna = _cek_urutan(urutan_warna)

    def select(self, rep, level="frame"):

        c = self.cfg
        q = self.iqa

        boleh = (
            OPS_FRAME if level == "frame"
            else OPS_CROP
        )

        f = set(rep.flags)

        rencana = []

        # Effective noise
        sigma_efektif = rep.noise

        if "GELAP" in f:

            m = min(
                max(rep.kecerahan / 255.0, 0.02),
                0.98
            )

            g = float(
                np.clip(
                    math.log(c.gamma_target) / math.log(m),
                    0.4,
                    2.0
                )
            )

            sigma_efektif = (
                rep.noise * g * m ** (g - 1)
            )

        if "NOISE" in f or sigma_efektif > q.noise:

            rencana.append(
                (
                    "denoise",
                    {
                        "sigma": round(
                            max(
                                rep.noise,
                                sigma_efektif / 2
                            ),
                            1
                        )
                    }
                )
            )

        if "KABUT" in f:

            keparahan = _clip01(
                (rep.kabut - q.kabut) / 0.3
            )

            rencana.append(
                (
                    "dehaze",
                    {
                        "omega": round(
                            0.75 + 0.2 * keparahan,
                            2
                        )
                    }
                )
            )

        if "GELAP" in f or "TERANG" in f:

            m = min(
                max(rep.kecerahan / 255.0, 0.02),
                0.98
            )

            g = math.log(c.gamma_target) / math.log(m)

            rencana.append(
                (
                    "gamma",
                    {
                        "gamma": round(
                            float(np.clip(g, 0.4, 2.0)),
                            2
                        )
                    }
                )
            )

        if "KONTRAS_RENDAH" in f or "KABUT" in f:

            clip = (
                2.0
                + 2.0 * (
                    1 - rep.sub_skor.get("kontras", 1.0)
                )
            )

            rencana.append(
                (
                    "clahe",
                    {
                        "clip": round(clip, 2)
                    }
                )
            )

        if "RESOLUSI_RENDAH" in f:

            rencana.append(
                (
                    "upscale",
                    {
                        "tinggi": c.upscale_tinggi
                    }
                )
            )

        if "BLUR" in f or "BLUR_BERAT" in f:

            amount = (
                0.5 + 1.0 * (1 - rep.skor_tajam)
            )

            if "NOISE" in f:
                amount *= 0.5

            rencana.append(
                (
                    "sharpen",
                    {
                        "amount": round(
                            min(amount, 1.5),
                            2
                        )
                    }
                )
            )

        return [
            (op, p)
            for op, p in rencana
            if op in boleh
        ]

    def apply(self, img, rep, level="frame"):

        rencana = self.select(
            rep,
            level
        )

        out = img

        for op, p in rencana:

            if op == "denoise":

                out = denoise(
                    out,
                    p["sigma"],
                    level,
                    urutan_warna=self.urutan_warna
                )

            elif op == "dehaze":

                out = dehaze(
                    out,
                    omega=p["omega"],
                    t0=self.cfg.dehaze_t0,
                    patch=15 if level == "frame" else 7,
                    urutan_warna=self.urutan_warna
                )

            elif op == "gamma":

                m = float(ke_gray(out, self.urutan_warna).mean()) / 255.0

                if (
                    self.iqa.gelap / 255
                    <= m
                    <= self.iqa.terang / 255
                ):

                    p["gamma"] = 1.0
                    continue

                m = min(
                    max(m, 0.02),
                    0.98
                )

                p["gamma"] = round(
                    float(
                        np.clip(
                            math.log(self.cfg.gamma_target)
                            / math.log(m),
                            0.4,
                            2.0
                        )
                    ),
                    2
                )

                out = koreksi_gamma(
                    out,
                    p["gamma"]
                )

            elif op == "clahe":

                std = float(ke_gray(out, self.urutan_warna).std())

                if (
                    std >= self.iqa.kontras
                    and "KABUT" not in rep.flags
                ):

                    p["clip"] = 0
                    continue

                out = clahe(
                    out,
                    p["clip"],
                    self.cfg.clahe_tile,
                    urutan_warna=self.urutan_warna
                )

            elif op == "upscale":

                out = upscale(
                    out,
                    p["tinggi"]
                )

            elif op == "sharpen":

                out = unsharp(
                    out,
                    p["amount"],
                    self.cfg.sharpen_sigma
                )

        operations = [
            f"{op}({','.join(f'{v}' for v in p.values())})"
            for op, p in rencana
            if not (
                op == "gamma"
                and p["gamma"] == 1.0
            )
            and not (
                op == "clahe"
                and p["clip"] == 0
            )
        ]

        return out, operations
