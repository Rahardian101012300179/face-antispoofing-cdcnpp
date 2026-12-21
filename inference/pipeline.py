"""Pipeline biometrik RAM-only: deteksi -> kualitas -> crop -> liveness -> ArcFace.

Load SEKALI di startup FastAPI (`BiometricPipeline(...)`), lalu panggil `.enroll()`
atau `.verify()`. Tidak pernah menulis citra ke disk/DB (B-02, S-10); yang
dikembalikan hanya skor/label/embedding.
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np

from .align import align_face_112, crop_face_square_px
from .detector import SCRFDDetector
from .liveness import CDCNPPLiveness, TARGET_CENTER_MEAN
from .recognition import ArcFaceRecognizer, cosine_similarity, l2_normalize

# Status pipeline
# Versi kontrak model (dipakai Backend/Frontend untuk menandai embedding yang tersimpan)
REC_MODEL_VERSION = "buffalo_sc_w600k_mbf_v1"
LIVENESS_MODEL_VERSION = "cdcnpp_center8_24_v1"

OK = "OK"
LOW_RESOLUTION = "LOW_RESOLUTION"
NO_FACE = "NO_FACE"
MULTIPLE_FACES = "MULTIPLE_FACES"
FACE_TOO_FAR = "FACE_TOO_FAR"
SPOOF_DETECTED = "SPOOF_DETECTED"
FACE_MISMATCH = "FACE_MISMATCH"
VERIFIED = "VERIFIED"
INCONSISTENT_IDENTITY = "INCONSISTENT_IDENTITY"

DEFAULT_MIN_RES_MIN_SIDE = 480
DEFAULT_MIN_RES_MAX_SIDE = 640
DEFAULT_MIN_FACE_RATIO = 0.18
# Threshold bisa di-override Backend lewat .env TANPA edit kode (stdlib os, tanpa PyYAML).
DEFAULT_TAU_LIVE = float(os.getenv("TAU_LIVE", "0.44"))
DEFAULT_TAU_FACE = float(os.getenv("TAU_FACE", "0.40"))
DEFAULT_MIN_CONSISTENCY = 0.45
DEFAULT_FACE_SCALE = 1.3

_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(os.path.dirname(_HERE), "models")
DETECTOR_PATH = os.path.join(MODELS_DIR, "buffalo_sc", "det_500m.onnx")
RECOGNITION_PATH = os.path.join(MODELS_DIR, "buffalo_sc", "w600k_mbf.onnx")
LIVENESS_PATH = os.path.join(MODELS_DIR, "cdcnpp_folded.onnx")


def decode_frame(img_or_bytes):
    """Terima `bytes` (JPEG/PNG di RAM) atau `np.ndarray` BGR. Return ndarray BGR atau None."""
    if img_or_bytes is None:
        return None
    if isinstance(img_or_bytes, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(bytes(img_or_bytes), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if isinstance(img_or_bytes, np.ndarray):
        img = img_or_bytes
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3 and img.shape[2] == 3:
            return img
        return None
    return None


def check_resolution(img_bgr, min_side: int = DEFAULT_MIN_RES_MIN_SIDE,
                     max_side: int = DEFAULT_MIN_RES_MAX_SIDE) -> bool:
    """Orientation-agnostic: lolos jika min(h,w) >= min_side DAN max(h,w) >= max_side.

    Portrait 720x1280 dan landscape 1280x720 sama-sama lolos; 480x640 juga lolos.
    """
    h, w = img_bgr.shape[:2]
    return min(h, w) >= int(min_side) and max(h, w) >= int(max_side)


class BiometricPipeline:
    """Deteksi SCRFD + liveness CDCN++ + pengenalan ArcFace, semuanya di CPU/RAM."""

    def __init__(self, detector_path: str = DETECTOR_PATH,
                 recognition_path: str = RECOGNITION_PATH,
                 liveness_path: str = LIVENESS_PATH,
                 intra_op_num_threads: int = 2,
                 inter_op_num_threads: int = 1,
                 target_center_mean: float = TARGET_CENTER_MEAN,
                 face_scale: float = DEFAULT_FACE_SCALE,
                 det_size=(640, 640), det_thresh: float = 0.5, nms_thresh: float = 0.4):
        self.detector = SCRFDDetector(
            detector_path, det_size=det_size, det_thresh=det_thresh,
            nms_thresh=nms_thresh, intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads)
        self.recognizer = ArcFaceRecognizer(
            recognition_path, intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads)
        self.liveness = CDCNPPLiveness(
            liveness_path, target_center_mean=target_center_mean,
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads)
        self.face_scale = float(face_scale)
        self.min_face_ratio = DEFAULT_MIN_FACE_RATIO

    # ---------------- internal ----------------
    def _gate(self, img, enforce_resolution: bool, min_face_ratio: float):
        """Return (bbox_px, kps, error_status). error_status None = lanjut."""
        h, w = img.shape[:2]
        if enforce_resolution and not check_resolution(img):
            return None, None, LOW_RESOLUTION
        det, kps = self.detector.detect(img)
        n = int(det.shape[0])
        if n == 0:
            return None, None, NO_FACE
        if n > 1:
            return None, None, MULTIPLE_FACES
        bbox = det[0, :4].astype(float)
        if min_face_ratio > 0:
            bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if min(bw, bh) / float(min(h, w)) < float(min_face_ratio):
                return bbox, kps[0], FACE_TOO_FAR
        return bbox, kps[0], None

    def _embed_from_bbox(self, img, bbox, kps):
        crop, bbox_px = crop_face_square_px(img, bbox, self.face_scale)
        if crop.size == 0:
            raise ValueError("crop kosong (bbox di luar frame)")
        aligned, _ = align_face_112(img, kps)
        return self.recognizer.embed(aligned), crop, bbox_px

    # ---------------- API ----------------
    def enroll(self, img_or_bytes, enforce_resolution: bool = True,
               min_face_ratio: float = DEFAULT_MIN_FACE_RATIO) -> dict:
        """Daftarkan wajah: return status, num_faces, bbox_px, embedding (512 list), timing_ms."""
        t0 = time.perf_counter()
        img = decode_frame(img_or_bytes)
        if img is None:
            return self._result(NO_FACE, 0, None, timing_ms=self._ms(t0))
        bbox, kps, err = self._gate(img, enforce_resolution, min_face_ratio)
        if err is not None:
            num = 1 if bbox is not None else 0
            if err == MULTIPLE_FACES:
                det, _ = self.detector.detect(img)
                num = int(det.shape[0])
            return self._result(err, num, None, timing_ms=self._ms(t0))
        emb, _, bbox_px = self._embed_from_bbox(img, bbox, kps)
        return self._result(OK, 1, bbox_px, embedding=[float(v) for v in emb],
                            timing_ms=self._ms(t0))

    def enroll_multi(self, images, tau_live: float | None = None,
                     min_consistency: float = DEFAULT_MIN_CONSISTENCY,
                     check_liveness: bool = True, enforce_resolution: bool = True,
                     min_face_ratio: float = DEFAULT_MIN_FACE_RATIO) -> dict:
        """Pendaftaran multi-foto (mis. 3 foto dari web) -> satu centroid embedding 512-D.

        `tau_live` = None -> pakai default env (`TAU_LIVE`).

        Tiap foto divalidasi (resolusi -> tepat 1 wajah -> FACE_TOO_FAR -> liveness bila
        check_liveness). Bila ada pasangan foto dengan cosine < min_consistency ->
        INCONSISTENT_IDENTITY. Sukses: centroid dirata-rata lalu L2-normalize ulang.
        `failed_index` = indeks foto yang menggagalkan proses (None bila sukses).
        """
        tau_live = DEFAULT_TAU_LIVE if tau_live is None else tau_live
        t0 = time.perf_counter()
        if images is None or len(images) == 0:
            return self._result(NO_FACE, 0, None, timing_ms=self._ms(t0))
        embs, spoofs = [], []
        max_spoof = None
        for idx, item in enumerate(images):
            img = decode_frame(item)
            if img is None:
                return self._result(NO_FACE, 0, None, timing_ms=self._ms(t0),
                                    failed_index=idx, max_spoof_score=max_spoof)
            bbox, kps, err = self._gate(img, enforce_resolution, min_face_ratio)
            if err is not None:
                num = 0
                if err == MULTIPLE_FACES:
                    det, _ = self.detector.detect(img)
                    num = int(det.shape[0])
                elif bbox is not None:
                    num = 1
                return self._result(err, num, None, timing_ms=self._ms(t0),
                                    failed_index=idx, max_spoof_score=max_spoof)
            emb, crop, _ = self._embed_from_bbox(img, bbox, kps)
            if check_liveness:
                spoof = float(self.liveness.score(crop))
                spoofs.append(spoof)
                max_spoof = spoof if max_spoof is None else max(max_spoof, spoof)
                if spoof >= float(tau_live):
                    return self._result(SPOOF_DETECTED, 1, None, spoof_score=spoof,
                                        timing_ms=self._ms(t0), failed_index=idx,
                                        max_spoof_score=max_spoof)
            embs.append(emb)

        if len(embs) == 1:
            min_pair = 1.0
        else:
            worst, worst_j = None, None
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    c = cosine_similarity(embs[i], embs[j])
                    if worst is None or c < worst:
                        worst, worst_j = c, j
            min_pair = 1.0 if worst is None else float(worst)
            if min_pair < float(min_consistency):
                return self._result(INCONSISTENT_IDENTITY, 1, None, cosine_sim=min_pair,
                                    timing_ms=self._ms(t0), failed_index=worst_j,
                                    min_pair_cosine=min_pair, max_spoof_score=max_spoof)

        centroid = l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))
        return self._result(OK, len(embs), None,
                            embedding=[float(v) for v in centroid],
                            spoof_score=max_spoof, timing_ms=self._ms(t0),
                            min_pair_cosine=min_pair, max_spoof_score=max_spoof)

    def verify(self, img_or_bytes, ref_embedding, tau_live: float | None = None,
               tau_face: float | None = None, audit_mode: bool = False,
               enforce_resolution: bool = True,
               min_face_ratio: float = DEFAULT_MIN_FACE_RATIO) -> dict:
        """Verifikasi fail-fast: kualitas -> deteksi -> liveness -> pencocokan.

        `tau_live`/`tau_face` = None -> pakai default env (`TAU_LIVE`/`TAU_FACE`).

        audit_mode=True hanya melonggarkan blokir liveness untuk pengukuran
        (spoof_score & cosine_sim tetap dilaporkan); keputusan tetap fail-fast.
        """
        tau_live = DEFAULT_TAU_LIVE if tau_live is None else tau_live
        tau_face = DEFAULT_TAU_FACE if tau_face is None else tau_face
        t0 = time.perf_counter()
        img = decode_frame(img_or_bytes)
        if img is None:
            return self._result(NO_FACE, 0, None, timing_ms=self._ms(t0))
        bbox, kps, err = self._gate(img, enforce_resolution, min_face_ratio)
        if err is not None:
            num = 1 if bbox is not None else 0
            if err == MULTIPLE_FACES:
                det, _ = self.detector.detect(img)
                num = int(det.shape[0])
            return self._result(err, num, None, timing_ms=self._ms(t0))

        emb, crop, bbox_px = self._embed_from_bbox(img, bbox, kps)
        cos = cosine_similarity(emb, ref_embedding)
        spoof = float(self.liveness.score(crop))

        if spoof >= float(tau_live) and not audit_mode:
            return self._result(SPOOF_DETECTED, 1, bbox_px, spoof_score=spoof,
                                cosine_sim=cos, timing_ms=self._ms(t0))
        status = VERIFIED if cos >= float(tau_face) else FACE_MISMATCH
        return self._result(status, 1, bbox_px, spoof_score=spoof, cosine_sim=cos,
                            timing_ms=self._ms(t0))

    # ---------------- helpers ----------------
    @staticmethod
    def _ms(t0: float) -> float:
        return round((time.perf_counter() - t0) * 1000.0, 2)

    @staticmethod
    def _result(status, num_faces, bbox_px, embedding=None, spoof_score=None,
                cosine_sim=None, timing_ms=None, failed_index=None,
                min_pair_cosine=None, max_spoof_score=None) -> dict:
        return {
            "status": status,
            "num_faces": int(num_faces),
            "bbox_px": None if bbox_px is None else [int(v) for v in bbox_px],
            "embedding": embedding,
            "spoof_score": None if spoof_score is None else float(spoof_score),
            "cosine_sim": None if cosine_sim is None else float(cosine_sim),
            "timing_ms": timing_ms,
            "failed_index": None if failed_index is None else int(failed_index),
            "min_pair_cosine": None if min_pair_cosine is None else float(min_pair_cosine),
            "max_spoof_score": None if max_spoof_score is None else float(max_spoof_score),
            "rec_model_version": REC_MODEL_VERSION,
            "liveness_model_version": LIVENESS_MODEL_VERSION,
        }
