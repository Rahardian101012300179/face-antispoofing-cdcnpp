"""Wrapper ArcFace `w600k_mbf.onnx` — onnxruntime + cv2 + numpy.

Kontrak: input aligned 112x112 BGR (swapRB=True), normalisasi (img-127.5)/127.5,
output 512-D float32 WAJIB di-L2-normalize agar cosine = dot(e1, e2).
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

INPUT_MEAN = 127.5
INPUT_STD = 127.5
EMBED_DIM = 512


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError("embedding bernorma nol, tidak bisa dinormalisasi")
    return (vec / norm).astype(np.float32)


def cosine_similarity(e1, e2) -> float:
    """Cosine similarity dua embedding (dinormalisasi ulang agar aman)."""
    a = l2_normalize(np.asarray(e1, dtype=np.float32))
    b = l2_normalize(np.asarray(e2, dtype=np.float32))
    if a.shape != b.shape:
        raise ValueError(f"dimensi embedding beda: {a.shape} vs {b.shape}")
    return float(np.clip(float(np.dot(a, b)), -1.0, 1.0))


class ArcFaceRecognizer:
    """ArcFace MobileFaceNet. Input aligned BGR 112x112, output embedding 512-D L2-normalized."""

    def __init__(self, model_path: str, intra_op_num_threads: int = 2,
                 inter_op_num_threads: int = 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_num_threads)
        so.inter_op_num_threads = int(inter_op_num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        """Embedding 512-D float32 L2-normalized dari citra aligned 112x112."""
        if aligned_bgr_112.shape[0] != 112 or aligned_bgr_112.shape[1] != 112:
            aligned_bgr_112 = cv2.resize(aligned_bgr_112, (112, 112),
                                         interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(aligned_bgr_112, 1.0 / INPUT_STD, (112, 112),
                                     (INPUT_MEAN, INPUT_MEAN, INPUT_MEAN), swapRB=True)
        out = self.sess.run([self.output_name], {self.input_name: blob})[0]
        return l2_normalize(out)
