"""Wrapper CDCN++ ONNX (`models/cdcnpp_folded.onnx`) — RAM-only, onnxruntime + cv2 + numpy.

Kontrak: input RGB 256x256, /255.0, normalisasi ImageNet persis train_cdcnpp.py,
skor spoof = 1 - (mean depth center_8_24 / TARGET_CENTER_MEAN). Skor TINGGI = SPOOF.
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

IMG_SIZE = 256
CENTER_SLICE = (slice(8, 24), slice(8, 24))
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32) * 255.0
TARGET_CENTER_MEAN = 0.921160


def spoof_score_from_depth(depth: np.ndarray, target_center_mean: float = TARGET_CENTER_MEAN) -> float:
    """Skor spoof mode center_8_24 dari depth map 32x32 (atau lebih besar)."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[0]
    center = float(depth[CENTER_SLICE[0], CENTER_SLICE[1]].mean())
    ratio = np.clip(center / float(target_center_mean), 0.0, 1.0)
    return float(1.0 - ratio)


class CDCNPPLiveness:
    """CDCN++ folded ONNX. Input crop BGR uint8, output skor spoof [0,1]."""

    def __init__(self, model_path: str, target_center_mean: float = TARGET_CENTER_MEAN,
                 intra_op_num_threads: int = 2, inter_op_num_threads: int = 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_num_threads)
        so.inter_op_num_threads = int(inter_op_num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name
        self.target_center_mean = float(target_center_mean)

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Crop BGR -> blob NCHW float32 (RGB, /255, ImageNet mean/std)."""
        img = cv2.resize(crop_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(img.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def depth_map(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Return depth map 32x32 (float32) untuk satu crop."""
        blob = self.preprocess(crop_bgr)
        out = self.sess.run([self.output_name], {self.input_name: blob})[0]
        return np.asarray(out, dtype=np.float32)[0, 0]

    def score(self, crop_bgr: np.ndarray) -> float:
        """Skor spoof [0,1] mode center_8_24. TINGGI = SPOOF."""
        return spoof_score_from_depth(self.depth_map(crop_bgr), self.target_center_mean)
