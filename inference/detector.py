"""SCRFD 500M (`models/buffalo_sc/det_500m.onnx`) — onnxruntime + numpy + cv2 saja.

Kontrak (AGENTS.md): 9 output, use_kps=True, input BGR (swapRB=True),
normalisasi (img-127.5)/128.0, CPUExecutionProvider, max_num=0 (kembalikan
SEMUA wajah agar pipeline bisa menolak NO_FACE / MULTIPLE_FACES).
Decode mengikuti reference/insightface/retinaface.py; `.clamp()` -> `np.clip()`.
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

INPUT_MEAN = 127.5
INPUT_STD = 128.0
FEAT_STRIDE_FPN = (8, 16, 32)
NUM_ANCHORS = 2


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, i])
        preds.append(points[:, 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _nms(dets: np.ndarray, thresh: float) -> list:
    x1, y1, x2, y2, score = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = score.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        ovr = (w * h) / (areas[i] + areas[rest] - w * h)
        order = rest[np.where(ovr <= thresh)[0]]
    return keep


class SCRFDDetector:
    """Detektor wajah SCRFD 500M. Input BGR uint8, output bbox + 5 keypoints."""

    def __init__(self, model_path: str, det_size=(640, 640), det_thresh: float = 0.5,
                 nms_thresh: float = 0.4, intra_op_num_threads: int = 2,
                 inter_op_num_threads: int = 1):
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(intra_op_num_threads)
        so.inter_op_num_threads = int(inter_op_num_threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(model_path, sess_options=so,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]
        if len(self.output_names) != 9:
            raise ValueError(f"det_500m.onnx harus punya 9 output, dapat {len(self.output_names)}")
        self.det_size = (int(det_size[0]), int(det_size[1]))  # (width, height)
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)
        self._center_cache = {}

    def _anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached
        centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        centers = np.stack([centers] * NUM_ANCHORS, axis=1).reshape((-1, 2))
        if len(self._center_cache) < 100:
            self._center_cache[key] = centers
        return centers

    def detect(self, img_bgr: np.ndarray):
        """Return (det (N,5) [x1,y1,x2,y2,score], kps (N,5,2)) pada koordinat citra asli."""
        h, w = img_bgr.shape[:2]
        iw, ih = self.det_size
        im_ratio = float(h) / float(w)
        model_ratio = float(ih) / float(iw)
        if im_ratio > model_ratio:
            new_height = ih
            new_width = int(new_height / im_ratio)
        else:
            new_width = iw
            new_height = int(new_width * im_ratio)
        new_height = max(1, min(new_height, ih))
        new_width = max(1, min(new_width, iw))
        det_scale = float(new_height) / float(h)

        resized = cv2.resize(img_bgr, (new_width, new_height))
        det_img = np.zeros((ih, iw, 3), dtype=np.uint8)
        det_img[:new_height, :new_width, :] = resized

        blob = cv2.dnn.blobFromImage(det_img, 1.0 / INPUT_STD, (iw, ih),
                                     (INPUT_MEAN, INPUT_MEAN, INPUT_MEAN), swapRB=True)
        outs = self.sess.run(self.output_names, {self.input_name: blob})

        fmc = len(FEAT_STRIDE_FPN)
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(FEAT_STRIDE_FPN):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc] * stride
            kps_preds = outs[idx + fmc * 2] * stride
            centers = self._anchor_centers(ih // stride, iw // stride, stride)
            pos_inds = np.where(scores >= self.det_thresh)[0]
            if pos_inds.size == 0:
                continue
            bboxes = _distance2bbox(centers, bbox_preds)
            kpss = _distance2kps(centers, kps_preds).reshape(-1, 5, 2)
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes[pos_inds])
            kpss_list.append(kpss[pos_inds])

        if not scores_list:
            return (np.zeros((0, 5), dtype=np.float32),
                    np.zeros((0, 5, 2), dtype=np.float32))

        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list)
        kpss = np.concatenate(kpss_list)
        order = scores.argsort()[::-1]

        pre_det = np.hstack((bboxes, scores[:, None])).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = _nms(pre_det, self.nms_thresh)
        det = pre_det[keep, :]
        kpss = kpss[order, :, :][keep, :, :]

        det[:, :4] = np.clip(det[:, :4] / det_scale, 0.0, [w, h, w, h])
        kpss = np.clip(kpss / det_scale, 0.0, [w, h])
        return det.astype(np.float32), kpss.astype(np.float32)

    def detect_largest(self, img_bgr: np.ndarray, max_num: int = 1):
        """Kompatibilitas lama: ambil `max_num` wajah terluas (bbox area terbesar)."""
        det, kps = self.detect(img_bgr)
        if max_num <= 0 or det.shape[0] == 0:
            return det, kps
        areas = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        idx = areas.argsort()[::-1][:max_num]
        return det[idx], kps[idx]
