"""Alignment 112x112 (Umeyama pure NumPy) + crop wajah persegi 1:1.

Runtime HANYA numpy + cv2 (tanpa skimage/insightface). Referensi perilaku:
reference/insightface/face_align.py (arcface_dst, estimate_norm).
"""
from __future__ import annotations

import cv2
import numpy as np

# Titik tujuan ArcFace 112x112 (sama dengan reference/insightface/face_align.py)
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray, estimate_scale: bool = True) -> np.ndarray:
    """Matriks similaritas 3x3 (pure NumPy) yang memetakan src -> dst.

    Reimplementasi skimage.transform._geometric.SimilarityTransform.estimate.
    src, dst: (N, 2) float. Return: (3, 3) float64.
    """
    src = np.array(src, dtype=np.float64, copy=True)
    dst = np.array(dst, dtype=np.float64, copy=True)
    num, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = (dst_demean.T @ src_demean) / num
    d = np.ones(dim, dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1.0
    T = np.eye(dim + 1, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T
    if rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            T[:dim, :dim] = U @ Vt
        else:
            s = d[dim - 1]
            d[dim - 1] = -1.0
            T[:dim, :dim] = U @ np.diag(d) @ Vt
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ Vt
    if estimate_scale:
        scale = 1.0 / (src_demean.var(axis=0).sum()) * (S * d).sum()
    else:
        scale = 1.0
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T


def estimate_norm_112(kps: np.ndarray) -> np.ndarray:
    """Matriks afine 2x3 untuk alignment 112x112 dari 5 keypoints (N,2)."""
    kps = np.asarray(kps, dtype=np.float32)
    if kps.shape != (5, 2):
        raise ValueError(f"kps harus (5, 2), dapat {kps.shape}")
    if not np.isfinite(kps).all():
        raise ValueError("kps mengandung NaN/Inf")
    M = umeyama_similarity(kps, ARCFACE_DST)[:2]
    if not np.isfinite(M).all():
        raise ValueError("matriks alignment tidak valid (keypoints degenerate)")
    return M.astype(np.float32)


def align_face_112(img_bgr: np.ndarray, kps: np.ndarray):
    """Warpa wajah ke 112x112 pakai arcface_dst + Umeyama. Return (aligned, M)."""
    M = estimate_norm_112(kps)
    aligned = cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)
    return aligned, M


def crop_face_square_px(img_bgr: np.ndarray, bbox_xyxy, scale: float = 1.3):
    """Crop persegi 1:1 berpusat bbox (kontrak sama dengan preprocessing/utils.crop_face_square).

    bbox_xyxy: (x1, y1, x2, y2) dalam piksel. Return (crop, (X1, Y1, X2, Y2)).
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = x2 - x1, y2 - y1
    side = max(bw, bh) * scale
    cx, cy = x1 + bw / 2.0, y1 + bh / 2.0
    X1 = max(0, int(cx - side / 2))
    Y1 = max(0, int(cy - side / 2))
    X2 = min(w, int(cx + side / 2))
    Y2 = min(h, int(cy + side / 2))
    return img_bgr[Y1:Y2, X1:X2], (X1, Y1, X2, Y2)
