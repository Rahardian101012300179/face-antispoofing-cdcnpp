"""Paket inferensi ONNX TACDCN+ (RAM-only: onnxruntime + opencv + numpy).

Entry point: `BiometricPipeline` (load 1x saat startup FastAPI).
"""
from .align import align_face_112, crop_face_square_px, estimate_norm_112, umeyama_similarity
from .detector import SCRFDDetector
from .liveness import CDCNPPLiveness, spoof_score_from_depth, TARGET_CENTER_MEAN
from .recognition import ArcFaceRecognizer, cosine_similarity, l2_normalize
from .pipeline import BiometricPipeline

__all__ = [
    "BiometricPipeline", "SCRFDDetector", "CDCNPPLiveness", "ArcFaceRecognizer",
    "align_face_112", "crop_face_square_px", "estimate_norm_112", "umeyama_similarity",
    "spoof_score_from_depth", "cosine_similarity", "l2_normalize", "TARGET_CENTER_MEAN",
]
