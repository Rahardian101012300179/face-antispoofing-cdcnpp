"""Verifikasi paket `inference/` di env inferensi (venv_infer, TANPA torch).

Cakupan: impor paket, Umeyama vs transformasi known, orientation-agnostic
LOW_RESOLUTION, decode bytes RAM-only, kontrak status pipeline, embedding 512-D
L2-normalized, cosine identity. Model ONNX dimuat bila ada di `models/`.

Jalankan: venv_infer/Scripts/python.exe tests/verify_inference.py
Exit code 0 = semua lulus.
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAILS = []


def check(name, fn):
    t = time.perf_counter()
    try:
        fn()
        print(f"[PASS] {name}  ({time.perf_counter() - t:.2f}s)")
    except Exception as e:  # noqa: BLE001
        FAILS.append(name)
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def test_import_package():
    import inference  # noqa: F401
    from inference import pipeline as pl
    for code in ("OK", "LOW_RESOLUTION", "NO_FACE", "MULTIPLE_FACES", "FACE_TOO_FAR",
                 "SPOOF_DETECTED", "FACE_MISMATCH", "VERIFIED"):
        assert isinstance(getattr(pl, code), str), f"status {code} hilang"


def test_no_forbidden_imports():
    banned = ("insightface", "skimage", "mediapipe", "torch", "onnx.")
    for name in sorted(os.listdir(os.path.join(ROOT, "inference"))):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(ROOT, "inference", name), encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip().startswith(("import ", "from "))]
        for ln in lines:
            for token in banned:
                assert token not in ln, f"{name} mengimpor {token!r}: {ln}"


def test_umeyama_known_transform():
    from inference.align import umeyama_similarity
    src = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    theta = np.deg2rad(30.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    scale = 1.7
    t = np.array([5.0, -3.0])
    dst = (scale * (R @ src.T).T) + t
    T = umeyama_similarity(src, dst)
    pred = (T[:2, :2] @ src.T).T + T[:2, 2]
    assert np.abs(pred - dst).max() < 1e-6, f"residu {np.abs(pred - dst).max():.3e}"
    assert abs(scale - np.sqrt(np.linalg.det(T[:2, :2]))) < 1e-6


def test_align_face_112():
    from inference.align import ARCFACE_DST, align_face_112, estimate_norm_112
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    theta = np.deg2rad(12.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    t = np.array([40.0, 30.0])
    scale = 2.5
    # kps = invers similaritas dari arcface_dst -> transform harus merekonstruksi dst persis
    kps = ((R.T @ ((ARCFACE_DST - t) / scale).T).T).astype(np.float32)
    aligned, M = align_face_112(img, kps)
    assert aligned.shape == (112, 112, 3), aligned.shape
    assert M.shape == (2, 3), M.shape
    pred = (M[:2, :2] @ kps.astype(np.float64).T).T + M[:2, 2]
    resid = np.abs(pred - ARCFACE_DST).max()
    assert resid < 1e-3, f"residu alignment {resid:.6f} (harus < 1e-3)"
    for bad in (np.zeros((4, 2), dtype=np.float32), np.zeros((5, 2), dtype=np.float32)):
        try:
            estimate_norm_112(bad)
            raise AssertionError(f"kps {bad.shape} degenerate seharusnya ditolak")
        except ValueError:
            pass


def test_crop_face_square_px_matches_contract():
    from inference.align import crop_face_square_px
    frame = np.zeros((1000, 800, 3), dtype=np.uint8)
    crop, box = crop_face_square_px(frame, (300, 400, 400, 500), scale=1.3)
    side = 100 * 1.3
    assert abs((box[2] - box[0]) - side) <= 2, box
    assert abs((box[3] - box[1]) - side) <= 2, box
    assert crop.shape[0] == box[3] - box[1] and crop.shape[1] == box[2] - box[0]


def test_resolution_orientation_agnostic():
    from inference.pipeline import check_resolution
    portrait = np.zeros((1280, 720, 3), dtype=np.uint8)
    landscape = np.zeros((720, 1280, 3), dtype=np.uint8)
    exact = np.zeros((640, 480, 3), dtype=np.uint8)
    small = np.zeros((400, 400, 3), dtype=np.uint8)
    assert check_resolution(portrait), "portrait 720x1280 harus lolos"
    assert check_resolution(landscape), "landscape 1280x720 harus lolos"
    assert check_resolution(exact), "480x640 harus lolos"
    assert not check_resolution(small), "400x400 harus ditolak"
    assert not check_resolution(np.zeros((1200, 300, 3), dtype=np.uint8)), \
        "min(h,w)=300 harus ditolak"


def test_decode_frame_ram_only():
    from inference.pipeline import decode_frame
    img = np.zeros((64, 48, 3), dtype=np.uint8)
    img[:] = (10, 20, 30)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    decoded = decode_frame(buf.tobytes())
    assert decoded is not None and decoded.shape == (64, 48, 3)
    assert np.abs(decoded.astype(int) - img.astype(int)).max() < 12
    assert decode_frame(img) is img
    assert decode_frame(None) is None
    assert decode_frame(b"") is None


def test_recognition_math():
    from inference.recognition import cosine_similarity, l2_normalize
    rng = np.random.default_rng(1)
    a = rng.normal(size=512).astype(np.float32)
    b = rng.normal(size=512).astype(np.float32)
    na = l2_normalize(a)
    assert abs(float(np.linalg.norm(na)) - 1.0) < 1e-6
    assert abs(cosine_similarity(a, a) - 1.0) < 1e-6
    assert abs(cosine_similarity(a, na) - 1.0) < 1e-6
    assert abs(cosine_similarity(a, b) - float(np.dot(na, l2_normalize(b)))) < 1e-6
    try:
        l2_normalize(np.zeros(512, dtype=np.float32))
        raise AssertionError("vektor nol seharusnya ditolak")
    except ValueError:
        pass


def test_liveness_center_mode_math():
    from inference.liveness import CENTER_SLICE, TARGET_CENTER_MEAN, spoof_score_from_depth
    assert abs(TARGET_CENTER_MEAN - 0.921160) < 1e-9, TARGET_CENTER_MEAN
    live = np.ones((32, 32), dtype=np.float32) * TARGET_CENTER_MEAN
    assert abs(spoof_score_from_depth(live)) < 1e-6, "depth = target harus skor 0"
    spoof = np.ones((32, 32), dtype=np.float32) * (TARGET_CENTER_MEAN * 0.5)
    assert abs(spoof_score_from_depth(spoof) - 0.5) < 1e-6
    # hanya center yang berpengaruh: border gelap tidak mengubah skor
    bordered = np.zeros((32, 32), dtype=np.float32)
    bordered[CENTER_SLICE[0], CENTER_SLICE[1]] = TARGET_CENTER_MEAN
    assert abs(spoof_score_from_depth(bordered)) < 1e-6


def _stub_pipeline_for_multi(embs, spoof_scores=None):
    """Pipeline tanpa model: stub detector/recognizer/liveness untuk menguji enroll_multi."""
    from inference.pipeline import BiometricPipeline
    pipe = BiometricPipeline.__new__(BiometricPipeline)
    pipe.face_scale = 1.3
    pipe.min_face_ratio = 0.18
    frames = [np.full((720, 1280, 3), 40 + i, dtype=np.uint8) for i in range(len(embs))]
    it = iter(embs)

    class _Det:
        @staticmethod
        def detect(img):
            return (np.array([[400.0, 200.0, 900.0, 700.0, 0.99]], dtype=np.float32),
                    np.array([[[420.0, 300.0], [880.0, 300.0], [650.0, 450.0],
                               [480.0, 600.0], [820.0, 600.0]]], dtype=np.float32))

    class _Rec:
        @staticmethod
        def embed(aligned):
            return np.asarray(next(it), dtype=np.float32)

    class _Live:
        _k = 0

        def score(self, crop):
            vals = spoof_scores if spoof_scores is not None else [0.05] * len(embs)
            v = vals[min(_Live._k, len(vals) - 1)]
            _Live._k += 1
            return float(v)

    pipe.detector, pipe.recognizer, pipe.liveness = _Det(), _Rec(), _Live()
    return pipe, frames


def test_enroll_multi_contract():
    from inference.pipeline import INCONSISTENT_IDENTITY, NO_FACE, SPOOF_DETECTED
    rng = np.random.default_rng(7)
    base = rng.normal(size=512).astype(np.float32)
    base /= np.linalg.norm(base)
    near = [(base + 0.02 * rng.normal(size=512)).astype(np.float32) for _ in range(3)]

    # 3 foto konsisten -> OK, centroid L2-normalized, min_pair_cosine terlaporkan
    pipe, frames = _stub_pipeline_for_multi(near)
    res = pipe.enroll_multi(frames)
    assert res["status"] == "OK", res
    assert res["failed_index"] is None, res
    assert len(res["embedding"]) == 512, len(res["embedding"])
    assert abs(float(np.linalg.norm(res["embedding"])) - 1.0) < 1e-6, "norm centroid != 1"
    assert 0.0 < res["min_pair_cosine"] <= 1.0, res["min_pair_cosine"]
    assert res["max_spoof_score"] is not None and res["max_spoof_score"] < 0.44

    # 3 foto saling jauh -> INCONSISTENT_IDENTITY + failed_index
    far = [rng.normal(size=512).astype(np.float32) for _ in range(3)]
    pipe, frames = _stub_pipeline_for_multi(far)
    res = pipe.enroll_multi(frames)
    assert res["status"] == INCONSISTENT_IDENTITY, res
    assert res["embedding"] is None and isinstance(res["failed_index"], int), res
    assert res["min_pair_cosine"] < 0.45, res["min_pair_cosine"]

    # 1 foto -> min_pair_cosine = 1.0
    pipe, frames = _stub_pipeline_for_multi([base])
    res = pipe.enroll_multi(frames)
    assert res["status"] == "OK" and res["min_pair_cosine"] == 1.0, res
    assert abs(float(np.linalg.norm(res["embedding"])) - 1.0) < 1e-6

    # 0 foto -> ditolak rapi (tanpa exception)
    pipe, frames = _stub_pipeline_for_multi([base])
    res = pipe.enroll_multi([])
    assert res["status"] == NO_FACE and res["embedding"] is None, res
    assert res["failed_index"] is None and res["num_faces"] == 0, res

    # foto spoof -> SPOOF_DETECTED + failed_index menunjuk foto ke-2
    pipe, frames = _stub_pipeline_for_multi(near, spoof_scores=[0.05, 0.90, 0.05])
    res = pipe.enroll_multi(frames, check_liveness=True)
    assert res["status"] == SPOOF_DETECTED, res
    assert res["failed_index"] == 1, res
    assert res["max_spoof_score"] == 0.90, res

    # check_liveness=False -> spoof dilewati, tetap OK
    pipe, frames = _stub_pipeline_for_multi(near, spoof_scores=[0.90, 0.90, 0.90])
    res = pipe.enroll_multi(frames, check_liveness=False)
    assert res["status"] == "OK", res
    assert res["max_spoof_score"] is None, res


def test_enroll_multi_key_set_matches_single():
    from inference.pipeline import BiometricPipeline
    rng = np.random.default_rng(11)
    base = rng.normal(size=512).astype(np.float32)
    pipe, frames = _stub_pipeline_for_multi([base, base])
    multi = pipe.enroll_multi(frames)
    pipe1, frames1 = _stub_pipeline_for_multi([base])
    single = pipe1.enroll_multi(frames1)
    assert set(multi) == set(single), (sorted(multi), sorted(single))
    assert multi["rec_model_version"] == single["rec_model_version"] == "buffalo_sc_w600k_mbf_v1"
    assert multi["liveness_model_version"] == single["liveness_model_version"] == \
        "cdcnpp_center8_24_v1"
    assert set(multi) >= {"status", "embedding", "failed_index", "min_pair_cosine",
                          "max_spoof_score", "timing_ms", "num_faces", "bbox_px",
                          "spoof_score", "cosine_sim", "rec_model_version",
                          "liveness_model_version"}


def test_pipeline_contract_with_models():
    from inference.pipeline import (LOW_RESOLUTION, NO_FACE, BiometricPipeline,
                                    check_resolution)
    paths = [os.path.join(ROOT, "models", "buffalo_sc", "det_500m.onnx"),
             os.path.join(ROOT, "models", "buffalo_sc", "w600k_mbf.onnx"),
             os.path.join(ROOT, "models", "cdcnpp_folded.onnx")]
    if not all(os.path.exists(p) for p in paths):
        print("      [SKIP] model ONNX belum lengkap di models/")
        return
    pipe = BiometricPipeline(intra_op_num_threads=2)
    rng = np.random.default_rng(0)

    small = rng.integers(0, 256, (400, 400, 3), dtype=np.uint8)
    res = pipe.enroll(small, enforce_resolution=True)
    assert res["status"] == LOW_RESOLUTION, res
    assert res["embedding"] is None and res["bbox_px"] is None

    noise = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    assert check_resolution(noise)
    res = pipe.enroll(noise, enforce_resolution=True)
    assert res["status"] in (NO_FACE, "OK"), res
    assert set(res) == {"status", "num_faces", "bbox_px", "embedding", "spoof_score",
                        "cosine_sim", "timing_ms", "failed_index", "min_pair_cosine",
                        "max_spoof_score", "rec_model_version",
                        "liveness_model_version"}, sorted(res)
    assert res["failed_index"] is None and res["min_pair_cosine"] is None
    assert res["rec_model_version"] == "buffalo_sc_w600k_mbf_v1", res
    assert res["liveness_model_version"] == "cdcnpp_center8_24_v1", res
    assert res["timing_ms"] is not None and res["timing_ms"] > 0

    ok, buf = cv2.imencode(".png", noise)
    res_bytes = pipe.enroll(buf.tobytes(), enforce_resolution=True)
    assert res_bytes["status"] == res["status"], (res_bytes, res)


def test_tau_env_override():
    """DEFAULT_TAU_* mengikuti env TAU_LIVE/TAU_FACE; parameter None = pakai default env."""
    import importlib
    import inspect

    from inference import pipeline as pl
    old = {k: os.environ.get(k) for k in ("TAU_LIVE", "TAU_FACE")}
    try:
        if old["TAU_LIVE"] is None:
            assert abs(pl.DEFAULT_TAU_LIVE - 0.44) < 1e-9, pl.DEFAULT_TAU_LIVE
        if old["TAU_FACE"] is None:
            assert abs(pl.DEFAULT_TAU_FACE - 0.40) < 1e-9, pl.DEFAULT_TAU_FACE
        os.environ["TAU_LIVE"] = "0.61"
        os.environ["TAU_FACE"] = "0.37"
        importlib.reload(pl)
        assert abs(pl.DEFAULT_TAU_LIVE - 0.61) < 1e-9, pl.DEFAULT_TAU_LIVE
        assert abs(pl.DEFAULT_TAU_FACE - 0.37) < 1e-9, pl.DEFAULT_TAU_FACE
        for meth in ("verify", "enroll_multi"):
            p = inspect.signature(getattr(pl.BiometricPipeline, meth)).parameters
            assert p["tau_live"].default is None, meth
        assert inspect.signature(pl.BiometricPipeline.verify).parameters["tau_face"].default is None
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        importlib.reload(pl)


def main():
    print(f"[INFO] python {sys.version.split()[0]} | root {ROOT}")
    check("import paket inference", test_import_package)
    check("tanpa import terlarang (torch/insightface/skimage/mediapipe)", test_no_forbidden_imports)
    check("Umeyama vs transformasi known", test_umeyama_known_transform)
    check("align_face_112 + estimate_norm_112", test_align_face_112)
    check("crop_face_square_px sesuai kontrak 1.3", test_crop_face_square_px_matches_contract)
    check("LOW_RESOLUTION orientation-agnostic", test_resolution_orientation_agnostic)
    check("decode_frame RAM-only (bytes/ndarray)", test_decode_frame_ram_only)
    check("cosine + L2-normalize 512-D", test_recognition_math)
    check("skor liveness center_8_24", test_liveness_center_mode_math)
    check("kontrak pipeline + model ONNX", test_pipeline_contract_with_models)
    check("enroll_multi (konsisten/jauh/0/1 foto/spoof)", test_enroll_multi_contract)
    check("enroll_multi: set key sama dengan enroll", test_enroll_multi_key_set_matches_single)
    check("override env TAU_LIVE/TAU_FACE", test_tau_env_override)
    print()
    if FAILS:
        print(f"[FAIL] {len(FAILS)} tes gagal: {', '.join(FAILS)}")
        return 1
    print("[PASS] semua tes inferensi lulus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
