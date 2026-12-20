"""tests/verify_pipeline.py - verifikasi cepat pipeline TACDCN+ (<5 detik, tanpa mediapipe).

Jalankan dari root proyek:
    venv\\Scripts\\python.exe tests/verify_pipeline.py

Exit code 0 = semua lulus. Non-zero = ada yang gagal (lihat baris FAIL).
"""
import py_compile
import sys
import time
import traceback
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

FAILS = []
T0 = time.perf_counter()


def check(name, fn):
    t = time.perf_counter()
    try:
        fn()
        print(f"[PASS] {name}  ({time.perf_counter() - t:.2f}s)")
    except Exception as e:
        FAILS.append(name)
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=2)


# ---------------------------------------------------------------- py_compile
PY_FILES = ["train_cdcnpp.py", "demo_webcam.py", "export_onnx.py",
            "preprocessing/utils.py", "preprocessing/extract_and_crop.py",
            "preprocessing/split_dataset.py"]


def test_compile():
    for rel in PY_FILES:
        p = BASE / rel
        if not p.is_file():
            if rel.endswith("split_dataset.py"):
                continue  # opsional
            raise FileNotFoundError(f"file hilang: {rel}")
        py_compile.compile(str(p), doraise=True)


# ------------------------------------------------------------------- imports
import numpy as np
import torch

from train_cdcnpp import (CDCNpp, compute_eer, depth_to_spoof_score,
                          train_transform, TARGET_CENTER_MEAN, CENTER_SLICE)
from export_onnx import fold_cdc_model
from preprocessing.utils import crop_face_square, select_largest_detection


def test_model_params_and_shapes():
    torch.manual_seed(0)
    model = CDCNpp(theta=0.7).eval()
    n = sum(p.numel() for p in model.parameters())
    assert 2.20e6 < n < 2.30e6, f"jumlah parameter {n/1e6:.4f} M di luar 2.20-2.30 M"
    with torch.no_grad():
        depth = model(torch.randn(2, 3, 256, 256))
        s = model.spoof_score(torch.randn(1, 3, 256, 256))
    assert tuple(depth.shape) == (2, 1, 32, 32), f"shape depth {tuple(depth.shape)}"
    assert float(depth.min()) >= 0.0 and float(depth.max()) <= 1.0, "depth di luar [0,1]"
    assert tuple(s.shape) == (1,), f"shape spoof_score {tuple(s.shape)}"
    assert float(s.min()) >= 0.0 and float(s.max()) <= 1.0, "spoof_score di luar [0,1]"


def test_fold_parity_default_weights():
    """Fold harus setara pada bobot default (bukan bobot jenuh/diskalakan).

    Input 128x128 cukup: kesetaraan folding tidak bergantung ukuran input, dan
    forward di CPU 4x lebih murah.
    """
    torch.manual_seed(0)
    model = CDCNpp(theta=0.7).eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        y_ref = model(x)
        y_fold = fold_cdc_model(model).eval()(x)
        y_other = model(torch.randn(2, 3, 128, 128))

    assert y_ref.std().item() > 1e-6, f"output konstan (std={y_ref.std().item():.3e})"
    assert not (float(y_ref.min()) == 0.0 and float(y_ref.max()) == 0.0), "output semua 0"
    assert not (float(y_ref.min()) == 1.0 and float(y_ref.max()) == 1.0), "output semua 1"
    assert (y_ref - y_other).abs().max().item() > 1e-6, "output tidak bergantung input"

    diff = (y_ref - y_fold).abs().max().item()
    assert diff < 1e-4, f"fold max_abs_diff {diff:.3e} >= 1e-4"
    print(f"       fold max_abs_diff={diff:.3e} | out std={y_ref.std().item():.3e} "
          f"| rentang [{float(y_ref.min()):.4f}, {float(y_ref.max()):.4f}]")


def test_transforms():
    names = [type(t).__name__ for t in train_transform.transforms]
    assert "GaussianBlur" not in names, f"GaussianBlur masih ada: {names}"
    assert "RandomErasing" in names, f"RandomErasing hilang: {names}"


def test_compute_eer():
    labels = np.array([0, 0, 1, 1])
    eer, thr = compute_eer(labels, np.full(4, 0.5))
    assert (eer, thr) == (1.0, 0.5), f"guard skor konstan salah: {(eer, thr)}"

    eer, thr = compute_eer(labels, np.array([0.05, 0.12, 0.78, 0.90]))
    assert eer == 0.0, f"EER separasi sempurna = {eer}, harus 0.0"
    assert abs(thr - 0.45) < 1e-6, f"threshold midpoint {thr}, harus 0.45"


def test_center_score_mode():
    """Skor aktif = area tengah; skor full-map lama harus tetap tersedia."""
    from train_cdcnpp import TARGET_LIVE_MEAN

    # Depth seragam = TARGET_LIVE_MEAN: full-map mentok (skor 0), area tengah belum.
    depth = torch.full((2, 1, 32, 32), float(TARGET_LIVE_MEAN))
    s_center = depth_to_spoof_score(depth)
    s_full = depth_to_spoof_score(depth, center_only=False)
    expected = 1.0 - min(1.0, TARGET_LIVE_MEAN / TARGET_CENTER_MEAN)
    assert torch.allclose(s_center, torch.full((2,), expected), atol=1e-6), \
        f"skor tengah {s_center.tolist()} != {expected:.6f}"
    assert torch.allclose(s_full, torch.zeros(2), atol=1e-6), "skor full-map harus mentok 0"
    assert expected > 0.05, "kasus uji tidak membedakan mode center vs full-map"
    assert 0.85 < TARGET_CENTER_MEAN < 0.99, f"TARGET_CENTER_MEAN {TARGET_CENTER_MEAN}"


# ------------------------------------------------------- crop & detection
class _BB:
    def __init__(self, xmin, ymin, width, height):
        self.xmin, self.ymin, self.width, self.height = xmin, ymin, width, height


class _Det:
    def __init__(self, bb):
        self.location_data = type("LD", (), {"relative_bounding_box": bb})()


def test_crop_face_square_ratio():
    for h, w in [(720, 1280), (1280, 720)]:
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        crop, (x1, y1, x2, y2) = crop_face_square(frame, _BB(0.35, 0.25, 0.20, 0.35), scale=1.3)
        ch, cw = crop.shape[:2]
        assert cw > 0 and ch > 0, f"crop kosong pada {h}x{w}"
        assert abs(cw / ch - 1.0) < 0.03, f"rasio crop {cw/ch:.4f} bukan ~1:1 pada {h}x{w}"
        assert (x2 - x1, y2 - y1) == (cw, ch), "bbox return tidak cocok dengan crop"


def test_select_largest_detection():
    assert select_largest_detection([], 640, 480) is None
    small = _Det(_BB(0.05, 0.05, 0.10, 0.10))
    big = _Det(_BB(0.35, 0.25, 0.20, 0.35))
    assert select_largest_detection([small, big], 640, 480) is big, "tidak memilih bbox terluas"
    assert select_largest_detection([big, small], 640, 480) is big, "urutan mempengaruhi pilihan"


CHECKS = [
    ("py_compile 6 file", test_compile),
    ("CDCNpp parameter & shape", test_model_params_and_shapes),
    ("fold_cdc_model paritas (bobot default)", test_fold_parity_default_weights),
    ("train_transform (tanpa GaussianBlur, ada RandomErasing)", test_transforms),
    ("compute_eer (guard + midpoint)", test_compute_eer),
    ("mode skor center_8_24", test_center_score_mode),
    ("crop_face_square rasio 1:1", test_crop_face_square_ratio),
    ("select_largest_detection", test_select_largest_detection),
]


def main():
    print("=" * 68)
    print(" VERIFIKASI PIPELINE TACDCN+ ".center(68, "="))
    print("=" * 68)
    for name, fn in CHECKS:
        check(name, fn)
    print("-" * 68)
    print(f"total {time.perf_counter() - T0:.2f}s "
          f"(di luar import torch; torch import ~2.5s di venv ini)")
    if FAILS:
        print(f"GAGAL {len(FAILS)}/{len(CHECKS)}: {', '.join(FAILS)}")
        return 1
    print(f"SEMUA LULUS ({len(CHECKS)}/{len(CHECKS)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
