"""
export_onnx.py
Ekspor CDCN++ ke ONNX dengan *weight folding* pada Conv2d_cd.

Ide folding: Central Difference Convolution
    out = conv(x, w) - theta * conv(x, sum_spatial(w))      (conv kedua: kernel 1x1, padding 0)
dapat digabung menjadi satu Conv2d 3x3 standar karena tap tengah kernel 3x3 (padding=1)
menunjuk ke piksel yang sama dengan konvolusi 1x1 tanpa padding:

    w_eff = w.clone()
    w_eff[:, :, 1, 1] -= theta * w.sum(dim=(2, 3))

Hasilnya arsitektur ONNX hanya berisi Conv2d/BN/ReLU/pool/interpolate/sigmoid biasa,
tanpa custom op CDC.

Contoh pemakaian:
    python export_onnx.py --dummy                       # tes tanpa checkpoint
    python export_onnx.py --ckpt best_cdcnpp_model.pth --out cdcnpp_folded.onnx
"""
import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train_cdcnpp import CDCNpp, Conv2d_cd, DEPTH_SIZE  # noqa: E402

INPUT_NAME = "image"
OUTPUT_NAME = "depth_map"
ONNX_OPSET = 17


def _foldable(module: Conv2d_cd) -> bool:
    c = module.conv
    return (c.kernel_size == (3, 3) and c.stride == (1, 1)
            and c.padding == (1, 1) and c.dilation == (1, 1)
            and c.groups == 1 and c.bias is None)


def fold_cdc_model(model: nn.Module) -> nn.Module:
    """Kembalikan deepcopy model dengan semua Conv2d_cd di-fold menjadi nn.Conv2d."""
    folded = copy.deepcopy(model)
    n_folded, n_skipped = 0, 0

    for parent in folded.modules():
        for name, child in list(parent.named_children()):
            if not isinstance(child, Conv2d_cd):
                continue
            if not _foldable(child):
                n_skipped += 1
                continue

            w = child.conv.weight.data
            w_eff = w.clone()
            w_eff[:, :, 1, 1] -= child.theta * w.sum(dim=(2, 3))

            new_conv = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=3,
                                 stride=1, padding=1, dilation=1, groups=1, bias=False)
            with torch.no_grad():
                new_conv.weight.copy_(w_eff)
            setattr(parent, name, new_conv)
            n_folded += 1

    if n_skipped:
        print(f"[WARNING] {n_skipped} Conv2d_cd dilewati (konfigurasi tidak didukung folding)")
    print(f"[INFO] Conv2d_cd di-fold: {n_folded}")
    return folded


def _load_model(ckpt_path, theta):
    if ckpt_path is None:
        return CDCNpp(theta=theta).eval()
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    theta = float(ckpt.get("theta", theta)) if isinstance(ckpt, dict) else theta
    model = CDCNpp(theta=theta)
    model.load_state_dict(state)
    print(f"[INFO] Checkpoint dimuat: {ckpt_path} (theta={theta})")
    return model.eval()


def main():
    ap = argparse.ArgumentParser(description="Export CDCN++ (weight-folded CDC) ke ONNX")
    ap.add_argument("--ckpt", type=str, default=None,
                    help="checkpoint .pth hasil training (kosongkan bila memakai --dummy)")
    ap.add_argument("--out", type=str, default="cdcnpp_folded.onnx")
    ap.add_argument("--dummy", action="store_true",
                    help="pakai model dengan bobot acak (tes tanpa checkpoint)")
    ap.add_argument("--theta", type=float, default=0.7)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    ckpt_path = None if args.dummy else args.ckpt
    if ckpt_path is not None and not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

    model = _load_model(ckpt_path, args.theta)
    folded = fold_cdc_model(model).eval()

    torch.manual_seed(0)
    x = torch.randn(args.batch, 3, args.img_size, args.img_size)

    with torch.no_grad():
        y_ref = model(x)
        y_fold = folded(x)
    max_abs_diff = (y_ref - y_fold).abs().max().item()
    print(f"[INFO] Output shape: {tuple(y_ref.shape)} | harapan (B, 1, {DEPTH_SIZE}, {DEPTH_SIZE})")
    print(f"[INFO] Paritas PyTorch asli vs folded: max_abs_diff = {max_abs_diff:.3e}")
    if max_abs_diff >= 1e-4:
        print("[ERROR] Folding tidak setara secara numerik (>= 1e-4). ONNX tidak diekspor.")
        return 1
    print("[OK] Folding setara secara numerik (< 1e-4)")

    try:
        import onnx  # noqa: F401
    except ImportError:
        print("[SKIP] Paket 'onnx' tidak tersedia -> ekspor ONNX dilewati.")
        return 0

    out_path = Path(args.out)
    torch.onnx.export(
        folded, x, str(out_path),
        input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
        opset_version=ONNX_OPSET,
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        do_constant_folding=True,
    )
    print(f"[OK] ONNX tersimpan: {out_path.resolve()} (opset {ONNX_OPSET}, dynamic batch)")

    try:
        import onnxruntime as ort
    except ImportError:
        print("[SKIP] Paket 'onnxruntime' tidak tersedia -> paritas ONNX tidak dicek.")
        return 0

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    y_onnx = sess.run([OUTPUT_NAME], {INPUT_NAME: x.numpy()})[0]
    diff = abs(y_onnx - y_fold.detach().numpy()).max()
    print(f"[INFO] Paritas ONNX vs PyTorch folded: max_abs_diff = {diff:.3e}")
    if diff < 1e-4:
        print("[OK] ONNX valid")
        return 0
    print("[ERROR] ONNX tidak setara dengan PyTorch (>= 1e-4)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
