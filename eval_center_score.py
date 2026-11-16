"""eval_center_score.py - hitung EER & threshold skor area tengah di split val.

Skor lama   : 1 - mean(depth 32x32) / TARGET_LIVE_MEAN
Skor tengah : 1 - mean(depth[8:24,8:24]) / mean(kubah Gaussian[8:24,8:24])

Tidak mengubah file utama. CPU, batch kecil, maks 100 gambar per kelas.
Jalankan: python eval_center_score.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from train_cdcnpp import (CDCNpp, get_live_mask, TARGET_LIVE_MEAN,
                          val_transform, compute_eer)
from preprocessing.utils import load_cfg

SPLIT = "val"
MAX_PER_CLASS = 100
BATCH = 8
CENTER = (slice(8, 24), slice(8, 24))

cfg = load_cfg()
ROOT = BASE / cfg.get("output_dir", "processed_frames")
CKPT = BASE / "best_cdcnpp_model.pth"

ck = torch.load(str(CKPT), map_location="cpu")
model = CDCNpp(theta=ck["theta"])
model.load_state_dict(ck["state_dict"])
model.eval()

score_scale = float(ck.get("target_live_mean", 1.0))
center_scale = float(get_live_mask()[0, 0][CENTER[0], CENTER[1]].mean())
thr_ckpt = float(ck.get("threshold", 0.65))

print("=" * 72)
print(f"EVALUASI SKOR AREA TENGAH - split '{SPLIT}'")
print("=" * 72)
print(f"checkpoint      : {CKPT.name} (epoch {ck.get('epoch')})")
print(f"skala lama      : {score_scale:.6f}  (target_live_mean 32x32)")
print(f"skala tengah    : {center_scale:.6f}  (kubah Gaussian [8:24,8:24])")
print(f"threshold ckpt  : {thr_ckpt:.6f}")


def files_of(split, label):
    d = ROOT / split / label
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:MAX_PER_CLASS]


def collect():
    out = {"live": [], "spoof": []}
    for label in ["live", "spoof"]:
        paths = files_of(SPLIT, label)
        for i in range(0, len(paths), BATCH):
            chunk = paths[i:i + BATCH]
            tens = torch.stack([val_transform(Image.open(p).convert("RGB")) for p in chunk])
            with torch.no_grad():
                d = model(tens)
            out[label].append(np.stack([
                1.0 - d.mean(dim=(1, 2, 3)).numpy() / score_scale,
                1.0 - d[:, :, CENTER[0], CENTER[1]].mean(dim=(1, 2, 3)).numpy() / center_scale,
            ], axis=1))
    return {k: np.concatenate(v) if v else np.zeros((0, 2)) for k, v in out.items()}


data = collect()
if data["live"].size == 0 or data["spoof"].size == 0:
    print(f"\n[ERROR] folder {SPLIT}/live atau {SPLIT}/spoof kosong di {ROOT}")
    raise SystemExit(1)

labels = np.concatenate([np.zeros(len(data["live"])), np.ones(len(data["spoof"]))])

print(f"\nn_live={len(data['live'])}  n_spoof={len(data['spoof'])}")

for idx, (name, scale) in enumerate([("SKOR LAMA (32x32)", score_scale),
                                     ("SKOR TENGAH ([8:24,8:24])", center_scale)]):
    s_live = np.clip(data["live"][:, idx], 0.0, 1.0)
    s_spoof = np.clip(data["spoof"][:, idx], 0.0, 1.0)
    scores = np.concatenate([s_live, s_spoof])
    eer, thr_eer = compute_eer(labels, scores)

    print()
    print("=" * 72)
    print(f"{name}   (normalisasi / {scale:.6f})")
    print("=" * 72)
    print(f"  {'kelas':<7} {'n':>4} {'mean':>9} {'min':>9} {'max':>9} {'median':>9}")
    for lbl, s in [("live", s_live), ("spoof", s_spoof)]:
        print(f"  {lbl:<7} {len(s):>4} {s.mean():>9.5f} {s.min():>9.5f} "
              f"{s.max():>9.5f} {np.median(s):>9.5f}")
    gap = s_spoof.mean() - s_live.mean()
    print(f"  gap mean(spoof - live) = {gap:+.6f}")
    print(f"  EER                    = {eer*100:.2f}%")
    print(f"  threshold EER          = {thr_eer:.6f}")
    print(f"  threshold checkpoint   = {thr_ckpt:.6f}")

    pred = (scores >= thr_eer).astype(int)
    n_spoof = max(1, int((labels == 1).sum()))
    n_live = max(1, int((labels == 0).sum()))
    apcer = ((pred == 0) & (labels == 1)).sum() / n_spoof
    bpcer = ((pred == 1) & (labels == 0)).sum() / n_live
    print(f"  @thr_EER  APCER={apcer*100:6.2f}%  BPCER={bpcer*100:6.2f}%  "
          f"ACER={(apcer+bpcer)/2*100:6.2f}%")
    pred_ck = (scores >= thr_ckpt).astype(int)
    apcer2 = ((pred_ck == 0) & (labels == 1)).sum() / n_spoof
    bpcer2 = ((pred_ck == 1) & (labels == 0)).sum() / n_live
    print(f"  @thr_ckpt APCER={apcer2*100:6.2f}%  BPCER={bpcer2*100:6.2f}%  "
          f"ACER={(apcer2+bpcer2)/2*100:6.2f}%")

s_live_old = data["live"][:, 0]
s_spoof_old = data["spoof"][:, 0]
eer_old, _ = compute_eer(labels, np.concatenate([s_live_old, s_spoof_old]))
s_live_new = data["live"][:, 1]
s_spoof_new = data["spoof"][:, 1]
eer_new, _ = compute_eer(labels, np.concatenate([s_live_new, s_spoof_new]))

print()
print("=" * 72)
print("PERBANDINGAN RINGKAS")
print("=" * 72)
print(f"  {'skor':<24} {'EER':>8} {'gap mean':>11}")
print(f"  {'lama   (32x32)':<24} {eer_old*100:>7.2f}% "
      f"{s_spoof_old.mean()-s_live_old.mean():>+11.6f}  (tanpa clip)")
print(f"  {'tengah ([8:24,8:24])':<24} {eer_new*100:>7.2f}% "
      f"{s_spoof_new.mean()-s_live_new.mean():>+11.6f}  (tanpa clip)")
