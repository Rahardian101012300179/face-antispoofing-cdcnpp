"""diagnose.py - skrip diagnostik TERPISAH. Tidak mengubah file utama.

Memeriksa 5 hal untuk kasus "wajah asli terdeteksi SPOOF":
  1. isi checkpoint (threshold, skala skor)
  2. kesehatan model (kolaps? bergantung input?)
  3. skor & metrik per kelas (val/test) + threshold EER
  4. rumus crop: extract_and_crop.py vs demo_webcam.py
  5. jumlah gambar per split/kelas/subjek (imbalance & leakage)

Jalankan: python diagnose.py        (CPU, batch kecil, maks 100 gambar/kelas)
"""
import sys
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from train_cdcnpp import (CDCNpp, TARGET_LIVE_MEAN, TARGET_CENTER_MEAN,
                          CENTER_SLICE, val_transform,
                          compute_eer, spoof_metrics)
from preprocessing.utils import load_cfg

MAX_PER_CLASS = 100
BATCH = 8

cfg = load_cfg()
ROOT = BASE / cfg.get("output_dir", "processed_frames")
CKPT = BASE / "best_cdcnpp_model.pth"

print("=" * 74)
print("1. CHECKPOINT")
print("=" * 74)
ck = torch.load(str(CKPT), map_location="cpu")
print(f"keys            : {sorted(ck.keys())}")
print(f"epoch           : {ck.get('epoch')}")
print(f"threshold ckpt  : {ck.get('threshold')}")
print(f"target_live_mean: {ck.get('target_live_mean')}  (TLM modul={TARGET_LIVE_MEAN:.6f})")
print(f"target_center_mean: {ck.get('target_center_mean')}  "
      f"(TCM modul={TARGET_CENTER_MEAN:.6f})")
print(f"score_mode      : {ck.get('score_mode')}  (demo/produksi = center_8_24)")
thr_ck = min(0.95, max(0.10, float(ck.get("threshold", 0.65))))
# Skala skor harus sama dengan skala saat threshold dihitung (center_8_24).
CENTER_SCALE = float(ck.get("target_center_mean", TARGET_CENTER_MEAN))
FULL_SCALE = float(ck.get("target_live_mean", TARGET_LIVE_MEAN))
SCALE = CENTER_SCALE          # skala aktif untuk score()
print(f"threshold dipakai demo : {thr_ck:.4f}")
print(f"skala skor aktif       : {SCALE:.6f} "
      f"(mode center_8_24: 1 - depth[8:24,8:24].mean()/TCM)")
print(f"skala fallback full-map: {FULL_SCALE:.6f} (1 - depth.mean()/TLM)")

model = CDCNpp(theta=ck["theta"])
model.load_state_dict(ck["state_dict"])


def files_of(split, label):
    d = ROOT / split / label
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:MAX_PER_CLASS]


def score(paths, center_only=True):
    """Skor spoof dalam skala checkpoint (sama dengan skala threshold).

    center_only=True  -> mode `center_8_24`: 1 - depth[8:24,8:24].mean()/TCM,
                         selaras train_cdcnpp.py, demo_webcam.py, dan `thr_ckpt`.
    center_only=False -> fallback full-map: 1 - depth.mean()/TLM.
    """
    scale_ = SCALE if center_only else FULL_SCALE
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), BATCH):
            t = torch.stack([val_transform(Image.open(p).convert("RGB"))
                             for p in paths[i:i + BATCH]])
            d = model(t)
            if center_only:
                m = d[:, :, CENTER_SLICE[0], CENTER_SLICE[1]].mean(dim=(1, 2, 3))
            else:
                m = d.mean(dim=(1, 2, 3))
            out.append((1.0 - (m / scale_).clamp(0.0, 1.0)).numpy())
    return np.concatenate(out) if out else np.array([])


print()
print("=" * 74)
print("2. KESEHATAN MODEL: apakah output bergantung pada input?")
print("=" * 74)
probes = [("noise N(0,1) #1", torch.randn(1, 3, 256, 256)),
          ("noise N(0,1) #2", torch.randn(1, 3, 256, 256)),
          ("semua nol", torch.zeros(1, 3, 256, 256)),
          ("semua satu", torch.ones(1, 3, 256, 256))]
for sp, lb in [("val", "live"), ("val", "spoof"), ("test", "live"), ("test", "spoof")]:
    f = files_of(sp, lb)
    if f:
        probes.append((f"{sp}/{lb}[0]",
                       val_transform(Image.open(f[0]).convert("RGB")).unsqueeze(0)))

for mode in ["eval", "train"]:
    model.train(mode == "train")
    print(f"\nmode={mode}")
    print(f"  {'input':<18} {'depth_mean':>11} {'skor':>9}")
    ds, ss = [], []
    for name, t in probes:
        with torch.no_grad():
            d = model(t)
        dm = d.mean().item()
        dc = d[:, :, CENTER_SLICE[0], CENTER_SLICE[1]].mean().item()
        s = float(np.clip(1.0 - dc / SCALE, 0.0, 1.0))
        ds.append(dm); ss.append(s)
        print(f"  {name:<18} {dm:>11.6f} {s:>9.5f}")
    print(f"  -> delta depth={max(ds)-min(ds):.6f}  delta skor={max(ss)-min(ss):.6f}"
          f"  {'*** KOLAPS ***' if (max(ds)-min(ds)) < 1e-3 else '(responsif)'}")
# Forward pass di mode train MENGUBAH running stats BatchNorm (walau no_grad),
# jadi state_dict harus dipulihkan agar pengukuran bagian 3 tidak tercemar.
model.load_state_dict(ck["state_dict"])
model.eval()

print()
print("=" * 74)
print("3. SKOR & METRIK PER KELAS  (label live=0, spoof=1)")
print("=" * 74)
store = {}
print(f"{'split':<7} {'kelas':<6} {'n':>4} {'mean':>8} {'min':>8} {'max':>8} {'median':>8}")
print(f"(skor mode center_8_24, dibagi TCM={SCALE:.6f}; bandingkan dengan thr_ckpt={thr_ck:.4f})")
for split in ["train", "val", "test"]:
    for label in ["live", "spoof"]:
        f = files_of(split, label)
        if not f:
            continue
        s = score(f)
        store[(split, label)] = s
        print(f"{split:<7} {label:<6} {len(s):>4} {s.mean():>8.4f} {s.min():>8.4f} "
              f"{s.max():>8.4f} {np.median(s):>8.4f}")

for split in ["val", "test", "train"]:
    if (split, "live") not in store or (split, "spoof") not in store:
        continue
    sl, ss_ = store[(split, "live")], store[(split, "spoof")]
    labels = np.concatenate([np.zeros(len(sl)), np.ones(len(ss_))])
    scores = np.concatenate([sl, ss_])
    eer, thr_eer = compute_eer(labels, scores)
    print(f"\n[{split}] n_live={len(sl)} n_spoof={len(ss_)} | "
          f"EER={eer*100:.2f}% thr_EER={thr_eer:.4f} | thr_ckpt={thr_ck:.4f}")
    for name, t in [("thr_EER", thr_eer), ("thr_ckpt", thr_ck), ("0.5", 0.5)]:
        a, b, c, acc = spoof_metrics(labels, scores, t)
        print(f"    @{name:<9} APCER={a*100:6.2f}%  BPCER={b*100:6.2f}%  "
              f"ACER={c*100:6.2f}%  acc={acc:6.2f}%")
    print(f"    >>> LIVE salah jadi SPOOF @thr_ckpt: "
          f"{int((sl > thr_ck).sum())}/{len(sl)}")

print()
print("=" * 74)
print("4. RUMUS CROP: extract_and_crop.py vs demo_webcam.py")
print("=" * 74)
M = cfg.get("margin_ratio", 0.20)
for (xmin, ymin, bw, bh, w, h) in [(0.35, 0.25, 0.25, 0.33, 640, 480),
                                   (0.30, 0.20, 0.35, 0.45, 640, 480)]:
    ex = (max(int((xmin - M) * w), 0), max(int((ymin - M) * h), 0),
          min(int((xmin + bw + M) * w), w), min(int((ymin + bh + M) * h), h))
    dm = (max(int(xmin * w - M * w), 0), max(int(ymin * h - M * h), 0),
          min(int(xmin * w + bw * w + M * w), w), min(int(ymin * h + bh * h + M * h), h))
    print(f"bbox=({xmin},{ymin},{bw},{bh}) frame={w}x{h}")
    print(f"  extract: {ex[2]-ex[0]:>4}x{ex[3]-ex[1]:<4} px  (margin {M} x frame)")
    print(f"  demo   : {dm[2]-dm[0]:>4}x{dm[3]-dm[1]:<4} px  (margin {M} x bbox)")
    print(f"  rasio luas demo/extract = "
          f"{((dm[2]-dm[0])*(dm[3]-dm[1]))/((ex[2]-ex[0])*(ex[3]-ex[1])):.3f}")
print(f"  margin: extract = {M} x LEBAR FRAME ; demo = {M} x LEBAR BBOX")

print()
print("=" * 74)
print("5. JUMLAH GAMBAR per split/kelas/subjek")
print("=" * 74)
tot = {}
for split in ["train", "val", "test"]:
    for label in ["live", "spoof"]:
        d = ROOT / split / label
        if not d.is_dir():
            continue
        subj = {}
        for p in d.iterdir():
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                parts = p.stem.split("_")
                key = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]
                subj[key] = subj.get(key, 0) + 1
        tot[(split, label)] = sum(subj.values())
        print(f"{split:<7} {label:<6} {sum(subj.values()):>4}  per subjek: {subj}")
print()
for split in ["train", "val", "test"]:
    nl, ns = tot.get((split, "live"), 0), tot.get((split, "spoof"), 0)
    if nl + ns:
        print(f"{split:<7} live:spoof = {nl}:{ns}  (1:{ns/max(1,nl):.2f})  total={nl+ns}")

hj = BASE / "history_cdcnpp.json"
if hj.exists():
    print()
    print("=" * 74)
    print("6. RIWAYAT TRAINING")
    print("=" * 74)
    h = json.loads(hj.read_text())
    print(f"total epoch: {len(h)}")
    print(f"{'ep':>3} {'loss':>9} {'EER%':>7} {'AUC':>7} {'ACER%':>7} {'thr':>7}")
    for r in h:
        print(f"{r['epoch']:>3} {r['train_loss']:>9.4f} {r['val_eer']*100:>7.2f} "
              f"{r['val_auc']:>7.4f} {r['val_acer']*100:>7.2f} {r['threshold']:>7.4f}")
