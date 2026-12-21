"""
train_cdcnpp.py
CDCN++ untuk Face Anti-Spoofing (Yu et al., CVPR 2020), versi PyTorch.

Arsitektur `arch="cdcnpp_official"` (fixed, hasil pencarian NAS paper — NAS tidak
diimplementasikan ulang di sini):
  - Stem 3->64; block1 64/128/204/128; block2 128/153/128/179/128;
    block3 128/128/153/128; head CDC 384->128 -> CDC 128->1.
  - Central Difference Convolution (CDC) dengan `theta` dibaca dari `config.yaml`
    (default 0.7).
  - MAFM: fusi 3 level (SAM 7x7 / 5x5 / 3x3 -> upsample ke 32x32 -> concat) —
    pembeda CDCN++ vs CDCN.
  - Output depth map 32x32 (sigmoid).

Loss = MSE depth + Contrast Depth Loss (CDL, bobot `cdl_weight`, default 1.0)
       + 0.5 * BCE pada skor spoof area tengah (logit), dengan bobot kelas
       `class_weights` dari `config.yaml` (default [2.0, 1.0] = live, spoof).

Pseudo-depth label: live = kubah Gaussian halus (tengah ~1.0, tepi ~0.3);
spoof = peta 0 (datar).

Label ImageFolder: live=0, spoof=1.
Skor spoof = 1 - (mean depth area tengah `center_8_24` / TARGET_CENTER_MEAN),
0 = live, 1 = spoof (skor TINGGI = SPOOF). Selaras demo_webcam.py, inference/
dan `score_mode` di checkpoint.
"""
import os
import sys
import json
import math
import random
import shutil
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

try:
    from tqdm import tqdm
except ImportError:  # tqdm opsional
    tqdm = None

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from preprocessing.utils import load_cfg

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

cfg = load_cfg()
root = os.path.join(cfg.get("output_dir", "processed_frames"))
IMG_SIZE = cfg.get("output_img_size", 256)
DEPTH_SIZE = 32


def get_live_mask(size=DEPTH_SIZE, device="cpu"):
    """Peta depth target untuk wajah LIVE: kubah Gaussian halus (tengah ~1.0, tepi ~0.3)."""
    lin = torch.linspace(-1.0, 1.0, size, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    mask = 0.3 + 0.7 * torch.exp(-(xx ** 2 + yy ** 2) / (2 * 0.85 ** 2))
    return mask.view(1, 1, size, size)


TARGET_LIVE_MEAN = float(get_live_mask().mean())

# Area tengah depth map 32x32 yang dipakai sebagai skor keputusan.
# Wajah live selalu mengisi tengah crop, sedangkan spoof (print/replay) memakai
# crop yang lebih lebar sehingga tepi depth map lebih datar -> skor tengah lebih stabil.
CENTER_SLICE = (slice(8, 24), slice(8, 24))
TARGET_CENTER_MEAN = float(get_live_mask()[:, :, CENTER_SLICE[0], CENTER_SLICE[1]].mean())


def depth_to_spoof_score(depth, center_only=True):
    """0 = live, 1 = spoof. Dinormalisasi terhadap rata-rata target depth live.

    center_only=True  -> hanya area tengah 16x16 (dipakai demo & threshold validasi).
    center_only=False -> seluruh depth map 32x32 (kompatibel skor lama).
    """
    if center_only:
        m = depth[:, :, CENTER_SLICE[0], CENTER_SLICE[1]].mean(dim=(1, 2, 3))
        return 1.0 - (m / TARGET_CENTER_MEAN).clamp(0.0, 1.0)
    return 1.0 - (depth.mean(dim=(1, 2, 3)) / TARGET_LIVE_MEAN).clamp(0.0, 1.0)


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.82, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

transform = val_transform  # kompatibel dengan script demo


# ==============================================================================
# Central Difference Convolution
# ==============================================================================
class Conv2d_cd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              stride=stride, padding=padding, dilation=dilation,
                              groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        out_normal = self.conv(x)
        if math.isclose(self.theta, 0.0):
            return out_normal
        kernel_diff = self.conv.weight.sum(dim=(2, 3), keepdim=True)
        out_diff = F.conv2d(x, kernel_diff, bias=self.conv.bias,
                            stride=self.conv.stride, padding=0,
                            groups=self.conv.groups)
        return out_normal - self.theta * out_diff


def cdc_bn_relu(cin, cout, theta):
    return [Conv2d_cd(cin, cout, 3, 1, 1, theta=theta),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True)]


# ==============================================================================
# Spatial Attention Module (SAM)
# ==============================================================================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        att = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * att


# ==============================================================================
# CDCN++ (fixed architecture + SAM + multi-level fusion)
# ==============================================================================
class CDCNpp(nn.Module):
    def __init__(self, theta=0.7, depth_size=DEPTH_SIZE):
        super().__init__()
        self.depth_size = depth_size

        self.stem = nn.Sequential(*cdc_bn_relu(3, 64, theta))

        self.block1 = nn.Sequential(
            *(cdc_bn_relu(64, 128, theta)
              + cdc_bn_relu(128, 204, theta)
              + cdc_bn_relu(204, 128, theta)
              + [nn.MaxPool2d(kernel_size=3, stride=2, padding=1)]))

        self.block2 = nn.Sequential(
            *(cdc_bn_relu(128, 153, theta)
              + cdc_bn_relu(153, 128, theta)
              + cdc_bn_relu(128, 179, theta)
              + cdc_bn_relu(179, 128, theta)
              + [nn.MaxPool2d(3, 2, 1)]))

        self.block3 = nn.Sequential(
            *(cdc_bn_relu(128, 128, theta)
              + cdc_bn_relu(128, 153, theta)
              + cdc_bn_relu(153, 128, theta)
              + [nn.MaxPool2d(3, 2, 1)]))

        self.sam1 = SpatialAttention(7)
        self.sam2 = SpatialAttention(5)
        self.sam3 = SpatialAttention(3)

        self.head = nn.Sequential(
            *cdc_bn_relu(128 * 3, 128, theta),
            Conv2d_cd(128, 1, 3, 1, 1, theta=theta),
        )

    def _to_depth_size(self, x):
        return F.interpolate(x, size=(self.depth_size, self.depth_size),
                             mode="bilinear", align_corners=False)

    def forward(self, x):
        x = self.stem(x)
        f1 = self.block1(x)
        f2 = self.block2(f1)
        f3 = self.block3(f2)

        f1 = self._to_depth_size(self.sam1(f1))
        f2 = self._to_depth_size(self.sam2(f2))
        f3 = self._to_depth_size(self.sam3(f3))

        fused = torch.cat([f1, f2, f3], dim=1)
        depth = torch.sigmoid(self.head(fused))  # (B,1,32,32) dalam [0,1]
        return depth

    @torch.no_grad()
    def spoof_score(self, x):
        """Skor spoof per gambar, 0 = live, 1 = spoof. Dipakai demo webcam."""
        return depth_to_spoof_score(self.forward(x))


# ==============================================================================
# Loss: depth MSE + Contrast Depth Loss
# ==============================================================================
_CDL_KERNELS = [
    [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
    [[0, 1, 0], [0, -1, 0], [0, 0, 0]],
    [[0, 0, 1], [0, -1, 0], [0, 0, 0]],
    [[0, 0, 0], [1, -1, 0], [0, 0, 0]],
    [[0, 0, 0], [0, -1, 1], [0, 0, 0]],
    [[0, 0, 0], [0, -1, 0], [1, 0, 0]],
    [[0, 0, 0], [0, -1, 0], [0, 1, 0]],
    [[0, 0, 0], [0, -1, 0], [0, 0, 1]],
]


class ContrastDepthLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor(_CDL_KERNELS, dtype=torch.float32).unsqueeze(1)  # (8,1,3,3)
        self.register_buffer("kernels", k)

    def forward(self, pred, gt):
        """Mengembalikan loss per-sample, shape (B,)."""
        cp = F.conv2d(pred, self.kernels, padding=0)
        cg = F.conv2d(gt, self.kernels, padding=0)
        return ((cp - cg) ** 2).mean(dim=(1, 2, 3))


def make_depth_labels(lbl, size=DEPTH_SIZE):
    """lbl: (B,) 0=live, 1=spoof -> peta depth (B,1,size,size).
    live (0) = kubah Gaussian, spoof (1) = 0.0 datar."""
    live = (lbl == 0).float().view(-1, 1, 1, 1)
    return get_live_mask(size, lbl.device) * live


# ==============================================================================
# Metrik
# ==============================================================================
def compute_eer(labels, scores):
    """labels: 1=spoof. scores: skor spoof. Return (eer, threshold)."""
    if len(np.unique(labels)) < 2:
        return 1.0, 0.5
    # Skor nyaris konstan (model belum belajar / kolaps) membuat roc_curve
    # mengembalikan EER 0.00% palsu, dan itu mengunci checkpoint di epoch awal.
    if float(np.ptp(scores)) < 1e-3:
        return 1.0, 0.5
    # Separasi sempurna: semua skor live di bawah semua skor spoof. roc_curve
    # memilih titik ujung sehingga threshold-nya menempel di nilai spoof terendah.
    live_s = scores[labels == 0]
    spoof_s = scores[labels == 1]
    if live_s.size > 0 and spoof_s.size > 0 and float(live_s.max()) < float(spoof_s.min()):
        return 0.0, float((live_s.max() + spoof_s.min()) / 2.0)
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    thr_val = float(thr[idx])
    if not np.isfinite(thr_val):
        thr_val = 0.5
    return float((fpr[idx] + fnr[idx]) / 2), thr_val


def spoof_metrics(labels, scores, thr):
    pred = (scores >= thr).astype(int)
    n_spoof = max(1, (labels == 1).sum())
    n_live = max(1, (labels == 0).sum())
    apcer = ((pred == 0) & (labels == 1)).sum() / n_spoof  # spoof lolos jadi live
    bpcer = ((pred == 1) & (labels == 0)).sum() / n_live   # live ditolak jadi spoof
    acc = (pred == labels).mean() * 100
    return float(apcer), float(bpcer), float((apcer + bpcer) / 2), float(acc)


# ==============================================================================
# Main
# ==============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    set_seed(cfg.get("seed", 42))

    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "val")
    test_dir = os.path.join(root, "test")

    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        logging.error(f"Folder dataset train/val tidak ditemukan di: {root}")
        return

    train_set = datasets.ImageFolder(train_dir, transform=train_transform)
    val_set = datasets.ImageFolder(val_dir, transform=val_transform)
    test_set = datasets.ImageFolder(test_dir, transform=val_transform) if os.path.exists(test_dir) else None

    logging.info(f"Class mapping ImageFolder: {train_set.class_to_idx}")
    logging.info(f"Total data train: {len(train_set)}, val: {len(val_set)}, "
                 f"test: {len(test_set) if test_set else 0}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Menggunakan device: {device}")

    batch_size = cfg.get("batch_size", 16)
    num_workers = cfg.get("num_workers", 0)
    pin = device.type == "cuda"

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin) if test_set else None

    theta = cfg.get("theta", 0.7)
    epochs = cfg.get("epochs", 30)
    lr = cfg.get("lr", 1e-4)
    cdl_weight = cfg.get("cdl_weight", 1.0)
    w_live, w_spoof = [float(v) for v in cfg.get("class_weights", [1.0, 1.0])]

    model = CDCNpp(theta=theta).to(device)
    cdl_fn = ContrastDepthLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    logging.info(f"Jumlah parameter CDCN++: {n_params:.2f} M")

    def run_train(epoch):
        model.train()
        total = 0.0
        it = tqdm(train_loader, desc=f"Epoch {epoch:02d}", leave=False) if tqdm else train_loader
        for imgs, lbl in it:
            imgs = imgs.to(device)
            lbl = lbl.to(device)
            gt = make_depth_labels(lbl)
            sample_w = (1.0 - lbl.float()) * w_live + lbl.float() * w_spoof

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = model(imgs)
            pred = pred.float()
            mse = ((pred - gt) ** 2).mean(dim=(1, 2, 3))
            cdl = cdl_fn(pred, gt)
            # BCE pada skor spoof global, memakai logit agar gradient tidak mati
            ratio = pred[:, :, CENTER_SLICE[0], CENTER_SLICE[1]].mean(dim=(1, 2, 3)) / TARGET_CENTER_MEAN
            logit = 10.0 * (0.5 - ratio)
            bce = F.binary_cross_entropy_with_logits(logit, lbl.float(), reduction="none")
            loss = ((mse + cdl_weight * cdl + 0.5 * bce) * sample_w).mean()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
        return total / max(1, len(train_loader))

    @torch.no_grad()
    def collect_scores(loader):
        model.eval()
        scores, labels = [], []
        for imgs, lbl in loader:
            s = model.spoof_score(imgs.to(device)).cpu().numpy()
            scores.append(s)
            labels.append(lbl.numpy())
        return np.concatenate(labels), np.concatenate(scores)

    best_key = (float("inf"), 0.0, float("inf"))  # (EER, -AUC, train_loss)
    best_path = os.path.join(str(BASE_DIR), "best_cdcnpp_model.pth")
    if os.path.exists(best_path):
        os.remove(best_path)  # agar evaluasi test tidak memuat checkpoint lama
    history = []

    for ep in range(1, epochs + 1):
        tr_loss = run_train(ep)
        scheduler.step()

        v_labels, v_scores = collect_scores(val_loader)
        eer, thr = compute_eer(v_labels, v_scores)
        auc = roc_auc_score(v_labels, v_scores) if len(np.unique(v_labels)) > 1 else 0.0
        apcer, bpcer, acer, acc = spoof_metrics(v_labels, v_scores, thr)

        live_scores = v_scores[v_labels == 0]
        spoof_scores = v_scores[v_labels == 1]
        live_mean = float(live_scores.mean()) if live_scores.size else float("nan")
        spoof_mean = float(spoof_scores.mean()) if spoof_scores.size else float("nan")

        logging.info(f"Epoch {ep:02d} | loss {tr_loss:.4f} | val EER {eer*100:.2f}% "
                     f"AUC {auc:.4f} | ACER {acer*100:.2f}% | thr {thr:.3f} "
                     f"| skor live {live_mean:.3f} spoof {spoof_mean:.3f}")
        history.append({"epoch": ep, "train_loss": tr_loss, "val_eer": eer,
                        "val_auc": auc, "val_acer": acer, "threshold": thr})

        key = (eer, -auc, tr_loss)
        if eer < 1.0 and key < best_key:
            best_key = key
            torch.save({
                "state_dict": model.state_dict(),
                "threshold": thr,
                "theta": theta,
                "img_size": IMG_SIZE,
                "epoch": ep,
                "target_live_mean": TARGET_LIVE_MEAN,
                "arch": "cdcnpp_official",
                "face_scale": cfg.get("face_scale", 1.3),
                "score_mode": "center_8_24",
                "target_center_mean": TARGET_CENTER_MEAN,
            }, best_path)
            logging.info(f"  --> Checkpoint terbaik disimpan: {os.path.basename(best_path)}")

    with open(os.path.join(str(BASE_DIR), "history_cdcnpp.json"), "w") as f:
        json.dump(history, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        eps = [h["epoch"] for h in history]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(eps, [h["train_loss"] for h in history])
        ax[0].set_title("Train loss"); ax[0].set_xlabel("Epoch")
        ax[1].plot(eps, [h["val_eer"] * 100 for h in history], label="EER (%)")
        ax[1].plot(eps, [h["val_acer"] * 100 for h in history], label="ACER (%)")
        ax[1].set_title("Validasi"); ax[1].set_xlabel("Epoch"); ax[1].legend()
        plt.tight_layout()
        plt.savefig(os.path.join(str(BASE_DIR), "training_curves_cdcnpp.png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        logging.warning(f"Gagal membuat grafik: {e}")

    # ---------------- Evaluasi test dengan threshold dari validasi ----------------
    test_summary = None
    if test_loader is not None and len(test_set) > 0 and os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        thr = ckpt["threshold"]
        t_labels, t_scores = collect_scores(test_loader)
        apcer, bpcer, acer, acc = spoof_metrics(t_labels, t_scores, thr)
        auc = roc_auc_score(t_labels, t_scores) if len(np.unique(t_labels)) > 1 else float("nan")
        test_summary = {"epoch": ckpt["epoch"], "threshold": thr, "apcer": apcer,
                        "bpcer": bpcer, "acer": acer, "acc": acc, "auc": auc}
        logging.info("=" * 60)
        logging.info(f"TEST (threshold dari val = {thr:.3f}, epoch terbaik {ckpt['epoch']})")
        logging.info(f"APCER {apcer*100:.2f}% | BPCER {bpcer*100:.2f}% | "
                     f"ACER {acer*100:.2f}% | Acc {acc:.2f}% | AUC {auc:.4f}")
        logging.info("=" * 60)

    # ---------------- Simpan salinan model + laporan training ----------------
    saved_dir = os.path.join(str(BASE_DIR), "saved_model")
    os.makedirs(saved_dir, exist_ok=True)
    if os.path.exists(best_path):
        shutil.copy2(best_path, os.path.join(saved_dir, "best_model.pth"))

    lines = [
        "LAPORAN TRAINING CDCN++ (Face Anti-Spoofing)",
        "=" * 60,
        f"Tanggal        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Device         : {device}",
        f"Epochs         : {epochs} | Batch size: {batch_size} | LR: {lr}",
        f"CDL weight     : {cdl_weight} | Class weights: live={w_live}, spoof={w_spoof}",
        f"Target live mean (depth): {TARGET_LIVE_MEAN:.4f}",
        f"Data train     : {len(train_set)}",
        f"Data val       : {len(val_set)}",
        f"Data test      : {len(test_set) if test_set else 0}",
        "",
        "Tabel per epoch:",
        f"{'Epoch':>5} {'Loss':>10} {'EER(%)':>8} {'AUC':>8} {'ACER(%)':>8} {'Thr':>6}",
        "-" * 60,
    ]
    for h in history:
        lines.append(f"{h['epoch']:>5} {h['train_loss']:>10.4f} {h['val_eer']*100:>8.2f} "
                     f"{h['val_auc']:>8.4f} {h['val_acer']*100:>8.2f} {h['threshold']:>6.3f}")
    lines.append("")
    if test_summary:
        lines += [
            "Metrik TEST (epoch terbaik):",
            f"  Epoch terbaik : {test_summary['epoch']}",
            f"  Threshold     : {test_summary['threshold']:.3f}",
            f"  APCER         : {test_summary['apcer']*100:.2f}%",
            f"  BPCER         : {test_summary['bpcer']*100:.2f}%",
            f"  ACER          : {test_summary['acer']*100:.2f}%",
            f"  Accuracy      : {test_summary['acc']:.2f}%",
            f"  AUC           : {test_summary['auc']:.4f}",
        ]
    else:
        lines.append("Metrik TEST: tidak tersedia (folder test kosong / checkpoint tidak ada).")

    with open(os.path.join(saved_dir, "training_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    logging.info(f"Laporan training disimpan: {os.path.join(saved_dir, 'training_report.txt')}")


if __name__ == "__main__":
    main()