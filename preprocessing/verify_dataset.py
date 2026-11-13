import logging
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from utils import load_cfg

cfg = load_cfg()
BASE_DIR = Path(__file__).resolve().parent.parent

out_dir_cfg = Path(cfg.get("output_dir", "processed_frames"))
OUT_ROOT = out_dir_cfg if out_dir_cfg.is_absolute() else (BASE_DIR / out_dir_cfg)

splits = ["train", "val", "test"]
labels = ["live", "spoof"]

def count_imgs(split: str, label: str) -> int:
    p = OUT_ROOT / split / label
    if not p.is_dir():
        return 0
    return sum(1 for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})

def get_subject_id(filename: str) -> str:
    """Mengekstrak ID subjek dari nama file (misal subjek_01_live_0000.jpg -> subjek_01)."""
    parts = filename.split("_")
    if len(parts) >= 2 and (parts[0].lower() == "subjek" or parts[1].isdigit()):
        return f"{parts[0]}_{parts[1]}"
    return parts[0]

def main():
    print("=" * 60)
    print(" VERIFIKASI DATASET PRE-PROCESSING ".center(60, "="))
    print("=" * 60)
    print("{:<8} | {:>6} | {:>6} | {:>6} | {:>9}".format(
        "Split", "Live", "Spoof", "Total", "Rasio L:S"))
    print("-" * 60)

    total_live, total_spoof = 0, 0
    for sp in splits:
        live_cnt = count_imgs(sp, "live")
        spoof_cnt = count_imgs(sp, "spoof")
        total = live_cnt + spoof_cnt
        ratio = f"{live_cnt}:{spoof_cnt}" if total > 0 else "0:0"
        total_live += live_cnt
        total_spoof += spoof_cnt
        print(f"{sp:<8} | {live_cnt:6d} | {spoof_cnt:6d} | {total:6d} | {ratio:>9}")

    print("-" * 60)
    grand = total_live + total_spoof
    grand_ratio = f"{total_live}:{total_spoof}" if grand > 0 else "0:0"
    print("{:<8} | {:>6} | {:>6} | {:>6} | {:>9}".format(
        "TOTAL", total_live, total_spoof, grand, grand_ratio))
    print("=" * 60)

    # ---- Cek data leakage ----
    subj_per_split = {sp: set() for sp in splits}
    for sp in splits:
        for lbl in labels:
            folder = OUT_ROOT / sp / lbl
            if not folder.is_dir():
                continue
            for f in folder.iterdir():
                if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    sub_id = get_subject_id(f.name)
                    subj_per_split[sp].add(sub_id)

    print("\n[Distribusi Subjek Per Split]")
    for sp in splits:
        subjs_str = ", ".join(sorted(subj_per_split[sp])) if subj_per_split[sp] else "(kosong)"
        print(f"  {sp:<8}: {subjs_str}")

    leakage = False
    for i, a in enumerate(splits):
        for b in splits[i+1:]:
            inter = subj_per_split[a] & subj_per_split[b]
            if inter:
                leakage = True
                print(f"  [BAHAYA] Data leakage terdeteksi antara {a} & {b}: {', '.join(sorted(inter))}")

    if not leakage:
        print("\n[OK] Tidak ada data leakage. Setiap subjek hanya ada di satu split.\n")
    else:
        print("\n[PERINGATAN] Data leakage terdeteksi! Pastikan pembagian subjek di config.yaml sudah benar.\n")

if __name__ == "__main__":
    main()
