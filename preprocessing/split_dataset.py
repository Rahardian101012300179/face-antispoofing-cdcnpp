import shutil
import os
import sys
from pathlib import Path
import logging

sys.path.append(str(Path(__file__).resolve().parent))
from utils import load_cfg, ensure_dir

cfg = load_cfg()
BASE_DIR = Path(__file__).resolve().parent.parent

out_dir_cfg = Path(cfg.get("output_dir", "processed_frames"))
OUT_ROOT = out_dir_cfg if out_dir_cfg.is_absolute() else (BASE_DIR / out_dir_cfg)
SPLIT = cfg.get("split", {})

def move_files(label: str, subj: str):
    src = OUT_ROOT / label / subj
    if not src.is_dir():
        logging.warning(f"Folder {src} tidak ditemukan.")
        return

    files = [f for f in src.iterdir() if f.is_file()]
    if not files:
        return

    moved = False
    for split_name, subjs in SPLIT.items():
        if subj not in subjs:
            continue
        dst = OUT_ROOT / split_name / label
        ensure_dir(dst)
        for f in files:
            shutil.move(str(f), str(dst / f.name))
        logging.info(f"Berhasil memindahkan {len(files)} file dari {src} -> {dst}")
        moved = True
        break

    if moved:
        # Hapus folder subjek jika sudah kosong
        try:
            src.rmdir()
        except OSError:
            pass

def main():
    # Periksa apakah ada folder sementara yang siap di-split
    has_unsplit = False
    for label in ["live", "spoof"]:
        label_dir = OUT_ROOT / label
        if label_dir.is_dir():
            for sub in label_dir.iterdir():
                if sub.is_dir() and any(sub.iterdir()):
                    has_unsplit = True
                    break

    if not has_unsplit:
        logging.info("Tidak ada file di folder temporary (mungkin sudah di-split sebelumnya atau belum di-extract).")
        return

    # Bersihkan folder split lama jika ada proses split ulang
    for split in ["train", "val", "test"]:
        for label in ["live", "spoof"]:
            p = OUT_ROOT / split / label
            if p.is_dir():
                shutil.rmtree(p)

    for label in ["live", "spoof"]:
        label_dir = OUT_ROOT / label
        if not label_dir.is_dir():
            continue
        for sub in list(label_dir.iterdir()):
            if sub.is_dir():
                move_files(label, sub.name)
        # Hapus label_dir jika sudah kosong
        try:
            label_dir.rmdir()
        except OSError:
            pass

    logging.info("=== Dataset split according to config.yaml selesai ===")

if __name__ == "__main__":
    main()
