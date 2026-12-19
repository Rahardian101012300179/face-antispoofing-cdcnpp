import logging
from pathlib import Path

# Fallback aman jika tqdm belum diinstal
try:
    from tqdm import tqdm
    def tqdm_desc(iterable, desc: str):
        """tqdm wrapper with a fixed description column."""
        return tqdm(iterable, desc=desc, unit="frame", ncols=100)
except ImportError:
    def tqdm_desc(iterable, desc: str):
        """Fallback jika library tqdm belum di-install."""
        return iterable

try:
    import yaml
except ImportError:
    yaml = None

def load_cfg(cfg_path: str = "config.yaml") -> dict:
    """Load yaml config and set up logging."""
    p = Path(cfg_path)
    
    # Resolusi path: cek CWD, kemudian root proyek (parent dari folder preprocessing), lalu folder lokal
    if not p.exists():
        parent_p = Path(__file__).resolve().parent.parent / cfg_path
        if parent_p.exists():
            p = parent_p
        else:
            local_p = Path(__file__).resolve().parent / cfg_path
            if local_p.exists():
                p = local_p

    if not p.exists():
        raise FileNotFoundError(f"File konfigurasi '{cfg_path}' tidak ditemukan.")

    if yaml is None:
        raise ImportError("Library 'PyYAML' belum di-install. Jalankan 'pip install -r requirements.txt'")

    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    level_name = cfg.get("log_level", "INFO")
    level = getattr(logging, level_name.upper(), logging.INFO)
    
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler()],
        force=True
    )
    return cfg

def ensure_dir(p: Path) -> None:
    """Create folder if it does not exist."""
    p.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Face detection & cropping bersama (dipakai extract_and_crop.py dan demo_webcam.py)
# Hanya bergantung pada numpy; tidak mengimpor mediapipe.
# ==============================================================================
def select_largest_detection(detections, w: int, h: int):
    """Pilih detection dengan luas bbox terbesar (koordinat relatif dikali w/h).

    detections: iterable detection MediaPipe (punya .location_data.relative_bounding_box).
    Return detection terpilih, atau None jika kosong/semua luasnya nol.
    """
    best_det, best_area = None, 0.0
    if not detections:
        return None
    for det in detections:
        bb = det.location_data.relative_bounding_box
        area = (bb.width * w) * (bb.height * h)
        if area > best_area:
            best_area, best_det = area, det
    return best_det


def crop_face_square(frame, bbox, scale: float = 1.3):
    """Crop wajah persegi (rasio ~1:1) di sekitar bbox, dengan margin `scale`.

    bbox: relative_bounding_box MediaPipe (xmin, ymin, width, height dalam 0..1).
    Return (crop, (x1, y1, x2, y2)); crop bisa berukuran 0 jika bbox di luar frame.
    """
    h, w = frame.shape[:2]
    bx, by = bbox.xmin * w, bbox.ymin * h
    bw, bh = bbox.width * w, bbox.height * h

    side = max(bw, bh) * scale
    cx, cy = bx + bw / 2.0, by + bh / 2.0

    x1 = max(0, int(cx - side / 2))
    y1 = max(0, int(cy - side / 2))
    x2 = min(w, int(cx + side / 2))
    y2 = min(h, int(cy + side / 2))

    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)
