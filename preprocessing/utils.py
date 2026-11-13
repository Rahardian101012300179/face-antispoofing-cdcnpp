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
