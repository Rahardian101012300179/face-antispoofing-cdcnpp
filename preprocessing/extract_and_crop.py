import cv2
import mediapipe as mp
import logging
import os
import sys
from pathlib import Path

# Memastikan modul lokal di folder preprocessing dapat diimpor
sys.path.append(str(Path(__file__).resolve().parent))
from utils import load_cfg, ensure_dir, tqdm_desc

cfg = load_cfg()
BASE_DIR = Path(__file__).resolve().parent.parent

# Resolusi path agar dapat dijalankan dari root maupun folder preprocessing
raw_dir_cfg = Path(cfg.get("raw_videos_dir", "raw_videos"))
RAW_ROOT = raw_dir_cfg if raw_dir_cfg.is_absolute() or raw_dir_cfg.exists() else (BASE_DIR / raw_dir_cfg)

out_dir_cfg = Path(cfg.get("output_dir", "processed_frames"))
OUT_ROOT = out_dir_cfg if out_dir_cfg.is_absolute() else (BASE_DIR / out_dir_cfg)

SKIP = cfg.get("skip_frames", 10)
MARGIN = cfg.get("margin_ratio", 0.20)
IMG_SZ = cfg.get("output_img_size", 256)
QUALITY = cfg.get("output_quality", 95)

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

def get_label(video_name: str) -> str:
    """Return 'live' or 'spoof' based on filename."""
    if "live" in video_name.lower():
        return "live"
    return "spoof"      # print atau replay

def process_video(video_path: Path, subj_id: str):
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    label = get_label(video_path.name)
    video_stem = video_path.stem

    saved = 0
    frame_idx = 0

    for _ in tqdm_desc(range(total_frames), f"{subj_id}/{video_path.name}"):
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % SKIP != 0:
            frame_idx += 1
            continue

        # ---- MediaPipe face detection ----
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(img_rgb)

        if not results.detections:
            logging.warning(f"No face in {video_path.name} frame {frame_idx}")
            frame_idx += 1
            continue

        det = results.detections[0]
        bbox = det.location_data.relative_bounding_box
        h, w, _ = frame.shape
        x1 = int((bbox.xmin - MARGIN) * w)
        y1 = int((bbox.ymin - MARGIN) * h)
        x2 = int((bbox.xmin + bbox.width + MARGIN) * w)
        y2 = int((bbox.ymin + bbox.height + MARGIN) * h)

        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, w), min(y2, h)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            frame_idx += 1
            continue

        crop = cv2.resize(crop, (IMG_SZ, IMG_SZ))

        out_dir = OUT_ROOT / label / subj_id
        ensure_dir(out_dir)
        
        # Sertakan video_stem agar video spoof_print dan spoof_replay tidak saling menimpa
        out_name = f"{subj_id}_{video_stem}_{saved:04d}.jpg"
        cv2.imwrite(str(out_dir / out_name), crop,
                    [int(cv2.IMWRITE_JPEG_QUALITY), QUALITY])
        saved += 1
        frame_idx += 1

    cap.release()
    logging.info(f"{video_path.name}: {saved} frame saved to {label}/{subj_id}")

def main():
    if not RAW_ROOT.exists():
        logging.error(f"Folder raw_videos tidak ditemukan di: {RAW_ROOT}")
        return

    for subj_folder in sorted(RAW_ROOT.iterdir()):
        if not subj_folder.is_dir():
            continue
        subj_id = subj_folder.name
        for video_file in sorted(subj_folder.iterdir()):
            if video_file.suffix.lower() not in {".mp4", ".avi", ".mov"}:
                continue
            process_video(video_file, subj_id)
    logging.info("=== Extraction & cropping complete ===")

if __name__ == "__main__":
    main()
