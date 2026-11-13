import cv2
import time
import os
import sys
from pathlib import Path
from collections import deque
import numpy as np
from PIL import Image

import torch
from torchvision import transforms
import mediapipe as mp

# Pastikan import dari folder saat ini
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from train_cdcnpp import CDCNpp
from preprocessing.utils import load_cfg

def main():
    cfg = load_cfg()
    margin_ratio = cfg.get("margin_ratio", 0.20)
    img_sz = cfg.get("output_img_size", 256)

    # 1. Menyiapkan Device & Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Menggunakan device: {device}")

    model_path = BASE_DIR / "best_cdcnpp_model.pth"
    if not model_path.exists():
        print(f"[ERROR] File model '{model_path.name}' tidak ditemukan!")
        print("Latih dulu dengan 'python train_cdcnpp.py' (bisa di Colab), lalu taruh file .pth di folder ini.")
        return

    ckpt = torch.load(str(model_path), map_location=device)
    model = CDCNpp(theta=ckpt["theta"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    threshold = ckpt.get("threshold", 0.65)
    print(f"[INFO] Berhasil memuat model: {model_path.name} (threshold val = {threshold:.3f})")

    # 2. Transformasi Gambar (Sesuai Pipeline Training)
    transform = transforms.Compose([
        transforms.Resize((img_sz, img_sz)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 3. Inisialisasi MediaPipe Face Detector
    mp_face = mp.solutions.face_detection
    face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

    # 4. Buka Webcam Laptop (Index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Tidak dapat mengakses webcam (index 0). Pastikan webcam tidak sedang dipakai aplikasi lain.")
        return

    # Buffer smoothing untuk meredam fluktuasi noise per-frame
    history_scores = deque(maxlen=6)

    print("=" * 65)
    print(" DEMO WEBCAM REAL-TIME FACE ANTI-SPOOFING (CDCN) ".center(65, "="))
    print("=" * 65)
    print("Instruksi:")
    print(" - Tekan tombol '+' / '=' untuk menaikkan threshold liveness")
    print(" - Tekan tombol '-' / '_' untuk menurunkan threshold liveness")
    print(" - Tekan tombol 'q' atau 'ESC' untuk menutup jendela.")
    print("=" * 65)

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Gagal membaca frame dari webcam.")
            break

        # Flip horizontal agar tampilan seperti cermin (mirror view)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Deteksi wajah dengan MediaPipe (konversi ke RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(rgb_frame)

        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box

                bx, by = bbox.xmin * w, bbox.ymin * h
                bw, bh = bbox.width * w, bbox.height * h

                x1 = int(bx - margin_ratio * bw)
                y1 = int(by - margin_ratio * bh)
                x2 = int(bx + bw + margin_ratio * bw)
                y2 = int(by + bh + margin_ratio * bh)

                # Pastikan batas koordinat tidak melebihi frame
                x1, y1 = max(x1, 0), max(y1, 0)
                x2, y2 = min(x2, w), min(y2, h)

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0 or (x2 - x1 < 20) or (y2 - y1 < 20):
                    continue

                # Konversi crop ke tensor PyTorch
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_crop = Image.fromarray(crop_rgb)
                input_tensor = transform(pil_crop).unsqueeze(0).to(device)

                # Prediksi Liveness dengan CDCN
                with torch.no_grad():
                    raw_spoof_prob = model.spoof_score(input_tensor).item()  # 0.0 (pasti live) s/d 1.0 (pasti spoof)

                # Temporal smoothing (rata-rata bergerak 6 frame terakhir)
                history_scores.append(raw_spoof_prob)
                smooth_spoof_prob = sum(history_scores) / len(history_scores)

                # Tentukan status berdasarkan threshold
                if smooth_spoof_prob > threshold:
                    label = "SPOOF"
                    conf = smooth_spoof_prob * 100.0
                    color = (0, 0, 255)  # Merah (BGR)
                else:
                    label = "LIVE"
                    conf = (1.0 - smooth_spoof_prob) * 100.0
                    color = (0, 255, 0)  # Hijau (BGR)

                text = f"{label} ({conf:.1f}%)"
                debug_text = f"Raw: {smooth_spoof_prob:.2f} | Thresh: {threshold:.2f}"

                # Gambar kotak bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                # Gambar background teks label agar mudah dibaca
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                text_y = max(y1 - 10, th + 10)
                cv2.rectangle(frame, (x1, text_y - th - 5), (x1 + tw + 10, text_y + 5), color, -1)
                cv2.putText(frame, text, (x1 + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Tampilkan skor mentah di bawah kotak wajah
                cv2.putText(frame, debug_text, (x1, min(y2 + 22, h - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

        # Hitung dan Tampilkan FPS & Info Kontrol
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {fps:.1f} | Ambang Batas (Threshold): {threshold:.2f}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Atur Threshold: tekan '+' (naik) / '-' (turun) | Keluar: 'q'", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("TACDCN+ Face Anti-Spoofing Live Demo", frame)

        # Keyboard event
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('+') or key == ord('='):
            threshold = min(0.95, round(threshold + 0.05, 2))
            print(f"[INFO] Threshold dinaikkan menjadi: {threshold:.2f}")
        elif key == ord('-') or key == ord('_'):
            threshold = max(0.10, round(threshold - 0.05, 2))
            print(f"[INFO] Threshold diturunkan menjadi: {threshold:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Demo webcam ditutup.")

if __name__ == "__main__":
    main()
