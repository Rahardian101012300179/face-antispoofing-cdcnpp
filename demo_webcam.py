"""[LEGACY] demo_webcam.py - demo liveness PyTorch + MediaPipe (jalur lama, tetap
dipakai untuk uji coba lokal/CDCN++). Inferensi PRODUKSI memakai ONNX:
scripts/demo_pipeline_onnx.py + SCRFD 500M (det_500m.onnx) via inference/.
"""
import cv2
import time
import os
import sys
import csv
from datetime import datetime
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

from train_cdcnpp import CDCNpp, get_live_mask
from preprocessing.utils import load_cfg, select_largest_detection, crop_face_square

def main():
    cfg = load_cfg()
    face_scale = cfg.get("face_scale", 1.3)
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
    threshold = min(0.95, max(0.10, float(threshold)))
    # Skala skor harus sama dengan skala saat threshold dihitung.
    # Checkpoint baru menyimpan target_live_mean; checkpoint lama memakai 1 - depth.mean().
    score_scale = float(ckpt.get("target_live_mean", 1.0))
    if "target_live_mean" not in ckpt:
        print("[WARNING] checkpoint lama: skor dihitung dalam skala 1 - depth.mean()")

    # Skor alternatif dari area tengah depth map 32x32, dinormalisasi dengan
    # rata-rata target kubah Gaussian di area yang sama.
    CENTER = (slice(8, 24), slice(8, 24))
    center_scale = float(get_live_mask()[0, 0][CENTER[0], CENTER[1]].mean())
    # Checkpoint baru menyimpan target_center_mean; pakai itu agar skala selalu sinkron.
    center_scale = float(ckpt.get("target_center_mean", center_scale))
    if ckpt.get("score_mode") not in (None, "center_8_24"):
        print(f"[WARNING] checkpoint memakai score_mode '{ckpt.get('score_mode')}' "
              f"(demo memakai center_8_24)")
    print(f"[INFO] Skala target area tengah depth[8:24,8:24] = {center_scale:.4f}")
    print(f"[INFO] Berhasil memuat model: {model_path.name} (threshold val = {threshold:.3f})")

    # Folder output laporan demo
    results_dir = BASE_DIR / "demo_results"
    shots_dir = results_dir / "screenshots"
    os.makedirs(str(shots_dir), exist_ok=True)
    log_csv = results_dir / "session_log.csv"
    if not log_csv.exists():
        with open(str(log_csv), "w", newline="") as f:
            csv.writer(f).writerow(["timestamp", "label", "raw_score", "smooth_score",
                                    "depth_mean", "threshold", "screenshot"])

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
    history_scores = deque(maxlen=3)
    history_scores_center = deque(maxlen=3)   # smoothing skor area tengah (skor aktif)

    # Statistik sesi
    session_start = time.time()
    count_live = 0
    count_spoof = 0
    score_sum = 0.0
    score_n = 0
    screenshots = []
    notify_text = ""
    notify_until = 0.0
    last_label, last_raw, last_depth = "NONE", 0.0, 0.0
    last_smooth = 0.0

    print("=" * 65)
    print(" DEMO WEBCAM REAL-TIME FACE ANTI-SPOOFING (CDCN) ".center(65, "="))
    print("=" * 65)
    print("Instruksi:")
    print(" - Tekan tombol '+' / '=' untuk menaikkan threshold liveness")
    print(" - Tekan tombol '-' / '_' untuk menurunkan threshold liveness")
    print(" - Tekan tombol 's' untuk menyimpan screenshot")
    print(" - Tekan tombol 'r' untuk reset statistik sesi")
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

        # Ambil hanya 1 wajah terbesar (luas bbox terbesar)
        best_det = select_largest_detection(results.detections, w, h)

        if best_det is not None:
            bbox = best_det.location_data.relative_bounding_box

            # Crop persegi (rasio 1:1) dengan skala sama seperti preprocessing training
            crop, (x1, y1, x2, y2) = crop_face_square(frame, bbox, scale=face_scale)
            if crop.size == 0 or (x2 - x1 < 20) or (y2 - y1 < 20):
                history_scores.clear()
                history_scores_center.clear()
            else:
                # Konversi crop ke tensor PyTorch
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_crop = Image.fromarray(crop_rgb)
                input_tensor = transform(pil_crop).unsqueeze(0).to(device)

                # Satu forward pass saja: depth map + skor spoof
                with torch.no_grad():
                    depth_map = model(input_tensor)
                    raw_spoof_prob = float(np.clip(1.0 - depth_map.mean().item() / score_scale, 0.0, 1.0))
                    depth_mean = depth_map.mean().item()
                    # Skor alternatif: hanya area tengah depth map (16x16 dari 32x32)
                    center_mean = depth_map[:, :, CENTER[0], CENTER[1]].mean().item()
                    raw_spoof_center = float(np.clip(1.0 - center_mean / center_scale, 0.0, 1.0))

                # Temporal smoothing (rata-rata bergerak 3 frame terakhir)
                history_scores.append(raw_spoof_prob)
                smooth_spoof_prob = sum(history_scores) / len(history_scores)
                history_scores_center.append(raw_spoof_center)
                smooth_spoof_center = sum(history_scores_center) / len(history_scores_center)

                # Keputusan memakai skor area tengah (CtrAvg): paling stabil terhadap
                # perbedaan crop live vs spoof, dan skalanya sinkron dengan threshold val.
                if smooth_spoof_center > threshold:
                    label = "SPOOF"
                    conf = 50.0 + 50.0 * ((smooth_spoof_center - threshold) / max(1e-5, 1.0 - threshold))
                    color = (0, 0, 255)  # Merah (BGR)
                    count_spoof += 1
                else:
                    label = "LIVE"
                    conf = 50.0 + 50.0 * ((threshold - smooth_spoof_center) / max(1e-5, threshold))
                    color = (0, 255, 0)  # Hijau (BGR)
                    count_live += 1
                conf = float(np.clip(conf, 0.0, 100.0))
                score_sum += smooth_spoof_center
                score_n += 1
                last_label, last_raw, last_depth = label, raw_spoof_center, depth_mean
                last_smooth = smooth_spoof_center

                text = f"{label} ({conf:.1f}%)"
                debug_text = (f"Raw: {raw_spoof_prob:.2f} | Avg: {smooth_spoof_prob:.2f} | "
                              f"Ctr: {raw_spoof_center:.2f} | CtrAvg*: {smooth_spoof_center:.2f} | "
                              f"Depth: {depth_mean:.2f} | Thr: {threshold:.2f}")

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

                # Mini depth map 32x32 -> 96x96 (rentang tetap 0..1, bukan min-max per frame)
                d = np.clip(depth_map[0, 0].cpu().numpy(), 0.0, 1.0)
                d_u8 = (d * 255).astype(np.uint8)
                d_big = cv2.resize(d_u8, (96, 96), interpolation=cv2.INTER_CUBIC)
                d_color = cv2.applyColorMap(d_big, cv2.COLORMAP_JET)
                dy1 = h - 96 - 40
                dx1 = 20
                if dy1 > 0:
                    frame[dy1:dy1 + 96, dx1:dx1 + 96] = d_color
                    cv2.rectangle(frame, (dx1, dy1), (dx1 + 96, dy1 + 96), (255, 255, 255), 1)
                    cv2.putText(frame, "Depth Map", (dx1, dy1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        else:
            # Tidak ada wajah: kosongkan buffer agar skor tidak nyangkut
            history_scores.clear()
            history_scores_center.clear()

        # Hitung dan Tampilkan FPS & Info Kontrol
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {fps:.1f} | Ambang Batas (Threshold): {threshold:.2f}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Threshold: '+'/'-' | Screenshot: 's' | Reset: 'r' | Keluar: 'q'",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        if notify_text and time.time() < notify_until:
            cv2.putText(frame, notify_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("TACDCN+ Face Anti-Spoofing Live Demo", frame)

        # Keyboard event
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        ch = chr(key).lower() if 0 <= key < 256 else ""

        if ch == "q":
            break
        elif key == ord('+') or key == ord('='):
            threshold = min(0.95, round(threshold + 0.05, 2))
            print(f"[INFO] Threshold dinaikkan menjadi: {threshold:.2f}")
        elif key == ord('-') or key == ord('_'):
            threshold = max(0.10, round(threshold - 0.05, 2))
            print(f"[INFO] Threshold diturunkan menjadi: {threshold:.2f}")
        elif ch == "r":
            history_scores.clear()
            history_scores_center.clear()
            count_live = count_spoof = 0
            score_sum, score_n = 0.0, 0
            session_start = time.time()
            screenshots.clear()
            notify_text, notify_until = "Statistik sesi direset!", time.time() + 2.0
            print("[INFO] Statistik sesi direset.")
        elif ch == "s":
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            cur_label = last_label
            shot_path = shots_dir / f"screenshot_{ts}_{cur_label}.jpg"
            cv2.imwrite(str(shot_path), frame)
            screenshots.append(shot_path.name)
            with open(str(log_csv), "a", newline="") as f:
                csv.writer(f).writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"), cur_label,
                    f"{last_raw:.4f}",
                    f"{last_smooth:.4f}",
                    f"{last_depth:.4f}", f"{threshold:.2f}", shot_path.name,
                ])
            notify_text, notify_until = "Screenshot tersimpan!", time.time() + 2.0
            print(f"[INFO] Screenshot tersimpan: {shot_path.name}")

    cap.release()
    cv2.destroyAllWindows()

    # ---------------- Laporan sesi demo ----------------
    duration = time.time() - session_start
    avg_score = (score_sum / score_n) if score_n else 0.0
    report = [
        "LAPORAN SESI DEMO WEBCAM - FACE ANTI-SPOOFING (CDCN++)",
        "=" * 60,
        f"Tanggal        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Durasi sesi    : {duration:.1f} detik",
        f"Total prediksi : {count_live + count_spoof} frame",
        f"  LIVE         : {count_live} frame",
        f"  SPOOF        : {count_spoof} frame",
        f"Rata-rata skor spoof : {avg_score:.4f}",
        f"Threshold dipakai    : {threshold:.2f}",
        f"Jumlah screenshot    : {len(screenshots)}",
    ]
    if screenshots:
        report.append("Daftar screenshot:")
        report += [f"  - {s}" for s in screenshots]
    with open(str(results_dir / "demo_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"[INFO] Laporan demo disimpan: {results_dir / 'demo_report.txt'}")
    print("[INFO] Demo webcam ditutup.")

if __name__ == "__main__":
    main()
