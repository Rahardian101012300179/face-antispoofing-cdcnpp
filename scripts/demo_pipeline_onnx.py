"""Demo webcam real-time BiometricPipeline ONNX (RAM-only).

Tombol: e = enroll wajah ke RAM, r = reset referensi, + / - = geser tau_face,
q = keluar. Menampilkan status, num_faces, spoof_score, cosine_sim, dan FPS.
Tidak ada frame yang ditulis ke disk.
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference import BiometricPipeline  # noqa: E402
from inference.pipeline import SPOOF_DETECTED, VERIFIED  # noqa: E402

COLOR_OK = (0, 200, 0)
COLOR_BAD = (0, 0, 255)
COLOR_WARN = (0, 200, 255)


def main():
    ap_cam = int(os.environ.get("CAM_INDEX", "0"))
    cap = cv2.VideoCapture(ap_cam)
    if not cap.isOpened():
        print(f"[FAIL] webcam index {ap_cam} tidak bisa dibuka")
        return 1

    print("[INFO] memuat model ONNX (sekali)...")
    pipe = BiometricPipeline(intra_op_num_threads=2)
    ref_emb = None
    tau_face = 0.40
    fps = 0.0
    last = time.perf_counter()
    notice = ""
    notice_until = 0.0

    print("[INFO] e=enroll  r=reset  +/-=tau_face  q=quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[FAIL] gagal membaca frame webcam")
            break

        now = time.perf_counter()
        dt = now - last
        last = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        res = pipe.verify(frame, ref_emb, tau_face=tau_face,
                          enforce_resolution=False, min_face_ratio=0.18) if ref_emb is not None \
            else pipe.enroll(frame, enforce_resolution=False, min_face_ratio=0.18)
        status = res["status"]
        color = COLOR_OK if status in (VERIFIED, "OK") else (
            COLOR_WARN if status == SPOOF_DETECTED else COLOR_BAD)
        if notice.startswith("ENROLL FAIL"):
            color = COLOR_BAD

        if notice and time.perf_counter() < notice_until:
            lines = [notice]
        else:
            notice = ""
            lines = []
        lines += [
            f"status={status} faces={res['num_faces']} fps={fps:5.1f}",
            f"spoof={res['spoof_score'] if res['spoof_score'] is not None else float('nan'):.3f} "
            f"cosine={res['cosine_sim'] if res['cosine_sim'] is not None else float('nan'):.3f} "
            f"tau_face={tau_face:.2f}",
            f"latency={res['timing_ms']} ms ref={'yes' if ref_emb is not None else 'no'}",
        ]
        for k, text in enumerate(lines):
            cv2.putText(frame, text, (10, 25 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color, 2, cv2.LINE_AA)
        bbox = res["bbox_px"]
        if bbox:
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        cv2.imshow("TACDCN+ ONNX pipeline (RAM-only)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            key = ord(chr(key).lower())  # tombol case-insensitive (e/E, r/R, q/Q)
        if key == ord("q"):
            break
        if key == ord("e"):
            en = pipe.enroll(frame, enforce_resolution=False, min_face_ratio=0.18)
            if en["status"] == "OK":
                ref_emb = np.asarray(en["embedding"], dtype=np.float32)
                notice = "ENROLL OK"
                print(f"[OK] enroll: {len(ref_emb)}-D, {en['timing_ms']} ms")
            else:
                notice = f"ENROLL FAIL: {en['status']}"
                print(f"[WARN] enroll gagal: {en['status']}")
            notice_until = time.perf_counter() + 1.5
        elif key == ord("r"):
            ref_emb = None
            notice = "RESET OK"
            notice_until = time.perf_counter() + 1.5
            print("[INFO] referensi direset")
        elif key in (ord("+"), ord("=")):
            tau_face = min(0.95, tau_face + 0.02)
            notice = f"tau_face={tau_face:.2f}"
            notice_until = time.perf_counter() + 1.5
            print(f"[INFO] tau_face={tau_face:.2f}")
        elif key == ord("-"):
            tau_face = max(0.05, tau_face - 0.02)
            notice = f"tau_face={tau_face:.2f}"
            notice_until = time.perf_counter() + 1.5
            print(f"[INFO] tau_face={tau_face:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
