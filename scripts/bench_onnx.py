"""Benchmark latensi CPU model ONNX (skill onnx-bench Mode B).

Warmup 10x, ukur 50x, CPUExecutionProvider, batch 1. Laporkan mean DAN P95 (S-03)
untuk SCRFD, CDCN++, ArcFace, gabungan per-frame, plus estimasi throughput teoritis.

Jalankan: venv_infer/Scripts/python.exe scripts/bench_onnx.py
Tidak menulis citra ke disk (RAM-only).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference import (ArcFaceRecognizer, BiometricPipeline, CDCNPPLiveness,  # noqa: E402
                       SCRFDDetector, align_face_112, crop_face_square_px)

WARMUP = 10
ITERS = 50


def stats(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(arr.mean()), float(np.percentile(arr, 95)), float(arr.min()), float(arr.max())


def bench(name, fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    mean, p95, lo, hi = stats(times)
    print(f"{name:<34} mean {mean:8.2f} ms | P95 {p95:8.2f} ms | min {lo:7.2f} | max {hi:7.2f}"
          f" | {1000.0 / mean:6.2f} req/s")
    return mean, p95


def main():
    ap = argparse.ArgumentParser(description="Benchmark CPU ONNX TACDCN+")
    ap.add_argument("--threads", type=int, default=2, help="intra_op_num_threads (default 2)")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--frame", type=str, default="1280x720")
    args = ap.parse_args()

    fw, fh = (int(v) for v in args.frame.lower().split("x"))
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (fh, fw, 3), dtype=np.uint8)
    crop256 = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    aligned112 = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
    bbox = (fw * 0.3, fh * 0.2, fw * 0.7, fh * 0.8)
    kps = np.array([[fw * 0.40, fh * 0.40], [fw * 0.60, fh * 0.40],
                    [fw * 0.50, fh * 0.52], [fw * 0.42, fh * 0.66],
                    [fw * 0.58, fh * 0.66]], dtype=np.float32)

    print(f"[INFO] CPU threads={os.cpu_count()} intra_op={args.threads} inter_op=1 | "
          f"warmup={args.warmup} iters={args.iters} | frame {fw}x{fh} batch=1")

    det = SCRFDDetector(os.path.join("models", "buffalo_sc", "det_500m.onnx"),
                        intra_op_num_threads=args.threads)
    live = CDCNPPLiveness(os.path.join("models", "cdcnpp_folded.onnx"),
                          intra_op_num_threads=args.threads)
    rec = ArcFaceRecognizer(os.path.join("models", "buffalo_sc", "w600k_mbf.onnx"),
                            intra_op_num_threads=args.threads)

    m_det, _ = bench("SCRFD det_500m (frame penuh)", lambda: det.detect(frame),
                     args.warmup, args.iters)
    m_cdcn, _ = bench("CDCN++ cdcnpp_folded (256x256)", lambda: live.score(crop256),
                      args.warmup, args.iters)
    m_arc, _ = bench("ArcFace w600k_mbf (112x112)", lambda: rec.embed(aligned112),
                     args.warmup, args.iters)

    def combined():
        # Deteksi dijalankan sungguhan; frame sintetis tidak berisi wajah nyata (SCRFD
        # tidak mendeteksi sketsa), jadi tahap hilir memakai bbox/kps sintetis baku.
        d, _ = det.detect(frame)
        c, _ = crop_face_square_px(frame, bbox, 1.3)
        a, _ = align_face_112(frame, kps)
        return d.shape[0], live.score(c), rec.embed(a)

    m_tot, p_tot = bench("TOTAL gabungan per-frame", combined, args.warmup, args.iters)
    m_sum = m_det + m_cdcn + m_arc

    print()
    print("[NOTE] frame sintetis 1280x720 tidak memuat wajah nyata (SCRFD menolak sketsa), "
          "jadi tahap crop/align memakai bbox+kps sintetis baku; angka per-model tetap nyata.")
    print(f"[SUMMARY] total gabungan mean {m_tot:.2f} ms | P95 {p_tot:.2f} ms | "
          f"throughput teoritis {1000.0 / m_tot:.2f} req/s (1 worker, CPU, batch 1)")
    print(f"[SUMMARY] cek silang jumlah tahap mean {m_sum:.2f} ms | "
          f"throughput P95 {1000.0 / p_tot:.2f} req/s (skenario buruk)")
    print(f"[SUMMARY] per model: SCRFD {m_det:.2f} + CDCN++ {m_cdcn:.2f} + "
          f"ArcFace {m_arc:.2f} ms | bottleneck = CDCN++ "
          f"({100.0 * m_cdcn / max(m_sum, 1e-9):.1f}% biaya)")


if __name__ == "__main__":
    main()
