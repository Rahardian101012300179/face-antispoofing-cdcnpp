---
name: onnx-bench
description: Use when exporting/benchmarking ONNX. Check parity, measure mean/P95.
---

# Ekspor & benchmark ONNX

Pakai saat menguji `export_onnx.py`, mengukur latensi, atau menyiapkan model server.

## Mode A — ekspor & paritas CDCN++
1. Butuh env terpisah dengan `onnx` + `onnxruntime` (`venv_infer` atau Docker
   `python:3.11-slim`). JANGAN `pip install` di `venv\Scripts` proyek.
2. Pakai checkpoint ASLI (`--ckpt best_cdcnpp_model.pth`). JANGAN bobot jenuh /
   diskalakan 50x: fold pada bobot jenuh selalu tampak setara dan menyembunyikan bug.
3. Cetak `max_abs_diff` PyTorch asli vs folded, lalu ONNX vs PyTorch. Syarat lulus `< 1e-4`;
   laporkan angka aktualnya, bukan hanya "OK".

## Mode B — benchmark latensi CPU
1. Ukur TERPISAH: CDCN++ ONNX, SCRFD `det_500m.onnx`, ArcFace `w600k_mbf.onnx`.
   Lalu ukur gabungan (deteksi -> alignment -> ArcFace -> CDCN++) sebagai total per-frame.
2. Prosedur per model: warmup 10x, lalu ukur 50x, `CPUExecutionProvider`.
   Batch 1 (CDCN++ 1x3x256x256, ArcFace 1x3x112x112) — jangan pakai batch besar untuk
   menyembunyikan latensi per-frame yang lambat.
3. Laporkan mean DAN P95 dalam ms (syarat S-03), plus info CPU/thread dan jumlah warmup/iterasi.
   Rata-rata saja tidak cukup.
4. Frame sintetis 1280x720 TIDAK memicu SCRFD (sketsa/derau ditolak), jadi angka gabungan
   per-frame memakai bbox+kps sintetis baku; sebutkan ini di output dan cek silang dengan
   penjumlahan mean per model. Di CPU 16-thread/intra_op=2, CDCN++ ~98% biaya (SCRFD ~14 ms,
   ArcFace ~7 ms) — jangan jadikan angka gabungan sebagai klaim throughput produksi.

## Larangan
- Jangan klaim paritas dari model yang outputnya mentok 0/1.
- Jangan commit `*.onnx` atau `*.pth` (sudah di `.gitignore`).
- Jangan campur benchmark warm vs cold start dalam satu angka.
