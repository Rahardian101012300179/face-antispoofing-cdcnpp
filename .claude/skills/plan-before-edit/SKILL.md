---
name: plan-before-edit
description: Use before cross-file edits. Show a <=6 line plan, wait for OK.
---

# Rencana sebelum edit

Pakai saat perubahan menyentuh >2 file, mengubah kontrak fungsi, atau mengubah
arsitektur/invarian model. Termasuk integrasi ArcFace/SCRFD, endpoint FastAPI,
dan pipeline ekspor ONNX.

## Langkah
1. Tampilkan rencana maksimal 6 baris, tepat berisi:
   - file yang diubah/dibuat (path relatif),
   - kontrak I/O yang berubah (nama fungsi, bentuk tensor, key checkpoint, format respons JSON),
   - cara membuktikannya (`tests/verify_pipeline.py` atau tes inferensi ONNX).
2. Tunggu "oke" dari pengguna. Jangan menulis kode sebelum ada konfirmasi.
3. Setelah disetujui, edit, lalu jalankan `venv\Scripts\python.exe tests/verify_pipeline.py`
   (kode torch) dan `venv_infer\Scripts\python.exe tests/verify_inference.py` (kode ONNX).
4. Jika hasil tes menyimpang dari rencana, laporkan penyimpangannya sebelum lanjut.

## Larangan
- Jangan rencana lebih dari 6 baris; ringkas, bukan esai.
- Jangan mulai edit hanya karena rencana sudah ditulis sendiri.
- Jangan ubah invarian di `AGENTS.md` (skor spoof, `center_8_24`, `face_scale 1.3`, tanpa GaussianBlur, kontrak ONNX murni tanpa `insightface`/`skimage`) tanpa alasan tertulis di rencana.
