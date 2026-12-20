---
name: verify-and-report
description: Use after any code edit. Run verify_pipeline.py, check git, report.
---

# Verifikasi & lapor

Pakai setelah SETIAP edit kode, sebelum mengklaim pekerjaan selesai.

## Langkah
1. `venv\Scripts\python.exe tests/verify_pipeline.py`
   - Exit code 0 = lulus. Non-zero = belum selesai; baca baris FAIL, perbaiki, ulangi.
   - Cepat dan tidak boleh mengimpor `mediapipe`.
2. Jika ada env inferensi (`venv_infer` / Docker `python:3.11-slim`) dan tes inferensi ONNX
   tersedia, jalankan juga di env itu. JANGAN `pip install` di `venv\Scripts` proyek.
3. `git status -s` — pastikan bebas file sampah/temp: tidak ada `*.pth`, `*.onnx`,
   `*.zip`, `_*.py`, atau skrip sekali-pakai di root. Hapus atau pindahkan ke `tests/`.
4. `git diff --stat` untuk daftar file yang berubah.
5. Lapor ringkas tanpa basa-basi: file berubah + hasil tes + penyimpangan (jika ada).

## Larangan
- Jangan lapor "selesai" tanpa menjalankan langkah 1 dan 3.
- Jangan commit `*.pth`, `*.onnx`, `*.zip`, atau file data.
- Jangan menjalankan training atau webcam sebagai bentuk verifikasi.
- Jangan sembunyikan tes yang gagal atau tes yang di-skip.
