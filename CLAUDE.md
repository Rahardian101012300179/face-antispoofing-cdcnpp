@AGENTS.md

# Aturan sesi Claude Code
- 1 tugas = 1 sesi fokus. Jangan campur refactor, tuning, dan eksperimen dalam satu sesi.
- Sebelum mengedit lebih dari 2 file, tulis rencana maksimal 6 baris (file, kontrak I/O, cara tes) dan tunggu konfirmasi.
- Jangan tinggalkan skrip verifikasi sementara di root; taruh di `tests/` atau hapus setelah dipakai.
- Wajib jalankan `venv\Scripts\python.exe tests/verify_pipeline.py` setelah edit kode; lapor ringkas.
