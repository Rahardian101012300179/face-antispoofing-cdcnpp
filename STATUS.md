# STATUS.md — TACDCN+

Branch aktif: `dev/cdcn-work`

## Selesai
- Arsitektur CDCN++ resmi (`cdcnpp_official`): block 64/128/204/128, 128/153/128/179/128, 128/128/153/128, SAM 7/5/3, head CDC 384->128->1.
- Crop wajah bersama `crop_face_square(scale=1.3)` persegi 1:1 + `select_largest_detection`, dipakai preprocessing dan demo.
- `GaussianBlur` dihapus dari `train_transform`; `RandomResizedCrop` + `RandomErasing` dipertahankan.
- Keputusan liveness pindah ke `center_8_24` (`depth[8:24,8:24]`, `TARGET_CENTER_MEAN ~0.9212`); smoothing demo `maxlen=3`.
- `compute_eer` memakai threshold midpoint saat separasi sempurna (run terakhir `thr=0.44`).
- `export_onnx.py` dengan weight folding CDC, paritas PyTorch vs folded < 1e-4 (ONNX belum diekspor: paket `onnx` belum ada di venv ini).
- Demo webcam: wajah asli skor <= 0.12, foto HP terdeteksi SPOOF. Wajah kacamata/hijab masih mepet ~0.46 karena train baru 2 subjek.
- Dataset hasil crop baru: 788 jpg (train 131/264, val 68/139, test 67/119), split per subjek tanpa leakage.
- Referensi `buffalo_sc` (`retinaface.py`, `face_align.py`, `arcface_onnx.py`) masuk `reference/insightface/` (di-gitignore); kontrak ONNX murni (`onnxruntime` + `opencv-python-headless` + `numpy`) tercatat di `AGENTS.md`.
- 3 skill `.claude/skills/` diperbarui untuk fase ONNX + ArcFace: `plan-before-edit`, `verify-and-report`, `onnx-bench`.
- `tests/verify_pipeline.py` lulus 8/8 (16s, di luar import torch).

## 3 target berikutnya
1. Ekspor ONNX CDCN++ pakai checkpoint asli di env inferensi terpisah + verifikasi paritas & benchmark CPU (mean/P95) untuk CDCN++, SCRFD `det_500m.onnx`, ArcFace `w600k_mbf.onnx`.
2. Bangun modul `inference/`: SCRFD 500M (9 output, `use_kps`, `(img-127.5)/128.0`) + Umeyama pure NumPy + ArcFace `w600k_mbf` (L2-normalize 512-D) + CDCN++, plus tes cosine 1:1.
3. Skeleton FastAPI `/verify` RAM-only + rekam dataset HP (30 subjek setelah etik) untuk retrain dan kalibrasi `tau_live` / `tau_face`.

## Catatan
- Model lama disimpan di `model_lama/` (tidak kompatibel dengan arsitektur baru). Perlu retrain sebelum demo penuh.
- `reference/` = acuan perilaku saja, bukan dependensi runtime.
