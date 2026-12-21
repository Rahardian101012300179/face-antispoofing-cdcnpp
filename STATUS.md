# STATUS.md — TACDCN+

Branch aktif: `dev/cdcn-work`

## Selesai
- Arsitektur CDCN++ resmi (`cdcnpp_official`): block 64/128/204/128, 128/153/128/179/128, 128/128/153/128, SAM 7/5/3, head CDC 384->128->1.
- Crop bersama `crop_face_square(scale=1.3)` 1:1 + `select_largest_detection`; `GaussianBlur` dihapus dari `train_transform`.
- Liveness `center_8_24` (`depth[8:24,8:24]`, `TARGET_CENTER_MEAN=0.921160`); `compute_eer` threshold midpoint.
- `export_onnx.py` dengan weight folding CDC; `models/cdcnpp_folded.onnx` + `models/buffalo_sc/{det_500m,w600k_mbf}.onnx` tersedia.
- Paket `inference/`: SCRFD 500M (`max_num=0`, `np.clip`) + Umeyama pure NumPy + ArcFace 512-D L2-normalized + CDCN++, semuanya RAM-only (onnxruntime + opencv + numpy).
- `BiometricPipeline`: fail-fast `LOW_RESOLUTION -> NO_FACE/MULTIPLE_FACES/FACE_TOO_FAR -> SPOOF_DETECTED -> FACE_MISMATCH/VERIFIED`, plus `enroll_multi` 3 foto (`INCONSISTENT_IDENTITY`, `failed_index`, centroid L2-normalized).
- Kontrak versi model: `REC_MODEL_VERSION=buffalo_sc_w600k_mbf_v1`, `LIVENESS_MODEL_VERSION=cdcnpp_center8_24_v1` (selalu ikut di dict respons).
- `docs/INTEGRATION.md`: arsitektur & flow end-to-end, kontrak API + 9 kode status + contoh JSON, path wajib 3 file `.onnx` (24,06 MiB), contoh FastAPI (`lifespan`, `asyncio.to_thread`, `Semaphore`), benchmark + catatan hosting (Render/Railway Free 512 MB berisiko OOM; HF Spaces Free / VPS 2-4 GB) & batasan v1.
- `README.md` halaman depan repo (struktur folder, quickstart `venv_infer`, tabel eval offline + webcam, tautan menonjol ke `docs/INTEGRATION.md`); `scripts/`: `bench_onnx.py`, `eval_arcface_cdcn.py`, `demo_pipeline_onnx.py`. Tes: `tests/verify_pipeline.py` 8/8 lulus (torch), `tests/verify_inference.py` lulus (ONNX, tanpa torch).

## Terverifikasi
- Liveness `test` murni (`subjek_04`, `tau_live=0.44`, tanpa cap): **BPCER 0/67 = 0,00%**, **APCER 0/119 = 0,00%**, **ACER 0,00%** (0 gagal deteksi) — satu-satunya angka klaim CDCN++.
- Fail-Fast `test` murni: 30/30 lolos cosine ArcFace (0,82-0,85) di `audit_mode=True`, **30/30 ditolak `SPOOF_DETECTED`**. (Agregat lama 90/90 dibuang: 60 sampel dari train/val.)
- ArcFace pralatih lintas split: Genuine n=900 min 0,8073 / mean 0,9427 / max 0,9925 vs Impostor n=300 min -0,0445 / mean 0,0061 / max 0,0990; EER ~0,00%.
- Demo webcam live: Genuine `VERIFIED` (spoof 0,000 / cosine 0,851 / ~622 ms); Impostor `FACE_MISMATCH` (spoof 0,023 / cosine 0,234 / ~677 ms); replay HP sempat lolos `spoof=0.224` lalu tertangkap `spoof=0.710`.
- Benchmark CPU (host Intel Core i5-12500H 12 core/16 logical, intra_op=2, satu run): SCRFD 13,16 / ArcFace 7,33 / CDCN++ 563,26 ms; TOTAL gabungan mean 597,22 ms, P95 626,19 ms (~1,67 req/s), RAM ~247 MB/worker, CDCN++ = ~94,3% biaya end-to-end (563,26/597,22). Selisih TOTAL vs jumlah tahap (583,75 ms) = overhead crop+align+glue, bukan beda model. Latensi demo webcam (~622-677 ms) lebih tinggi karena ikut menghitung overhead capture kamera + rendering overlay OpenCV, bukan biaya model.
- Dataset crop: 788 jpg (train 131/264, val 68/139, test 67/119), split per subjek tanpa leakage.

## 3 target berikutnya
1. Push ke GitHub (repo bersih dari artefak biner) + hand-off `docs/INTEGRATION.md` ke tim Backend/Frontend; kontrak versi model sudah dikunci.
2. Integrasi FastAPI `/enroll` + `/verify` dengan Backend (Supabase `real[]` + Geofence PostGIS), lalu ukur ulang latensi mean/P95 di VPS target.
3. Kumpulkan dataset 30 subjek (setelah etik) untuk retrain CDCN++ -> `cdcnpp_center8_24_v2` (drop-in, tanpa re-enroll user) + kalibrasi ulang `tau_live`/`tau_face`.

## Catatan
- Model lama di `model_lama/` tidak kompatibel dengan arsitektur baru; `reference/` hanya acuan perilaku, bukan dependensi runtime. `venv_infer/` (Python 3.12) untuk inferensi ONNX; `venv/` (torch) untuk training — jangan `pip install` di keduanya.
