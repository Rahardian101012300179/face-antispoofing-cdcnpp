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
- `README.md` halaman depan repo (struktur folder, quickstart `venv_infer`, tabel eval offline + webcam, tautan menonjol ke `docs/INTEGRATION.md`); `scripts/`: `bench_onnx.py`, `eval_arcface_cdcn.py`, `demo_pipeline_onnx.py`.
- Tes: `tests/verify_pipeline.py` 8/8 lulus (jalur torch); `tests/verify_inference.py` lulus (jalur ONNX, tanpa torch).

## Terverifikasi
- Eval offline: cosine **Genuine 0,9427** vs **Impostor 0,0061** (margin besar, terpisah); **Fail-Fast Spoof 90/90** ditolak walau cosine tinggi.
- Demo webcam live: Genuine cosine 0,851 / Impostor 0,234 / Spoof HP 0,710; pernah lolos `spoof=0.224` di sudut 480p (liveness v1 masih bergantung sudut & pencahayaan).
- Benchmark CPU (host Intel Core i5-12500H 12 core/16 logical, intra_op=2, satu run): SCRFD 13,16 / ArcFace 7,33 / CDCN++ 563,26 ms; TOTAL gabungan mean 597,22 ms, P95 626,19 ms (~1,67 req/s), RAM ~247 MB/worker, bottleneck CDCN++ 96,5%. Selisih TOTAL vs jumlah tahap (583,75 ms) = overhead crop+align+glue, bukan beda model.
- Dataset crop: 788 jpg (train 131/264, val 68/139, test 67/119), split per subjek tanpa leakage.

## 3 target berikutnya
1. Push ke GitHub (repo bersih dari artefak biner) + hand-off `docs/INTEGRATION.md` ke tim Backend/Frontend; kontrak versi model sudah dikunci.
2. Integrasi FastAPI `/enroll` + `/verify` dengan Backend (Supabase `real[]` + Geofence PostGIS), lalu ukur ulang latensi mean/P95 di VPS target.
3. Kumpulkan dataset 30 subjek (setelah etik) untuk retrain CDCN++ -> `cdcnpp_center8_24_v2` (drop-in, tanpa re-enroll user) + kalibrasi ulang `tau_live`/`tau_face`.

## Catatan
- Model lama di `model_lama/` tidak kompatibel dengan arsitektur baru; `reference/` hanya acuan perilaku, bukan dependensi runtime.
- `venv_infer/` (Python 3.12) untuk inferensi ONNX; `venv/` (torch) untuk training — jangan `pip install` di keduanya.
