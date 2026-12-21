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
- `docs/INTEGRATION.md`: flow end-to-end, kontrak API + 9 kode status + contoh JSON, path wajib 3 file `.onnx` di `models/`, contoh FastAPI (`lifespan`, `asyncio.to_thread`, `Semaphore`), benchmark & batasan v1.
- `README.md` ringkas (struktur folder, quickstart `venv_infer`, link integrasi, hasil eval); `scripts/`: `bench_onnx.py` (mean + P95), `eval_arcface_cdcn.py` (split rekursif, `--pad-cropped`, Genuine vs Impostor), `demo_pipeline_onnx.py` (webcam).
- Tes: `tests/verify_pipeline.py` 8/8 lulus (jalur torch); `tests/verify_inference.py` lulus (jalur ONNX, tanpa torch).

## Terverifikasi
- Eval offline: cosine **Genuine 0,9427** vs **Impostor 0,0061** (margin besar, terpisah); **Fail-Fast Spoof 90/90** ditolak walau cosine tinggi.
- Demo webcam: wajah asli skor rendah, foto HP terdeteksi SPOOF; kacamata/hijab masih mepet ambang.
- Benchmark CPU (16 thread, intra_op=2): SCRFD 14,20 / ArcFace 7,30 / CDCN++ 589 ms; total mean 589 ms, P95 608 ms (~1,7 req/s), RAM ~247 MB/worker, bottleneck CDCN++ ~98%.
- Dataset crop: 788 jpg (train 131/264, val 68/139, test 67/119), split per subjek tanpa leakage.

## 3 target berikutnya
1. Push ke GitHub (repo bersih dari artefak biner) dan hand-off `docs/INTEGRATION.md` ke tim Backend/Frontend.
2. Rekam dataset HP 30 subjek (setelah etik) untuk retrain CDCN++ -> `cdcnpp_center8_24_v2` (drop-in, tanpa re-enroll user) + kalibrasi ulang `tau_live`/`tau_face`.
3. Deploy FastAPI `/enroll` + `/verify` di VPS 2-4 GB atau HF Spaces Free, ukur ulang latensi mean/P95 di target.

## Catatan
- Model lama di `model_lama/` tidak kompatibel dengan arsitektur baru; `reference/` hanya acuan perilaku, bukan dependensi runtime.
- `venv_infer/` (Python 3.12) untuk inferensi ONNX; `venv/` (torch) untuk training — jangan `pip install` di keduanya.
