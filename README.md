# TACDCN+ — Face Anti-Spoofing CDCN++ (Tugas Akhir)

Presensi biometrik wajah dengan **anti-spoofing** (liveness) CDCN++ dan pengenalan
ArcFace, dijalankan penuh di CPU dengan **onnxruntime** dan aturan **RAM-only**
(citra mentah tidak pernah ditulis ke disk/DB).

## Ringkasan

**Penamaan model resmi:** *CDCN++ dengan penyesuaian pelatihan dan penilaian*, dipadukan
dengan SCRFD 500M (`det_500m.onnx`) dan ArcFace MobileFaceNet (`w600k_mbf.onnx`).

- **Liveness (CDCN++ + penyesuaian):** arsitektur tetap hasil NAS Yu dkk. (CVPR 2020) dengan
  attention spasial 7x7/5x5/3x3, target pseudo-depth kubah Gaussian, loss
  `MSE + CDL + 0.5*BCE` dengan bobot kelas `[2.0, 1.0]`; model `cdcnpp_folded.onnx`, input RGB
  256x256, keputusan memakai mode `center_8_24` (`depth[8:24, 8:24] / TARGET_CENTER_MEAN`).
  Skor tinggi = SPOOF.
- **Deteksi wajah (SCRFD 500M)**: `buffalo_sc/det_500m.onnx`, 9 output, `use_kps=True`,
  `max_num=0` (semua wajah) agar pipeline bisa menolak `NO_FACE` / `MULTIPLE_FACES`.
- **Pengenalan (ArcFace MobileFaceNet)**: `buffalo_sc/w600k_mbf.onnx`, embedding 512-D
  L2-normalized; cosine = dot product.
- **Pipeline**: `inference.BiometricPipeline` — fail-fast (kualitas → jumlah wajah →
  jarak wajah → liveness → pencocokan) dan RAM-only, siap di-load 1x saat startup FastAPI.
- Versi kontrak model: `rec_model_version = buffalo_sc_w600k_mbf_v1`,
  `liveness_model_version = cdcnpp_center8_24_v1` (selalu ikut di respons).

## Struktur folder

```
TACDCN+/
├── inference/                 # paket inferensi ONNX (onnxruntime + opencv + numpy)
│   ├── pipeline.py            # BiometricPipeline: enroll / enroll_multi / verify
│   ├── detector.py            # SCRFD 500M (bbox + 5 keypoints)
│   ├── align.py               # Umeyama pure NumPy + crop persegi 1.3 -> 112x112
│   ├── liveness.py            # CDCN++ center_8_24
│   └── recognition.py         # ArcFace 512-D + cosine_similarity
├── scripts/
│   ├── bench_onnx.py          # benchmark CPU: warmup 10x, 50 iterasi, mean + P95
│   ├── eval_arcface_cdcn.py   # evaluasi Genuine vs Impostor + fail-fast spoof
│   └── demo_pipeline_onnx.py  # demo webcam (e/r/+/-/q)
├── models/                    # TIDAK di-commit (lihat docs/INTEGRATION.md §3.2)
│   ├── cdcnpp_folded.onnx
│   └── buffalo_sc/{det_500m.onnx, w600k_mbf.onnx}
├── docs/INTEGRATION.md        # kontrak API + setup FastAPI + benchmark & batasan v1
├── tests/
│   ├── verify_pipeline.py     # verifikasi jalur torch (arsitektur, fold, transform, EER)
│   └── verify_inference.py    # verifikasi jalur ONNX (align, status, enroll_multi, versi)
├── preprocessing/             # ekstraksi & crop dataset (MediaPipe, di luar jalur inferensi)
├── train_cdcnpp.py            # training CDCN++ + compute_eer
├── export_onnx.py             # ekspor CDCN++ ke ONNX dengan weight folding CDC
└── requirements.infer.txt     # dependensi VPS Backend (pin versi)
```

## Quickstart

Prasyarat: Python 3.12 dan tiga file ONNX di `models/` (lihat `docs/INTEGRATION.md` §3.2).

```bash
python3.12 -m venv venv_infer
venv_infer/Scripts/python.exe -m pip install -r requirements.infer.txt   # Windows
venv_infer/bin/pip install -r requirements.infer.txt                     # Linux/VPS

venv_infer/Scripts/python.exe tests/verify_inference.py                  # 14 tes, tanpa torch
venv_infer/Scripts/python.exe scripts/bench_onnx.py                      # mean + P95 per model
venv_infer/Scripts/python.exe scripts/demo_pipeline_onnx.py              # demo webcam
```

Jalur torch (training/verifikasi arsitektur) memakai venv terpisah `venv/`
(`requirements.txt`); jangan mencampur dependensi kedua env.

## Hasil evaluasi offline terbaru

Perintah: `venv_infer/Scripts/python.exe scripts/eval_arcface_cdcn.py --data-dir processed_frames --pad-cropped`

**1. CDCN++ Liveness — split `test` murni** (`subjek_04`, nol kebocoran data latih, `tau_live=0.44`,
blok `[LIVENESS-ONLY]`, tanpa cap sampel):

| Metrik | Hasil |
|---|---|
| Sampel dievaluasi | live **67/67** & spoof **119/119** (0 gagal deteksi) |
| BPCER (live ditolak) | **0,00%** (0/67) |
| APCER (spoof lolos) | **0,00%** (0/119) |
| ACER | **0,00%** |

**2. Fail-Fast gabungan — split `test` murni** (`subjek_04`, `n=30` sampel spoof):

| Metrik | Hasil |
|---|---|
| Lolos cosine ArcFace di `audit_mode=True` | **30/30** (cosine 0,82–0,85) |
| Ditolak `SPOOF_DETECTED` saat gerbang liveness aktif | **30/30 (100%)** |

> Agregat lama 90/90 **tidak dipakai** sebagai klaim CDCN++: 60 sampel sisanya berasal dari
> split `train`/`val` yang ada di data latih. Hanya angka `test` murni di atas yang diklaim.

**3. ArcFace pralatih — lintas split** (valid karena bobot pretrained, bukan hasil training kita):

| Kelas | n | min | mean | max |
|---|---|---|---|---|
| Genuine (subjek sama) | 900 | 0,8073 | **0,9427** | 0,9925 |
| Impostor (subjek beda) | 300 | -0,0445 | **0,0061** | 0,0990 |

EER **~0,00%** (separasi sempurna pada data uji).

## Benchmark CPU & resource

Host **Intel Core i5-12500H** (12 core / 16 logical), `intra_op=2`, Python 3.12 + pure ONNX Runtime:

| Tahap / resource | Hasil |
|---|---|
| SCRFD `det_500m` (1280x720) | 13,16 ms |
| ArcFace `w600k_mbf` (112x112) | 7,33 ms |
| CDCN++ `cdcnpp_folded` (256x256) | 563,26 ms (**~94,3%** dari total) |
| TOTAL gabungan per-frame | mean **597,22 ms** / P95 **626,19 ms** (~1,67 req/s per 1 worker) |
| Overhead crop + align + glue | ~13,5 ms (selisih TOTAL vs jumlah tahap) |
| RAM 1 worker | **~247 MB** (`246.936 KB`) |
| Total 3 file `.onnx` | ~**24,1 MiB** |

## Uji webcam live

Demo resmi: `scripts/demo_pipeline_onnx.py` (SCRFD 500M + CDCN++ ONNX, tanpa MediaPipe).
`demo_webcam.py` berstatus `[LEGACY]` (PyTorch + MediaPipe).

| Skenario | Hasil |
|---|---|
| Wajah asli (Genuine) | `VERIFIED` — `spoof=0.000`, `cosine=0.851`, ~622 ms |
| Wajah orang lain (Impostor live) | `FACE_MISMATCH` — `spoof=0.023`, `cosine=0.234`, ~677 ms |
| Replay foto HP | sempat lolos di sudut tertentu (`spoof=0.224`), lalu tertangkap `SPOOF_DETECTED` (`spoof=0.710`) |

Waktu webcam (~622–677 ms) lebih tinggi dari benchmark karena mencakup overhead capture kamera
dan rendering overlay OpenCV — bukan biaya model.

## Kontrak ringkas & konfigurasi

- `enroll_multi()` untuk pendaftaran 3 foto (centroid L2-normalized, `INCONSISTENT_IDENTITY`
  bila konsistensi antar foto < 0,45).
- Override threshold tanpa edit kode: env `TAU_LIVE` (default **0.44**) & `TAU_FACE`
  (default **0.40**).
- Field versi di setiap respons: `rec_model_version` (`buffalo_sc_w600k_mbf_v1`) &
  `liveness_model_version` (`cdcnpp_center8_24_v1`).
- Struktur wajib `models/`: `cdcnpp_folded.onnx` + `buffalo_sc/{det_500m.onnx, w600k_mbf.onnx}`
  (tidak di-commit; lihat `docs/INTEGRATION.md` §3.2).

## Keterbatasan v1 (jujur)

Baseline masih **4 subjek** dan split `test` hanya **1 subjek** (`subjek_04`) dengan kondisi
perekaman seragam, sehingga angka `test` di atas belum membuktikan generalisasi populasi luas.
Generalisasi akhir, kalibrasi ulang `tau_live`/`tau_face` berbasis FAR/FRR, dan uji live
*print attack* diselesaikan pada fase retrain **v2 (30 subjek)** — model drop-in
(`cdcnpp_center8_24_v2`, tanpa re-enroll user).

## Integrasi Backend/Frontend

### 📘 **[docs/INTEGRATION.md](docs/INTEGRATION.md)** — panduan satu pintu untuk tim Backend & Frontend

Isinya: diagram flow end-to-end (getUserMedia -> Geofence PostGIS -> pipeline Fail-Fast
RAM-only -> Supabase `real[]` 512-D), kontrak `enroll` / `enroll_multi` / `verify`, tabel
9 kode status + contoh payload JSON lengkap (termasuk `rec_model_version` &
`liveness_model_version`), struktur wajib folder `models/`, contoh server FastAPI
(`lifespan` + `asyncio.to_thread` + `Semaphore`), serta benchmark, kebutuhan resource, dan
keterbatasan v1.

## Aturan proyek

Baca `AGENTS.md` sebelum menyentuh kode: invarian model (skor spoof, `center_8_24`,
`face_scale 1.3`, tanpa `GaussianBlur`), kontrak runtime inferensi (tanpa
`insightface`/`onnx`/`skimage`), dan larangan menulis citra mentah ke disk.
