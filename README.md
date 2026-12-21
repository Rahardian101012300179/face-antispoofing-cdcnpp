# TACDCN+ — Face Anti-Spoofing CDCN++ (Tugas Akhir)

Presensi biometrik wajah dengan **anti-spoofing** (liveness) CDCN++ dan pengenalan
ArcFace, dijalankan penuh di CPU dengan **onnxruntime** dan aturan **RAM-only**
(citra mentah tidak pernah ditulis ke disk/DB).

## Ringkasan

- **Liveness (CDCN++)**: `cdcnpp_folded.onnx`, input RGB 256x256, keputusan memakai mode
  `center_8_24` (`depth[8:24, 8:24] / TARGET_CENTER_MEAN`). Skor tinggi = SPOOF.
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

## Hasil evaluasi offline

**Evaluasi offline** (dataset `live/` vs `spoof/`, `scripts/eval_arcface_cdcn.py`):

| Metrik | Hasil |
|---|---|
| Cosine Genuine (subjek sama) | mean **0,9427** |
| Cosine Impostor (subjek beda) | mean **0,0061** |
| EER | **~0,00%** (separasi sempurna pada data uji) |
| Fail-Fast Spoof | **90/90** sampel spoof ditolak CDCN++ |
| Latensi CPU (1 worker, batch 1) | mean **597,22 ms** / P95 **626,19 ms** (~1,67 req/s) |
| RAM proses | **~247 MB** per worker (bottleneck: CDCN++ 96,5% biaya) |
| Host benchmark | **Intel Core i5-12500H, 12 core / 16 logical** |
| Ukuran 3 file ONNX | **24,06 MiB** |

**Demo webcam live** (satu subjek, pencahayaan ruangan, `scripts/demo_pipeline_onnx.py`):

| Skenario | Cosine / spoof |
|---|---|
| Wajah asli (Genuine) | cosine **0,851** |
| Wajah orang lain (Impostor) | cosine **0,234** |
| Foto HP di depan kamera (Spoof) | spoof **0,710** |

Angka di atas dari run terbatas (baseline 4 subjek): liveness v1 masih bergantung sudut dan
pencahayaan (pada sudut HP tertentu pernah lolos `spoof=0.224` di webcam 480p). Ukur ulang di
VPS target sebelum go-live.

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
