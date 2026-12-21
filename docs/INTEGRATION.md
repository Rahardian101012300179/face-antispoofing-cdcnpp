# INTEGRATION.md — Panduan Integrasi Backend & Frontend (TACDCN+)

Satu pintu untuk tim Backend & Frontend: kontrak modul `inference/`, kode status,
contoh respons JSON, cara menaruh model, dan contoh server FastAPI.

Versi kontrak saat ini:

| Komponen | Konstanta | Nilai |
|---|---|---|
| Recognition (ArcFace) | `inference.pipeline.REC_MODEL_VERSION` | `buffalo_sc_w600k_mbf_v1` |
| Liveness (CDCN++) | `inference.pipeline.LIVENESS_MODEL_VERSION` | `cdcnpp_center8_24_v1` |

Kedua field versi ini SELALU ikut di setiap dict respons (`enroll`, `enroll_multi`,
`verify`). Simpan di Supabase bersama embedding supaya upgrade model bisa dilacak.

## 1. Arsitektur & Flow End-to-End

```mermaid
flowchart TD
    A["Frontend: getUserMedia 1280x720<br/>tanpa resize, canvas.toBlob(image/jpeg, 0.92), <= 2 MB"] -->|POST /verify multipart| B
    B["Backend: cek Geofence (PostGIS)<br/>ST_Contains(area_kerja, titik_user)"] -->|di luar area| B2["Tolak: OUT_OF_GEOFENCE"]
    B -->|di dalam area| C["BiometricPipeline (RAM-only)<br/>bytes -> cv2.imdecode, tanpa tulis disk"]
    C --> D{"Fail-Fast berurutan"}
    D -->|LOW_RESOLUTION| E1["status: LOW_RESOLUTION"]
    D -->|0 wajah| E2["status: NO_FACE"]
    D -->|lebih dari 1 wajah| E3["status: MULTIPLE_FACES"]
    D -->|wajah terlalu kecil| E4["status: FACE_TOO_FAR"]
    D -->|spoof_score >= tau_live| E5["status: SPOOF_DETECTED"]
    D -->|cosine < tau_face| E6["status: FACE_MISMATCH"]
    D -->|lolos semua| F["status: VERIFIED"]
    F --> G["Persist HANYA skor/label/embedding 512-D<br/>Supabase kolom real[] (vector 512)"]
```

Aturan yang mengikat seluruh flow (AGENTS.md §4, B-02/S-10):
citra mentah tidak pernah ditulis ke disk/DB; yang dipersist hanya skor, label, dan embedding.

## 2. Kontrak API modul `inference/`

Load sekali di startup, lalu panggil dari request handler:

```python
from inference import BiometricPipeline

pipe = BiometricPipeline(intra_op_num_threads=2)   # load 1x saat startup
```

### 2.1 `enroll()`

```python
pipe.enroll(img_or_bytes, enforce_resolution=True, min_face_ratio=0.18) -> dict
```

| Parameter | Tipe | Default | Keterangan |
|---|---|---|---|
| `img_or_bytes` | `bytes` \| `np.ndarray` BGR | — | JPEG/PNG di RAM, atau array BGR |
| `enforce_resolution` | `bool` | `True` | Tolak `min(h,w) < 480` atau `max(h,w) < 640` |
| `min_face_ratio` | `float` | `0.18` | `min(bw,bh)/min(h,w)` minimal; di bawah ini -> `FACE_TOO_FAR` |

### 2.2 `enroll_multi()` — pendaftaran 3 foto dari web

```python
pipe.enroll_multi(
    images,                      # list[bytes | np.ndarray], panjang >= 1
    tau_live=0.44,               # ambang spoof
    min_consistency=0.45,        # cosine antar foto minimal (konsistensi identitas)
    check_liveness=True,         # False hanya untuk uji/debug
    enforce_resolution=True,
    min_face_ratio=0.18,
) -> dict
```

Tiap foto divalidasi berurutan (resolusi -> tepat 1 wajah -> `FACE_TOO_FAR` -> liveness).
Bila ada pasangan foto dengan `cosine < min_consistency` -> `INCONSISTENT_IDENTITY`
(`failed_index` menunjuk foto penyebab). Sukses: centroid embedding dirata-rata lalu
di-L2-normalize ulang (norm == 1.0).

`failed_index` (`int | None`) selalu ada: `None` bila sukses, indeks foto (0-based) bila gagal.
`len(images) == 0` -> `NO_FACE` (tanpa exception); `len(images) == 1` -> `min_pair_cosine = 1.0`.

### 2.3 `verify()`

```python
pipe.verify(
    img_or_bytes,
    ref_embedding,               # list[float] 512-D dari Supabase (real[])
    tau_live=0.44,
    tau_face=0.40,
    audit_mode=False,            # PRODUKSI WAJIB False
    enforce_resolution=True,
    min_face_ratio=0.18,
) -> dict
```

`audit_mode=True` HANYA untuk pengukuran offline (mis. `scripts/eval_arcface_cdcn.py`):
blokir liveness dilewati agar `spoof_score` dan `cosine_sim` tetap terlihat. Di endpoint
produksi selalu `audit_mode=False` — fail-fast liveness adalah lapisan keamanan, bukan opsi.

Urutan fail-fast: `LOW_RESOLUTION` -> `NO_FACE` / `MULTIPLE_FACES` / `FACE_TOO_FAR`
-> `SPOOF_DETECTED` -> `FACE_MISMATCH` / `VERIFIED`. Tahap setelah kegagalan tidak dijalankan,
sehingga biaya CPU terbesar (CDCN++ ~98%) hanya dibayar bila kualitas & deteksi lolos.

### 2.4 Dict respons (key identik untuk ketiga method)

| Key | Tipe | Keterangan |
|---|---|---|
| `status` | `str` | Salah satu kode di tabel §2.6 |
| `num_faces` | `int` | Jumlah wajah terdeteksi (0, 1, atau N) |
| `bbox_px` | `[x1,y1,x2,y2]` \| `None` | Bbox wajah dalam piksel (crop 1.3x, persegi 1:1) |
| `embedding` | `list[float]` (512) \| `None` | L2-normalized, siap masuk kolom `real[]` |
| `spoof_score` | `float` \| `None` | 0..1, TINGGI = SPOOF (`verify`; `enroll_multi` = nilai maksimum) |
| `cosine_sim` | `float` \| `None` | Cosine vs referensi (`verify`) / pasangan terburuk (`enroll_multi`) |
| `timing_ms` | `float` | Latensi total pemrosesan request ini |
| `failed_index` | `int` \| `None` | Indeks foto yang gagal (`enroll_multi`) |
| `min_pair_cosine` | `float` \| `None` | Cosine pasangan terburuk antar foto (`enroll_multi`) |
| `max_spoof_score` | `float` \| `None` | Skor spoof tertinggi antar foto (`enroll_multi`) |
| `rec_model_version` | `str` | Selalu `buffalo_sc_w600k_mbf_v1` |
| `liveness_model_version` | `str` | Selalu `cdcnpp_center8_24_v1` |

### 2.5 Asal & konfigurasi threshold (`tau_live`, `tau_face`)

- `tau_live = 0.44` = **midpoint EER** baseline 4 subjek pada mode skor `center_8_24_v1`
  (bukan angka bebas): skor spoof demo terukur 0,710 sedangkan wajah asli jauh di bawahnya.
- `tau_face = 0.40` = **default konservatif** di celah impostor vs genuine demo live
  (Impostor 0,234 vs Genuine 0,851). Angka ini akan **dikalibrasi ulang berbasis FAR/FRR**
  setelah dataset 30 subjek siap (bersamaan dengan retrain `cdcnpp_center8_24_v2`).
- **Override tanpa edit kode** — `inference/pipeline.py` membaca env saat impor
  (stdlib `os`, tanpa PyYAML):

  ```bash
  TAU_LIVE=0.50 TAU_FACE=0.45 python -m uvicorn app:app   # atau set di .env server
  ```

  `os.getenv("TAU_LIVE", "0.44")` / `os.getenv("TAU_FACE", "0.40")` mengisi
  `DEFAULT_TAU_LIVE` / `DEFAULT_TAU_FACE`; `verify()`/`enroll_multi()` juga menerima
  `tau_live=None`/`tau_face=None` untuk memakai default env tersebut.
- Demo resmi tim memakai `scripts/demo_pipeline_onnx.py` (SCRFD 500M + CDCN++ ONNX,
  **tanpa MediaPipe**); `demo_webcam.py` berstatus `[LEGACY]` (PyTorch + MediaPipe).

### 2.6 Tabel kode status

| Status | HTTP yang disarankan | Arti | Aksi Frontend |
|---|---|---|---|
| `OK` | 200 | Enrollment sukses | Simpan embedding + versi model |
| `VERIFIED` | 200 | Liveness lolos & wajah cocok | Lanjutkan presensi |
| `LOW_RESOLUTION` | 422 | `min(h,w) < 480` atau `max(h,w) < 640` | Ambil ulang, kirim 1280x720 tanpa resize |
| `NO_FACE` | 422 | Tidak ada wajah terdeteksi | Arahkan wajah ke kamera |
| `MULTIPLE_FACES` | 422 | Lebih dari 1 wajah dalam frame | Pastikan hanya 1 orang di frame |
| `FACE_TOO_FAR` | 422 | Wajah terlalu kecil relatif frame | Dekatkan wajah / majukan kamera |
| `SPOOF_DETECTED` | 403 | Liveness gagal (indikasi foto/layar) | Ulangi dengan wajah langsung |
| `FACE_MISMATCH` | 403 | Wajah mirip tapi di bawah `tau_face` | Ulangi pencahayaan lebih baik |
| `INCONSISTENT_IDENTITY` | 422 | Foto-foto pendaftaran bukan orang yang sama | Ulangi pendaftaran, foto orang yang sama |

### 2.7 Contoh JSON respons

`enroll` sukses:

```json
{
  "status": "OK",
  "num_faces": 1,
  "bbox_px": [412, 198, 905, 691],
  "embedding": [0.0121, -0.0344, 0.0087],
  "spoof_score": null,
  "cosine_sim": null,
  "timing_ms": 512.4,
  "failed_index": null,
  "min_pair_cosine": null,
  "max_spoof_score": null,
  "rec_model_version": "buffalo_sc_w600k_mbf_v1",
  "liveness_model_version": "cdcnpp_center8_24_v1"
}
```

`enroll_multi` (3 foto) sukses:

```json
{
  "status": "OK",
  "num_faces": 3,
  "bbox_px": null,
  "embedding": [0.0118, -0.0339, 0.0091],
  "spoof_score": 0.0873,
  "cosine_sim": null,
  "timing_ms": 1587.2,
  "failed_index": null,
  "min_pair_cosine": 0.6134,
  "max_spoof_score": 0.0873,
  "rec_model_version": "buffalo_sc_w600k_mbf_v1",
  "liveness_model_version": "cdcnpp_center8_24_v1"
}
```

`enroll_multi` foto ke-2 adalah orang lain:

```json
{
  "status": "INCONSISTENT_IDENTITY",
  "num_faces": 1,
  "bbox_px": null,
  "embedding": null,
  "spoof_score": null,
  "cosine_sim": 0.1288,
  "timing_ms": 1043.7,
  "failed_index": 1,
  "min_pair_cosine": 0.1288,
  "max_spoof_score": 0.0912,
  "rec_model_version": "buffalo_sc_w600k_mbf_v1",
  "liveness_model_version": "cdcnpp_center8_24_v1"
}
```

`verify` ditolak liveness:

```json
{
  "status": "SPOOF_DETECTED",
  "num_faces": 1,
  "bbox_px": [401, 190, 898, 687],
  "embedding": null,
  "spoof_score": 0.6120,
  "cosine_sim": 0.8704,
  "timing_ms": 603.9,
  "failed_index": null,
  "min_pair_cosine": null,
  "max_spoof_score": null,
  "rec_model_version": "buffalo_sc_w600k_mbf_v1",
  "liveness_model_version": "cdcnpp_center8_24_v1"
}
```

Catatan: `embedding` pada respons `verify` selalu `null` (tidak perlu dikirim balik);
yang disimpan Backend adalah hasil `enroll`/`enroll_multi`.

## 3. Setup & contoh integrasi FastAPI (Python 3.12, tanpa Docker)

### 3.1 Instalasi

```bash
python3.12 -m venv venv_infer
venv_infer/Scripts/python.exe -m pip install -r requirements.infer.txt   # Windows
# Linux/VPS: venv_infer/bin/pip install -r requirements.infer.txt
```

Isi `requirements.infer.txt`: `onnxruntime`, `opencv-python-headless`, `numpy` (versi dipin).
JANGAN menambah `insightface`, `onnx`, `skimage`, atau `torch` di jalur inferensi.

### 3.2 Struktur wajib folder `models/`

Ketiga file ONNX harus berada TEPAT di path berikut (nama & nesting-nya dibaca langsung
oleh `inference/pipeline.py` lewat `MODELS_DIR`) — ekstrak arsip model lalu pastikan:

```
TACDCN+/
├── inference/
│   ├── __init__.py
│   ├── pipeline.py          # BiometricPipeline + REC/LIVENESS_MODEL_VERSION
│   ├── detector.py          # SCRFD 500M wrapper
│   ├── align.py             # Umeyama 112x112 + crop persegi 1.3
│   ├── liveness.py          # CDCN++ center_8_24
│   └── recognition.py       # ArcFace 512-D L2-normalized
├── models/
│   ├── cdcnpp_folded.onnx            # <-- liveness (CDCN++ weight-folded)
│   └── buffalo_sc/
│       ├── det_500m.onnx             # <-- detector (SCRFD 500M, 9 output, use_kps)
│       └── w600k_mbf.onnx            # <-- recognition (ArcFace MobileFaceNet)
├── scripts/
│   ├── bench_onnx.py
│   ├── eval_arcface_cdcn.py
│   └── demo_pipeline_onnx.py
└── requirements.infer.txt
```

Cek cepat setelah ekstrak (gagal = penempatan salah):

```bash
venv_infer/Scripts/python.exe -c "from inference import BiometricPipeline; p=BiometricPipeline(); print('models OK')"
```

### 3.3 Contoh server FastAPI

```python
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from inference import BiometricPipeline
from inference.pipeline import REC_MODEL_VERSION, LIVENESS_MODEL_VERSION

MAX_UPLOAD_BYTES = 2 * 1024 * 1024      # 2 MB, sesuai kontrak Frontend
STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model SEKALI saat startup (bukan per request).
    STATE["pipe"] = BiometricPipeline(intra_op_num_threads=2)
    STATE["sem"] = asyncio.Semaphore(2)   # batasi 2 inferensi paralel -> CPU tidak jenuh
    yield
    STATE.clear()


app = FastAPI(lifespan=lifespan)


async def _read_upload(file: UploadFile) -> bytes:
    """Baca upload ke RAM dengan batas ukuran (RAM-only, tanpa temp file)."""
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=422, detail="NO_FACE")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PAYLOAD_TOO_LARGE")
    return data


@app.post("/enroll")
async def enroll(file: UploadFile = File(...)):
    data = await _read_upload(file)
    async with STATE["sem"]:
        res = await asyncio.to_thread(
            STATE["pipe"].enroll, data, True, 0.18)
    if res["status"] != "OK":
        raise HTTPException(status_code=422, detail=res)
    # Persist HANYA embedding + skor/versi (kolom real[] Supabase). Tidak ada gambar ke disk.
    # await db.insert("face_embeddings", user_id=..., embedding=res["embedding"],
    #                 rec_model_version=res["rec_model_version"])
    return res


@app.post("/verify")
async def verify(file: UploadFile = File(...), ref_embedding: list[float] = []):
    data = await _read_upload(file)
    async with STATE["sem"]:
        res = await asyncio.to_thread(
            STATE["pipe"].verify, data, ref_embedding, 0.44, 0.40, False, True, 0.18)
        #                                        tau_live  tau_face  audit=False ^
    return res


@app.get("/health")
async def health():
    return {"status": "ok", "rec": REC_MODEL_VERSION, "liveness": LIVENESS_MODEL_VERSION}
```

Catatan RAM-only yang penting (B-02/S-10): `UploadFile` di Starlette adalah
`SpooledTemporaryFile` dengan `max_size` 1 MB — upload lebih besar DARIPAT ditulis ke temp
file oleh parser multipart. Karena itu batasi `MAX_UPLOAD_BYTES` (2 MB) dan, bila perlu
kepatuhan ketat, baca langsung dari stream request (`body = await request.body()` dengan
guard `Content-Length`) atau turunkan `spool_max_size`. Jangan pernah `shutil.copy` upload ke disk.

## 4. Benchmark & keterbatasan v1

Perintah reproduksi:

```bash
venv_infer/Scripts/python.exe scripts/bench_onnx.py            # warmup 10x, 50 iterasi, batch 1
venv_infer/Scripts/python.exe scripts/eval_arcface_cdcn.py --data-dir <folder live/spoof>
```

Ukuran model (isi `models/`, total **24,06 MiB** ≈ 24,1 MiB):

| File | Ukuran |
|---|---|
| `models/cdcnpp_folded.onnx` | 8,67 MiB |
| `models/buffalo_sc/det_500m.onnx` | 2,41 MiB |
| `models/buffalo_sc/w600k_mbf.onnx` | 12,99 MiB |
| **Total** | **24,06 MiB** |

Hasil terukur (host: **Intel Core i5-12500H, 12 core / 16 logical**, 16 thread terdeteksi,
`intra_op_num_threads=2`, `inter_op_num_threads=1`):

| Tahap | mean | P95 |
|---|---|---|
| SCRFD `det_500m` (frame 1280x720) | 13,16 ms | 13,84 ms |
| ArcFace `w600k_mbf` (112x112) | 7,33 ms | 7,63 ms |
| CDCN++ `cdcnpp_folded` (256x256) | 563,26 ms | 620,69 ms |
| **Total per-frame** | **597,22 ms** | **626,19 ms** |

- Semua angka di tabel berasal dari SATU run `bench_onnx.py` (run #3, 16 thread,
  `intra_op=2`). Jumlah mean per model = **583,75 ms**, sedangkan `TOTAL gabungan` =
  **597,22 ms**: selisih **+13,5 ms (+2,3%)** adalah overhead tahap crop 1:1 + alignment
  + glue Python yang hanya ada di jalur gabungan (per-model diukur standalone), bukan
  perbedaan model. Jangan mencampur angka per-model run A dengan TOTAL run B — host
  throttling membuat TOTAL bisa melompat (pernah terukur 1223 ms di run lain).
- Throughput teoritis: **~1,67 req/s per 1 worker** (P95 ~1,60 req/s). Bottleneck: **CDCN++ ~94,3%** biaya end-to-end (563,26 / 597,22 ms).
- RAM proses: **~247 MB per worker** (`246.936 KB` RSS terukur). Naik linear per worker.
- Karena itu: 2 worker ≈ 494 MB hanya untuk model — **Render/Railway Free (512 MB RAM)
  berisiko OOM** saat worker kedua naik atau saat upload besar masuk. Opsi demo gratis yang
  aman: **Hugging Face Spaces Free (2 vCPU, 16 GB RAM)**. Produksi sesuai CD-3: VPS
  **2-4 vCPU / 2-4 GB RAM**. Batasi worker = 1-2 dan pasang `Semaphore` agar latensi P95
  tidak memburuk.
- Angka CDCN++ bervariasi antar run (host throttling); jangan klaim throughput produksi dari
  satu run tunggal. Ukur ulang di VPS target sebelum go-live.

Evaluasi offline terakhir (env inferensi, `eval_arcface_cdcn.py --data-dir processed_frames
--pad-cropped`), **hanya split `test` murni** (`subjek_04`, nol kebocoran data latih) yang
diklaim untuk CDCN++: liveness **BPCER 0/67 = 0,00%**, **APCER 0/119 = 0,00%**, **ACER 0,00%**
(0 gagal deteksi, `tau_live=0.44`), dan fail-fast **30/30 ditolak `SPOOF_DETECTED`** (30/30
lolos cosine ArcFace 0,82-0,85 di `audit_mode=True`). ArcFace pralatih lintas split (valid
karena bobot pretrained): Genuine n=900 min 0,8073 / mean 0,9427 / max 0,9925 vs Impostor
n=300 min -0,0445 / mean 0,0061 / max 0,0990 (EER ~0,00%).

Keterbatasan yang harus disampaikan apa adanya:

1. `cdcnpp_center8_24_v1` adalah **baseline 4 subjek**. Wajah berkacamata/hijab masih
   mepet ambang; akurasi pada populasi luas belum teruji. Bukti jujur dari demo webcam:
   pada sudut HP tertentu di webcam 480p sempat lolos dengan `spoof=0.224` (di bawah
   `tau_live=0.44`) sebelum akhirnya tertangkap pada frame berikutnya dengan `spoof=0.710`.
   Artinya liveness v1 masih bergantung sudut/pencahayaan — jangan jadikan satu frame
   sebagai bukti kelayakan produksi.
2. Rencana upgrade `cdcnpp_center8_24_v2` (30 subjek, setelah etik) bersifat **drop-in**:
   arsitektur, input, dan `score_mode` tidak berubah, jadi **embedding ArcFace lama tetap
   sah dan user TIDAK perlu enroll ulang** — hanya `liveness_model_version` yang berubah.
3. Ambang `tau_live=0.44` dan `tau_face=0.40` berasal dari run terbatas; kalibrasi ulang
   setelah data bertambah.
4. `bbox_px`/`timing_ms` hanya diagnostik; jangan dipakai sebagai keputusan bisnis.

## 5. Aturan singkat untuk tim

- Frontend: kirim **1280x720 apa adanya**, JPEG quality 0.92, maksimum 2 MB. Jangan resize,
  jangan crop di klien — crop 1:1 1.3x dilakukan server.
- Backend: 1 instance pipeline per proses, load di `lifespan`, panggil lewat `asyncio.to_thread`,
  batasi konkurensi dengan `Semaphore`, dan simpan embedding sebagai `real[]` panjang 512.
- Keamanan: ikuti OWASP ASVS v5.0.0; jangan log payload citra; jangan simpan gambar mentah
  di disk/DB walau sementara.
