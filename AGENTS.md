# AGENTS.md — Kontrak Proyek TACDCN+

Face anti-spoofing (CDCN++) untuk Tugas Akhir. Baca ini sebelum menyentuh kode.

## 1. Lingkungan
- Jalankan SEMUA skrip Python proyek dengan `venv\Scripts\python.exe` (PyTorch CPU, MediaPipe 0.10.14, NumPy<2).
- Venv ini RAPUH. DILARANG `pip install`/`uninstall` di dalamnya. Paket tambahan masuk env terpisah `venv_infer` (Python 3.12, `onnxruntime` + `opencv-python` + `numpy`, tanpa Docker); pin versinya di `requirements.infer.txt`.
- Import `mediapipe` pertama kali di Windows makan 1-2 menit; jangan anggap proses hang.

## 2. Invarian model (JANGAN diubah tanpa alasan tertulis)
- Arsitektur `cdcnpp_official`: stem 3->64; block1 64/128/204/128; block2 128/153/128/179/128; block3 128/128/153/128; SAM kernel 7/5/3; head CDC 384->128 -> CDC 128->1; output sigmoid 32x32.
- Skor spoof = `1 - depth` yang dinormalisasi. Skor TINGGI = SPOOF. JANGAN dibalik.
- Keputusan liveness memakai mode `center_8_24`: `depth[8:24, 8:24]` dibagi `TARGET_CENTER_MEAN` (~0.9212), bukan full map (`TARGET_LIVE_MEAN` ~0.7484).
- Crop wajah WAJIB lewat `crop_face_square(frame, bbox, scale=cfg["face_scale"])` dengan `face_scale: 1.3` (persegi 1:1, pusat bbox). Deteksi wajah lewat `select_largest_detection` (bbox terluas).
- `train_transform` TIDAK boleh memakai `GaussianBlur` (sudah dihapus karena merusak tekstur mikro). `RandomErasing` harus tetap ada.
- `compute_eer` mengembalikan threshold midpoint `(live.max()+spoof.min())/2` saat separasi sempurna, bukan nilai ujung `roc_curve`.
- Checkpoint `.pth` harus memuat `arch`, `face_scale`, `score_mode`, `target_live_mean`, `target_center_mean`.

## 3. Kontrak ArcFace & Detektor Server (`buffalo_sc`)
Referensi: `reference/insightface/` (`retinaface.py`, `face_align.py`, `arcface_onnx.py`). Ini acuan perilaku, BUKAN dependensi.
- Runtime server HANYA `onnxruntime`, `opencv-python-headless`, `numpy`. DILARANG `insightface`, `onnx`, atau `skimage` di jalur inferensi (berat/gagal deploy). Ganti `.clamp()` -> `np.clip()`.
- Detektor `det_500m.onnx` (SCRFD 500M, 9 output, `use_kps=True`): input BGR (`swapRB=True`), normalisasi `(img-127.5)/128.0`, `CPUExecutionProvider`, ambil `max_num=0` (SEMUA wajah) -> bbox (umpan `crop_face_square` 1.3 CDCN++) + 5 keypoints (umpan alignment). `max_num=0` wajib: pipeline butuh hitung jumlah wajah untuk menolak `NO_FACE`/`MULTIPLE_FACES`.
- Alignment `112x112`: `arcface_dst` + Umeyama pure NumPy (tanpa `skimage`) -> `cv2.warpAffine`.
- Recognition `w600k_mbf.onnx`: input aligned `112x112` BGR (`swapRB=True`), normalisasi `(img-127.5)/127.5`, output vektor `512-D float32` WAJIB di-L2-normalize agar `cosine = dot(e1, e2)`.
- Output pipeline WAJIB menyertakan `rec_model_version` (`buffalo_sc_w600k_mbf_v1`) & `liveness_model_version` (`cdcnpp_center8_24_v1`) di setiap respons; pendaftaran 3 foto memakai `enroll_multi()` (konsistensi antar foto >= 0.45).

## 4. Aturan sistem CD-3
- RAM-only: citra mentah TIDAK boleh ditulis ke disk/DB (B-02, S-10). Hanya skor/label yang boleh dipersist.
- Patuhi OWASP ASVS v5.0.0 untuk endpoint/verifikasi apa pun.
- Laporkan latensi CPU dalam mean DAN P95 (S-03). Satu angka rata-rata saja tidak cukup.

## 5. Larangan keras
- JANGAN baca/scan: `raw_videos/`, `processed_frames*/`, `model_lama/`, `venv/`, `.venv/`, `demo_results/`, `CDCN REFERENCE/`.
- JANGAN import `mediapipe` di skrip verifikasi cepat.
- JANGAN `git add`/commit `*.pth`, `*.onnx`, `*.zip`, atau skrip tes sementara. Cek `git status -s` sebelum commit.

## 6. Protokol kerja
1. Setelah SETIAP edit kode, jalankan `venv\Scripts\python.exe tests/verify_pipeline.py`; untuk kode `inference/`, juga `venv_infer\Scripts\python.exe tests/verify_inference.py`. Exit code != 0 = pekerjaan belum selesai.
2. Ikuti 3 skill di `.claude/skills/` saat tugasnya cocok: `plan-before-edit`, `verify-and-report`, `onnx-bench`.
3. Edit yang menyentuh lebih dari 2 file: tulis rencana maksimal 6 baris lebih dulu (file, kontrak I/O, cara tes), tunggu konfirmasi.
4. Lapor ringkas: `git diff --stat` + hasil tes. Tanpa narasi proses.
5. Jangan tinggalkan file sementara di root; hapus atau taruh di `tests/`.
6. Satu tugas = satu commit bermakna di `dev/cdcn-work`.
