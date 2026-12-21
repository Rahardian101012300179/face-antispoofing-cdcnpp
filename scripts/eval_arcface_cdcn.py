r"""Evaluasi ArcFace + CDCN++ pada dataset berstruktur `live/` & `spoof/`.

Dukung struktur split rekursif: `--data-dir processed_frames` yang berisi
`train/val/test/{live,spoof}`, atau satu split langsung (`<dir>/{live,spoof}`).
ID subjek diekstrak otomatis dari nama file (regex `subjek[_-]?\d+`, fallback
token sebelum `_`) sehingga dihitung cosine Genuine (subjek sama) vs Impostor
(subjek beda) + uji fail-fast spoof (`audit_mode=True`).

Jalankan: venv_infer/Scripts/python.exe scripts/eval_arcface_cdcn.py --data-dir <dir> [--pad-cropped]
RAM-only: citra hanya dibaca di memori, tidak ada yang ditulis ke disk.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference import BiometricPipeline  # noqa: E402
from inference.pipeline import SPOOF_DETECTED, VERIFIED  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SUBJECT_RE = re.compile(r"subjek[_-]?\d+", re.IGNORECASE)


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, n) for n in sorted(os.listdir(folder))
            if n.lower().endswith(EXTS)]


def read_bgr(path):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"gagal membaca {path}")
    return img


def pad_to_min_640(img, min_side: int = 480, target: int = 640):
    """Pad BORDER_REPLICATE ke >= 640x640 bila sisi terpendek < min_side.

    Replicate (bukan konstanta abu-abu) agar tidak muncul tepi buatan yang bisa
    memicu false-positive CDCN++. Return (img, dipad: bool).
    """
    import cv2
    h, w = img.shape[:2]
    if min(h, w) >= min_side:
        return img, False
    size = max(target, h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_REPLICATE), True


def subject_id(path: str) -> str:
    r"""ID subjek: regex `subjek[_-]?\d+`, fallback token sebelum `_`."""
    name = os.path.splitext(os.path.basename(path))[0]
    m = SUBJECT_RE.search(name)
    if m:
        return m.group(0).lower().replace("-", "_")
    return name.split("_")[0].lower() or name.lower()


def discover_splits(data_dir: str):
    """Return list (split_name, live_paths, spoof_paths): satu split langsung atau banyak."""
    splits = []
    if os.path.isdir(os.path.join(data_dir, "live")) or \
            os.path.isdir(os.path.join(data_dir, "spoof")):
        splits.append(("root", list_images(os.path.join(data_dir, "live")),
                       list_images(os.path.join(data_dir, "spoof"))))
    for entry in sorted(os.listdir(data_dir)):
        sub = os.path.join(data_dir, entry)
        if not os.path.isdir(sub) or entry in ("live", "spoof"):
            continue
        live = list_images(os.path.join(sub, "live"))
        spoof = list_images(os.path.join(sub, "spoof"))
        if live or spoof:
            splits.append((entry, live, spoof))
    return splits


def main():
    ap = argparse.ArgumentParser(description="Evaluasi cosine ArcFace + fail-fast CDCN++")
    ap.add_argument("--data-dir", required=True,
                    help="folder berisi {live,spoof} atau train/val/test")
    ap.add_argument("--max-pairs", type=int, default=300, help="maks pasangan per kelas")
    ap.add_argument("--tau-live", type=float, default=0.44)
    ap.add_argument("--tau-face", type=float, default=0.40)
    ap.add_argument("--pad-cropped", action="store_true",
                    help="pad BORDER_REPLICATE ke 640x640 bila sisi gambar < 480")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    splits = discover_splits(args.data_dir)
    if not splits:
        print(f"[FAIL] tidak ada folder live/ atau spoof/ di {args.data_dir}")
        return 1
    total_live = sum(len(s[1]) for s in splits)
    total_spoof = sum(len(s[2]) for s in splits)
    print(f"[INFO] split: {', '.join(s[0] for s in splits)} | live={total_live} "
          f"spoof={total_spoof} | pad_cropped={args.pad_cropped} | "
          f"enforce_resolution=False min_face_ratio=0.0")

    pipe = BiometricPipeline(intra_op_num_threads=2)
    rng = np.random.default_rng(args.seed)

    def load(path):
        img = read_bgr(path)
        if args.pad_cropped:
            img, _ = pad_to_min_640(img)
        return img

    def embed_split(paths, tag):
        embs, fails, pads = [], 0, 0
        for p in paths:
            img = read_bgr(p)
            if args.pad_cropped:
                img, did = pad_to_min_640(img)
                pads += int(did)
            res = pipe.enroll(img, enforce_resolution=False, min_face_ratio=0.0)
            if res["status"] != "OK" or res["embedding"] is None:
                fails += 1
                continue
            embs.append((p, np.asarray(res["embedding"], dtype=np.float32), subject_id(p)))
        extra = f", {pads} dipad ke 640x640" if args.pad_cropped else ""
        print(f"[INFO] {tag:<12} {len(embs)}/{len(paths)} terdeteksi, {fails} gagal "
              f"(status != OK){extra}")
        return embs, fails

    def pairs_within(embs, same_subject, max_pairs):
        cand = []
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                if (embs[i][2] == embs[j][2]) == same_subject:
                    cand.append((i, j))
        if not cand:
            return []
        idx = rng.permutation(len(cand))[:max_pairs]
        out = []
        for k in idx:
            i, j = cand[int(k)]
            out.append(float(np.dot(embs[i][1], embs[j][1])))
        return out

    def report(tag, name, sims):
        if not sims:
            print(f"[STAT] {tag:<8} {name:<9} tidak ada pasangan")
            return None
        a = np.asarray(sims)
        print(f"[STAT] {tag:<8} {name:<9} n={a.size:<5} min {a.min():.4f} | "
              f"mean {a.mean():.4f} | max {a.max():.4f}")
        return a

    all_g, all_i = [], []
    per_split = {}
    total_fail_live = total_fail_spoof = 0
    for name, live_paths, spoof_paths in splits:
        live_embs, f_live = embed_split(live_paths, f"{name}/live")
        spoof_embs, f_spoof = embed_split(spoof_paths, f"{name}/spoof")
        total_fail_live += f_live
        total_fail_spoof += f_spoof
        per_split[name] = (live_embs, spoof_embs)
        g = pairs_within(live_embs, True, args.max_pairs)
        i = pairs_within(live_embs, False, args.max_pairs)
        all_g += g
        all_i += i
        ga, ia = report(name, "Genuine", g), report(name, "Impostor", i)
        if ga is not None and ia is not None:
            print(f"[STAT] {name:<8} margin (mean genuine - mean impostor) = "
                  f"{float(ga.mean() - ia.mean()):+.4f} | tumpang-tindih = "
                  f"{float(ia.max() - ga.min()):+.4f} "
                  f"{'(terpisah)' if ia.max() < ga.min() else '(masih tumpang tindih)'}")

    print()
    G, I = report("GLOBAL", "Genuine", all_g), report("GLOBAL", "Impostor", all_i)
    if G is not None and I is not None:
        print(f"[STAT] GLOBAL   margin separasi = {float(G.mean() - I.mean()):+.4f} | "
              f"tumpang-tindih = {float(I.max() - G.min()):+.4f} "
              f"{'(terpisah)' if I.max() < G.min() else '(masih tumpang tindih)'}")
        grid = np.linspace(-1.0, 1.0, 2001)
        far = np.array([(I >= t).mean() for t in grid])
        frr = np.array([(G < t).mean() for t in grid])
        k = int(np.argmin(np.abs(far - frr)))
        print(f"[STAT] GLOBAL   EER ~ {100 * (far[k] + frr[k]) / 2:.2f}% pada threshold "
              f"{grid[k]:+.4f}")

    print()
    # ------------------------------------------------------------------
    # [LIVENESS-ONLY] BPCER/APCER/ACER pada SEMUA sampel live & spoof (tanpa cap),
    # keputusan MURNI dari spoof_score vs tau_live (tau_face tidak dipakai).
    # Sampel yang gagal deteksi (spoof_score is None) DIKELUARKAN dari denominator;
    # bila tidak ada sampel yang benar-benar dievaluasi CDCN++ -> cetak N/A (bukan
    # 0.00% palsu).
    # ------------------------------------------------------------------
    print(f"[LIVENESS-ONLY] semua sampel, tau_live={args.tau_live} | keputusan hanya "
          f"dari skor CDCN++ (tau_face={args.tau_face} tidak dipakai)")
    if "test" in per_split:
        print("[LIVENESS-ONLY] split 'test' murni = angka yang boleh diklaim "
              "(nol kebocoran data latih train/val).")
    # verify() wajib menerima embedding referensi; keputusan liveness terjadi SEBELUM
    # pencocokan, jadi dummy unit vector 512-D tidak memengaruhi BPCER/APCER (dan
    # mencegah ValueError saat wajah lolos liveness lalu masuk cosine_similarity).
    dummy_ref = np.zeros(512, dtype=np.float32)
    dummy_ref[0] = 1.0

    def liveness_score(path):
        """Skor spoof CDCN++ per citra, atau None bila tidak ada wajah (fail-fast)."""
        r = pipe.verify(load(path), dummy_ref, tau_live=args.tau_live,
                        tau_face=args.tau_face, audit_mode=False,
                        enforce_resolution=False, min_face_ratio=0.0)
        return r["spoof_score"]

    def pct(num, den):
        return f"{100.0 * num / den:6.2f}%" if den else "   N/A"

    def acer_str(n_bpcer, eval_live, n_apcer, eval_spoof):
        if not eval_live or not eval_spoof:
            return "   N/A"
        return f"{100.0 * (n_bpcer / eval_live + n_apcer / eval_spoof) / 2:6.2f}%"

    lv_tot = [0, 0, 0, 0, 0, 0]  # n_live, eval_live, bpcer, n_spoof, eval_spoof, apcer
    for name, live_paths, spoof_paths in splits:
        n_live = eval_live = n_bpcer = 0
        n_spoof = eval_spoof = n_apcer = 0
        for p in live_paths:
            n_live += 1
            s = liveness_score(p)
            if s is None:
                continue
            eval_live += 1
            if s >= args.tau_live:
                n_bpcer += 1
        for p in spoof_paths:
            n_spoof += 1
            s = liveness_score(p)
            if s is None:
                continue
            eval_spoof += 1
            if s < args.tau_live:
                n_apcer += 1
        lv_tot[0] += n_live; lv_tot[1] += eval_live; lv_tot[2] += n_bpcer
        lv_tot[3] += n_spoof; lv_tot[4] += eval_spoof; lv_tot[5] += n_apcer
        print(f"[LIVENESS-ONLY] {name:<8} live : n={n_live:<4} eval={eval_live:<4} "
              f"gagal_deteksi={n_live - eval_live:<4} -> BPCER {n_bpcer}/{eval_live} = "
              f"{pct(n_bpcer, eval_live)}")
        print(f"[LIVENESS-ONLY] {name:<8} spoof: n={n_spoof:<4} eval={eval_spoof:<4} "
              f"gagal_deteksi={n_spoof - eval_spoof:<4} -> APCER {n_apcer}/{eval_spoof} = "
              f"{pct(n_apcer, eval_spoof)} | ACER = "
              f"{acer_str(n_bpcer, eval_live, n_apcer, eval_spoof)}")
    print(f"[LIVENESS-ONLY] TOTAL    live : n={lv_tot[0]:<4} eval={lv_tot[1]:<4} "
          f"gagal_deteksi={lv_tot[0] - lv_tot[1]:<4} -> BPCER {lv_tot[2]}/{lv_tot[1]} = "
          f"{pct(lv_tot[2], lv_tot[1])}")
    print(f"[LIVENESS-ONLY] TOTAL    spoof: n={lv_tot[3]:<4} eval={lv_tot[4]:<4} "
          f"gagal_deteksi={lv_tot[3] - lv_tot[4]:<4} -> APCER {lv_tot[5]}/{lv_tot[4]} = "
          f"{pct(lv_tot[5], lv_tot[4])} | ACER = "
          f"{acer_str(lv_tot[2], lv_tot[1], lv_tot[5], lv_tot[4])}")
    if not lv_tot[1] or not lv_tot[4]:
        print("[LIVENESS-ONLY] CATATAN: ada kelas tanpa sampel tereksekusi CDCN++ "
              "(semua gagal deteksi / folder kosong) -> metriknya N/A, bukan 0.00%.")
    if any(n != "test" for n in per_split):
        print("[LIVENESS-ONLY] PERINGATAN: TOTAL di atas mencampur split train/val "
              "(model dilatih di sana) -> hanya 'test' yang valid sebagai klaim liveness.")

    tested = audit_pass = gate_reject = 0
    ff_test = [0, 0, 0]   # [n_test, audit_pass, gate_reject] khusus split 'test'
    ff_other = [0, 0, 0]
    print()
    for name, (live_embs, spoof_embs) in per_split.items():
        if not live_embs or not spoof_embs:
            continue
        ref_path, ref_emb, _ = live_embs[0]
        n_test = min(30, len(spoof_embs))
        rows = []
        for path, _, _ in spoof_embs[:n_test]:
            img = load(path)
            audit = pipe.verify(img, ref_emb, tau_live=args.tau_live, tau_face=args.tau_face,
                                audit_mode=True, enforce_resolution=False, min_face_ratio=0.0)
            real = pipe.verify(img, ref_emb, tau_live=args.tau_live, tau_face=args.tau_face,
                               audit_mode=False, enforce_resolution=False, min_face_ratio=0.0)
            rows.append((os.path.basename(path), audit["spoof_score"], audit["cosine_sim"],
                         audit["status"], real["status"]))
        n_pass = sum(1 for r in rows if r[3] == VERIFIED)
        n_rej = sum(1 for r in rows if r[4] == SPOOF_DETECTED)
        audit_pass += n_pass
        gate_reject += n_rej
        tested += n_test
        bucket = ff_test if name == "test" else ff_other
        bucket[0] += n_test; bucket[1] += n_pass; bucket[2] += n_rej
        print(f"[FASTFAIL] {name}: referensi {os.path.basename(ref_path)} | {n_test} sampel spoof "
              f"| tau_live={args.tau_live} tau_face={args.tau_face}")
        print(f"[FASTFAIL] {name}: audit_mode=True -> {n_pass}/{n_test} lolos cosine "
              f"(harus diblokir liveness) | audit_mode=False -> {n_rej}/{n_test} "
              f"ditolak SPOOF_DETECTED")
        print(f"{'file':<30} {'spoof':>7} {'cosine':>8}  {'audit':<14} {'gate':<16}")
        for row in rows[:8]:
            print(f"{row[0][:30]:<30} {row[1]:7.4f} {row[2]:8.4f}  {row[3]:<14} {row[4]:<16}")
        if n_test > 8:
            print(f"... ({n_test - 8} baris lain disembunyikan)")
    if tested:
        print(f"[FASTFAIL] TOTAL: {audit_pass}/{tested} lolos cosine di audit_mode, "
              f"{gate_reject}/{tested} ditolak SPOOF_DETECTED")
        if ff_test[0]:
            print(f"[FASTFAIL] TEST (murni): {ff_test[1]}/{ff_test[0]} lolos cosine, "
                  f"{ff_test[2]}/{ff_test[0]} ditolak SPOOF_DETECTED  <- angka klaim generalisasi")
        if ff_other[0]:
            print(f"[FASTFAIL] LAIN (train/val, {ff_other[0]} sampel): {ff_other[1]} lolos cosine, "
                  f"{ff_other[2]} ditolak SPOOF_DETECTED")
            print("[FASTFAIL] PERINGATAN: split train/val ada di data latih model, jadi "
                  "hasilnya HANYA valid untuk ArcFace pra-latih (embedding), BUKAN klaim "
                  "generalisasi CDCN++.")
    else:
        print("[FASTFAIL] dilewati: tidak ada pasangan live+spoof yang terdeteksi")

    print()
    print(f"[DONE] gagal deteksi: live {total_fail_live}, spoof {total_fail_spoof}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
