"""P14 + P15 + P16 koşu akışı (Colab, L4 + Yüksek RAM). docs/predictions.md P14, P15, P16.

Sıra (ucuz ve hızlı sonuç veren adımlar önce; biten adım atlanır, kesilirse aynı komutla devam eder):
  1. P16 (a, b): mevcut stage_gate çıktılarında hasta kümeli bootstrap ve sınıf içi çap ρ (CPU, dakikalar)
  2. P15: hasta düzeyinde pN, ABMIL / A1 / A3 (CPU, dakikalar)
  3. UNI öznitelikleri yoksa Drive'daki zip'ten açılır (~25 dk)
  4. P14: ABMIL-Σ seed 0, 5 bölünme (~1,5–2 sa); ardından ara değerlendirme (karar yok)
  5. P16 (c, d): stage_gate --rule nll ve --rule last, UNI seed 0, 1, 2
  6. P14: ABMIL-Σ seed 1 ve 2; ara değerlendirme
  7. Tam raporlar: p14_rapor.txt, p15_pn.txt (ABMIL-Σ ile), p16_rapor.txt
  8. (--diag) P13 kanıt yayılımı tanısı

Kullanım (Colab, repo kökünden): python -u -m src.p14_run [--diag] [--dry-run]
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

from .p11_p12 import ensure_feats
from .run_seeds import argv_from

T0 = time.time()
UNI_RUNS = {0: "p9uni_abmil_s{k}", 1: "p9uni_abmil_s{k}_seed1", 2: "p9uni_abmil_s{k}_seed2"}
GATES = [("UNI s0", "p12_uni_s0"), ("UNI s1", "p11_uni_s1"), ("UNI s2", "p11_uni_s2"), ("CONCH s2", "p11_conch_s2")]


def say(msg):
    print(f"\n[{(time.time() - T0) / 60:6.1f} dk] {msg}", flush=True)


def sh(cmd, dry, check=True):
    say(cmd)
    if not dry:
        subprocess.run(cmd, shell=True, check=check)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/content/drive/MyDrive/camelyonplus/results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--diag", action="store_true", help="sonda P13 kanıt yayılımı tanısı")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    R, dry = a.results, a.dry_run
    py = sys.executable
    runs = " ".join(f'--run "{n}" "{R}/{d}"' for n, d in GATES)
    alt = " ".join(f'--alt {r} "UNI s{s}" "{R}/p16_{r}_uni_s{s}"' for r in ("nll", "last") for s in (0, 1, 2))

    # 1-2: CPU adımları
    sh(f'{py} -m src.robust {runs} --out "{R}/p16_ab.txt"', dry, check=False)
    sh(f'{py} -m src.pn_stage --results "{R}" --out "{R}/p15_pn_ara.txt"', dry, check=False)

    # 3: öznitelikler
    f_uni = json.load(open(f"{R}/p9uni_abmil_s0/config.json"))["feat_dir"]
    ensure_feats("UNI", f_uni, os.path.join(os.path.dirname(R.rstrip("/")), "UNI.zip"), dry)
    from . import train

    def train_sig(s):
        for k in range(5):
            out = os.path.join(R, f"p14_abmilsig_s{k}_seed{s}")
            if all(os.path.exists(os.path.join(out, f)) for f in ("metrics.json", "rule_epochs.json")):
                say(f"[atlandı] ABMIL-Σ seed {s} bölünme {k}")
                continue
            cfg = json.load(open(os.path.join(R, f"p9uni_abmil_s{k}", "config.json")))
            av = argv_from(cfg, s, out, f_uni, "abmil_sig")
            say(f"ABMIL-Σ seed {s} bölünme {k}: python -m src.train {' '.join(av)}")
            if dry:
                continue
            sys.argv = ["src.train"] + av
            train.main()
        sh(f'{py} -m src.p14_eval --results "{R}" --seeds {" ".join(map(str, a.seeds))} --out "{R}/p14_ara.txt"', dry, check=False)

    # 4: ABMIL-Σ seed 0
    if 0 in a.seeds:
        train_sig(0)

    # 5: nll ve last kapıları (alt süreç; önce eğitim önbelleği boşaltılır, kapı öznitelikleri kendisi okur)
    from . import dataset
    dataset._CACHE.clear()
    gc.collect()
    for rule in ("nll", "last"):
        for s in (0, 1, 2):
            out = f"{R}/p16_{rule}_uni_s{s}"
            if os.path.exists(f"{out}/slides.csv"):
                say(f"[atlandı] {rule} kapısı seed {s}")
                continue
            miss = [k for k in range(5) if not os.path.exists(os.path.join(R, UNI_RUNS[s].format(k=k), f"ckpt_{rule}.pt"))]
            if miss:
                say(f"{rule} kapısı seed {s}: ckpt_{rule}.pt eksik (bölünme {miss}), atlandı")
                continue
            sh(f'{py} -m src.stage_gate --feat-dir "{f_uni}" --runs "{R}/{UNI_RUNS[s]}" --rule {rule} --out "{out}"', dry, check=False)

    # 6: ABMIL-Σ seed 1, 2
    for s in a.seeds:
        if s != 0:
            train_sig(s)

    # 7: tam raporlar
    sh(f'{py} -m src.p14_eval --results "{R}" --out "{R}/p14_rapor.txt"', dry, check=False)
    sh(f'{py} -m src.pn_stage --results "{R}" --out "{R}/p15_pn.txt"', dry, check=False)
    sh(f'{py} -m src.robust {runs} {alt} --out "{R}/p16_rapor.txt"', dry, check=False)

    # 8: isteğe bağlı tanı
    if a.diag:
        sh(f'{py} -m src.p13_diag --results "{R}" --feat-dir "{f_uni}" --out "{R}/p13_tani2.txt"', dry, check=False)
    say(f"tamam. Raporlar: {R}/p14_rapor.txt, p15_pn.txt, p16_rapor.txt")


if __name__ == "__main__":
    main()
