"""P13 koşu akışı (Colab). docs/predictions.md P13.

Sıra: UNI öznitelikleri yoksa Drive'daki zip'ten açılır; sonra seed seed: E2E-G (sizemil_g) ve E2E-S (sizemil_s),
5 bölünme, P9 ayarlarıyla (taban: p9uni_abmil_s{k}/config.json; yalnızca model, seed, çıktı değişir). Her seed
bitince ara değerlendirme basılır (karar yok); üç seed bitince kanıt çapı ρ ile birlikte tam rapor yazılır.
Bütün eğitimler tek süreçte koşar, öznitelikler bir kez okunur. Biten koşu atlanır; kesilirse aynı komutla devam eder.

Kullanım (Colab, repo kökünden): python -u -m src.p13_run [--seeds 0 1 2]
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
VARIANTS = (("sizemil_g", "p13_sizeg_s{k}_seed{s}"), ("sizemil_s", "p13_sizes_s{k}_seed{s}"))


def say(msg):
    print(f"\n[{(time.time() - T0) / 60:6.1f} dk] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/content/drive/MyDrive/camelyonplus/results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    R = a.results
    f_uni = json.load(open(f"{R}/p9uni_abmil_s0/config.json"))["feat_dir"]
    ensure_feats("UNI", f_uni, os.path.join(os.path.dirname(R.rstrip("/")), "UNI.zip"), a.dry_run)
    from . import dataset, train
    for s in a.seeds:
        for model, pat in VARIANTS:
            for k in range(5):
                out = os.path.join(R, pat.format(k=k, s=s))
                if all(os.path.exists(os.path.join(out, f)) for f in ("metrics.json", "rule_epochs.json")):
                    say(f"[atlandı] {model} seed {s} bölünme {k}")
                    continue
                cfg = json.load(open(os.path.join(R, f"p9uni_abmil_s{k}", "config.json")))
                av = argv_from(cfg, s, out, f_uni, model)
                say(f"{model} seed {s} bölünme {k}: python -m src.train {' '.join(av)}")
                if a.dry_run:
                    continue
                sys.argv = ["src.train"] + av
                train.main()
        say(f"seed {s} bitti, ara değerlendirme (karar yok)")
        if not a.dry_run:
            subprocess.run([sys.executable, "-m", "src.p13_eval", "--results", R, "--seeds", *map(str, a.seeds),
                            "--out", os.path.join(R, "p13_ara.txt")], check=False)
    if a.dry_run:
        return
    dataset._CACHE.clear()
    gc.collect()
    say("tam rapor: üç seed, kanıt çapı ρ ile")
    subprocess.run([sys.executable, "-m", "src.p13_eval", "--results", R, "--seeds", "0", "1", "2",
                    "--feat-dir", f_uni, "--out", os.path.join(R, "p13_rapor.txt")], check=True)
    say(f"tamam. Rapor: {R}/p13_rapor.txt")


if __name__ == "__main__":
    main()
