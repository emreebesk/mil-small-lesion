"""P11a: bir koşuyu (ör. UNI-ABMIL seed 0) başka seed'lerle, aynı ayarlarla yeniden eğitir.

Ayarlar her bölünmenin taban koşusundaki config.json'dan okunur; yalnızca seed ve çıktı klasörü değişir.
Bütün koşular tek süreçte çalışır: --cache-f16 önbelleği bölünmeler ve seed'ler arasında paylaşılır,
öznitelikler bir kez okunur. Biten koşu (metrics.json ve rule_epochs.json var) atlanır; yarıda kalan koşu
baştan başlar. Böylece hücre kesilirse aynı komutla kaldığı yerden devam eder.

Kullanım (Colab, repo kökünden):
python -m src.run_seeds --base "$R/p9uni_abmil_s{k}" --out "$R/p9uni_abmil_s{k}_seed{s}" --seeds 1 2 --feat-dir /content/f_UNI
"""
import argparse
import json
import os
import sys
import time

VALUE = ["model", "split_csv", "feat_dir", "epochs", "patience", "lr", "wd", "max_patches", "topk", "pool", "chunk",
         "coords", "aux_weight"]
FLAG = ["save_epoch_preds", "cache_f16", "no_mean_mix", "fix_einsum", "ka_scale", "self_gate", "class_weights"]


def argv_from(cfg, seed, out, feat_dir, model=None):
    cfg = {**cfg, "seed": seed, "out": out, "cache_f16": True}
    if model:
        cfg["model"] = model
    if feat_dir:
        cfg["feat_dir"] = feat_dir
    if not cfg.get("save_epoch_preds"):
        raise SystemExit("taban koşu --save-epoch-preds ile eğitilmemiş; ckpt_{kural}.pt üretilmez")
    if not os.path.exists(cfg["split_csv"]):
        cfg["split_csv"] = os.path.join("splits", os.path.basename(cfg["split_csv"]))
    av = []
    for k in VALUE + ["seed", "out"]:
        if cfg.get(k) is not None:
            av += ["--" + k.replace("_", "-"), str(cfg[k])]
    av += ["--" + k.replace("_", "-") for k in FLAG if cfg.get(k)]
    return av


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="taban koşu deseni, {k} = bölünme")
    ap.add_argument("--out", required=True, help="çıktı deseni, {k} = bölünme, {s} = seed")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--feat-dir", default=None, help="config.json'daki yerine bu öznitelik klasörü")
    ap.add_argument("--model", default=None, help="taban koşunun modeli yerine bu model (P13: sizemil_s, sizemil_g)")
    a = ap.parse_args()
    from . import train
    t0 = time.time()
    for s in a.seeds:
        for k in a.splits:
            out = a.out.format(k=k, s=s)
            if all(os.path.exists(os.path.join(out, f)) for f in ("metrics.json", "rule_epochs.json")):
                print(f"[atlandı] seed {s} bölünme {k}: {out} zaten bitmiş", flush=True)
                continue
            cfg = json.load(open(os.path.join(a.base.format(k=k), "config.json")))
            av = argv_from(cfg, s, out, a.feat_dir, a.model)
            print(f"\n[{(time.time() - t0) / 60:6.1f} dk] seed {s} bölünme {k}: python -m src.train {' '.join(av)}", flush=True)
            sys.argv = ["src.train"] + av
            train.main()
    print(f"\nbitti: {(time.time() - t0) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
