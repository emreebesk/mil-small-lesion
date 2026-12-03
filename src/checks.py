"""Mevcut koşular üzerinde ek kontroller (GPU gerekmez).

1) Seçilen epoch'lar: her koşunun metrics.json'daki best_epoch değeri.
2) ITC karar metrikleri (sonradan kontrol, öngörü değil): argmax ile ITC precision/recall/F1,
   ITC'ye karşı diğerleri (OvR) AUC ve ITC slaytlarının hangi sınıfa atandığı.
   RLT (ICLR 2027 başvurusu) ve Dual-HGNet (CVPR 2026) ITC'yi argmax F1 ile raporluyor;
   bizim ana metriğimiz eşiksiz tümör-negatif AUC. İkisini aynı tahminlerde yan yana koyar.
3) Kat içi AUC: her test katının AUC'si kendi modeliyle hesaplanır, katların ortalaması alınır.
   Katları birleştirmek (OOF) farklı modellerin kalibrasyonunu karıştırır; bu ölçüm karıştırmaz.
4) Yama sayısı <= --max-n olan slaytlar: eğitimde en fazla 12.000 yama kullanıldı; testte bütün
   yamalar. Yoğunluk farkı olmayan alt kümede de fark sürüyor mu?

Bootstrap: sınıf içinde (ve 3'te kat içinde) tabakalı, tüm modeller için aynı örnekler; farklar
ilk modele (referans) göre eşleştirilmiş.

Örnek (Colab):
python -m src.checks \
  --model ABMIL "{R}/abmil_s{k}" "{R}/abmil_s{k}_seed1" "{R}/abmil_s{k}_seed2" \
  --model "WiKG k=6" "{R}/wikg_s{k}" "{R}/wikg_s{k}_seed1" "{R}/wikg_s{k}_seed2" \
  --counts "{R}/patch_counts.csv" --feat-dir /content/feats
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from .evaluate import LABEL_NAMES
from .pool import load_oof
from .pool_seeds import fast_auc

PCOLS = [f"p_{n}" for n in LABEL_NAMES]
CLASSES = [(1, "itc"), (2, "micro"), (3, "macro")]


def patch_counts(path: str, feat_dir: str | None) -> pd.Series:
    if os.path.exists(path):
        return pd.read_csv(path).set_index("slide")["n_patches"]
    if not feat_dir:
        raise FileNotFoundError(f"{path} yok; --feat-dir verilirse öznitelik dosyalarından hesaplanır")
    import h5py
    import torch
    from .dataset import index_features, load_features
    rows = []
    for slide, f in sorted(index_features(feat_dir).items()):
        if f.endswith(".h5"):
            with h5py.File(f, "r") as h:
                key = next(k for k in ("features", "feats", "feature", "x") if k in h)
                shape = h[key].shape
            n = shape[-2] if len(shape) == 3 else shape[0]
        else:
            n = load_features(f).shape[0]
        rows.append({"slide": slide, "n_patches": int(n)})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"yama sayıları kaydedildi: {path} ({len(df)} slayt)")
    return df.set_index("slide")["n_patches"]


def best_epochs(models: dict, splits) -> pd.DataFrame:
    rows = []
    for name, patterns in models.items():
        for p in patterns:
            for k in splits:
                f = os.path.join(p.format(k=k), "metrics.json")
                if os.path.exists(f):
                    rows.append({"model": name, "run": os.path.basename(p), "split": k,
                                 "best_epoch": json.load(open(f)).get("best_epoch")})
    return pd.DataFrame(rows)


def itc_decision(df: pd.DataFrame) -> dict:
    y = df["label"].values
    prob = df[PCOLS].values
    pred = prob.argmax(1)
    is_itc, pred_itc = y == 1, pred == 1
    row = {
        "itc_precision": precision_score(is_itc, pred_itc, zero_division=0),
        "itc_recall": recall_score(is_itc, pred_itc, zero_division=0),
        "itc_f1": f1_score(is_itc, pred_itc, zero_division=0),
        "itc_ovr_auc": fast_auc(prob[is_itc, 1], prob[~is_itc, 1]),
        "macro_f1": f1_score(y, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0),
        "n_pred_itc": int(pred_itc.sum()),
    }
    for c, n in enumerate(LABEL_NAMES):
        row[f"itc_as_{n}"] = int((pred[is_itc] == c).sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", action="append", required=True, metavar=("AD", "KALIP"))
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--counts", required=True, help="slide,n_patches CSV; yoksa --feat-dir'den üretilir")
    ap.add_argument("--feat-dir", default=None)
    ap.add_argument("--max-n", type=int, default=12000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="sonuç CSV önekini buraya yazar")
    a = ap.parse_args()
    pd.set_option("display.width", 200)

    models = {m[0]: m[1:] for m in a.model}
    names = list(models)

    # --- 1) seçilen epoch'lar
    be = best_epochs(models, a.splits)
    if len(be):
        print("== 1) Seçilen epoch'lar (val macro-F1 kuralı)")
        print(be.pivot_table(index=["model", "run"], columns="split", values="best_epoch").to_string())

    # tahminleri yükle, slayt sırasını hizala
    runs, ref_index, y, split = {}, None, None, None
    for name, patterns in models.items():
        runs[name] = []
        for p in patterns:
            df = load_oof(p, a.splits).set_index("slide")
            if ref_index is None:
                ref_index, y, split = df.index, df["label"].values, df["split"].values
            df = df.loc[ref_index]
            assert (df["label"].values == y).all()
            runs[name].append(df)

    # --- 2) ITC karar metrikleri (seed başına hesap, ortalama)
    print("\n== 2) ITC karar metrikleri (argmax; seed ortalaması) — sonradan kontrol")
    rows = []
    for name in names:
        per = pd.DataFrame([itc_decision(d.reset_index()) for d in runs[name]])
        row = {"model": name, "n_seed": len(per), **per.mean().round(3).to_dict()}
        row["itc_f1_seedler"] = ", ".join(f"{v:.2f}" for v in per["itc_f1"])
        rows.append(row)
    dec = pd.DataFrame(rows)
    print(dec.to_string(index=False))
    print(f"  (ITC slayt sayısı: {(y == 1).sum()}; itc_as_* = ITC slaytlarının argmax ile atandığı sınıf)")

    # --- 3) kat içi AUC ve 4) yama sayısı alt kümesi, ortak bootstrap
    counts = patch_counts(a.counts, a.feat_dir)
    missing = [s for s in ref_index if s not in counts.index]
    assert not missing, f"yama sayısı eksik: {missing[:3]}"
    n_patch = counts.loc[ref_index].values
    small = n_patch <= a.max_n

    scores = {n: [1 - d["p_negative"].values for d in runs[n]] for n in names}
    folds = sorted(set(split))

    def within_fold(name, k, idx_by_fold):
        vals = []
        for s in scores[name]:
            per_fold = [fast_auc(s[pos], s[neg]) for neg, pos in idx_by_fold[k] if len(pos) and len(neg)]
            vals.append(np.mean(per_fold))
        return np.mean(vals)

    def subset_auc(name, k, neg, pos):
        return np.mean([fast_auc(s[pos], s[neg]) for s in scores[name]])

    base_wf = {k: [(np.where((split == f) & (y == 0))[0], np.where((split == f) & (y == k))[0]) for f in folds]
               for k, _ in CLASSES}
    base_sm = {k: (np.where(small & (y == 0))[0], np.where(small & (y == k))[0]) for k, _ in CLASSES}

    rng = np.random.default_rng(a.seed)
    boot_wf = {n: {c: np.empty(a.n_boot) for _, c in CLASSES} for n in names}
    boot_sm = {n: {c: np.empty(a.n_boot) for _, c in CLASSES} for n in names}
    for b in range(a.n_boot):
        wf_b = {k: [(rng.choice(neg, len(neg)), rng.choice(pos, len(pos)) if len(pos) else pos)
                    for neg, pos in base_wf[k]] for k, _ in CLASSES}
        sm_b = {k: (rng.choice(neg, len(neg)), rng.choice(pos, len(pos))) for k, (neg, pos) in base_sm.items()}
        for n in names:
            for k, c in CLASSES:
                boot_wf[n][c][b] = within_fold(n, k, wf_b)
                boot_sm[n][c][b] = subset_auc(n, k, *sm_b[k])

    def report(title, point_fn, boots):
        print(f"\n== {title}")
        out = []
        for k, c in CLASSES:
            print(f"[{c}]")
            for n in names:
                pt = point_fn(n, k)
                lo, hi = np.percentile(boots[n][c], [2.5, 97.5])
                line = f"  {n:16s} {pt:.3f} [{lo:.3f}, {hi:.3f}]"
                row = {"sinif": c, "model": n, "auc": pt, "lo": lo, "hi": hi}
                if n != names[0]:
                    d = boots[n][c] - boots[names[0]][c]
                    dpt = pt - point_fn(names[0], k)
                    dlo, dhi = np.percentile(d, [2.5, 97.5])
                    line += f" | fark: {dpt:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
                    row.update({"fark": dpt, "fark_lo": dlo, "fark_hi": dhi})
                print(line)
                out.append(row)
        return pd.DataFrame(out)

    wf = report("3) Kat içi tümör-negatif AUC (katların ortalaması, seed ortalaması)",
                lambda n, k: within_fold(n, k, base_wf), boot_wf)
    sizes = {c: int(len(base_sm[k][1])) for k, c in CLASSES}
    sm = report(f"4) Yama sayısı <= {a.max_n} olan slaytlarda tümör-negatif AUC "
                f"(negatif={len(base_sm[1][0])}, ITC={sizes['itc']}, mikro={sizes['micro']}, makro={sizes['macro']})",
                lambda n, k: subset_auc(n, k, *base_sm[k]), boot_sm)

    if a.out:
        dec.to_csv(f"{a.out}_itc_karar.csv", index=False)
        wf.to_csv(f"{a.out}_kat_ici.csv", index=False)
        sm.to_csv(f"{a.out}_kucuk_slayt.csv", index=False)
        if len(be):
            be.to_csv(f"{a.out}_best_epoch.csv", index=False)
        print(f"\nkaydedildi: {a.out}_*.csv")


if __name__ == "__main__":
    main()
