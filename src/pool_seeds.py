"""Birden fazla seed ve birden fazla modeli tek bir analizde birleştirir.

Her model için seed başına katlar dışı (OOF) tahminler yüklenir. Bootstrap'in her turunda
aynı slaytlar (sınıf içinde tabakalı) yeniden örneklenir, her seed için AUC hesaplanır ve
seed'lerin ortalaması alınır. Böylece tek bir sayı ve tek bir güven aralığı elde edilir.
Farklar ilk verilen modele (referans) göre, eşleştirilmiş olarak hesaplanır.

Örnek (Colab, R = sonuç klasörü):
python -m src.pool_seeds \
  --model ABMIL      "{R}/abmil_s{k}" "{R}/abmil_s{k}_seed1" "{R}/abmil_s{k}_seed2" \
  --model "WiKG k=6" "{R}/wikg_s{k}"  "{R}/wikg_s{k}_seed1"  "{R}/wikg_s{k}_seed2" \
  --out "{R}/summary_seeds.csv"
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .pool import load_oof

CLASSES = [(1, "itc"), (2, "micro"), (3, "macro")]


def fast_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Mann-Whitney U ile AUC (eşitlikler ortalama rank ile)."""
    s = np.concatenate([pos_scores, neg_scores])
    r = rankdata(s)
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    return (r[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", action="append", required=True,
                    metavar=("AD", "KALIP"), help="model adı ve seed başına bir klasör kalıbı ({k} = bölünme)")
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="özet CSV yolu")
    a = ap.parse_args()

    names = [m[0] for m in a.model]
    runs = {}  # ad -> [seed başına (slayt sırasına hizalanmış) tümör skoru]
    ref_index = None
    y = None
    for m in a.model:
        name, patterns = m[0], m[1:]
        scores = []
        for p in patterns:
            df = load_oof(p, a.splits).set_index("slide")
            if ref_index is None:
                ref_index = df.index
                y = df["label"].values
            df = df.loc[ref_index]
            assert (df["label"].values == y).all(), f"{p}: etiketler referansla uyuşmuyor"
            scores.append(1 - df["p_negative"].values)
        runs[name] = scores
        print(f"{name}: {len(scores)} seed")

    idx_neg = np.where(y == 0)[0]
    idx_cls = {k: np.where(y == k)[0] for k, _ in CLASSES}

    def mean_auc(name, k, neg_idx, pos_idx):
        return np.mean([fast_auc(s[pos_idx], s[neg_idx]) for s in runs[name]])

    # nokta tahminleri
    point = {n: {c: mean_auc(n, k, idx_neg, idx_cls[k]) for k, c in CLASSES} for n in names}
    per_seed = {n: {c: [fast_auc(s[idx_cls[k]], s[idx_neg]) for s in runs[n]] for k, c in CLASSES} for n in names}

    # bootstrap (sınıf içinde tabakalı, tüm modeller ve seed'ler için aynı örnekler)
    rng = np.random.default_rng(a.seed)
    boots = {n: {c: np.empty(a.n_boot) for _, c in CLASSES} for n in names}
    for b in range(a.n_boot):
        neg_b = rng.choice(idx_neg, len(idx_neg), replace=True)
        pos_b = {k: rng.choice(ix, len(ix), replace=True) for k, ix in idx_cls.items()}
        for n in names:
            for k, c in CLASSES:
                boots[n][c][b] = mean_auc(n, k, neg_b, pos_b[k])

    def ci(v):
        return np.percentile(v, 2.5), np.percentile(v, 97.5)

    rows = []
    ref = names[0]
    print(f"\nTümör-negatif AUC (seed ortalaması), %95 bootstrap GA | referans: {ref}")
    for c in [c for _, c in CLASSES]:
        print(f"\n[{c}]")
        for n in names:
            lo, hi = ci(boots[n][c])
            seeds_txt = ", ".join(f"{v:.3f}" for v in per_seed[n][c])
            line = f"  {n:14s} {point[n][c]:.3f} [{lo:.3f}, {hi:.3f}]  (seed'ler: {seeds_txt})"
            row = {"sinif": c, "model": n, "auc": point[n][c], "auc_lo": lo, "auc_hi": hi,
                   "n_seed": len(runs[n]), "seed_auclari": seeds_txt}
            if n != ref:
                d = boots[n][c] - boots[ref][c]
                dlo, dhi = ci(d)
                dpt = point[n][c] - point[ref][c]
                line += f" | fark: {dpt:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
                row.update({"fark_ref": dpt, "fark_lo": dlo, "fark_hi": dhi})
            print(line)
            rows.append(row)

    if a.out:
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"\nözet kaydedildi: {a.out}")


if __name__ == "__main__":
    main()
