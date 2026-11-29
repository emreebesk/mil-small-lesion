"""Katlar dışı (out-of-fold) birleştirme ve bootstrap güven aralıkları.

5 bölünmenin test katları birbiriyle örtüşmüyor: her slayt tam bir kez test ediliyor.
Tüm test tahminlerini birleştirince 54 ITC'nin hepsi tek bir değerlendirmeye giriyor.

Örnek:
python -m src.pool "/content/drive/MyDrive/camelyonplus/results/abmil_s{k}" --splits 0 1 2 3 4
python -m src.pool ".../abmil_s{k}" ".../wikg_s{k}"   # iki model: eşleştirilmiş fark ve GA
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .evaluate import LABEL_NAMES, compute_metrics, format_metrics

PCOLS = [f"p_{n}" for n in LABEL_NAMES]


def load_oof(pattern: str, splits) -> pd.DataFrame:
    dfs = []
    for k in splits:
        path = os.path.join(pattern.format(k=k), "preds_test.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        dfs.append(pd.read_csv(path).assign(split=k))
    df = pd.concat(dfs, ignore_index=True)
    assert df["slide"].is_unique, "Bir slayt birden fazla test katında: bölünmeler örtüşüyor!"
    return df


def auc_vs_neg(y, tumor_score, k):
    mask = (y == 0) | (y == k)
    return roc_auc_score(y[mask] == k, tumor_score[mask])


def bootstrap(dfs: list, n_boot: int = 2000, seed: int = 0) -> dict:
    """Sınıf içinde tabakalı bootstrap. Birden fazla model verilirse aynı örneklerle (eşleştirilmiş) çeker."""
    rng = np.random.default_rng(seed)
    base = dfs[0].set_index("slide")
    aligned = [d.set_index("slide").loc[base.index] for d in dfs]
    y = base["label"].values
    by_class = [np.where(y == c)[0] for c in range(len(LABEL_NAMES))]
    out = {}
    for k, n in [(1, "itc"), (2, "micro"), (3, "macro")]:
        vals = np.empty((n_boot, len(aligned)))
        for b in range(n_boot):
            idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by_class])
            for j, d in enumerate(aligned):
                vals[b, j] = auc_vs_neg(y[idx], 1 - d["p_negative"].values[idx], k)
        out[n] = vals
    return out


def ci(v):
    return f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+", help="sonuç klasörü kalıbı, {k} bölünme numarası")
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    dfs = [load_oof(p, a.splits) for p in a.patterns]
    for p, d in zip(a.patterns, dfs):
        counts = d["label"].value_counts().sort_index().tolist()
        print(f"\n== {p} | slayt={len(d)} | sınıf sayıları (N/ITC/Mi/Ma)={counts}")
        print(format_metrics(compute_metrics(d["label"], d[PCOLS].values)))

    boots = bootstrap(dfs, a.n_boot)
    print("\nTümör-negatif AUC, %95 bootstrap GA:")
    for n, vals in boots.items():
        line = " | ".join(f"model{j}: {np.median(vals[:, j]):.3f} {ci(vals[:, j])}" for j in range(len(dfs)))
        if len(dfs) == 2:
            diff = vals[:, 1] - vals[:, 0]
            line += f" | fark (model1 - model0): {np.median(diff):+.3f} {ci(diff)}"
        print(f"  {n:6s} {line}")
