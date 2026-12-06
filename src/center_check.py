"""Merkez kestirmesi kontrolü (sonradan): tümör-negatif AUC'yi yalnızca aynı merkezden gelen
slayt çiftleri üzerinden hesaplar ve ITC'yi alt gruplara ayırır.

- birleşik      : bütün (tümör, negatif) çiftleri; OOF
- merkez içi    : yalnızca aynı merkezdeki çiftler (çift sayısıyla ağırlıklı); 'unknown' kendi grubu
- merkez içi*   : 'unknown' merkez hariç
- kaynak içi    : C16 ile C16, C17 ile C17 (merkez sütunundan)
- ITC alt grupları (birleşik, bütün negatiflere karşı): çekirdek yamalı / çekirdeksiz annotasyonlu / annotasyonsuz
Fark satırları: ilk skora göre, merkez ve sınıf içinde tabakalı eşleştirilmiş bootstrap.

Kullanım:
python -m src.center_check --oracle "oracle zor neg" "$R/oracle_hn50/slides.csv" --oracle "oracle" "$R/oracle/slides.csv" \
    --mil ABMIL "$S/auc/p0_abmil_s{k}" --mil "WiKG k=6" "$S/auc/p0_wikg6_s{k}" --out "$R/center_check.txt"
"""
import argparse
import os

import numpy as np
import pandas as pd

from .evaluate import LABEL_NAMES
from .pool_seeds import fast_auc

CLASSES = [(1, "itc"), (2, "micro"), (3, "macro")]


def grouped_auc(v, y, g, c, mask=None):
    """Yalnızca aynı gruptaki (pozitif, negatif) çiftler; çift sayısıyla ağırlıklı AUC."""
    num = den = 0.0
    for gg in np.unique(g):
        pos = (y == c) & (g == gg) & (True if mask is None else mask)
        neg = (y == 0) & (g == gg)
        if pos.sum() and neg.sum():
            w = pos.sum() * neg.sum()
            num += w * fast_auc(v[pos], v[neg])
            den += w
    return num / den if den else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", nargs=2, action="append", default=[], metavar=("AD", "SLIDES_CSV"))
    ap.add_argument("--mil", nargs=2, action="append", default=[], metavar=("AD", "DESEN"))
    ap.add_argument("--oracle-col", default="lr_max")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    sp = pd.read_csv(os.path.join(a.splits_dir, "split0.csv")).set_index("slide")
    info = None
    scores = {}
    for name, path in a.oracle:
        d = pd.read_csv(path).set_index("slide")
        scores[name] = d[a.oracle_col]
        if info is None:
            info = d[["label", "has_ann", "n_core"]]
    for name, pat in a.mil:
        p = pd.concat([pd.read_csv(os.path.join(pat.format(k=k), "preds_test.csv")) for k in range(5)]).set_index("slide")
        scores[name] = 1 - p[f"p_{LABEL_NAMES[0]}"]
    idx = sp.index
    y = sp.label.values
    center = np.array([str(v) for v in sp.center], dtype=object)
    source = np.array(["C16" if v.startswith("C16") else "C17" for v in center], dtype=object)
    known = center != "unknown"
    V = {n: s.reindex(idx).values.astype(float) for n, s in scores.items()}
    # Bütün skorların olduğu ortak slayt kümesi (bir modelde çıkarılmış slayt varsa hepsinden çıkar)
    ok = np.all([~np.isnan(v) for v in V.values()], axis=0)
    if (~ok).sum():
        print(f"ortak kümede olmayan {(~ok).sum()} slayt çıkarıldı: {list(idx[~ok])}")
    idx, y, center, source, known = idx[ok], y[ok], center[ok], source[ok], known[ok]
    V = {n: v[ok] for n, v in V.items()}
    if info is not None:
        info = info.reindex(idx)  # ortak küme
        ann = info.has_ann.fillna(False).astype(bool).values
        core = (info.n_core.fillna(0) > 0).values
    else:
        ann = core = np.zeros(len(idx), bool)

    def metrics(v, c):
        out = {"birleşik": fast_auc(v[y == c], v[y == 0]),
               "merkez içi": grouped_auc(v, y, center, c),
               "merkez içi*": grouped_auc(v, y, np.where(known, center, "x"), c, known),
               "kaynak içi": grouped_auc(v, y, source, c)}
        if c == 1:
            for t, m in [("çekirdekli", core), ("çekirdeksiz", ann & ~core), ("annotasyonsuz", ~ann)]:
                pos = (y == 1) & m
                out[t] = fast_auc(v[pos], v[y == 0]) if pos.sum() else np.nan
        return out

    lines = ["Merkez kontrolü (sonradan). * = 'unknown' merkez hariç. ITC alt grupları birleşik, bütün negatiflere karşı.", ""]
    n_itc = {"çekirdekli": int(((y == 1) & core).sum()), "çekirdeksiz": int(((y == 1) & ann & ~core).sum()),
             "annotasyonsuz": int(((y == 1) & ~ann).sum())}
    lines.append(f"ITC n: toplam {int((y == 1).sum())} | " + " | ".join(f"{k} {v}" for k, v in n_itc.items()))
    lines.append("merkez başına ITC/negatif: " + ", ".join(
        f"{g} {int(((y == 1) & (center == g)).sum())}/{int(((y == 0) & (center == g)).sum())}" for g in np.unique(center)))
    names = list(V)
    for c, cn in CLASSES:
        res = {n: metrics(V[n], c) for n in names}
        cols = list(res[names[0]])
        lines += ["", f"[{cn}]", f"{'':18s}" + "".join(f"{k:>15s}" for k in cols)]
        for n in names:
            lines.append(f"{n:18s}" + "".join(f"{res[n][k]:15.3f}" for k in cols))
        # Fark: her skor - ilk skor, merkez ve sınıf içinde tabakalı eşleştirilmiş bootstrap
        base = names[0]
        strata = [np.where((y == cc) & (center == g))[0] for cc in (0, c) for g in np.unique(center)]
        strata = [s for s in strata if len(s)]
        boots = {n: [] for n in names[1:]}
        for _ in range(a.n_boot):
            ii = np.concatenate([rng.choice(s, len(s)) for s in strata])
            yy, gg = y[ii], center[ii]
            b0 = grouped_auc(V[base][ii], yy, gg, c)
            for n in names[1:]:
                boots[n].append(grouped_auc(V[n][ii], yy, gg, c) - b0)
        for n in names[1:]:
            lo, hi = np.nanpercentile(boots[n], [2.5, 97.5])
            lines.append(f"  merkez içi fark {n} − {base}: {res[n]['merkez içi'] - res[base]['merkez içi']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
