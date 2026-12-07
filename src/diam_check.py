"""P11c: dikkatten / oracle'dan çıkan lezyon çapı, XML'den ölçülen gerçek çapı izliyor mu?

Girdi: stage_gate'in slides.csv'si (test rolündeki satırlar; her slayt bir kez) ve meta/lesion_stats.csv
(annotasyonlu tümörlü slaytlar, largest_focus_mm = en büyük odağın uzun kenarı, XML poligonlarından).
Çıktı: Spearman ρ (bütün annotasyonlu tümörlü slaytlar; yalnızca mikro+makro), yalnızca çapla mikro-makro AUC
(kat içi), sınıf başına medyan tahmini çap.

Kullanım: python -m src.diam_check --slides "$R/p10/slides.csv" --out "$R/p11_diam.txt"
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .pool_seeds import fast_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", required=True)
    ap.add_argument("--lesions", default="meta/lesion_stats.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = pd.read_csv(a.slides)
    d = d[d.role == "test"].merge(pd.read_csv(a.lesions)[["slide", "largest_focus_mm"]], on="slide", how="left")
    t = d[(d.label > 0) & d.largest_focus_mm.notna()]
    mm = t[t.label >= 2]
    L = [f"Tahmini çap ile XML en büyük odak çapı | annotasyonlu tümörlü test slaytı {len(t)} "
         f"(ITC {int((t.label == 1).sum())}, mikro {int((t.label == 2).sum())}, makro {int((t.label == 3).sum())})", "",
         f"{'skorlayıcı':12s}{'ρ (hepsi)':>11s}{'ρ (mi+ma)':>11s}{'mi-ma AUC':>11s}   medyan tahmini çap mm (ITC / mikro / makro)"]
    for sc in ("oracle", "attn", "inst"):
        c = f"{sc}_diam"
        if c not in d:
            continue
        r_all = spearmanr(t[c], t.largest_focus_mm).statistic
        r_mm = spearmanr(mm[c], mm.largest_focus_mm).statistic
        auc = np.mean([fast_auc(mm[c][(mm.label == 3) & (mm.fold == k)].values, mm[c][(mm.label == 2) & (mm.fold == k)].values)
                       for k in range(5)])
        med = " / ".join(f"{t[c][t.label == l].median():.2f}" for l in (1, 2, 3))
        L.append(f"{sc:12s}{r_all:11.3f}{r_mm:11.3f}{auc:11.3f}   {med}")
    L.append(f"\ngerçek çap medyanı (ITC / mikro / makro): " +
             " / ".join(f"{t.largest_focus_mm[t.label == l].median():.2f}" for l in (1, 2, 3)))
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
