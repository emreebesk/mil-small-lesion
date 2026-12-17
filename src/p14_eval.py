"""P14 değerlendirmesi: sayımı koruyan taban (ABMIL-Σ) ile ABMIL ve iki aşamalı A3. docs/predictions.md P14.

Her model kendi `auc` epoch'unda; ölçüler ve hasta kümeli bootstrap P13 ile aynı (src/p13_eval).
Üç seed tamam değilse ara sonuç basılır, karar verilmez.

Kullanım (Colab, repo kökünden): python -m src.p14_eval --results "$R" --out "$R/p14_rapor.txt"
"""
import argparse
import os

import numpy as np

from .p13_eval import PATTERNS, TWOSTAGE, bootstrap, load_arm, metrics, run_done, twostage_a3
from .pn_stage import SIG
from .stage_gate import P_COLS, confusion, f1s, fold_auc, mm_auc

PAIRS = [("ABMIL-Σ", "ABMIL"), ("A3", "ABMIL-Σ"), ("A3", "ABMIL")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = a.results
    L, S = [], {}
    for s in a.seeds:
        if not (run_done(R, PATTERNS["ABMIL"](s)) and run_done(R, SIG(s))):
            L.append(f"seed {s}: ABMIL-Σ ya da ABMIL eksik, atlandı")
            continue
        ab, e0 = load_arm(R, PATTERNS["ABMIL"](s))
        sg, e1 = load_arm(R, SIG(s))
        idx = ab.index
        y, f = ab.label.values.astype(int), ab.fold.values.astype(int)
        P = {"ABMIL": ab.loc[idx, P_COLS].values.astype(float), "ABMIL-Σ": sg.loc[idx, P_COLS].values.astype(float)}
        ts = os.path.join(R, TWOSTAGE.get(s, ""))
        if os.path.exists(os.path.join(ts, "slides.csv")):
            P["A3"] = twostage_a3(ts).loc[idx, P_COLS].values.astype(float)
        res = {n: metrics(p, y, f) for n, p in P.items()}
        pairs = [pq for pq in PAIRS if pq[0] in P and pq[1] in P]
        pred = {n: p.argmax(1) for n, p in P.items()}
        b = {pq: {"f1": [], "mm": [], "itc": []} for pq in pairs}
        for ii in bootstrap(None, y, f, idx.values, a.n_boot, "hasta"):
            yy, ff = y[ii], f[ii]
            for pq in pairs:
                m = [f1s(confusion(yy, pred[n][ii]))[0].mean() for n in pq]
                b[pq]["f1"].append(m[0] - m[1])
                b[pq]["mm"].append(mm_auc(P[pq[0]][ii], yy, ff) - mm_auc(P[pq[1]][ii], yy, ff))
                b[pq]["itc"].append(fold_auc(1 - P[pq[0]][ii][:, 0], yy, ff, 1) - fold_auc(1 - P[pq[1]][ii][:, 0], yy, ff, 1))
        key = {"f1": "macro_f1", "mm": "mm_auc", "itc": "itc_auc"}
        ci = {pq: {m: (res[pq[0]][key[m]] - res[pq[1]][key[m]], *np.percentile(b[pq][m], [2.5, 97.5])) for m in key}
              for pq in pairs}
        S[s] = {"res": res, "ci": ci}
        L += [f"=== seed {s} | test slaytı {len(y)} | auc epoch'ları ABMIL {list(e0.values())}, ABMIL-Σ {list(e1.values())}", "",
              f"{'kol':10s}{'Macro-F1':>9s}{'F1 N/ITC/Mi/Ma':>22s}{'mi-ma AUC':>11s}{'Mi<->Ma':>8s}{'ITC AUC':>9s}"]
        for n, r in res.items():
            L.append(f"{n:10s}{r['macro_f1']:9.3f}{' '.join(f'{v:.2f}' for v in r['f1']):>22s}"
                     f"{r['mm_auc']:11.3f}{r['mm_conf']:8d}{r['itc_auc']:9.3f}")
        L.append("\nFarklar (hasta kümeli bootstrap, %95 GA):")
        for pq in pairs:
            c = ci[pq]
            L.append(f"  {pq[0]} − {pq[1]:8s} Macro-F1 {c['f1'][0]:+.3f} [{c['f1'][1]:+.3f}, {c['f1'][2]:+.3f}]  "
                     f"mi-ma AUC {c['mm'][0]:+.3f} [{c['mm'][1]:+.3f}, {c['mm'][2]:+.3f}]  "
                     f"ITC AUC {c['itc'][0]:+.3f} [{c['itc'][1]:+.3f}, {c['itc'][2]:+.3f}]")
        L.append("")
    full = [s for s in (0, 1, 2) if s in S and all(pq in S[s]["ci"] for pq in PAIRS)]
    L.append("=" * 100)
    if len(full) < 3:
        L.append(f"P14: üç seed tamam değil ({len(full)}/3); ara sonuç, karar verilmez.")
    else:
        def c(s, pq, m):
            return S[s]["ci"][pq][m]
        caus = [s for s in full if c(s, ("ABMIL-Σ", "ABMIL"), "mm")[1] > 0
                and S[s]["res"]["ABMIL-Σ"]["mm_conf"] < S[s]["res"]["ABMIL"]["mm_conf"]]
        a3_win = [s for s in full if c(s, ("A3", "ABMIL-Σ"), "f1")[1] > 0]
        sg_win = [s for s in full if c(s, ("A3", "ABMIL-Σ"), "f1")[2] < 0]
        harm = [s for s in full if c(s, ("ABMIL-Σ", "ABMIL"), "itc")[0] <= -0.02]
        L += ["P14 kararı (hasta kümeli bootstrap)",
              f"  a) Normalizasyonu kaldırmak mikro↔makroyu düzeltiyor mu (ABMIL-Σ − ABMIL mi-ma AUC alt sınır > 0 ve "
              f"karışma azalıyor): {len(caus)}/3 -> "
              + ("bildiride 'softmax nedensel' (müdahale kanıtı)" if len(caus) >= 2 else
                 "'toplamı korumak tek başına yetmiyor; boyut dikkatten açıkça ölçülünce geri geliyor'"),
              f"  b) A3 − ABMIL-Σ Macro-F1 alt sınır > 0: {len(a3_win)}/3; üst sınır < 0: {len(sg_win)}/3 -> "
              + ("A3 bildirinin yöntemi, ABMIL-Σ taban" if len(a3_win) >= 2 else
                 "ana katkı teşhis + nedensellik; A3 yeniden eğitimsiz, mm çıktılı alternatif" if len(sg_win) >= 2 else
                 "A3 ile ABMIL-Σ eşdeğer; A3'ün farkı yeniden eğitimsiz olması ve mm çıktısı"),
              f"  Öngörü 1 (ABMIL-Σ − ABMIL mi-ma AUC alt sınır > 0, ≥2/3): "
              f"{'tuttu' if sum(c(s, ('ABMIL-Σ', 'ABMIL'), 'mm')[1] > 0 for s in full) >= 2 else 'tutmadı'}",
              f"  Öngörü 2 (A3 − ABMIL-Σ Macro-F1 alt sınır > 0, ≥2/3): {'tuttu' if len(a3_win) >= 2 else 'tutmadı'}",
              f"  Öngörü 3 (ABMIL-Σ ITC'de kötü, fark ≤ −0,02, ≥2/3): {'tuttu' if len(harm) >= 2 else 'tutmadı'}"]
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
