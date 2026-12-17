"""P15: hasta düzeyinde pN evresi (CAMELYON17 hastaları). Öngörü ve karar kuralı: docs/predictions.md P15.

Gerçek pN, Camelyon+ slayt etiketlerinden CAMELYON17 kurallarıyla türetilir; tahmini pN aynı kurallarla slayt
tahminlerinden (her slayt kendi test katında; hasta gruplu bölünme sayesinde bir hastanın bütün nodları aynı katta).
Yalnızca 5 nodunun hepsi veride olan hastalar (170). Resmi CAMELYON17 pN etiketleri kullanılmaz.

pN kuralı (pozitif nod = mikro ya da makro; ITC pozitif sayılmaz):
  pN0      hiçbir nodda tümör yok          pN0(i+)  yalnızca ITC
  pN1mi    mikro var, makro yok            pN1      1–3 pozitif nod, en az biri makro
  pN2      4–9 pozitif nod, en az biri makro (5 nodda 4–5)

Kollar: ABMIL (auc epoch'u, argmax), A1 ve A3 (iki aşamalı, stage_gate slides.csv), varsa ABMIL-Σ (P14).
Ölçüler: kuadratik ağırlıklı kappa (CAMELYON17'nin resmi ölçüsü), doğruluk, pN1mi↔pN1 karışma sayısı.
Belirsizlik: hasta bootstrap'ı (eşleştirilmiş).

Kullanım (Colab, repo kökünden): python -m src.pn_stage --results "$R" --out "$R/p15_pn.txt"
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .p13_eval import PATTERNS, TWOSTAGE, load_arm, patient_of, run_done
from .robust import arm_probs
from .stage_gate import P_COLS

PN = ["pN0", "pN0(i+)", "pN1mi", "pN1", "pN2"]
SIG = lambda s: "p14_abmilsig_s{k}" + f"_seed{s}"  # noqa: E731


def pn_of(labels):
    labels = np.asarray(labels)
    pos = int((labels >= 2).sum())
    if pos == 0:
        return 1 if (labels == 1).any() else 0
    if not (labels == 3).any():
        return 2
    return 3 if pos <= 3 else 4


def patient_table(slides, y_true, preds, n_nodes=5):
    """slides: slayt adları; preds: {kol: slayt başına sınıf}. Döner: hasta listesi, gerçek pN, {kol: tahmini pN}."""
    df = pd.DataFrame({"slide": slides, "y": y_true, **preds})
    df = df[df.slide.str.contains("_node_")].assign(pat=lambda d: d.slide.map(patient_of))
    g = df.groupby("pat")
    full = [p for p, d in g if len(d) >= n_nodes]
    t = np.array([pn_of(g.get_group(p).y.values) for p in full], dtype=int)
    est = {n: np.array([pn_of(g.get_group(p)[n].values) for p in full], dtype=int) for n in preds}
    return full, t, est


def scores(t, e):
    cm = np.zeros((5, 5), int)
    np.add.at(cm, (t, e), 1)
    return {"qwk": cohen_kappa_score(t, e, weights="quadratic", labels=list(range(5))),
            "acc": float((t == e).mean()), "mi_ma": int(cm[2, 3] + cm[3, 2]), "cm": cm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-nodes", type=int, default=5, help="yalnızca sınama için; P15 = 5")
    a = ap.parse_args()
    R = a.results
    L, S = ["P15 hasta düzeyinde pN (CAMELYON17, 5 nodu tam hastalar)", ""], {}
    for s in a.seeds:
        if not run_done(R, PATTERNS["ABMIL"](s)) or not os.path.exists(os.path.join(R, TWOSTAGE[s], "slides.csv")):
            L.append(f"seed {s}: ABMIL ya da iki aşamalı çıktı eksik, atlandı")
            continue
        ab, _ = load_arm(R, PATTERNS["ABMIL"](s))
        T, P = arm_probs(pd.read_csv(os.path.join(R, TWOSTAGE[s], "slides.csv")))
        idx = T.index
        preds = {"ABMIL": ab.loc[idx, P_COLS].values.argmax(1), "A1": P["A1"].argmax(1), "A3": P["A3"].argmax(1)}
        if run_done(R, SIG(s)):
            sg, _ = load_arm(R, SIG(s))
            preds["ABMIL-Σ"] = sg.loc[idx, P_COLS].values.argmax(1)
        full, t, est = patient_table(idx.values, T.label.values.astype(int), preds, a.min_nodes)
        if len(full) < 10:
            L.append(f"seed {s}: 5 nodu tam hasta {len(full)}, atlandı")
            continue
        sc = {n: scores(t, e) for n, e in est.items()}
        rng = np.random.default_rng(1)
        pairs = [(x, "ABMIL") for x in ("A3", "A1", "ABMIL-Σ") if x in est] + ([("A3", "ABMIL-Σ")] if "ABMIL-Σ" in est else [])
        bq, bc = {pq: [] for pq in pairs}, {pq: [] for pq in pairs}
        for _ in range(a.n_boot):
            i = rng.integers(0, len(t), len(t))
            for pq in pairs:
                s0, s1 = scores(t[i], est[pq[0]][i]), scores(t[i], est[pq[1]][i])
                bq[pq].append(s0["qwk"] - s1["qwk"])
                bc[pq].append(s0["mi_ma"] - s1["mi_ma"])
        S[s] = {"sc": sc, "ci": {pq: (np.percentile(bq[pq], [2.5, 97.5]), np.percentile(bc[pq], [2.5, 97.5])) for pq in pairs}}
        L.append(f"=== seed {s} | hasta {len(full)} | gerçek pN dağılımı: "
                 + ", ".join(f"{PN[j]} {int((t == j).sum())}" for j in range(5)))
        L.append(f"{'kol':10s}{'QWK':>7s}{'doğruluk':>10s}{'pN1mi<->pN1':>13s}")
        for n, r in sc.items():
            L.append(f"{n:10s}{r['qwk']:7.3f}{r['acc']:10.3f}{r['mi_ma']:13d}")
        for pq in pairs:
            (ql, qh), (cl, ch) = S[s]["ci"][pq]
            L.append(f"  {pq[0]} − {pq[1]}: QWK {sc[pq[0]]['qwk'] - sc[pq[1]]['qwk']:+.3f} [{ql:+.3f}, {qh:+.3f}], "
                     f"pN1mi↔pN1 karışma {sc[pq[0]]['mi_ma'] - sc[pq[1]]['mi_ma']:+d} [{cl:+.0f}, {ch:+.0f}]")
        L.append("  karışıklık matrisi A3 (satır gerçek, sütun tahmin; " + " ".join(PN) + "):")
        L += ["    " + " ".join(f"{v:4d}" for v in row) for row in sc["A3"]["cm"]]
        L.append("")
    done = [s for s in S]
    if len(done) == 3:
        red = [s for s in done if S[s]["sc"]["ABMIL"]["mi_ma"] > 0 and
               S[s]["sc"]["A3"]["mi_ma"] <= 0.7 * S[s]["sc"]["ABMIL"]["mi_ma"]]
        qwk_ok = [s for s in done if S[s]["ci"][("A3", "ABMIL")][0][0] > 0]
        dq = np.mean([S[s]["sc"]["A3"]["qwk"] - S[s]["sc"]["ABMIL"]["qwk"] for s in done])
        L += ["=" * 90, "P15 kararı",
              f"  pN1mi↔pN1 karışması A3'te ABMIL'e göre en az %30 az: {len(red)}/3 -> "
              + ("bildiride klinik karşılık paragrafı (hasta düzeyi)" if len(red) >= 2 else "pN yalnızca sınırlılıklarda anılır"),
              f"  Öngörü 1 (karışma ≥ %30 azalır, ≥2/3): {'tuttu' if len(red) >= 2 else 'tutmadı'}",
              f"  Öngörü 2 (QWK artışı küçük, ortalama < +0,03; ölçülen {dq:+.3f}): {'tuttu' if dq < 0.03 else 'tutmadı'}",
              f"  (bilgi) A3 − ABMIL QWK alt sınırı > 0: {len(qwk_ok)}/3"]
    else:
        L.append(f"Üç seed tamam değil ({len(done)}/3); karar verilmez.")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
