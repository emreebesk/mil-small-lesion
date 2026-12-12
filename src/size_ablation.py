"""P12 — boyut sinyali sayımdan mı, geometriden mi geliyor; dikkat tümörde ne kadar toplanıyor; çapraz uydurma
kırılımı. Sonda P11 ve P12 karar kuralları uygulanır. Öngörü ve karar kuralı: docs/predictions.md (P11, P12).

Girdi: stage_gate'in çıktı klasörleri (slides.csv; varsa diffs.csv). GPU gerekmez, öznitelik okumaz.
İkinci aşama ve bootstrap stage_gate ile aynıdır (aynı tohum ve tabakalar: A1 ve A3, stage_gate'in
sonuçlarını birebir yeniden üretir).

Kollar (hepsi A1 + ...):
  A3c  dikkat: n1, n2 (τ1/τ2 üstü yama sayısı)          A2c  oracle: aynı
  A3g  dikkat: cc, diam (en büyük 8-komşu grup, çap mm)  A2g  oracle: aynı
  A3   dikkat: dördü (P10)                               A2   oracle: dördü (P10)

Kullanım (Colab, repo kökünden):
python -m src.size_ablation --run "UNI s0" "$R/p12_uni_s0" --run "UNI s1" "$R/p11_uni_s1" \
  --run "UNI s2" "$R/p11_uni_s2" --run "CONCH s2" "$R/p11_conch_s2" \
  --p11 "UNI s1" "UNI s2" "CONCH s2" --out "$R/p12.txt"
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .evaluate import LABEL_NAMES
from .stage_gate import P_COLS, confusion, f1s, mm_auc, stage2

COUNT, GEOM = ["n1", "n2"], ["cc", "diam"]
ARMS = {"A1": []}
for sc, tag in (("attn", "A3"), ("oracle", "A2")):
    ARMS[tag + "c"] = [f"{sc}_{c}" for c in COUNT]
    ARMS[tag + "g"] = [f"{sc}_{c}" for c in GEOM]
    ARMS[tag] = [f"{sc}_{c}" for c in COUNT + GEOM]
XF = ["A1", "A3c", "A3g", "A3"]
PAIRS = [("A3", "A3c"), ("A3g", "A3c"), ("A3c", "A1"), ("A3g", "A1"), ("A3", "A1"),
         ("A2", "A2c"), ("A2g", "A2c"), ("A3xf", "A3cxf"), ("A3gxf", "A3cxf"), ("A3xf", "A1xf")]
SHORT = ["N", "ITC", "Mi", "Ma"]


def X_of(d, cols):
    base = np.log(np.clip(d[P_COLS].values, 1e-6, None))
    return np.hstack([base] + ([d[cols].values] if cols else []))


def analyse(name, folder, n_boot):
    D = pd.read_csv(os.path.join(folder, "slides.csv"))
    T = D[D.role == "test"].sort_values(["k", "slide"]).reset_index(drop=True)
    y, f = T.label.values, T.fold.values
    P = {}
    for arm, cols in ARMS.items():
        out = np.zeros((len(T), 4))
        for k in range(5):
            tr, te = D[(D.k == k) & (D.role == "val")], (T.k == k).values
            out[te] = stage2(X_of(tr, cols), tr.label.values, X_of(T[te], cols))
        P[arm] = out
    for arm in XF:  # çapraz uydurma: ikinci aşama diğer 4 katın test satırlarıyla
        out = np.zeros((len(T), 4))
        for k in range(5):
            tr, te = T[T.k != k], (T.k == k).values
            out[te] = stage2(X_of(tr, ARMS[arm]), tr.label.values, X_of(T[te], ARMS[arm]))
        P[arm + "xf"] = out

    res = {}
    for n, Pm in P.items():
        cm = confusion(y, Pm.argmax(1))
        f1, rec = f1s(cm)
        res[n] = {"macro_f1": f1.mean(), "f1": f1, "mm_auc": mm_auc(Pm, y, f), "mm_conf": int(cm[2, 3] + cm[3, 2])}

    # Eşleştirilmiş bootstrap: stage_gate ile aynı tohum ve tabakalar
    rng = np.random.default_rng(1)
    strata = [np.where((f == k) & (y == c))[0] for k in range(5) for c in range(4)]
    strata = [s for s in strata if len(s)]
    preds = {n: Pm.argmax(1) for n, Pm in P.items()}
    used = sorted({x for pq in PAIRS for x in pq})
    bf, bm = {pq: [] for pq in PAIRS}, {pq: [] for pq in PAIRS}
    for _ in range(n_boot):
        ii = np.concatenate([rng.choice(s, len(s)) for s in strata])
        yy, ff = y[ii], f[ii]
        mf = {n: f1s(confusion(yy, preds[n][ii]))[0].mean() for n in used}
        ma = {n: mm_auc(P[n][ii], yy, ff) for n in used}
        for pq in PAIRS:
            bf[pq].append(mf[pq[0]] - mf[pq[1]])
            bm[pq].append(ma[pq[0]] - ma[pq[1]])
    ci = {pq: (res[pq[0]]["macro_f1"] - res[pq[1]]["macro_f1"], *np.percentile(bf[pq], [2.5, 97.5])) for pq in PAIRS}
    cim = {pq: (res[pq[0]]["mm_auc"] - res[pq[1]]["mm_auc"], *np.percentile(bm[pq], [2.5, 97.5])) for pq in PAIRS}

    L = [f"=== {name} | {folder} | test slaytı {len(T)} (ITC {int((y == 1).sum())}, mikro {int((y == 2).sum())}, "
         f"makro {int((y == 3).sum())})", "",
         f"{'kol':7s}{'Macro-F1':>9s}{'F1 ' + '/'.join(SHORT):>22s}{'mikro-makro AUC':>16s}{'Mi<->Ma':>8s}"]
    for n, r in res.items():
        L.append(f"{n:7s}{r['macro_f1']:9.3f}{' '.join(f'{v:.2f}' for v in r['f1']):>22s}"
                 f"{r['mm_auc']:16.3f}{r['mm_conf']:8d}")
    L += ["", "Farklar (eşleştirilmiş bootstrap %95 GA):"]
    for pq in PAIRS:
        d0, lo, hi = ci[pq]
        m0, mlo, mhi = cim[pq]
        L.append(f"  {pq[0]:6s} − {pq[1]:6s} mikro-makro AUC {m0:+.3f} [{mlo:+.3f}, {mhi:+.3f}]   "
                 f"Macro-F1 {d0:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    # P12c: çapraz uydurma kırılımı (açıklayıcı)
    g_in = res["A3"]["f1"] - res["A1"]["f1"]
    g_xf = res["A3xf"]["f1"] - res["A1xf"]["f1"]
    L += ["", "Çapraz uydurma kırılımı (P12c, açıklayıcı): A3 − A1 sınıf başına F1 kazancı",
          f"  {'':14s}" + "".join(f"{s:>8s}" for s in SHORT) + f"{'Macro':>8s}",
          f"  {'aynı model':14s}" + "".join(f"{v:+8.3f}" for v in g_in) + f"{g_in.mean():+8.3f}",
          f"  {'çapraz uydurma':14s}" + "".join(f"{v:+8.3f}" for v in g_xf) + f"{g_xf.mean():+8.3f}",
          f"  {'kayıp':14s}" + "".join(f"{v:+8.3f}" for v in g_in - g_xf) + f"{(g_in - g_xf).mean():+8.3f}",
          "  (kayıp sütunlarının ortalaması = Macro-F1 kaybı; her sınıfın katkısı kayıp/4)"]

    # P12b: dikkat payı
    mass = None
    if "attn_mass_core" in T:
        t = T[(T.n_core > 0) & T.attn_mass_core.notna()]
        med = {c: (t.attn_mass_core[t.label == c].median(), t.n_core[t.label == c].median(), int((t.label == c).sum()))
               for c in (1, 2, 3)}
        mm_ = t[t.label >= 2]
        rho = spearmanr(mm_.attn_mass_core, mm_.n_core).statistic if len(mm_) > 2 else np.nan
        rM = med[3][0] / med[2][0] if med[2][0] > 0 else np.inf
        rN = med[3][1] / med[2][1] if med[2][1] > 0 else np.inf
        mass = {"M_mi": med[2][0], "M_ma": med[3][0], "rM": rM, "rN": rN, "rho": rho}
        L += ["", "Dikkat payı (P12b): softmax dikkatinin çekirdek tümör yamalarına düşen toplamı M, çekirdek yama sayısı n",
              "  " + " | ".join(f"{LABEL_NAMES[c]} (slayt {med[c][2]}): medyan M {med[c][0]:.3f}, medyan n {med[c][1]:.0f}"
                                for c in (1, 2, 3)),
              f"  makro/mikro oranı: M {rM:.2f}, n {rN:.1f} | Spearman ρ(M, n), mikro+makro: {rho:.3f}"]
    else:
        L += ["", "Dikkat payı (P12b): slides.csv'de sütun yok (eski stage_gate çıktısı)"]

    # P11 için stage_gate'in kendi farkı (varsa), yoksa buradaki
    p11 = (ci[("A3", "A1")][1], cim[("A3", "A1")][0], "size_ablation")
    dp = os.path.join(folder, "diffs.csv")
    if os.path.exists(dp):
        dd = pd.read_csv(dp).set_index("kol")
        if "A3 − A1" in dd.index:
            r_ = dd.loc["A3 − A1"]
            p11 = (float(r_.f1_lo), float(r_.mm_fark), "stage_gate diffs.csv")
            L.append(f"\n  denetim: A3 − A1 Macro-F1 burada {ci[('A3', 'A1')][0]:+.3f} [{ci[('A3', 'A1')][1]:+.3f}], "
                     f"stage_gate'te {float(r_.f1_fark):+.3f} [{float(r_.f1_lo):+.3f}]")
    return {"lines": L, "ci": ci, "cim": cim, "res": res, "mass": mass, "p11": p11}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("AD", "KLASÖR"))
    ap.add_argument("--primary", nargs="*", default=None, help="P12 kararına giren koşular (varsayılan: adı UNI ile başlayanlar)")
    ap.add_argument("--p11", nargs="*", default=[], help="P11 kararına giren koşular (ör. UNI s1, UNI s2, CONCH s2)")
    ap.add_argument("--ek", nargs="*", default=None,
                    help="P12 eki (çapraz uydurmada geometri > sayım) için koşular (varsayılan: --p11 koşuları)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = {}
    for name, folder in a.run:
        R[name] = analyse(name, folder, a.n_boot)
        print("\n".join(R[name]["lines"]) + "\n", flush=True)
    prim = a.primary if a.primary is not None else [n for n in R if n.startswith("UNI")]
    L = ["", "=" * 100, f"P12 kararı | birincil koşular: {', '.join(prim)}"]
    geo = [n for n in prim if R[n]["cim"][("A3", "A3c")][1] > 0]
    pr1 = [n for n in prim if R[n]["cim"][("A3", "A3c")][0] < 0.02 and R[n]["cim"][("A3", "A3c")][1] <= 0]
    pr2 = [n for n in prim if abs(R[n]["cim"][("A3g", "A3c")][0]) < 0.02]
    need = 2 if len(prim) >= 3 else len(prim)
    for n in prim:
        m0, lo, hi = R[n]["cim"][("A3", "A3c")]
        g0, glo, ghi = R[n]["cim"][("A3g", "A3c")]
        L.append(f"  {n}: A3 − A3c mikro-makro AUC {m0:+.3f} [{lo:+.3f}, {hi:+.3f}] | A3g − A3c {g0:+.3f} [{glo:+.3f}, {ghi:+.3f}]")
    L += [f"  Öngörü 1 (A3 − A3c < +0,02 ve GA 0'ı kapsar, ≥{need}/{len(prim)}): {len(pr1)}/{len(prim)} -> "
          f"{'tuttu' if len(pr1) >= need else 'tutmadı'}",
          f"  Öngörü 2 (|A3g − A3c| < 0,02, ≥{need}/{len(prim)}): {len(pr2)}/{len(prim)} -> {'tuttu' if len(pr2) >= need else 'tutmadı'}"]
    ms = {n: R[n]["mass"] for n in prim if R[n]["mass"] is not None}
    if ms:
        p3 = [n for n, m in ms.items() if m["M_mi"] >= 0.40 and m["M_ma"] >= 0.80 and m["rM"] < 3 and m["rN"] > 20]
        comp = [n for n, m in ms.items() if m["rM"] < 3 and m["rN"] > 20]
        low = [n for n, m in ms.items() if m["M_mi"] < 0.20]
        for n, m in ms.items():
            L.append(f"  {n}: medyan M mikro {m['M_mi']:.3f}, makro {m['M_ma']:.3f}; oran M {m['rM']:.2f}, n {m['rN']:.1f}")
        nd = 2 if len(ms) >= 3 else len(ms)
        L.append(f"  Öngörü 3 (M mikro ≥ 0,40, makro ≥ 0,80, oran M < 3, oran n > 20; ≥{nd}/{len(ms)}): "
                 f"{len(p3)}/{len(ms)} -> {'tuttu' if len(p3) >= nd else 'tutmadı'}")
        if len(low) >= nd:
            act_b = "mikroda medyan M < 0,20: dikkat tümörde toplanmıyor; 'sıkıştırma' yazılmaz, açıklama yeniden kurulur"
        elif len(comp) >= nd:
            act_b = "'softmax boyutu sıkıştırıyor' ölçümle yazılır"
        else:
            act_b = "arada: sayılar olduğu gibi raporlanır, mekanizma cümlesi yumuşatılır"
    else:
        act_b = "dikkat payı ölçülmedi"
    act_a = ("geometri sayımın üstüne katkı yapıyor: yenilik iddiası 'geometri'; uçtan uca dalda bağlı grup ve çap çekirdek"
             if len(geo) >= need else
             "iddia 'normalize edilmemiş sayım boyutu geri getiriyor'a daralır; yöntem sayım dalı, Additive MIL / toplam "
             "havuzlama doğrudan kıyas, geometri yalnızca ablasyonda")
    L += [f"  KARAR a ({len(geo)}/{len(prim)} koşuda A3 − A3c alt sınır > 0): {act_a}", f"  KARAR b: {act_b}"]

    if a.p11:
        held = []
        L += ["", f"P11 kararı | koşular: {', '.join(a.p11)}"]
        for n in a.p11:
            lo, md, src = R[n]["p11"]
            ok = lo > 0 and md > 0
            held.append(ok)
            L.append(f"  {n}: A3 − A1 Macro-F1 alt sınır {lo:+.3f}, mikro-makro AUC farkı {md:+.3f} ({src}) -> "
                     f"{'tuttu' if ok else 'tutmadı'}")
        k_ = sum(held)
        L.append(f"  KARAR: {k_}/{len(a.p11)} -> " + (
            "Seçenek 2 kesinleşir; yöntem iki aşamalı başlık üzerine kurulur, ana sonuç UNI (3 seed), CONCH ikincil"
            if k_ >= 2 else "P10 seed 0'a özgü; makale teşhis makalesi olarak kalır, P10 keşif bulgusu"))
        L.append("  (P11c için ayrıca: python -m src.diam_check)")
    ek = a.ek if a.ek is not None else a.p11
    if ek:
        L += ["", f"P12 eki (seed 0'da görülen desen, bağımsız koşularda): {', '.join(ek)}"]
        held = []
        for n in ek:
            d0, lo, hi = R[n]["ci"][("A3gxf", "A3cxf")]
            held.append(lo > 0)
            L.append(f"  {n}: A3gxf − A3cxf Macro-F1 {d0:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'tuttu' if lo > 0 else 'tutmadı'}")
        k_ = sum(held)
        L.append(f"  KARAR: {k_}/{len(ek)} -> " + (
            "fiziksel birimli geometri modeller arasında taşınıyor, sayım taşınmıyor: bulgu olarak yazılır"
            if k_ >= 2 else "seed 0'a özgü gözlem olarak kalır"))
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write("\n\n".join("\n".join(R[n]["lines"]) for n in R) + "\n" + txt + "\n")


if __name__ == "__main__":
    main()
