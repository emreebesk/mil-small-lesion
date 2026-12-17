"""P16 sağlamlık kontrolleri. Öngörü ve karar kuralı: docs/predictions.md P16. GPU gerekmez, öznitelik okumaz.

(a) A3 − A1 ve A3 − A0 (ham ABMIL), hasta kümeli bootstrap ile (P11'de slayt düzeyi tabakalı bootstrap kullanılmıştı).
(b) Dikkatten çıkan çap ile XML çapı arasında sınıf içi Spearman ρ (yalnız mikro, yalnız makro; ITC bilgi amaçlı).
(c, d) --alt KURAL AD KLASÖR verilirse: aynı karşılaştırma, taban ABMIL başka kuralla seçildiğinde
(stage_gate --rule nll: doğrulama kaybı; --rule last: son epoch, doğrulamaya hiç bakmadan).

Girdi: stage_gate çıktı klasörleri (slides.csv). İkinci aşama stage_gate/size_ablation ile aynı.

Kullanım (Colab, repo kökünden):
python -m src.robust --run "UNI s0" "$R/p12_uni_s0" --run "UNI s1" "$R/p11_uni_s1" --run "UNI s2" "$R/p11_uni_s2" \
  --run "CONCH s2" "$R/p11_conch_s2" --alt nll "UNI s0" "$R/p16_nll_uni_s0" ... --out "$R/p16_rapor.txt"
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .p13_eval import bootstrap, metrics
from .size_ablation import ARMS, X_of
from .stage_gate import P_COLS, confusion, f1s, mm_auc, stage2

LESIONS = "meta/lesion_stats.csv"
warnings.filterwarnings("ignore", message="An input array is constant")


def arm_probs(D):
    """Test satırları; A0 = kayıtlı ABMIL olasılıkları, A1/A3 = o bölünmenin doğrulama slaytlarında eğitilen ikinci aşama."""
    T = D[D.role == "test"].sort_values(["k", "slide"]).set_index("slide")
    P = {"A0": T[P_COLS].values.astype(float)}
    for arm in ("A1", "A3"):
        out = np.zeros((len(T), 4))
        for k in range(5):
            tr, m = D[(D.k == k) & (D.role == "val")], (T.k == k).values
            out[m] = stage2(X_of(tr, ARMS[arm]), tr.label.values, X_of(T[m], ARMS[arm]))
        P[arm] = out
    return T, P


def compare(D, n_boot):
    T, P = arm_probs(D)
    y, f, sl = T.label.values.astype(int), T.fold.values.astype(int), T.index.values
    res = {n: metrics(p, y, f) for n, p in P.items()}
    pairs = [("A3", "A1"), ("A3", "A0")]
    pred = {n: p.argmax(1) for n, p in P.items()}
    bf, bm = {pq: [] for pq in pairs}, {pq: [] for pq in pairs}
    for ii in bootstrap(None, y, f, sl, n_boot, "hasta"):
        yy, ff = y[ii], f[ii]
        for pq in pairs:
            m = [f1s(confusion(yy, pred[n][ii]))[0].mean() for n in pq]
            bf[pq].append(m[0] - m[1])
            bm[pq].append(mm_auc(P[pq[0]][ii], yy, ff) - mm_auc(P[pq[1]][ii], yy, ff))
    ci = {pq: {"f1": (res[pq[0]]["macro_f1"] - res[pq[1]]["macro_f1"], *np.percentile(bf[pq], [2.5, 97.5])),
               "mm": (res[pq[0]]["mm_auc"] - res[pq[1]]["mm_auc"], *np.percentile(bm[pq], [2.5, 97.5]))}
          for pq in pairs}
    return res, ci


def within_class(D, n_boot):
    les = pd.read_csv(LESIONS)[["slide", "largest_focus_mm"]]
    T = D[D.role == "test"].merge(les, on="slide", how="inner")
    rng = np.random.default_rng(1)
    out = {}
    for lab, name in ((1, "ITC"), (2, "mikro"), (3, "makro")):
        t = T[T.label == lab]
        for sc in ("attn", "oracle"):
            c = f"{sc}_diam"
            if c not in t or len(t) < 5:
                continue
            x, g = t[c].values, t.largest_focus_mm.values
            r = spearmanr(x, g).statistic
            bs = []
            for _ in range(n_boot):
                i = rng.integers(0, len(t), len(t))
                bs.append(spearmanr(x[i], g[i]).statistic)
            out[(name, sc)] = (r, *np.nanpercentile(bs, [2.5, 97.5]), len(t))
    return out


def fmt(c):
    return f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("AD", "KLASÖR"))
    ap.add_argument("--alt", nargs=3, action="append", default=[], metavar=("KURAL", "AD", "KLASÖR"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    L = ["P16 sağlamlık kontrolleri (hasta kümeli bootstrap, kat içinde; %95 GA)", ""]
    A = {}
    L.append("(a) A3 − A1 ve A3 − A0, `auc` kuralı")
    miss = [n for n, d in a.run if not os.path.exists(os.path.join(d, "slides.csv"))]
    if miss:
        L.append(f"  slides.csv yok, atlandı: {', '.join(miss)}")
    a.run = [(n, d) for n, d in a.run if n not in miss]
    for name, d in a.run:
        D = pd.read_csv(os.path.join(d, "slides.csv"))
        res, ci = compare(D, a.n_boot)
        A[name] = (res, ci)
        L.append(f"  {name:9s} Macro-F1 A0/A1/A3 {res['A0']['macro_f1']:.3f}/{res['A1']['macro_f1']:.3f}/"
                 f"{res['A3']['macro_f1']:.3f} | A3 − A1 Macro-F1 {fmt(ci[('A3', 'A1')]['f1'])}, "
                 f"mi-ma AUC {fmt(ci[('A3', 'A1')]['mm'])} | A3 − A0 Macro-F1 {fmt(ci[('A3', 'A0')]['f1'])}")
    ok_a = [n for n, (_, ci) in A.items() if ci[("A3", "A1")]["f1"][1] > 0]
    L.append(f"  Karar (a): A3 − A1 Macro-F1 alt sınırı > 0 olan koşu {len(ok_a)}/{len(A)} -> "
             + ("öngörü tuttu, hasta kümeli aralıklar bildiride birincil" if len(ok_a) == len(A)
                else f"bildiride hasta kümeli aralıklar ve '{len(ok_a)}/{len(A)}' yazılır"))

    L += ["", "(b) Sınıf içi Spearman ρ, dikkat çapı (A3) ve oracle çapı (A2) ile XML çapı [slayt bootstrap %95 GA]"]
    W = {}
    for name, d in a.run:
        D = pd.read_csv(os.path.join(d, "slides.csv"))
        W[name] = within_class(D, 1000)
        parts = []
        for (cls, sc), (r, lo, hi, n) in W[name].items():
            parts.append(f"{cls}/{'dikkat' if sc == 'attn' else 'oracle'} {r:+.2f} [{lo:+.2f}, {hi:+.2f}] n={n}")
        L.append(f"  {name:9s} " + " | ".join(parts))
    uni = [n for n in W if n.startswith("UNI")]
    mac = [W[n][("makro", "attn")][0] for n in uni if ("makro", "attn") in W[n]]
    mic = [W[n][("mikro", "attn")][0] for n in uni if ("mikro", "attn") in W[n]]
    if mac:
        L.append(f"  UNI ortalaması: makro içi ρ {np.mean(mac):+.3f}, mikro içi ρ {np.mean(mic):+.3f}")
        L.append("  Karar (b): " + ("makro içi ρ ≥ 0,30 -> 'çap sınıf içinde de boyutu izliyor' yazılabilir"
                                   if np.mean(mac) >= 0.30 else
                                   "makro içi ρ < 0,30 -> 'çap sınıfı izliyor, sınıf içi boyutu zayıf izliyor' yazılır"))
        L.append(f"  Öngörü (makro içi ρ ≥ 0,40; mikro içi ρ makro içinden düşük): "
                 f"{'tuttu' if np.mean(mac) >= 0.40 and np.mean(mic) < np.mean(mac) else 'tutmadı'}")

    for rule in dict.fromkeys(r for r, _, _ in a.alt):
        tag = {"nll": "(c)", "last": "(d)"}.get(rule, "(+)")
        what = {"nll": "doğrulama kaybı en düşük epoch", "last": "son epoch, doğrulamaya bakılmadan"}.get(rule, rule)
        L += ["", f"{tag} Taban ABMIL `{rule}` kuralıyla seçildiğinde ({what}; stage_gate --rule {rule})"]
        ok_c, gain = [], []
        for _, name, d in [x for x in a.alt if x[0] == rule]:
            if not os.path.exists(os.path.join(d, "slides.csv")):
                L.append(f"  {name}: {d}/slides.csv yok, atlandı")
                continue
            D = pd.read_csv(os.path.join(d, "slides.csv"))
            res, ci = compare(D, a.n_boot)
            L.append(f"  {name:9s} mi-ma AUC A0/A1/A3 {res['A0']['mm_auc']:.3f}/{res['A1']['mm_auc']:.3f}/"
                     f"{res['A3']['mm_auc']:.3f} | Macro-F1 A0/A1/A3 {res['A0']['macro_f1']:.3f}/"
                     f"{res['A1']['macro_f1']:.3f}/{res['A3']['macro_f1']:.3f} | A3 − A1 Macro-F1 "
                     f"{fmt(ci[('A3', 'A1')]['f1'])}, mi-ma AUC {fmt(ci[('A3', 'A1')]['mm'])}")
            gain.append(ci[("A3", "A1")]["mm"][0])
            if ci[("A3", "A1")]["f1"][1] > 0 and ci[("A3", "A1")]["mm"][0] >= 0.04:
                ok_c.append(name)
        if gain:
            L.append(f"  Karar {tag}: Macro-F1 alt sınırı > 0 ve mi-ma AUC kazancı ≥ +0,04 olan koşu {len(ok_c)}/{len(gain)} -> "
                     + ("kazanç bu epoch seçimine bağlı değil (öngörü tuttu)" if len(ok_c) >= 2 else
                        "kazanç epoch seçimine bağlı; ana sonuç kurallarla birlikte raporlanır"))
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
