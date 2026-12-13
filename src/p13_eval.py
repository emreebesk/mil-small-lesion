"""P13 değerlendirmesi: ABMIL, E2E-S (sayım dalı), E2E-G (geometri dalı); iki aşamalı A3 açıklayıcı referans.

Her model kendi `auc` epoch'unda (rule_epochs.json), 5 katın test tahminleri birleşik (preds_epochs_test.csv).
Ölçüler: 4 sınıflı Macro-F1, kat içi mikro-makro AUC, mikro↔makro karışma, kat içi ITC-negatif AUC.
Belirsizlik: hasta kümeli bootstrap (birincil; CAMELYON17 hastasının slaytları birlikte, kat içinde örneklenir) ve
slayt düzeyi kat×sınıf tabakalı bootstrap (ikincil, P10-P12 ile aynı). --feat-dir verilirse E2E kollarının kanıt
haritasından çap (e > 0,5) ile XML çapı arasında Spearman ρ da hesaplanır (öznitelikler okunur, GPU kullanılır).
Öngörü ve karar kuralı: docs/predictions.md P13. Üç seed tamam değilse ara sonuç basılır, karar verilmez.

Kullanım (Colab, repo kökünden):
python -m src.p13_eval --results "$R" --seeds 0 1 2 --feat-dir /content/f_UNI --out "$R/p13_rapor.txt"
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .evaluate import LABEL_NAMES
from .size_ablation import ARMS, X_of
from .stage_gate import P_COLS, confusion, f1s, fold_auc, mm_auc, stage2

PATTERNS = {  # {k} bölünme, {s} seed; ABMIL seed 0'ın klasörü son eksiz
    "ABMIL": lambda s: "p9uni_abmil_s{k}" + (f"_seed{s}" if s else ""),
    "E2E-S": lambda s: "p13_sizes_s{k}" + f"_seed{s}",
    "E2E-G": lambda s: "p13_sizeg_s{k}" + f"_seed{s}",
}
TWOSTAGE = {0: "p12_uni_s0", 1: "p11_uni_s1", 2: "p11_uni_s2"}  # A3 için stage_gate slides.csv
PAIRS = [("E2E-G", "ABMIL"), ("E2E-S", "ABMIL"), ("E2E-G", "E2E-S")]


def run_done(R, pat):
    return all(os.path.exists(os.path.join(R, pat.format(k=k), "rule_epochs.json")) for k in range(5))


def load_arm(R, pat, rule="auc"):
    rows, eps = [], {}
    for k in range(5):
        d = os.path.join(R, pat.format(k=k))
        ep = json.load(open(os.path.join(d, "rule_epochs.json")))[rule]
        p = pd.read_csv(os.path.join(d, "preds_epochs_test.csv"))
        rows.append(p[p.epoch == ep].assign(fold=k))
        eps[k] = ep
    return pd.concat(rows).set_index("slide"), eps


def twostage_a3(path):
    D = pd.read_csv(os.path.join(path, "slides.csv"))
    T = D[D.role == "test"].set_index("slide")
    out = pd.DataFrame(index=T.index, columns=P_COLS, dtype=float)
    for k in range(5):
        tr, te = D[(D.k == k) & (D.role == "val")], T[T.k == k]
        out.loc[te.index, P_COLS] = stage2(X_of(tr, ARMS["A3"]), tr.label.values, X_of(te, ARMS["A3"]))
    return out


def metrics(P, y, f):
    cm = confusion(y, P.argmax(1))
    f1, _ = f1s(cm)
    return {"macro_f1": f1.mean(), "f1": f1, "mm_auc": mm_auc(P, y, f), "mm_conf": int(cm[2, 3] + cm[3, 2]),
            "itc_auc": fold_auc(1 - P[:, 0], y, f, 1)}


def patient_of(s):
    return s.rsplit("_node_", 1)[0] if "_node_" in s else s


def bootstrap(P, y, f, slides, n_boot, kind):
    """kind = 'hasta' (kat içinde hasta kümeleri) ya da 'slayt' (kat×sınıf tabakalı). Her tekrar için indeksler."""
    rng = np.random.default_rng(1)
    if kind == "slayt":
        groups = [[np.where((f == k) & (y == c))[0]] for k in range(5) for c in range(4)]
        groups = [g[0] for g in groups if len(g[0])]
        for _ in range(n_boot):
            yield np.concatenate([rng.choice(g, len(g)) for g in groups])
    else:
        pat = np.array([patient_of(s) for s in slides])
        per_fold = []
        for k in range(5):
            idx = np.where(f == k)[0]
            u, inv = np.unique(pat[idx], return_inverse=True)
            per_fold.append([idx[inv == j] for j in range(len(u))])
        for _ in range(n_boot):
            parts = []
            for clusters in per_fold:
                pick = rng.integers(0, len(clusters), len(clusters))
                parts.extend(clusters[j] for j in pick)
            yield np.concatenate(parts)


def evidence_diameters(R, pat, feat_dir, slides_needed, cache):
    """Her bölünmenin ckpt_auc modeliyle test slaytlarında kanıt; e > 0,5 yamalarından P10 ölçüsüyle çap (mm)."""
    import torch
    from .dataset import index_features, load_coords, load_features
    from .models import build_model
    from .stage_gate import size_feats
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xy_all = load_coords("meta/patch_coords.npz")
    paths = index_features(feat_dir)
    nm = pd.read_csv("meta/name_convert.csv") if os.path.exists("meta/name_convert.csv") else None
    if nm is not None:
        for o_, n_ in zip(nm.origin, nm.slide):
            if n_ not in paths and o_ in paths:
                paths[n_] = paths.pop(o_)
    out, pdiff = {}, []
    for k in range(5):
        d = os.path.join(R, pat.format(k=k))
        cfg = json.load(open(os.path.join(d, "config.json")))
        m = build_model(cfg["model"], cfg["dim_in"]).to(dev).eval()
        m.load_state_dict(torch.load(os.path.join(d, "ckpt_auc.pt"), map_location=dev))
        sp = pd.read_csv(cfg["split_csv"] if os.path.exists(cfg["split_csv"]) else f"splits/split{k}.csv")
        for s in sp[sp.split == "test"].slide:
            if s not in slides_needed:
                continue
            if s not in cache:
                cache[s] = load_features(paths[s]).half()
            xy = xy_all[s]
            with torch.no_grad():
                lg = m(cache[s].float().unsqueeze(0).to(dev), xy=torch.from_numpy(xy.astype(np.float32)).to(dev))
                e = m.last["e"].float().cpu().numpy()
            out[s] = (size_feats(e, xy.astype(np.float32), 0.5, 0.9)["diam"], torch.softmax(lg.float(), -1)[0].cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--feat-dir", default=None, help="verilirse kanıt çapı ρ hesaplanır")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = a.results
    L, S = [], {}
    lesion = pd.read_csv("meta/lesion_stats.csv").set_index("slide") if os.path.exists("meta/lesion_stats.csv") else None
    cache = {}
    for s in a.seeds:
        arms = {n: PATTERNS[n](s) for n in PATTERNS if run_done(R, PATTERNS[n](s))}
        if "ABMIL" not in arms or len(arms) < 2:
            L.append(f"seed {s}: eksik koşu (hazır olanlar: {', '.join(arms) or 'yok'}), atlandı")
            continue
        loaded = {n: load_arm(R, p) for n, p in arms.items()}
        idx = loaded["ABMIL"][0].index
        y = loaded["ABMIL"][0].label.values.astype(int)
        f = loaded["ABMIL"][0].fold.values.astype(int)
        P = {n: d.loc[idx, P_COLS].values.astype(float) for n, (d, _) in loaded.items()}
        ts = os.path.join(R, TWOSTAGE.get(s, ""), "slides.csv")
        if s in TWOSTAGE and os.path.exists(ts):
            P["A3 (iki aşamalı)"] = twostage_a3(os.path.dirname(ts)).loc[idx, P_COLS].values.astype(float)
        res = {n: metrics(Pm, y, f) for n, Pm in P.items()}
        pairs = [pq for pq in PAIRS if pq[0] in P and pq[1] in P]
        ci = {}
        for kind in ("hasta", "slayt"):
            bf = {pq: [] for pq in pairs}
            bm = {pq: [] for pq in pairs}
            bi = {pq: [] for pq in pairs}
            preds = {n: Pm.argmax(1) for n, Pm in P.items()}
            for ii in bootstrap(P["ABMIL"], y, f, idx.values, a.n_boot, kind):
                yy, ff = y[ii], f[ii]
                for pq in pairs:
                    m0 = [f1s(confusion(yy, preds[n][ii]))[0].mean() for n in pq]
                    bf[pq].append(m0[0] - m0[1])
                    bm[pq].append(mm_auc(P[pq[0]][ii], yy, ff) - mm_auc(P[pq[1]][ii], yy, ff))
                    bi[pq].append(fold_auc(1 - P[pq[0]][ii][:, 0], yy, ff, 1) - fold_auc(1 - P[pq[1]][ii][:, 0], yy, ff, 1))
            for pq in pairs:
                d = {k_: res[pq[0]][k_] - res[pq[1]][k_] for k_ in ("macro_f1", "mm_auc", "itc_auc")}
                ci[(kind,) + pq] = {"f1": (d["macro_f1"], *np.percentile(bf[pq], [2.5, 97.5])),
                                    "mm": (d["mm_auc"], *np.percentile(bm[pq], [2.5, 97.5])),
                                    "itc": (d["itc_auc"], *np.percentile(bi[pq], [2.5, 97.5]))}
        rho = {}
        if a.feat_dir and lesion is not None:
            ann = lesion[lesion.label.isin(["itc", "micro", "macro"]) | lesion.label.isin([1, 2, 3])].index
            need = set(idx) & set(ann)
            for n in ("E2E-S", "E2E-G"):
                if n in arms:
                    ev = evidence_diameters(R, arms[n], a.feat_dir, need, cache)
                    ss = [x for x in ev if x in lesion.index]
                    rho[n] = spearmanr([ev[x][0] for x in ss], lesion.loc[ss, "largest_focus_mm"]).statistic
                    pd_ = np.abs(np.array([ev[x][1] for x in ss]) - loaded[n][0].loc[ss, P_COLS].values).max()
                    rho[n + "_pdiff"] = float(pd_)
        S[s] = {"res": res, "ci": ci, "rho": rho, "eps": {n: e for n, (_, e) in loaded.items()}}
        L += [f"=== seed {s} | test slaytı {len(y)} | auc epoch'ları: " +
              "; ".join(f"{n} {list(e.values())}" for n, e in S[s]["eps"].items()), "",
              f"{'kol':18s}{'Macro-F1':>9s}{'F1 N/ITC/Mi/Ma':>22s}{'mi-ma AUC':>11s}{'Mi<->Ma':>8s}{'ITC AUC':>9s}"]
        for n, r in res.items():
            L.append(f"{n:18s}{r['macro_f1']:9.3f}{' '.join(f'{v:.2f}' for v in r['f1']):>22s}"
                     f"{r['mm_auc']:11.3f}{r['mm_conf']:8d}{r['itc_auc']:9.3f}")
        for kind in ("hasta", "slayt"):
            L.append(f"\nFarklar ({kind} bootstrap, %95 GA{', birincil' if kind == 'hasta' else ''}):")
            for pq in pairs:
                c = ci[(kind,) + pq]
                L.append(f"  {pq[0]} − {pq[1]:6s} Macro-F1 {c['f1'][0]:+.3f} [{c['f1'][1]:+.3f}, {c['f1'][2]:+.3f}]  "
                         f"mi-ma AUC {c['mm'][0]:+.3f} [{c['mm'][1]:+.3f}, {c['mm'][2]:+.3f}]  "
                         f"ITC AUC {c['itc'][0]:+.3f} [{c['itc'][1]:+.3f}, {c['itc'][2]:+.3f}]")
        if rho:
            L.append("\nKanıt çapı (e > 0,5) ile XML çapı, Spearman ρ: " + ", ".join(
                f"{n} {v:.3f} (kayıtlı olasılıkla fark en çok {rho[n + '_pdiff']:.4f})" for n, v in rho.items()
                if not n.endswith("_pdiff")))
        L.append("")

    full = [s for s in (0, 1, 2) if s in S and all(pq[0] in S[s]["res"] and pq[1] in S[s]["res"] for pq in PAIRS)]
    L += ["=" * 100]
    if len(full) < 3:
        L.append(f"P13: üç seed tamam değil ({len(full)}/3); ara sonuç, karar verilmez.")
    else:
        def c(s, pq, m):
            return S[s]["ci"][("hasta",) + pq][m]
        L.append("P13 kararı (hasta kümeli bootstrap)")
        for arm in ("E2E-G", "E2E-S"):
            ok = [s for s in full if c(s, (arm, "ABMIL"), "f1")[1] > 0 and c(s, (arm, "ABMIL"), "mm")[0] > 0]
            L.append(f"  Yöntem çalışıyor mu, {arm} − ABMIL (Macro-F1 alt sınır > 0 ve mi-ma AUC farkı > 0): "
                     f"{len(ok)}/3 -> {'evet' if len(ok) >= 2 else 'hayır'}")
        harm = [s for s in full if c(s, ("E2E-G", "ABMIL"), "itc")[0] <= -0.02]
        L.append(f"  ITC zararı (E2E-G − ABMIL ITC AUC ≤ −0,02): {len(harm)}/3 -> "
                 f"{'ITC için zararlı diye raporlanır' if len(harm) >= 2 else 'zarar yok'}")
        geo = [s for s in full if c(s, ("E2E-G", "E2E-S"), "mm")[1] > 0]
        L.append(f"  Geometri (E2E-G − E2E-S mi-ma AUC alt sınır > 0): {len(geo)}/3 -> "
                 f"{'uçtan uca eğitimde de geometri iddiası' if len(geo) >= 2 else 'geometri iddiası yalnızca iki aşamalı başlık için (P12)'}")
        below = [s for s in full if "A3 (iki aşamalı)" in S[s]["res"]
                 and S[s]["res"]["E2E-G"]["macro_f1"] < S[s]["res"]["A3 (iki aşamalı)"]["macro_f1"]]
        L.append(f"  E2E-G Macro-F1 < iki aşamalı A3: {len(below)}/3 -> "
                 f"{'bildirinin yöntemi iki aşamalı başlık' if len(below) >= 2 else 'bildirinin yöntemi E2E-G'}")
        g1 = [c(s, ("E2E-G", "ABMIL"), "f1")[0] for s in full]
        p1 = sum(c(s, ("E2E-G", "ABMIL"), "f1")[1] > 0 and c(s, ("E2E-G", "ABMIL"), "mm")[0] > 0 for s in full) >= 2 \
            and 0.03 <= np.mean(g1) <= 0.05
        p2 = sum(abs(c(s, ("E2E-G", "E2E-S"), "mm")[0]) < 0.02 and c(s, ("E2E-G", "E2E-S"), "mm")[1] <= 0
                 for s in full) >= 2
        p3 = all(c(s, ("E2E-G", "ABMIL"), "itc")[0] > -0.02 for s in full)
        rr = [S[s]["rho"].get("E2E-G") for s in full if "E2E-G" in S[s]["rho"]]
        p4 = (np.mean(rr) >= 0.70) if rr else None
        L += [f"  Öngörü 1 (E2E-G iyi, ortalama Macro-F1 farkı +0,03 … +0,05; ölçülen {np.mean(g1):+.3f}): "
              f"{'tuttu' if p1 else 'tutmadı'}",
              f"  Öngörü 2 (E2E-G ≈ E2E-S): {'tuttu' if p2 else 'tutmadı'}",
              f"  Öngörü 3 (ITC zararı yok, üçünde de): {'tuttu' if p3 else 'tutmadı'}",
              f"  Öngörü 4 (kanıt çapı ρ ≥ 0,70): " + ("ölçülmedi" if p4 is None else
                                                      f"{'tuttu' if p4 else 'tutmadı'} (ortalama {np.mean(rr):.3f})")]
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
