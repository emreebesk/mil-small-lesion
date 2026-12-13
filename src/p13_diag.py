"""P13 sonradan tanı (açıklayıcı, karar değiştirmez; docs/predictions.md P13).

Soru: uçtan uca boyut dalı neden ABMIL'i geçemedi? Üç bakış:
1. δ (boyut dalının mikro/makro logit kaydırması) öğrenildi mi? ckpt_{kural}.pt ile test slaytlarında δ'nın sınıf
   başına dağılımı ve gerçek çapla ilişkisi. δ hep ~0 ise dal ya kod yüzünden ya eğitim yüzünden devre dışı.
2. Eğitim kaybı: ABMIL kolu eğitim slaytlarını ezberleyip (kayıp ~0) boyut dalına düzeltilecek hata bırakmıyor mu?
3. Epoch kuralı: `auc` kuralı erken epoch seçiyor; `nll` ve `last` kurallarında tablo değişiyor mu? (yalnızca kayıtlı
   tahminlerden, öznitelik gerekmez)

Kullanım (Colab, repo kökünden; 1. madde için öznitelik gerekir, GPU şart değil):
python -m src.p13_diag --results "$R" --feat-dir /content/f_UNI --out "$R/p13_tani.txt"
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .p13_eval import PATTERNS, load_arm, metrics, run_done
from .stage_gate import P_COLS

E2E = ("E2E-S", "E2E-G")


def deltas(R, pat, rule, feat_dir, cache):
    import torch
    from .dataset import index_features, load_coords, load_features
    from .models import build_model
    from .stage_gate import size_feats
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xy_all = load_coords("meta/patch_coords.npz")
    paths = index_features(feat_dir)
    if os.path.exists("meta/name_convert.csv"):
        nm = pd.read_csv("meta/name_convert.csv")
        for o_, n_ in zip(nm.origin, nm.slide):
            if n_ not in paths and o_ in paths:
                paths[n_] = paths.pop(o_)
    rows = []
    for k in range(5):
        d = os.path.join(R, pat.format(k=k))
        cfg = json.load(open(os.path.join(d, "config.json")))
        m = build_model(cfg["model"], cfg["dim_in"]).to(dev).eval()
        m.load_state_dict(torch.load(os.path.join(d, f"ckpt_{rule}.pt"), map_location=dev))
        sp = pd.read_csv(cfg["split_csv"] if os.path.exists(cfg["split_csv"]) else f"splits/split{k}.csv")
        for s, y in zip(sp[sp.split == "test"].slide, sp[sp.split == "test"].label):
            if s not in cache:
                cache[s] = load_features(paths[s]).half()
            with torch.no_grad():
                m(cache[s].float().unsqueeze(0).to(dev), xy=torch.from_numpy(xy_all[s].astype(np.float32)).to(dev))
            e = m.last["e"].float().cpu().numpy()
            rows.append({"slide": s, "label": y, "delta": float(m.last["delta"]), "count": float(m.last["s"][0]) * 5,
                         "k": k, "n05": int((e > 0.5).sum()), "emax": float(e.max()),
                         "diam": size_feats(e, xy_all[s].astype(np.float32), 0.5, 0.9)["diam"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--feat-dir", default=None)
    ap.add_argument("--rules", nargs="+", default=["auc", "last"], help="δ için ckpt kuralları")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R, L = a.results, ["P13 sonradan tanı (açıklayıcı; karar değiştirmez)", ""]
    lab = {"negative": 0, "itc": 1, "micro": 2, "macro": 3}

    # 3) Epoch kuralı duyarlılığı (kayıtlı tahminler)
    L.append("Epoch kuralı duyarlılığı (Macro-F1 / mikro-makro AUC / mikro↔makro karışma; nokta tahmin):")
    for rule in ("auc", "nll", "last"):
        for s in a.seeds:
            arms = {n: PATTERNS[n](s) for n in PATTERNS if run_done(R, PATTERNS[n](s))}
            if len(arms) < 3:
                continue
            loaded = {n: load_arm(R, p, rule)[0] for n, p in arms.items()}
            idx = loaded["ABMIL"].index
            y = loaded["ABMIL"].label.values.astype(int)
            f = loaded["ABMIL"].fold.values.astype(int)
            res = {n: metrics(d.loc[idx, P_COLS].values.astype(float), y, f) for n, d in loaded.items()}
            L.append(f"  {rule:5s} seed {s}: " + " | ".join(
                f"{n} {r['macro_f1']:.3f} / {r['mm_auc']:.3f} / {r['mm_conf']}" for n, r in res.items()))
    # 2) Eğitim kaybı
    L += ["", "Eğitim kaybı (CE + zayıf denetim), koşuların ortalaması: epoch 0 / 4 / 10 / 49 ve auc epoch'unda:"]
    for n in ("ABMIL",) + E2E:
        v, va = [], []
        for s in a.seeds:
            pat = PATTERNS[n](s)
            for k in range(5):
                d = os.path.join(R, pat.format(k=k))
                if not os.path.exists(os.path.join(d, "history.csv")):
                    continue
                h = pd.read_csv(os.path.join(d, "history.csv")).set_index("epoch")
                ep = json.load(open(os.path.join(d, "rule_epochs.json")))["auc"]
                v.append([h.train_loss.get(e, np.nan) for e in (0, 4, 10, 49)])
                va.append(h.train_loss.get(ep, np.nan))
        if v:
            m_ = np.nanmean(np.array(v), 0)
            L.append(f"  {n:6s} {' / '.join(f'{x:.4f}' for x in m_)} | auc epoch'unda {np.nanmean(va):.4f} ({len(v)} koşu)")
    # 1) δ
    if a.feat_dir:
        les = pd.read_csv("meta/lesion_stats.csv").set_index("slide") if os.path.exists("meta/lesion_stats.csv") else None
        cache = {}
        L += ["", "δ (makro logit'ine +δ/2, mikroya −δ/2), test slaytları, seed'ler birleşik:"]
        for rule in a.rules:
            for n in E2E:
                parts = [deltas(R, PATTERNS[n](s), rule, a.feat_dir, cache).assign(seed=s)
                         for s in a.seeds if run_done(R, PATTERNS[n](s))]
                if not parts:
                    continue
                D = pd.concat(parts)
                D["y"] = D.label.map(lambda v: lab.get(v, v)).astype(int)
                q = {c: D.delta[D.y == c].quantile([0.25, 0.5, 0.75]).values for c in (0, 1, 2, 3)}
                right = ((D.y == 2) & (D.delta < 0)).sum() + ((D.y == 3) & (D.delta > 0)).sum()
                mm = D[D.y >= 2]
                line = (f"  {rule:4s} {n}: medyan δ [Ç1, Ç3]  N {q[0][1]:+.2f} | ITC {q[1][1]:+.2f} | "
                        f"mikro {q[2][1]:+.2f} [{q[2][0]:+.2f}, {q[2][2]:+.2f}] | makro {q[3][1]:+.2f} "
                        f"[{q[3][0]:+.2f}, {q[3][2]:+.2f}] | ortalama |δ| {D.delta.abs().mean():.3f} | "
                        f"doğru yöne iten mikro+makro %{100 * right / max(len(mm), 1):.0f}")
                if les is not None:
                    sub = mm[mm.slide.isin(les.index)]
                    if len(sub) > 2:
                        rho = spearmanr(sub.delta, les.loc[sub.slide, "largest_focus_mm"].values).statistic
                        line += f" | ρ(δ, gerçek çap) {rho:.3f}"
                L.append(line)
                # kanıt haritasının yayılımı: e > 0,5 yama sayısı ve çap, seed başına
                for sd, G in D.groupby("seed"):
                    med = {c: G[G.y == c][["n05", "diam", "emax"]].median() for c in (0, 1, 2, 3)}
                    r_ = ""
                    if les is not None:
                        gg = G[(G.y >= 1) & G.slide.isin(les.index)]
                        if len(gg) > 2:
                            r_ = f" | ρ(çap, gerçek) {spearmanr(gg.diam, les.loc[gg.slide, 'largest_focus_mm'].values).statistic:.3f}"
                    L.append(f"      seed {sd}: medyan e>0,5 yama N/ITC/mikro/makro "
                             f"{med[0].n05:.0f}/{med[1].n05:.0f}/{med[2].n05:.0f}/{med[3].n05:.0f} | medyan çap mm "
                             f"{med[1].diam:.2f}/{med[2].diam:.2f}/{med[3].diam:.2f} (ITC/mikro/makro) | "
                             f"medyan maks e N {med[0].emax:.2f}{r_}")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
