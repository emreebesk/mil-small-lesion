"""P10 — evreleme kapısı: 4 sınıflı hata eşikte mi, boyutta mı? Öngörü ve karar kuralı: docs/predictions.md.

Kollar (hepsi aynı ikinci aşama: StandardScaler + çok sınıflı lojistik regresyon, C=1, sınıf dengeli;
bölünme k'da doğrulama katında eğitilir, test katında uygulanır):
  A0  ham ABMIL argmax
  A1  ABMIL'in 4 log-olasılığı (kalibrasyon)
  A2  A1 + oracle boyut öznitelikleri (piksel etiketli yama sınıflandırıcısı; yalnızca üst sınır)
  A3  A1 + ABMIL boyut öznitelikleri (softmax öncesi dikkat logit'i; zayıf denetim)
Boyut öznitelikleri: τ1/τ2 = doğrulama katındaki negatif slaytların yama skorlarının %99,9/%99,99 yüzdeliği;
log(1+#{s>τ1}), log(1+#{s>τ2}), τ1 üstü yamaların en büyük 8-komşu bileşeni log(1+n), bileşen kutularının
en uzun kenarı (mm).
slides.csv ayrıca P12b için attn_mass_core (softmax dikkatinin çekirdek tümör yamalarına düşen toplamı) ve
n_core (çekirdek yama sayısı; annotasyonsuz slaytta 0, pay NaN) içerir. Ablasyon: src/size_ablation.py.

Kullanım (Colab, repo kökünden):
python -m src.stage_gate --feat-dir /content/f_UNI --runs "$R/p9uni_abmil_s{k}" --out "$R/p10" --robust
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import index_features, load_features
from .evaluate import LABEL_NAMES
from .pool_seeds import fast_auc

UNIT = 16          # meta/patch_coords.npz: seviye-0 pikseli / 16
STEP = 512 // UNIT  # yama adımı (256 px @ seviye 1 = 512 px @ seviye 0)
MPP = 0.243        # µm/piksel, seviye 0 (lesion_stats ile aynı)
P_COLS = [f"p_{n}" for n in LABEL_NAMES]
SIZE = ["n1", "n2", "cc", "diam"]
DET = ["max", "top5"]
SCORERS = ["oracle", "attn", "inst"]


def size_feats(s, xy, t1, t2):
    """Bir slaytın yama skorlarından (s) ve koordinatlarından (xy, UNIT biriminde) boyut öznitelikleri."""
    srt = np.sort(s)
    o = {"max": float(srt[-1]), "top5": float(srt[-5:].mean())}
    m1 = s > t1
    n1 = int(m1.sum())
    o["n1"], o["n2"] = np.log1p(n1), np.log1p(int((s > t2).sum()))
    if n1 == 0:
        o["cc"], o["diam"] = 0.0, 0.0
        return o
    p = xy[m1].astype(np.float32)
    if n1 == 1:
        lab = np.zeros(1, int)
    else:
        # 8-komşuluk: Chebyshev uzaklığı <= 1 adım; farklı doku konturlarının ızgaraları birkaç piksel kayık olabilir
        pr = cKDTree(p).query_pairs(r=1.25 * STEP, p=np.inf, output_type="ndarray")
        g = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n1, n1))
        _, lab = connected_components(g, directed=False)
    o["cc"] = np.log1p(np.bincount(lab).max())
    order = np.argsort(lab, kind="stable")
    q, ll = p[order], lab[order]
    st = np.r_[0, np.flatnonzero(np.diff(ll)) + 1]
    side = (np.maximum.reduceat(q, st, axis=0) - np.minimum.reduceat(q, st, axis=0)).max()
    o["diam"] = float((side + STEP) * UNIT * MPP / 1000)
    return o


def confusion(y, pred):
    return np.bincount(y * 4 + pred, minlength=16).reshape(4, 4)


def f1s(cm):
    tp = np.diag(cm).astype(float)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0), rec


def mm_auc(P, y, f):
    """Mikro-makro ayrımı: yalnızca mikro ve makro slaytlar, log p_makro - log p_mikro, kat içi ortalama."""
    sc = np.log(np.clip(P[:, 3], 1e-9, None)) - np.log(np.clip(P[:, 2], 1e-9, None))
    r = [fast_auc(sc[(y == 3) & (f == k)], sc[(y == 2) & (f == k)]) for k in np.unique(f)
         if ((y == 3) & (f == k)).any() and ((y == 2) & (f == k)).any()]
    return float(np.mean(r))


def fold_auc(v, y, f, c):
    r = [fast_auc(v[(y == c) & (f == k)], v[(y == 0) & (f == k)]) for k in np.unique(f)
         if ((y == c) & (f == k)).any() and ((y == 0) & (f == k)).any()]
    return float(np.mean(r))


def stage2(Xtr, ytr, Xte, balanced=True):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000,
                                                           class_weight="balanced" if balanced else None))
    m.fit(Xtr, ytr)
    P = np.full((len(Xte), 4), 1e-9)
    P[:, m.classes_] = m.predict_proba(Xte)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--runs", required=True, help="UNI-ABMIL koşu klasörü deseni, {k} = bölünme")
    ap.add_argument("--rule", default="auc")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--labels", default="meta/patch_labels.csv.gz")
    ap.add_argument("--coords", default="meta/patch_coords.npz")
    ap.add_argument("--name-map", default="meta/name_convert.csv")
    ap.add_argument("--n-pos", type=int, default=200)
    ap.add_argument("--n-neg", type=int, default=200)
    ap.add_argument("--hard-neg", type=int, default=50)
    ap.add_argument("--q1", type=float, default=0.999)
    ap.add_argument("--q2", type=float, default=0.9999)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--robust", action="store_true", help="kapıdan sonra oracle sağlamlık kontrolleri (P10 son paragraf)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()

    def log(msg):
        print(f"[{(time.time() - t0) / 60:5.1f} dk] {msg}", flush=True)

    splits = [pd.read_csv(os.path.join(a.splits_dir, f"split{k}.csv")) for k in range(5)]
    slides = splits[0][["slide", "label"]].set_index("slide")["label"]
    fold = {s: k for k in range(5) for s in splits[k].loc[splits[k].split == "test", "slide"]}
    part = {r: {k: list(splits[k].loc[splits[k].split == r, "slide"]) for k in range(5)} for r in ("train", "val", "test")}
    train = {k: set(v) for k, v in part["train"].items()}
    pl = pd.read_csv(a.labels)
    pl["core"] = (pl.center == 1) | (pl.frac >= 0.25)
    core_idx = {s: g.idx.values for s, g in pl[pl.core].groupby("slide")}
    xy_all = np.load(a.coords)

    # 0) Öznitelikler RAM'e (float16). Oracle örnekleri P7b'de de float16 tutuluyordu.
    paths = index_features(a.feat_dir)
    if a.name_map and os.path.exists(a.name_map):
        nm = pd.read_csv(a.name_map)
        for o_, n_ in zip(nm.origin, nm.slide):
            if n_ not in paths and o_ in paths:
                paths[n_] = paths.pop(o_)
    miss = [s for s in slides.index if s not in paths]
    if miss:
        raise SystemExit(f"{len(miss)} slaytın özniteliği yok, ör. {miss[:5]}")
    F = {}
    for i, s in enumerate(slides.index):
        F[s] = load_features(paths[s]).half().numpy()
        if len(F[s]) != len(xy_all[s]):
            raise SystemExit(f"{s}: öznitelik {len(F[s])} yama, koordinat {len(xy_all[s])} -> sıralar uyuşmuyor")
        if i % 300 == 0:
            log(f"öznitelik {i}/{len(slides)}")
    log(f"öznitelikler RAM'de: {sum(v.nbytes for v in F.values()) / 1e9:.1f} GB")

    # 1) Oracle: oracle_probe ile aynı örnekleme sırası ve tohum (P7b/P9 UNI oracle'ının yeniden üretimi)
    rng = np.random.default_rng(a.seed)
    samp = {}
    for s, lab in slides.items():
        if lab != 0 and s not in core_idx:
            continue
        x = F[s]
        if lab == 0:
            sel = rng.choice(len(x), min(a.n_neg, len(x)), replace=False)
        else:
            ci = core_idx[s]
            sel = rng.choice(ci, min(a.n_pos, len(ci)), replace=False)
        samp[s] = (x[sel], int(lab != 0))

    def design(k, extra=None):
        tr = [s for s in train[k] if s in samp]
        X = np.concatenate([samp[s][0] for s in tr] + ([e[0] for e in extra] if extra else [])).astype(np.float32)
        y = np.concatenate([np.full(len(samp[s][0]), samp[s][1]) for s in tr]
                           + ([np.zeros(len(e[0]), int) for e in extra] if extra else []))
        sid = np.concatenate([np.full(len(samp[s][0]), s, dtype=object) for s in tr]
                             + ([np.full(len(e[0]), e[1], dtype=object) for e in extra] if extra else []))
        return X, y, sid

    def fit_lr(X, y, w=None):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000,
                                                                class_weight=None if w is not None else "balanced"))
        lr.fit(X, y, **({"logisticregression__sample_weight": w} if w is not None else {}))
        return lr

    def mine(probes, exclude=None):
        """Her eğitim negatif slaytından, o bölünmenin yoklamasına göre en yüksek skorlu a.hard_neg yama."""
        mined, idx = {k: [] for k in range(5)}, {}
        for s, lab in slides.items():
            ks = [k for k in range(5) if s in train[k]]
            if lab != 0 or not ks:
                continue
            x = F[s].astype(np.float32)
            for k in ks:
                sc = probes[k].decision_function(x)
                if exclude is not None:
                    sc[exclude[(k, s)]] = -np.inf
                top = np.argsort(sc)[::-1][:a.hard_neg]
                mined[k].append((F[s][top], s))
                idx[(k, s)] = top
        return mined, idx

    probes0 = {}
    for k in range(5):
        X, y, _ = design(k)
        probes0[k] = fit_lr(X, y)
        log(f"oracle bölünme {k}: {int(y.sum())} pozitif / {int((y == 0).sum())} negatif yama")
    mined1, idx1 = mine(probes0)
    log("zor negatifler toplandı")
    probes = {}
    for k in range(5):
        X, y, _ = design(k, mined1[k])
        probes[k] = fit_lr(X, y)
    del probes0
    log("zor negatifli oracle hazır")

    # 2) Her bölünme: doğrulama ve test slaytlarında yama skorları, eşikler, boyut öznitelikleri
    from .models import build_model
    rows, pdiff, ep_used = [], [], {}
    top10 = {}
    for k in range(5):
        run = a.runs.format(k=k)
        cfg = json.load(open(os.path.join(run, "config.json")))
        assert cfg["model"] == "abmil", f"{run}: ABMIL değil"
        ep = json.load(open(os.path.join(run, "rule_epochs.json")))[a.rule]
        ep_used[k] = ep
        model = build_model("abmil", cfg["dim_in"])
        model.load_state_dict(torch.load(os.path.join(run, f"ckpt_{a.rule}.pt"), map_location="cpu"))
        model.to(dev).eval()
        pr = {}
        for role in ("val", "test"):
            d = pd.read_csv(os.path.join(run, f"preds_epochs_{role}.csv"))
            pr[role] = d[d.epoch == ep].set_index("slide")
        per = {}
        for role in ("val", "test"):
            for s in part[role][k]:
                x32 = F[s].astype(np.float32)
                with torch.no_grad():
                    xt = torch.from_numpy(x32).to(dev)
                    h = model.fc(xt)
                    att = model.attn_w(model.attn_V(h) * model.attn_U(h)).squeeze(-1)
                    inst = model.classifier(h)
                    z = (torch.softmax(att, 0).unsqueeze(-1) * h).sum(0)
                    p = torch.softmax(model.classifier(z), -1).cpu().numpy()
                    tum = (torch.logsumexp(inst[:, 1:], -1) - inst[:, 0]).cpu().numpy()
                    w = torch.softmax(att, 0).cpu().numpy()
                    att = att.cpu().numpy()
                pdiff.append(np.abs(p - pr[role].loc[s, P_COLS].values.astype(float)).max())
                per[(role, s)] = {"oracle": probes[k].decision_function(x32), "attn": att, "inst": tum}
                # P12b: softmax dikkatinin çekirdek tümör yamalarına düşen toplamı
                ci_ = core_idx.get(s)
                per[(role, s)]["mass"] = (float(w[ci_].sum()), len(ci_)) if ci_ is not None else (np.nan, 0)
                if role == "test":
                    top10[s] = np.sort(per[(role, s)]["oracle"])[::-1][:10]
        thr = {}
        for sc in SCORERS:
            v = np.concatenate([per[("val", s)][sc] for s in part["val"][k] if slides[s] == 0])
            thr[sc] = (np.quantile(v, a.q1), np.quantile(v, a.q2))
        for (role, s), d in per.items():
            r = {"slide": s, "label": int(slides[s]), "k": k, "role": role, "fold": fold[s],
                 **{c: float(pr[role].loc[s, c]) for c in P_COLS},
                 "attn_mass_core": d["mass"][0], "n_core": d["mass"][1]}
            for sc in SCORERS:
                for fn, fv in size_feats(d[sc], xy_all[s], *thr[sc]).items():
                    r[f"{sc}_{fn}"] = fv
            rows.append(r)
        del per
        log(f"bölünme {k} puanlandı (epoch {ep}; eşikler oracle {thr['oracle'][0]:.2f}, dikkat {thr['attn'][0]:.2f})")
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "slides.csv"), index=False)
    pdiff = np.array(pdiff)
    log(f"kayıtlı olasılık ile yeniden hesaplanan arasındaki fark: medyan {np.median(pdiff):.4f}, %95 {np.quantile(pdiff, .95):.4f}")
    if np.quantile(pdiff, .95) > 0.02:
        raise SystemExit("ckpt ağırlıkları kayıtlı epoch tahminleriyle uyuşmuyor; kapı hesaplanmadı")

    # 3) İkinci aşama ve ölçüler (test rolündeki satırlar: her slayt bir kez)
    T = D[D.role == "test"].sort_values(["k", "slide"]).reset_index(drop=True)
    y, f = T.label.values, T.fold.values

    def X_of(d, cols):
        base = np.log(np.clip(d[P_COLS].values, 1e-6, None))
        return np.hstack([base] + ([d[cols].values] if cols else []))

    arms = {"A1": [], "A1u": [], "A2": [f"oracle_{c}" for c in SIZE], "A3": [f"attn_{c}" for c in SIZE],
            "A2d": [f"oracle_{c}" for c in SIZE + DET], "A3d": [f"attn_{c}" for c in SIZE + DET],
            "A3i": [f"inst_{c}" for c in SIZE]}
    P = {"A0": T[P_COLS].values}
    for name, cols in arms.items():
        out = np.zeros((len(T), 4))
        for k in range(5):
            tr, te = D[(D.k == k) & (D.role == "val")], (T.k == k).values
            out[te] = stage2(X_of(tr, cols), tr.label.values, X_of(T[te], cols), balanced=(name != "A1u"))
        P[name] = out
    for name in ("A1", "A2", "A3"):  # çapraz uydurma: ikinci aşama diğer 4 katın test satırlarıyla
        out = np.zeros((len(T), 4))
        for k in range(5):
            tr, te = T[T.k != k], (T.k == k).values
            out[te] = stage2(X_of(tr, arms[name]), tr.label.values, X_of(T[te], arms[name]))
        P[name + "xf"] = out

    res = {}
    for name, Pm in P.items():
        pred = Pm.argmax(1)
        cm = confusion(y, pred)
        f1, rec = f1s(cm)
        res[name] = {"macro_f1": f1.mean(), "f1": f1, "rec": rec, "cm": cm, "mm_auc": mm_auc(Pm, y, f),
                     "mm_conf": int(cm[2, 3] + cm[3, 2]), "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
                     "bacc": rec.mean()}

    # Eşleştirilmiş bootstrap, kat×sınıf tabakalı
    rng_b = np.random.default_rng(1)
    strata = [np.where((f == k) & (y == c))[0] for k in range(5) for c in range(4)]
    strata = [s_ for s_ in strata if len(s_)]
    preds = {n: Pm.argmax(1) for n, Pm in P.items()}
    pairs = [("A1", "A0"), ("A1u", "A0"), ("A2", "A1"), ("A3", "A1"), ("A2d", "A1"), ("A3d", "A1"), ("A3i", "A1"),
             ("A2xf", "A1xf"), ("A3xf", "A1xf")]
    bf = {pq: [] for pq in pairs}
    bm = {pq: [] for pq in pairs}
    for _ in range(a.n_boot):
        ii = np.concatenate([rng_b.choice(s_, len(s_)) for s_ in strata])
        yy, ff = y[ii], f[ii]
        mf = {n: f1s(confusion(yy, preds[n][ii]))[0].mean() for n in P}
        ma = {n: mm_auc(P[n][ii], yy, ff) for n in {x for pq in pairs for x in pq}}
        for pq in pairs:
            bf[pq].append(mf[pq[0]] - mf[pq[1]])
            bm[pq].append(ma[pq[0]] - ma[pq[1]])
    ci = {pq: (res[pq[0]]["macro_f1"] - res[pq[1]]["macro_f1"], *np.percentile(bf[pq], [2.5, 97.5])) for pq in pairs}
    cim = {pq: (res[pq[0]]["mm_auc"] - res[pq[1]]["mm_auc"], *np.percentile(bm[pq], [2.5, 97.5])) for pq in pairs}

    # Yazım
    L = [f"P10 evreleme kapısı | {a.runs} | kural {a.rule}, epoch'lar {ep_used} | test slaytı {len(T)} "
         f"(ITC {int((y == 1).sum())}, mikro {int((y == 2).sum())}, makro {int((y == 3).sum())})", ""]
    ab_itc = fold_auc(1 - T.p_negative.values, y, f, 1)
    or_itc = fold_auc(np.array([top10[s][0] for s in T.slide]), y, f, 1)
    L.append(f"Kat içi ITC-negatif AUC: oracle (maks) {or_itc:.3f} | ABMIL {ab_itc:.3f} "
             f"(P10 UNI seed 0'da 0,857 / 0,842)")
    L += ["", f"{'kol':6s}{'Macro-F1':>9s}{'F1 N/ITC/Mi/Ma':>24s}{'duyarlılık N/ITC/Mi/Ma':>26s}"
              f"{'mikro-makro AUC':>16s}{'Mi<->Ma':>8s}{'QWK':>7s}{'bAcc':>7s}"]
    for n, r in res.items():
        L.append(f"{n:6s}{r['macro_f1']:9.3f}{' '.join(f'{v:.2f}' for v in r['f1']):>24s}"
                 f"{' '.join(f'{v:.2f}' for v in r['rec']):>26s}{r['mm_auc']:16.3f}{r['mm_conf']:8d}{r['qwk']:7.3f}{r['bacc']:7.3f}")
    L += ["", "Karışıklık matrisleri (satır = gerçek N/ITC/Mi/Ma):"]
    for n in ("A0", "A1", "A2", "A3"):
        L.append(f"  {n}: " + " | ".join(" ".join(f"{v:3d}" for v in row) for row in res[n]["cm"]))
    L += ["", "Farklar (eşleştirilmiş bootstrap %95 GA):"]
    for pq in pairs:
        d0, lo, hi = ci[pq]
        m0, mlo, mhi = cim[pq]
        L.append(f"  {pq[0]:5s} − {pq[1]:5s}  Macro-F1 {d0:+.3f} [{lo:+.3f}, {hi:+.3f}]   "
                 f"mikro-makro AUC {m0:+.3f} [{mlo:+.3f}, {mhi:+.3f}]")

    # Öngörüler ve karar kuralı (P10)
    cm0 = res["A0"]["cm"]
    L += ["", "P10 öngörüleri, bu koşuda:",
          f"  1. A0 ITC duyarlılığı {res['A0']['rec'][1]:.2f} (≤ 0,20?) | yanlış mikrolar: negatif {cm0[2, 0]}, "
          f"ITC {cm0[2, 1]}, makro {cm0[2, 3]} (negatif > makro?) -> "
          f"{'tuttu' if res['A0']['rec'][1] <= 0.20 and cm0[2, 0] > cm0[2, 3] else 'tutmadı'}",
          f"  2. A0 mikro-makro AUC {res['A0']['mm_auc']:.3f} (≥ 0,90?) -> {'tuttu' if res['A0']['mm_auc'] >= 0.90 else 'tutmadı'}",
          f"  3. A1 − A0 Macro-F1 {ci[('A1', 'A0')][0]:+.3f} (≥ +0,02?) -> {'tuttu' if ci[('A1', 'A0')][0] >= 0.02 else 'tutmadı'}"]
    dO, loO, _ = ci[("A2", "A1")]
    dM, loM, _ = ci[("A3", "A1")]
    mech = cim[("A2", "A1")][0] > 0
    if dO < 0.01:
        sc_, act = "A", "boyut körlüğü desteklenmiyor; Seçenek 2 kapanır"
    elif loO <= 0:
        sc_, act = "D", "kararsız; Seçenek 2'ye zaman yatırılmaz"
    elif not mech:
        sc_, act = "A*", "kazanç boyuttan gelmiyor (mikro-makro ayrımı artmıyor); Seçenek 2 için A gibi"
    elif loM > 0 and dM >= dO / 2:
        sc_, act = "B", "Seçenek 2: zayıf denetimli dikkat haritası geometrisi başlığı"
    else:
        sc_, act = "C", "Seçenek 2: yöntem, MIL'in boyut bilgisini çıkaramamasını kapatmak"
    L += ["", f"KARAR: senaryo {sc_} — {act}",
          f"  Δ_O (A2 − A1) {dO:+.3f}, alt sınır {loO:+.3f} | Δ_M (A3 − A1) {dM:+.3f}, alt sınır {loM:+.3f} | "
          f"mikro-makro AUC farkı A2 − A1 {cim[('A2', 'A1')][0]:+.3f}"]
    L.append(f"\nsüre: {(time.time() - t0) / 60:.1f} dk")
    txt = "\n".join(L)
    print(txt, flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)
    pd.DataFrame([{"kol": n, **{k_: v for k_, v in r.items() if k_ not in ("f1", "rec", "cm")},
                   **{f"f1_{LABEL_NAMES[i]}": r["f1"][i] for i in range(4)},
                   **{f"rec_{LABEL_NAMES[i]}": r["rec"][i] for i in range(4)}} for n, r in res.items()]
                 ).to_csv(os.path.join(a.out, "arms.csv"), index=False)
    pd.DataFrame([{"kol": f"{p_} − {q_}", "f1_fark": ci[(p_, q_)][0], "f1_lo": ci[(p_, q_)][1], "f1_hi": ci[(p_, q_)][2],
                   "mm_fark": cim[(p_, q_)][0], "mm_lo": cim[(p_, q_)][1], "mm_hi": cim[(p_, q_)][2]} for p_, q_ in pairs]
                 ).to_csv(os.path.join(a.out, "diffs.csv"), index=False)
    if not a.robust:
        return

    # 4) Oracle sağlamlık kontrolleri (P9'u sınar). Kat içi ITC ve mikro AUC, test slaytları.
    log("sağlamlık kontrolleri başlıyor")
    ys = np.array([slides[s] for s in top10])
    fs_ = np.array([fold[s] for s in top10])
    tt = np.array(list(top10.values()))
    R = {"oracle LR maks (P9 kurulumu)": tt[:, 0]}
    for kk in (3, 5, 10):
        R[f"okuma: ilk {kk} ortalaması"] = tt[:, :kk].mean(1)

    def score_test(fn):
        return np.array([fn[fold[s]](F[s].astype(np.float32)).max() for s in top10])

    # Slayt-dengeli: her slaytın toplam ağırlığı 1; sonra iki sınıfın toplamı eşitlenir
    probes_w = {}
    for k in range(5):
        X, yk, sid = design(k, mined1[k])
        cnt = pd.Series(sid).value_counts()
        w = 1.0 / cnt.reindex(sid).values
        w[yk == 1] *= w[yk == 0].sum() / w[yk == 1].sum()
        probes_w[k] = fit_lr(X, yk, w * len(w) / w.sum())
    R["slayt-dengeli ağırlık"] = score_test({k: v.decision_function for k, v in probes_w.items()})
    del probes_w
    log("slayt-dengeli bitti")
    mined2, _ = mine(probes, exclude=idx1)
    probes2 = {}
    for k in range(5):
        X, yk, _ = design(k, mined1[k] + mined2[k])
        probes2[k] = fit_lr(X, yk)
    R["2. tur zor negatif"] = score_test({k: v.decision_function for k, v in probes2.items()})
    del probes2, mined2
    log("2. tur zor negatif bitti")
    from .oracle_probe import train_mlp
    mlps = {}
    for k in range(5):
        X, yk, _ = design(k, mined1[k])
        mlps[k] = train_mlp(X, yk, dev, a.seed + k)
    R["MLP (zor negatifli veri)"] = score_test(mlps)
    log("MLP bitti")
    ab = T.set_index("slide").reindex(list(top10))
    ab_v = 1 - ab.p_negative.values
    L2 = ["Oracle sağlamlık kontrolleri (P10). Kat içi tümör-negatif AUC, test slaytları.", "",
          f"{'':34s}{'ITC':>8s}{'mikro':>8s}{'ITC − ABMIL-UNI':>18s}"]
    ab_itc2 = fold_auc(ab_v, ys, fs_, 1)
    L2.append(f"{'ABMIL-UNI (seed 0, auc)':34s}{ab_itc2:8.3f}{fold_auc(ab_v, ys, fs_, 2):8.3f}")
    worst = 0.0
    for n, v in R.items():
        g = fold_auc(v, ys, fs_, 1) - ab_itc2
        worst = max(worst, g)
        L2.append(f"{n:34s}{fold_auc(v, ys, fs_, 1):8.3f}{fold_auc(v, ys, fs_, 2):8.3f}{g:+18.3f}")
    L2.append("")
    L2.append("KARAR: " + ("bir varyant ABMIL-UNI'yi ≥ 0,05 geçiyor -> 'UNI'de MIL tavanda' cümlesi geri çekilir"
                           if worst >= 0.05 else "hiçbir varyant ABMIL-UNI'yi 0,05 geçmiyor -> P9 cümlesi durur"))
    txt2 = "\n".join(L2)
    print("\n" + txt2, flush=True)
    open(os.path.join(a.out, "robust.txt"), "w").write(txt2)
    log("bitti")


if __name__ == "__main__":
    main()
