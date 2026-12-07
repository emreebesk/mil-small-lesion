"""Teşhis: öznitelik tavanı (D1) ve MIL dikkat sırası (D2). Öngörüler P5/P6: docs/predictions.md.

D1 - Piksel etiketli yama sınıflandırıcısı ("oracle"; MIL değil, zayıf denetim varsayımını bilerek çiğner):
    Her bölünme k için yalnızca o bölünmenin eğitim slaytları kullanılır.
    Pozitif: tümörlü eğitim slaytlarının çekirdek yamaları (merkezi tümörde ya da en az %25'i tümör), slayt başına en çok P.
    Negatif: negatif eğitim slaytlarından rastgele N yama.
    Birincil: lojistik regresyon (doğrusal yoklama). İkincil: tek gizli katmanlı MLP.
    Test slaytında slayt skoru = en yüksek yama skoru (ikincil: en yüksek 5 yamanın ortalaması).
    Soru: CONCH 20x yama özniteliğinde ITC sinyali var mı; MIL bu tavanın ne kadar altında?
D2 - Eğitilmiş MIL modelinin okuma dikkatinde tümör yamasının sırası (ABMIL ve pool=attn WiKG).
    Varsayılan best.pt eski kurala (val macro-F1) göre kaydedildi; birincil (auc) kuralın epoch'u değil.
    Seed 1-2 koşularında --attn-ckpt ckpt_auc.pt ile seçilen epoch'ta ölçülür.

Kullanım (Colab):
    python -m src.oracle_probe --feat-dir /content/feats --labels meta/patch_labels.csv.gz \
        --mil ABMIL "$S/auc/p0_abmil_s{k}" --mil "WiKG6" "$S/auc/p0_wikg6_s{k}" \
        --attn ABMIL "$R/p0_abmil_s{k}" --attn "WiKG fix" "$R/p0_wikg6_fix_s{k}" --out "$R/oracle"
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import index_features, load_features
from .evaluate import LABEL_NAMES
from .pool_seeds import fast_auc

CLASSES = [(1, "itc"), (2, "micro"), (3, "macro")]


def train_mlp(X, y, device, seed, epochs=15):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    m = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.25), nn.Linear(256, 1)).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), device=device))
    for _ in range(epochs):
        m.train()
        for b in torch.randperm(len(Xt), device=device).split(1024):
            loss = loss_fn(m(Xt[b]).squeeze(-1), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    m.eval()
    mu_t = torch.tensor(mu, dtype=torch.float32, device=device)
    sd_t = torch.tensor(sd, dtype=torch.float32, device=device)

    @torch.no_grad()
    def score(x):
        return m((torch.as_tensor(x, dtype=torch.float32, device=device) - mu_t) / sd_t).squeeze(-1).cpu().numpy()
    return score


def load_mil(run_dir, device, ckpt="best.pt"):
    from .models import build_model
    if not os.path.exists(os.path.join(run_dir, ckpt)):
        print(f"uyarı: {run_dir}/{ckpt} yok, bu bölünmede dikkat ölçülmeyecek", flush=True)
        return None
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model = build_model(cfg["model"], cfg["dim_in"], topk=cfg.get("topk", 6), mean_mix=not cfg.get("no_mean_mix", False),
                        fix_einsum=cfg.get("fix_einsum", False), ka_scale=cfg.get("ka_scale", False),
                        self_gate=cfg.get("self_gate", False), chunk=4096, pool=cfg.get("pool", "attn"))
    model.load_state_dict(torch.load(os.path.join(run_dir, ckpt), map_location=device))
    model.to(device).eval()
    if cfg["model"] == "abmil":
        return lambda x: model(x, return_attn=True)[1]
    if cfg.get("pool", "attn") != "attn":
        return None
    box = {}
    model.readout.gate_nn.register_forward_hook(lambda mod, inp, out: box.__setitem__("g", out))

    def attn(x):
        model(x.unsqueeze(0))
        return torch.softmax(box["g"].squeeze(-1).float(), 0)
    return attn


def rank_of_best(scores, idx):
    """idx içindeki en yüksek skorlu yamanın, tüm yamalar arasındaki sırası (0 = en üstte)."""
    if len(idx) == 0:
        return np.nan
    return int((scores > scores[idx].max()).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--feat-dir", required=True, nargs="+",
                    help="birden fazla verilirse aynı yamaların öznitelikleri yan yana eklenir (temel model birleşimi)")
    ap.add_argument("--labels", default="meta/patch_labels.csv.gz")
    ap.add_argument("--n-pos", type=int, default=200)
    ap.add_argument("--n-neg", type=int, default=200)
    ap.add_argument("--hard-neg", type=int, default=0,
                    help=">0 ise her eğitim negatif slaytından bu kadar en zor yama eklenip yoklama yeniden eğitilir")
    ap.add_argument("--mil", nargs=2, action="append", default=[], metavar=("AD", "DESEN"),
                    help="preds_test.csv içeren koşu klasörü deseni ({k} = bölünme); aynı ölçümle yan yana")
    ap.add_argument("--attn", nargs=2, action="append", default=[], metavar=("AD", "DESEN"),
                    help="best.pt + config.json içeren koşu klasörü deseni; D2 dikkat sırası")
    ap.add_argument("--attn-ckpt", default="best.pt",
                    help="dikkat için ağırlık dosyası: best.pt (eski kural) ya da ckpt_auc.pt / ckpt_nll.pt ...")
    ap.add_argument("--attn-classes", default="itc,micro")
    ap.add_argument("--check-counts", default=None,
                    help="patch_counts.csv (slide,n): her slaytın yama sayısı bununla aynı değilse durur. "
                         "Başka bir temel modelin öznitelikleri XML etiketleriyle aynı yama sırasında mı diye")
    ap.add_argument("--no-mlp", action="store_true", help="ikincil MLP yoklamasını atla (hız)")
    ap.add_argument("--name-map", default="meta/name_convert.csv",
                    help="origin,slide CSV: özgün Camelyon16 adlarını Camelyon+ adlarına çevirir")
    ap.add_argument("--drop-mismatch", action="store_true",
                    help="yama sayısı tutmayan slaytları durmak yerine bütün analizden çıkar (raporlanır)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    splits = [pd.read_csv(os.path.join(a.splits_dir, f"split{k}.csv")) for k in range(5)]
    slides = splits[0][["slide", "label"]].set_index("slide")["label"]
    fold = {s: k for k in range(5) for s in splits[k].loc[splits[k].split == "test", "slide"]}
    train = {k: set(splits[k].loc[splits[k].split == "train", "slide"]) for k in range(5)}
    pl = pd.read_csv(a.labels)
    pl["core"] = (pl.center == 1) | (pl.frac >= 0.25)
    hit_idx = {s: g.idx.values for s, g in pl.groupby("slide")}
    core_idx = {s: g.idx.values for s, g in pl[pl.core].groupby("slide")}
    dirs = [index_features(d) for d in a.feat_dir]
    # Bazı temel modellerin zip'lerinde Camelyon16 eğitim slaytları özgün adlarıyla (normal_xxx, tumor_xxx) duruyor
    if a.name_map and os.path.exists(a.name_map):
        nm = pd.read_csv(a.name_map)
        for dd in dirs:
            for o, n in zip(nm.origin, nm.slide):
                if n not in dd and o in dd:
                    dd[n] = dd.pop(o)
    for d, dd in zip(a.feat_dir, dirs):
        miss = [s for s in slides.index if s not in dd]
        if miss:
            raise SystemExit(f"{d}: {len(miss)} slaytın öznitelik dosyası yok, ör. {miss[:5]}")

    def feats(s):
        xs = [load_features(d[s]) for d in dirs]
        if len({x.shape[0] for x in xs}) > 1:
            raise SystemExit(f"{s}: öznitelik kaynakları arasında yama sayısı farklı {[x.shape[0] for x in xs]}")
        return (xs[0] if len(xs) == 1 else torch.cat(xs, dim=1)), xs[0]
    attn_cls = {n: c for c, n in CLASSES if n in a.attn_classes.split(",")}

    if a.check_counts:
        import h5py
        from .dataset import FEATURE_KEYS
        cc = pd.read_csv(a.check_counts)
        want = cc.set_index("slide")["n" if "n" in cc else "n_patches"]

        def count(p):
            if p.endswith(".h5"):
                with h5py.File(p, "r") as h:
                    return h[next(k for k in FEATURE_KEYS if k in h)].shape[-2]
            return load_features(p).shape[0]
        bad = []
        for s in slides.index:
            ns = [count(dd[s]) for dd in dirs]
            if any(n != want.get(s, -1) for n in ns):
                bad.append((s, ns, int(want.get(s, -1)), LABEL_NAMES[slides[s]]))
        if bad and not a.drop_mismatch:
            raise SystemExit(f"yama sayısı uyuşmuyor: {len(bad)} slayt, ör. {bad[:5]} -> etiketler bu özniteliklere uygulanamaz")
        if bad:
            slides = slides.drop([b[0] for b in bad])
            print(f"yama sayısı uyuşmayan {len(bad)} slayt bütün analizden çıkarıldı: {bad}", flush=True)
        print(f"yama sayıları tutuyor ({len(slides)} slayt, {time.time() - t0:.0f} sn)", flush=True)
        dropped = [b[0] for b in bad]
    else:
        dropped = []

    # 1) Eğitim örnekleri: her slayttan bir kez çek (bölünmeden bağımsız), sonra bölünmeye göre seç
    samp = {}
    for s, lab in slides.items():
        if lab != 0 and s not in core_idx:
            continue  # annotasyonsuz ya da çekirdek yaması olmayan tümörlü slayt eğitimde kullanılmaz
        x = feats(s)[0].numpy()
        if lab == 0:
            sel = rng.choice(len(x), min(a.n_neg, len(x)), replace=False)
        else:
            ci = core_idx[s]
            sel = rng.choice(ci, min(a.n_pos, len(ci)), replace=False)
        samp[s] = (x[sel].astype(np.float16), int(lab != 0))
    print(f"örnekleme bitti: {len(samp)} slayt ({time.time() - t0:.0f} sn)", flush=True)

    def fit(k, extra=None):
        tr = [s for s in train[k] if s in samp]
        X = np.concatenate([samp[s][0] for s in tr] + ([extra] if extra is not None else [])).astype(np.float32)
        y = np.concatenate([np.full(len(samp[s][0]), samp[s][1]) for s in tr]
                           + ([np.zeros(len(extra), int)] if extra is not None else []))
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))
        lr.fit(X, y)
        print(f"bölünme {k}: {int(y.sum())} pozitif / {int((y == 0).sum())} negatif yama ({time.time() - t0:.0f} sn)", flush=True)
        out = {"lr": lr.decision_function}
        if not a.no_mlp:
            out["mlp"] = train_mlp(X, y, device, a.seed + k)
        return out

    probes = {k: fit(k) for k in range(5)}

    # 1b) İsteğe bağlı zor negatif madenciliği: her eğitim negatif slaytının, o bölünmenin LR yoklamasına
    #     göre en yüksek skorlu yamaları eğitime eklenir ve yoklamalar yeniden eğitilir (tek tur).
    if a.hard_neg:
        mined = {k: [] for k in range(5)}
        for s, lab in slides.items():
            ks = [k for k in range(5) if s in train[k]]
            if lab != 0 or not ks:
                continue
            x = feats(s)[0].numpy()
            for k in ks:
                top = np.argsort(probes[k]["lr"](x))[::-1][:a.hard_neg]
                mined[k].append(x[top].astype(np.float16))
        print(f"zor negatifler toplandı ({time.time() - t0:.0f} sn)", flush=True)
        probes = {k: fit(k, np.concatenate(mined[k])) for k in range(5)}
        del mined
    del samp

    # 2) Her slayt kendi test katının yoklamasıyla puanlanır; seçili sınıflarda MIL dikkati
    mil_attn = {(name, k): load_mil(pat.format(k=k), device, a.attn_ckpt) for name, pat in a.attn for k in range(5)}
    rows = []
    for i, (s, lab) in enumerate(slides.items()):
        k = fold[s]
        xc, x = feats(s)  # x: ilk kaynak (MIL dikkati bununla eğitildi)
        xn = xc.numpy()
        hi, co = hit_idx.get(s, np.array([], int)), core_idx.get(s, np.array([], int))
        r = {"slide": s, "label": int(lab), "fold": k, "n": len(xn), "has_ann": s in hit_idx,
             "n_hit": len(hi), "n_core": len(co)}
        for pn, fn in probes[k].items():
            sc = fn(xn)
            top = np.sort(sc)[::-1]
            r[f"{pn}_max"], r[f"{pn}_top5"] = top[0], top[:5].mean()
            r[f"{pn}_rank_hit"], r[f"{pn}_rank_core"] = rank_of_best(sc, hi), rank_of_best(sc, co)
        if LABEL_NAMES[lab] in attn_cls and len(hi):
            for name, _ in a.attn:
                fn = mil_attn[(name, k)]
                if fn is None:
                    continue
                with torch.no_grad():
                    w = fn(x.to(device)).float().cpu().numpy()
                r[f"{name}_rank_hit"], r[f"{name}_rank_core"] = rank_of_best(w, hi), rank_of_best(w, co)
                r[f"{name}_mass_hit"] = float(w[hi].sum())
                r[f"{name}_mass_uniform"] = len(hi) / len(w)
        rows.append(r)
        if i % 200 == 0:
            print(f"puanlama {i}/{len(slides)} ({time.time() - t0:.0f} sn)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "slides.csv"), index=False)

    # 3) AUC: tümör sınıfı vs negatif, kat içi ortalama ve birleşik
    scores = {"oracle LR (maks)": df.set_index("slide")["lr_max"], "oracle LR (ilk 5)": df.set_index("slide")["lr_top5"]}
    if "mlp_max" in df:
        scores.update({"oracle MLP (maks)": df.set_index("slide")["mlp_max"], "oracle MLP (ilk 5)": df.set_index("slide")["mlp_top5"]})
    for name, pat in a.mil:
        p = pd.concat([pd.read_csv(os.path.join(pat.format(k=k), "preds_test.csv")) for k in range(5)])
        scores[name] = (1 - p.set_index("slide")[f"p_{LABEL_NAMES[0]}"]).reindex(df.slide)
    base = df.set_index("slide")
    y, f = base.label.values, base.fold.values

    def within(sc, c, mask=None):
        v = sc.reindex(base.index).values
        out = []
        for k in range(5):
            pos = (y == c) & (f == k) & (True if mask is None else mask)
            neg = (y == 0) & (f == k)
            if pos.sum() and neg.sum():
                out.append(fast_auc(v[pos], v[neg]))
        return float(np.mean(out))

    def pooled(sc, c, mask=None):
        v = sc.reindex(base.index).values
        pos = (y == c) & (True if mask is None else mask)
        return fast_auc(v[pos], v[y == 0])

    lines = ["Tümör-negatif AUC (kat içi ortalama | birleşik). Oracle = piksel etiketli yama sınıflandırıcısı.", ""]
    lines.append(f"{'':22s}" + "".join(f"{n:>18s}" for _, n in CLASSES))
    for name, sc in scores.items():
        lines.append(f"{name:22s}" + "".join(f"{within(sc, c):8.3f} | {pooled(sc, c):.3f}  " for c, _ in CLASSES))

    has_core = (base.n_core > 0).values
    ann = base.has_ann.values
    lines += ["", "ITC alt kümeleri (kat içi | birleşik):"]
    for title, m in [(f"çekirdek yaması olan (n={int(((y == 1) & has_core).sum())})", has_core),
                     (f"çekirdek yaması olmayan, annotasyonlu (n={int(((y == 1) & ann & ~has_core).sum())})", ann & ~has_core)]:
        lines.append(f"  {title}")
        for name, sc in scores.items():
            lines.append(f"    {name:22s} {within(sc, 1, m):.3f} | {pooled(sc, 1, m):.3f}")

    # 4) Önceden yazılan karar: Δ = oracle LR (maks) - ilk MIL modeli, kat içi ITC AUC; eşleştirilmiş bootstrap
    if a.mil:
        ref = a.mil[0][0]
        o, mm = scores["oracle LR (maks)"].reindex(base.index).values, scores[ref].reindex(base.index).values
        for c, n in CLASSES[:2]:
            d0 = within(scores["oracle LR (maks)"], c) - within(scores[ref], c)
            bs = []
            for _ in range(a.n_boot):
                diffs = []
                for k in range(5):
                    pos, neg = np.where((y == c) & (f == k))[0], np.where((y == 0) & (f == k))[0]
                    pb, nb = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
                    diffs.append(fast_auc(o[pb], o[nb]) - fast_auc(mm[pb], mm[nb]))
                bs.append(np.mean(diffs))
            lo, hi_ = np.percentile(bs, [2.5, 97.5])
            lines.append(f"\nΔ {n} (oracle LR maks - {ref}, kat içi): {d0:+.3f} [{lo:+.3f}, {hi_:+.3f}]")
            if n == "itc":
                verdict = ("MIL tarafında boşluk var (P5 karar kuralı: Δ ≥ 0,10 ve alt sınır > 0)" if d0 >= 0.10 and lo > 0 else
                           "öznitelik tavanı (P5 karar kuralı: Δ < 0,05)" if d0 < 0.05 else "arada: karar D2'ye kalır")
                lines.append(f"  -> {verdict}")

    # 5) Sıra: annotasyonlu ITC/mikro slaytlarda en iyi tümör yamasının sırası
    rank_cols = ["lr"] + [name for name, _ in a.attn]
    for cname, c in attn_cls.items():
        d = df[(df.label == c) & (df.n_hit > 0)]
        lines += ["", f"{cname}: annotasyonlu ve tümöre değen yaması olan {len(d)} test slaytı. "
                      "En iyi tümör yamasının sırası (0 = en üstte)"]
        lines.append(f"  {'':12s}{'ilk 1':>8s}{'ilk 10':>8s}{'ilk %1':>8s}{'medyan sıra':>13s}{'medyan dikkat payı (düzgün)':>32s}")
        for rc in rank_cols:
            if f"{rc}_rank_hit" not in d:
                continue
            dd = d[d[f"{rc}_rank_hit"].notna()]
            if not len(dd):
                continue
            rk = dd[f"{rc}_rank_hit"]
            pct = rk / dd.n
            mass = (f"{dd[f'{rc}_mass_hit'].median():.4f} ({dd[f'{rc}_mass_uniform'].median():.4f})"
                    if f"{rc}_mass_hit" in dd else "")
            lines.append(f"  {('oracle LR' if rc == 'lr' else rc):12s}{(rk == 0).mean():8.0%}{(rk < 10).mean():8.0%}"
                         f"{(pct < 0.01).mean():8.0%}{rk.median():13.0f}{mass:>32s}   n={len(dd)}")
    lines.append(f"\ndikkat ağırlıkları: {a.attn_ckpt} | zor negatif (slayt başına): {a.hard_neg}")
    if dropped:
        lines.append(f"analiz dışı bırakılan slaytlar (yama sayısı tutmadı): {dropped}")
    lines.append(f"süre: {(time.time() - t0) / 60:.1f} dk")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
