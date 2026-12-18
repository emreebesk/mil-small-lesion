"""Bildiri şekilleri için veri dışa aktarımı (Colab). Çıktı: $R/figdata.zip (birkaç MB); şekiller yerelde çizilir.

İçerik:
  slides_<koşu>.csv   stage_gate çıktıları (boyut öznitelikleri, attn_mass_core, n_core, A0 olasılıkları)
  preds.csv           test tahminleri, seed × kol (A0 = ABMIL, A1, A3, ABMIL-Σ), `auc` epoch'u
  maps.npz            seçilen slaytlarda yama düzeyi: ABMIL ham skor ve softmax ağırlığı, ABMIL-Σ sigmoid ağırlığı,
                      o bölünmenin dikkat eşikleri (τ1, τ2)
  maps_meta.csv       seçilen slaytlar: etiket, bölünme, XML çapı, dikkat çapı, kolların tahminleri, seçilme nedeni
  mass.csv            (sonradan) maskeli bütün tümörlü test slaytlarında (UNI seed 0) çekirdek yama sayısı, softmax
                      dikkatinin çekirdeğe düşen payı, ABMIL-Σ sigmoid ağırlıklarının çekirdek ve toplam toplamı
  kontrol.txt         yeniden hesaplanan boyut özniteliklerinin slides.csv ile uyumu

Slayt seçimi kurala bağlı (elle seçim yok): UNI seed 0 test slaytları, maskeli; her sınıfta (ITC, mikro, makro) A3'ün doğru
bildiği ve XML çapı sınıf medyanına en yakın n slayt; mikro ve makroda ABMIL'in öbür sınıfa karıştırıp A3'ün düzelttiği 2'şer
slayt; ABMIL-Σ'nın tümörsüz sanıp A3'ün mikro bildiği en küçük 2 mikro; A3'ün doğru bildiği bir tümörsüz slayt.

Kullanım (Colab, repo kökünden): python -u -m src.fig_export [--skip-maps]
"""
import argparse
import json
import os
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from .dataset import index_features, load_features
from .p13_eval import TWOSTAGE, load_arm, run_done
from .pn_stage import SIG
from .robust import arm_probs
from .stage_gate import P_COLS, size_feats

GATES = ["p12_uni_s0", "p11_uni_s1", "p11_uni_s2", "p11_conch_s2"] + \
        [f"p16_{r}_uni_s{s}" for r in ("nll", "last") for s in (0, 1, 2)]
T0 = time.time()


def say(m):
    print(f"[{(time.time() - T0) / 60:6.1f} dk] {m}", flush=True)


def scores(model, x, dev):
    with torch.no_grad():
        h = model.fc(torch.from_numpy(x).to(dev))
        s = model.attn_w(model.attn_V(h) * model.attn_U(h)).squeeze(-1)
    return s.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="/content/drive/MyDrive/camelyonplus/results")
    ap.add_argument("--work", default="/content/figdata")
    ap.add_argument("--n-per-class", type=int, default=4)
    ap.add_argument("--skip-maps", action="store_true")
    ap.add_argument("--q1", type=float, default=0.999)
    ap.add_argument("--q2", type=float, default=0.9999)
    a = ap.parse_args()
    R, O = a.results, a.work
    os.makedirs(O, exist_ok=True)

    # A) stage_gate çıktıları
    for g in GATES:
        p = os.path.join(R, g, "slides.csv")
        if os.path.exists(p):
            shutil.copy(p, os.path.join(O, f"slides_{g}.csv"))
        else:
            say(f"yok, atlandı: {p}")

    # B) test tahminleri
    rows = []
    for s in (0, 1, 2):
        T, P = arm_probs(pd.read_csv(os.path.join(R, TWOSTAGE[s], "slides.csv")))
        idx = T.index
        arms = dict(P)
        if run_done(R, SIG(s)):
            sg, _ = load_arm(R, SIG(s))
            arms["ABMIL-Σ"] = sg.loc[idx, P_COLS].values.astype(float)
        for n, p in arms.items():
            df = pd.DataFrame(p, columns=P_COLS, index=idx).reset_index()
            df["label"], df["fold"], df["k"], df["seed"], df["arm"] = T.label.values, T.fold.values, T.k.values, s, n
            rows.append(df)
    pd.concat(rows).to_csv(os.path.join(O, "preds.csv"), index=False)
    say("slides ve preds yazıldı")

    if not a.skip_maps:
        export_maps(a, R, O)

    zp = os.path.join(R, "figdata.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(O)):
            z.write(os.path.join(O, f), f)
    say(f"tamam: {zp} ({os.path.getsize(zp) / 1e6:.1f} MB)")


def export_maps(a, R, O):
    from .models import build_model
    from .p11_p12 import ensure_feats

    f_uni = json.load(open(os.path.join(R, "p9uni_abmil_s0", "config.json")))["feat_dir"]
    ensure_feats("UNI", f_uni, os.path.join(os.path.dirname(R.rstrip("/")), "UNI.zip"), False)
    paths = index_features(f_uni)
    nm = pd.read_csv("meta/name_convert.csv")
    for o_, n_ in zip(nm.origin, nm.slide):
        if n_ not in paths and o_ in paths:
            paths[n_] = paths.pop(o_)
    xy_all = np.load("meta/patch_coords.npz")
    les = pd.read_csv("meta/lesion_stats.csv").set_index("slide")["largest_focus_mm"]
    pl = pd.read_csv("meta/patch_labels.csv.gz")
    pl = pl[(pl.center == 1) | (pl.frac >= 0.25)]
    core_idx = {s: g.idx.values for s, g in pl.groupby("slide")}

    D = pd.read_csv(os.path.join(R, "p12_uni_s0", "slides.csv"))
    T = D[D.role == "test"].set_index("slide")
    pr = pd.read_csv(os.path.join(O, "preds.csv"))
    pr = pr[pr.seed == 0]
    P = pd.DataFrame({arm: pd.Series(g[P_COLS].values.argmax(1), index=g.slide.values) for arm, g in pr.groupby("arm")})
    T = T.join(P).join(les)
    has_sig = "ABMIL-Σ" in T.columns

    # kurala bağlı slayt seçimi
    pick = []
    for c in (1, 2, 3):
        base = T[(T.label == c) & T.largest_focus_mm.notna()]
        med = base.largest_focus_mm.median()
        t = base[base.A3 == c].assign(d=lambda x: (x.largest_focus_mm - med).abs()).sort_values("d")
        pick += [(s, f"sınıf {c}: XML çapı medyana yakın, A3 doğru") for s in t.index[:a.n_per_class]]
    for c, other in ((2, 3), (3, 2)):
        base = T[(T.label == c) & T.largest_focus_mm.notna()]
        med = base.largest_focus_mm.median()
        t = base[(base.A0 == other) & (base.A3 == c)].assign(d=lambda x: (x.largest_focus_mm - med).abs()).sort_values("d")
        pick += [(s, f"ABMIL {other} dedi, A3 düzeltti") for s in t.index[:2]]
    if has_sig:
        base = T[(T.label == 2) & T.largest_focus_mm.notna()]
        t = base[(base["ABMIL-Σ"] == 0) & (base.A3 == 2)].sort_values("largest_focus_mm")
        pick += [(s, "ABMIL-Σ tümörsüz dedi, A3 mikro dedi") for s in t.index[:2]]
    pick += [(T[(T.label == 0) & (T.A3 == 0)].index[0], "tümörsüz, A3 doğru")]
    why = {}
    for s, w in pick:
        why.setdefault(s, w)
    say(f"{len(why)} harita slaytı seçildi")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    arrays, meta, chk, mass = {}, [], [], []
    for k in range(5):
        dim = json.load(open(os.path.join(R, f"p9uni_abmil_s{k}", "config.json")))["dim_in"]
        ab = build_model("abmil", dim)
        ab.load_state_dict(torch.load(os.path.join(R, f"p9uni_abmil_s{k}", "ckpt_auc.pt"), map_location="cpu"))
        ab.to(dev).eval()
        sg = None
        sgp = os.path.join(R, f"p14_abmilsig_s{k}_seed0", "ckpt_auc.pt")
        if os.path.exists(sgp):
            sg = build_model("abmil_sig", dim)
            sg.load_state_dict(torch.load(sgp, map_location="cpu"))
            sg.to(dev).eval()
        negs = D[(D.k == k) & (D.role == "val") & (D.label == 0)].slide.values
        v = np.concatenate([scores(ab, load_features(paths[s]).float().numpy(), dev) for s in negs])
        t1, t2 = np.quantile(v, a.q1), np.quantile(v, a.q2)
        say(f"bölünme {k}: {len(negs)} tümörsüz doğrulama slaytından τ1 {t1:.3f}, τ2 {t2:.3f}")
        todo = [s for s in T.index[T.k == k] if s in why or (T.loc[s, "label"] != 0 and s in core_idx)]
        for s in todo:
            x = load_features(paths[s]).float().numpy()
            r = scores(ab, x, dev)
            w = np.exp(r - r.max())
            w /= w.sum()
            rs = scores(sg, x, dev) if sg is not None else None
            sig = 1 / (1 + np.exp(-rs)) if rs is not None else None
            ci = core_idx.get(s)
            if ci is not None:
                mass.append({"slide": s, "label": int(T.loc[s, "label"]), "k": k, "n_patch": len(x), "n_core": len(ci),
                             "xml_mm": T.loc[s, "largest_focus_mm"], "softmax_core": float(w[ci].sum()),
                             "raw_n1": int((r > t1).sum()), "raw_n1_core": int((r[ci] > t1).sum()),
                             "sig_core": float(sig[ci].sum()) if sig is not None else np.nan,
                             "sig_total": float(sig.sum()) if sig is not None else np.nan})
            if s not in why:
                continue
            arrays[f"{s}__raw"] = r.astype(np.float32)
            arrays[f"{s}__softmax"] = w.astype(np.float32)
            if sig is not None:
                arrays[f"{s}__sig"] = sig.astype(np.float32)
            arrays[f"{s}__thr"] = np.array([t1, t2], np.float32)
            f = size_feats(r, xy_all[s], t1, t2)
            chk.append(f"{s}: n1 yeniden {f['n1']:.4f} / slides.csv {T.loc[s, 'attn_n1']:.4f} | "
                       f"çap {f['diam']:.3f} / {T.loc[s, 'attn_diam']:.3f}")
            meta.append({"slide": s, "label": int(T.loc[s, "label"]), "k": k, "neden": why[s],
                         "xml_mm": T.loc[s, "largest_focus_mm"], "attn_diam": T.loc[s, "attn_diam"],
                         "A0": int(T.loc[s, "A0"]), "A3": int(T.loc[s, "A3"]),
                         "ABMIL_sig": int(T.loc[s, "ABMIL-Σ"]) if has_sig else -1, "n_patch": len(x)})
        say(f"bölünme {k}: {len(todo)} test slaytı işlendi")
        del ab, sg
    np.savez_compressed(os.path.join(O, "maps.npz"), **arrays)
    pd.DataFrame(meta).to_csv(os.path.join(O, "maps_meta.csv"), index=False)
    pd.DataFrame(mass).to_csv(os.path.join(O, "mass.csv"), index=False)
    open(os.path.join(O, "kontrol.txt"), "w").write("\n".join(chk) + "\n")
    print("\n".join(chk))


if __name__ == "__main__":
    main()
