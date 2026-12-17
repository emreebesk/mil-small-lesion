"""MIL eğitimi. Örnek:
python -m src.train --model abmil --split-csv splits/split0.csv --feat-dir /content/feats/CONCH --out results/abmil_s0
python -m src.train --model wikg_var --fix-einsum --split-csv splits/split0.csv --feat-dir ... --out results/wikg_fix_s0

Sabit epoch protokolü (Hafta 3, P0): --patience 0 --save-epoch-preds
  Erken durdurma kapalı; her epoch sonunda val ve test olasılıkları preds_epochs_{val,test}.csv'ye,
  epoch özetleri history.csv'ye yazılır. Epoch seçimi sonradan src/select_epoch.py ile,
  önceden yazılmış kurallarla yapılır. best.pt / preds_test.csv eski kurala (val macro-F1) göre
  kaydedilmeye devam eder; eski analizlerle uyum için.
  --save-epoch-preds açıkken her epoch'un ağırlıkları geçici klasöre yazılır; eğitim bitince
  select_epoch kurallarının seçtiği epoch'lar ckpt_{kural}.pt olarak koşu klasörüne kopyalanır
  (rule_epochs.json), geçici klasör silinir. Dikkat ölçümü böylece seçilen epoch'ta yapılabilir.
"""
import argparse
import json
import os
import random
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .dataset import BagDataset
from .evaluate import LABEL_NAMES, compute_metrics, format_metrics
from .models import build_model


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def forward(model, item, device):
    """SizeMIL koordinat ister (needs_xy); diğer modeller yalnızca öznitelik."""
    x = item[0].unsqueeze(0).to(device)
    if getattr(model, "needs_xy", False):
        return model(x, xy=item[3].to(device))
    return model(x)


@torch.no_grad()
def predict(model, ds, device, collect_diag=False):
    model.eval()
    rows, diags = [], []
    for i in range(len(ds)):
        item = ds[i]
        x, y, slide = item[:3]
        logits = forward(model, item, device)
        prob = torch.softmax(logits.float(), -1).squeeze(0).cpu().numpy()
        rows.append({"slide": slide, "label": y, **{f"p_{n}": p for n, p in zip(LABEL_NAMES, prob)}})
        if collect_diag and getattr(model, "last_diag", None):
            diags.append({"slide": slide, **model.last_diag})
    df = pd.DataFrame(rows)
    probs = df[[f"p_{n}" for n in LABEL_NAMES]].values
    metrics = compute_metrics(df["label"], probs)
    metrics["nll"] = float(-np.log(np.clip(probs[np.arange(len(df)), df["label"].values], 1e-12, None)).mean())
    return metrics, df, pd.DataFrame(diags)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["abmil", "abmil_sig", "wikg", "wikg_var", "sizemil_s", "sizemil_g"])
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10, help="val macro-F1 iyileşmezse erken dur; 0 = kapalı")
    ap.add_argument("--save-epoch-preds", action="store_true",
                    help="her epoch val ve test olasılıklarını kaydet (sonradan epoch seçimi için)")
    ap.add_argument("--lr", type=float, default=1e-4, help="WiKG makalesindeki değer")
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-patches", type=int, default=None, help="sadece eğitimde rastgele alt örnekleme")
    ap.add_argument("--cache-f16", action="store_true",
                    help="öznitelikleri ilk okumada RAM'de float16 tut (UNI/GigaPath gibi büyük kümelerde hız)")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--no-mean-mix", action="store_true")
    ap.add_argument("--fix-einsum", action="store_true", help="makaledeki iç çarpım formülü")
    ap.add_argument("--ka-scale", action="store_true", help="1/sqrt(C) ölçek (makalede yok)")
    ap.add_argument("--self-gate", action="store_true")
    ap.add_argument("--pool", default="attn", choices=["attn", "mean", "max"],
                    help="WiKG okuma katmanı; yazarların son modeli 'mean' (GitHub issue #5)")
    ap.add_argument("--chunk", type=int, default=0, help="wikg_var: değerlendirmede komşu hesabını bu kadar satırlık parçalarla yap (bellek)")
    ap.add_argument("--class-weights", action="store_true", help="ters frekans sınıf ağırlıkları")
    ap.add_argument("--coords", default="meta/patch_coords.npz", help="sizemil_*: yama koordinatları")
    ap.add_argument("--aux-weight", type=float, default=1.0, help="sizemil_*: zayıf denetim kaybının ağırlığı (P13: 1)")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    co = a.coords if a.model.startswith("sizemil") else None
    tr = BagDataset(a.split_csv, "train", a.feat_dir, max_patches=a.max_patches, seed=a.seed, cache=a.cache_f16,
                    coords=co)
    va = BagDataset(a.split_csv, "val", a.feat_dir, cache=a.cache_f16, coords=co)
    te = BagDataset(a.split_csv, "test", a.feat_dir, cache=a.cache_f16, coords=co)
    dim_in = tr[0][0].shape[1]
    print(f"train/val/test = {len(tr)}/{len(va)}/{len(te)} | dim_in={dim_in} | device={device}")

    model = build_model(a.model, dim_in, topk=a.topk, mean_mix=not a.no_mean_mix,
                        fix_einsum=a.fix_einsum, ka_scale=a.ka_scale, self_gate=a.self_gate,
                        chunk=a.chunk, pool=a.pool).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    weight = None
    if a.class_weights:
        counts = np.bincount(tr.df["label"], minlength=len(LABEL_NAMES))
        weight = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float, device=device)

    cfg = {**vars(a), "dim_in": dim_in, "n_params": sum(p.numel() for p in model.parameters())}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project="mil-small-lesion", name=os.path.basename(a.out), config=cfg)

    tmp_ckpt = os.path.join(tempfile.gettempdir(), "mil_ckpt", os.path.basename(os.path.normpath(a.out)))
    if a.save_epoch_preds:
        os.makedirs(tmp_ckpt, exist_ok=True)
    best, best_ep, wait = -1.0, -1, 0
    history, ep_val, ep_test = [], [], []
    ckpt = os.path.join(a.out, "best.pt")
    for ep in range(a.epochs):
        model.train()
        t0, losses, aux = time.time(), [], []
        for i in np.random.permutation(len(tr)):
            item = tr[i]
            y = item[1]
            logits = forward(model, item, device)
            loss = F.cross_entropy(logits, torch.tensor([y], device=device), weight=weight)
            if hasattr(model, "aux_loss"):
                la = model.aux_loss(y)
                aux.append(la.item())
                loss = loss + a.aux_weight * la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vm, vdf, _ = predict(model, va, device)
        hist = {"epoch": ep, "train_loss": float(np.mean(losses)), "train_aux": float(np.mean(aux)) if aux else np.nan,
                **{f"val_{k}": v for k, v in vm.items() if k != "confusion"}}
        if a.save_epoch_preds:
            tm, tdf, _ = predict(model, te, device)
            hist.update({f"test_{k}": v for k, v in tm.items() if k != "confusion"})
            ep_val.append(vdf.assign(epoch=ep)); ep_test.append(tdf.assign(epoch=ep))
            pd.concat(ep_val).to_csv(os.path.join(a.out, "preds_epochs_val.csv"), index=False)
            pd.concat(ep_test).to_csv(os.path.join(a.out, "preds_epochs_test.csv"), index=False)
            torch.save(model.state_dict(), os.path.join(tmp_ckpt, f"ep{ep}.pt"))
        history.append(hist)
        pd.DataFrame(history).to_csv(os.path.join(a.out, "history.csv"), index=False)
        print(f"ep {ep:02d} loss={np.mean(losses):.4f} val macroF1={vm['macro_f1']:.3f} "
              f"valAUC={vm['macro_auc_ovr']:.3f} valNLL={vm['nll']:.3f} "
              f"recall_itc={vm['recall_itc']:.2f} ({time.time() - t0:.0f}s)")
        if run:
            run.log({k: v for k, v in hist.items()})
        if vm["macro_f1"] > best:
            best, best_ep, wait = vm["macro_f1"], ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if a.patience > 0 and wait >= a.patience:
                print(f"erken durdurma: en iyi epoch {best_ep}")
                break

    if a.save_epoch_preds:
        from .select_epoch import RULES
        h = pd.DataFrame(history).set_index("epoch").sort_index()
        sel = {rule: int(f(h)) for rule, f in RULES.items()}
        for rule, e in sel.items():
            shutil.copy(os.path.join(tmp_ckpt, f"ep{e}.pt"), os.path.join(a.out, f"ckpt_{rule}.pt"))
        json.dump(sel, open(os.path.join(a.out, "rule_epochs.json"), "w"), indent=2)
        shutil.rmtree(tmp_ckpt, ignore_errors=True)
        print("kural epoch'ları:", sel)

    model.load_state_dict(torch.load(ckpt, map_location=device))
    results = {"best_epoch": best_ep}
    for name, ds in [("val", va), ("test", te)]:
        m, preds, diag = predict(model, ds, device, collect_diag=True)
        preds.to_csv(os.path.join(a.out, f"preds_{name}.csv"), index=False)
        if len(diag):
            diag.to_csv(os.path.join(a.out, f"diag_{name}.csv"), index=False)
        results[name] = m
        print(f"\n[{name}] {format_metrics(m)}")
    json.dump(results, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    if run:
        run.summary.update({f"test_{k}": v for k, v in results["test"].items() if k != "confusion"})
        run.finish()


if __name__ == "__main__":
    main()
