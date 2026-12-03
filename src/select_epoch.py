"""Önceden yazılmış kurallarla epoch seçimi (öngörü P0, docs/predictions.md).

Sabit epoch protokolüyle (--patience 0 --save-epoch-preds) eğitilen koşularda her epoch'un
val ve test olasılıkları kayıtlı. Bu betik her kural için yalnızca val'e bakarak bir epoch seçer,
o epoch'un test tahminlerini ayrı bir klasöre preds_test.csv olarak yazar. Böylece pool.py ve
pool_seeds.py her kural için aynen kullanılabilir.

Kurallar (eşitlikte en erken epoch):
  auc        val makro OvR AUC en yüksek   <- birincil kural (P0'da önceden seçildi)
  nll        val çapraz entropi en düşük
  f1         val makro-F1 en yüksek        (eski kural)
  f1_floor5  val makro-F1 en yüksek, epoch >= 5
  last       son epoch (seçim yok)

Örnek (Colab):
python -m src.select_epoch "{R}/p0_abmil_s{k}" "{R}/p0_wikg6_s{k}" --out-root "{R}/sel"
-> {R}/sel/auc/p0_abmil_s{k}/preds_test.csv ... ve {R}/sel/selected_epochs.csv
"""
import argparse
import os

import pandas as pd

RULES = {
    "auc": lambda h: h["val_macro_auc_ovr"].idxmax(),
    "nll": lambda h: h["val_nll"].idxmin(),
    "f1": lambda h: h["val_macro_f1"].idxmax(),
    "f1_floor5": lambda h: h.loc[h.index >= min(5, h.index.max()), "val_macro_f1"].idxmax(),
    "last": lambda h: h.index.max(),
}
PRIMARY = "auc"


def select(run_dir: str) -> dict:
    h = pd.read_csv(os.path.join(run_dir, "history.csv")).set_index("epoch").sort_index()
    return {rule: int(f(h)) for rule, f in RULES.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+", help="koşu klasörü kalıbı, {k} = bölünme numarası")
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()

    rows = []
    for pat in a.patterns:
        for k in a.splits:
            run_dir = pat.format(k=k)
            if not os.path.exists(os.path.join(run_dir, "preds_epochs_test.csv")):
                print(f"atlandı (epoch tahminleri yok): {run_dir}")
                continue
            chosen = select(run_dir)
            test = pd.read_csv(os.path.join(run_dir, "preds_epochs_test.csv"))
            n_ep = test["epoch"].nunique()
            for rule, ep in chosen.items():
                out_dir = os.path.join(a.out_root, rule, os.path.basename(run_dir))
                os.makedirs(out_dir, exist_ok=True)
                sel = test[test["epoch"] == ep].drop(columns="epoch")
                sel.to_csv(os.path.join(out_dir, "preds_test.csv"), index=False)
                rows.append({"run": os.path.basename(pat), "split": k, "rule": rule, "epoch": ep, "n_epochs": n_ep})
    df = pd.DataFrame(rows)
    if df.empty:
        print("Hiç koşu bulunamadı.")
        return
    os.makedirs(a.out_root, exist_ok=True)
    df.to_csv(os.path.join(a.out_root, "selected_epochs.csv"), index=False)
    table = df.pivot_table(index=["run", "split"], columns="rule", values="epoch", aggfunc="first")[list(RULES)].astype(int)
    print(f"Seçilen epoch'lar (birincil kural: {PRIMARY}):")
    print(table.to_string())


if __name__ == "__main__":
    main()
