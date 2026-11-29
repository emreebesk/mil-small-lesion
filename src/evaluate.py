"""Sınıf bazında metrikler. Ana ilgi: ITC ve mikro duyarlılığı."""
import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)

LABEL_NAMES = ["negative", "itc", "micro", "macro"]


def compute_metrics(y_true, y_prob) -> dict:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob.argmax(1)
    labels = list(range(len(LABEL_NAMES)))
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    m = {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "acc": float((y_true == y_pred).mean()),
        **{f"recall_{n}": float(r) for n, r in zip(LABEL_NAMES, rec)},
        # ikili görev: negatif mi tümör mü (ITC dahil)
        "binary_auc": roc_auc_score(y_true > 0, 1 - y_prob[:, 0]) if len(set(y_true > 0)) > 1 else float("nan"),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    try:
        m["macro_auc_ovr"] = roc_auc_score(y_true, y_prob, multi_class="ovr", labels=labels)
    except ValueError:
        m["macro_auc_ovr"] = float("nan")
    # Eşikten bağımsız küçük lezyon metrikleri: model ITC'yi argmax ile hiç seçmese bile
    # ITC slaytlarına negatiflerden daha yüksek "tümör" olasılığı veriyor mu?
    tumor_score = 1 - y_prob[:, 0]
    for k, n in [(1, "itc"), (2, "micro"), (3, "macro")]:
        mask = (y_true == 0) | (y_true == k)
        m[f"auc_{n}_vs_neg"] = (roc_auc_score(y_true[mask] == k, tumor_score[mask])
                                if (y_true == k).any() else float("nan"))
    return m


def format_metrics(m: dict) -> str:
    rec = " ".join(f"{n}={m[f'recall_{n}']:.2f}" for n in LABEL_NAMES)
    cm = "\n".join("   " + " ".join(f"{v:4d}" for v in row) for row in m["confusion"])
    return (f"macro-F1={m['macro_f1']:.3f} QWK={m['qwk']:.3f} bAcc={m['balanced_acc']:.3f} "
            f"AUC(ovr)={m['macro_auc_ovr']:.3f} AUC(ikili)={m['binary_auc']:.3f}\n"
            f"  tümör-negatif AUC: ITC={m['auc_itc_vs_neg']:.3f} mikro={m['auc_micro_vs_neg']:.3f} makro={m['auc_macro_vs_neg']:.3f}\n"
            f"  duyarlılık: {rec}\n  karışıklık (satır=gerçek N/ITC/Mi/Ma):\n{cm}")


if __name__ == "__main__":
    # Kayıtlı tahminlerden metrikleri yeniden hesapla: python -m src.evaluate results/abmil_s0/preds_test.csv
    import sys
    import pandas as pd
    for path in sys.argv[1:]:
        df = pd.read_csv(path)
        print(path)
        print(format_metrics(compute_metrics(df["label"], df[[f"p_{n}" for n in LABEL_NAMES]].values)))
