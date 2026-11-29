"""Camelyon+ etiketleri, kaynak/merkez bilgisi, tutarlılık kontrolleri ve bölünmeler.

Kullanım (repo kökünden):
    python -m src.data --check
    python -m src.data --make-splits --n-folds 5 --seed 0
"""
import argparse
import glob
import os
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Sınıf sırası klinik tümör yüküyle aynı: ordinal kayıp bu sıraya dayanır.
LABEL_MAP = {"negative": 0, "itc": 1, "micro": 2, "macro": 3}
LABEL_NAMES = ["negative", "itc", "micro", "macro"]

DATA_DIR = "data"
LABELS_XLSX = os.path.join(DATA_DIR, "labels_4class.xlsx")
H5_DIR = os.path.join(DATA_DIR, "h5")
ANN_ZIP = os.path.join(DATA_DIR, "pixel-annotations.zip")
SPLIT_DIR = "splits"


def _source(slide: str) -> str:
    if slide.startswith("patient_"):
        return "C17"
    if slide.startswith("random_slide_"):
        return "C16_train"  # isimleri Camelyon+ tarafından anonimleştirilmiş, eşleşme: name-convert.xlsx
    if slide.startswith("test_"):
        return "C16_test"
    raise ValueError(f"Bilinmeyen slayt adı kalıbı: {slide}")


def load_labels(path: str = LABELS_XLSX) -> pd.DataFrame:
    """slide, label_str, label (0-3), source, patient (grup), center sütunlu tablo."""
    df = pd.read_excel(path).rename(columns={"label": "label_str"})
    df["label_str"] = df["label_str"].str.strip().str.lower()
    unknown = set(df["label_str"]) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Bilinmeyen etiket(ler): {unknown}")
    df["label"] = df["label_str"].map(LABEL_MAP).astype(int)
    df["source"] = df["slide"].map(_source)

    # Grup = hasta. CAMELYON17'de her hastanın 5 lenf nodu slaytı var; aynı hastanın
    # slaytları farklı bölümlere düşerse veri sızıntısı olur. C16'da her slayt ayrı vaka sayılır.
    pid = df["slide"].str.extract(r"^patient_(\d+)_node_\d+$")[0]
    df["patient"] = np.where(pid.notna(), "C17_p" + pid.fillna(""), df["slide"])

    # Merkez: CAMELYON17 eğitim hastaları (0-99) merkezlere 20'şerli bloklarla dağıtılmış.
    # TODO: CAMELYON17 makalesinden teyit et; test hastaları (100-199) için merkez bilinmiyor.
    pnum = pd.to_numeric(pid, errors="coerce")
    df["center"] = np.where(pnum < 100, (pnum // 20).astype("Int64").astype(str), "unknown")
    df.loc[df["source"] != "C17", "center"] = df.loc[df["source"] != "C17", "source"]
    return df


def h5_paths(h5_dir: str = H5_DIR) -> dict:
    return {os.path.splitext(os.path.basename(f))[0]: f
            for f in glob.glob(os.path.join(h5_dir, "**", "*.h5"), recursive=True)}


def annotated_slides(ann_zip: str = ANN_ZIP) -> set:
    with zipfile.ZipFile(ann_zip) as z:
        return {os.path.splitext(os.path.basename(n))[0] for n in z.namelist() if n.endswith(".xml")}


def check(df: pd.DataFrame) -> pd.DataFrame:
    """Etiket, h5 ve annotasyon dosyalarının tutarlılığını raporlar; has_ann sütunu ekler."""
    h5 = h5_paths()
    ann = annotated_slides()
    labelled = set(df["slide"])
    print(f"Slayt: {len(df)} | h5: {len(h5)} | annotasyon: {len(ann)}")
    print("Etiketli ama h5'i yok:", sorted(labelled - set(h5)) or "yok")
    print("h5'i var ama etiketi yok:", sorted(set(h5) - labelled) or "yok")
    print("Annotasyonu var ama etiketi yok:", sorted(ann - labelled) or "yok")

    df = df.assign(has_ann=df["slide"].isin(ann))
    print("\nSınıf × kaynak:")
    print(pd.crosstab(df["label_str"], df["source"], margins=True))
    print("\nAnnotasyon kapsamı (sınıf bazında):")
    print(pd.crosstab(df["label_str"], df["has_ann"], margins=True))
    pos_no_ann = df[(df["label"] > 0) & ~df["has_ann"]]
    print(f"\nPozitif ama annotasyonsuz ({len(pos_no_ann)}):",
          pos_no_ann[["slide", "label_str"]].values.tolist())
    neg_ann = df[(df["label"] == 0) & df["has_ann"]]
    print(f"Negatif ama annotasyonlu ({len(neg_ann)}, Camelyon+ düzeltmesi olabilir):",
          neg_ann["slide"].tolist())
    print("\nHasta sayısı:", df["patient"].nunique(),
          "| C17 hasta başına slayt:", df[df.source == "C17"].groupby("patient").size().value_counts().to_dict())
    return df


def make_splits(df: pd.DataFrame, n_folds: int = 5, seed: int = 0, out_dir: str = SPLIT_DIR):
    """Hasta düzeyinde gruplanmış, sınıf × kaynak tabakalı K katlı bölünmeler.

    split{k}: test = kat k, val = kat (k+1) % K, train = geri kalan (~%60/%20/%20).
    """
    os.makedirs(out_dir, exist_ok=True)
    strata = df["label_str"] + "|" + df["source"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, strata, groups=df["patient"])):
        fold_of[idx] = k

    for k in range(n_folds):
        split = np.where(fold_of == k, "test", np.where(fold_of == (k + 1) % n_folds, "val", "train"))
        out = df[["slide", "label_str", "label", "source", "center", "patient"]].assign(split=split)
        # sızıntı kontrolü: bir hasta tek bir bölümde olmalı
        assert out.groupby("patient")["split"].nunique().max() == 1, "Hasta sızıntısı!"
        path = os.path.join(out_dir, f"split{k}.csv")
        out.to_csv(path, index=False)
        print(f"\n{path}")
        print(pd.crosstab(out["label_str"], out["split"], margins=True).loc[LABEL_NAMES + ["All"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--make-splits", action="store_true")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    labels = load_labels()
    if a.check:
        check(labels)
    if a.make_splits:
        make_splits(labels, n_folds=a.n_folds, seed=a.seed)
