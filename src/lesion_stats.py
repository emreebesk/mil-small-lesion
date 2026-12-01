"""Lezyon istatistikleri: slayt başına tümörlü yama sayısı, odak sayısı, tümör alanı.

Amaç: "k, en küçük lezyonun yama sayısını aştığında komşu katkısı tümör sinyali taşımaz"
argümanını sınamak için ITC/mikro/makro slaytlarda kaç yamanın tümöre değdiğini ölçmek.

Kullanım (repo kökünden):
    python -m src.lesion_stats --out results/lesion_stats.csv

Yama kutuları h5 koordinatlarından: seviye-0 referansında, 256 px @ seviye 1 = 512 px @ seviye 0.
Tümör = annotasyonların birleşimi eksi dışlama grupları (_2, Exclusion, normal).
"""
import argparse
import glob
import os
import zipfile
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

DATA_DIR = "data"
LABELS_XLSX = os.path.join(DATA_DIR, "labels_4class.xlsx")
ANN_ZIP = os.path.join(DATA_DIR, "pixel-annotations.zip")
H5_DIR = os.path.join(DATA_DIR, "h5")
EXCLUDE_GROUPS = {"_2", "Exclusion", "normal"}
SKIP_TYPES = {"Measurement", "Dot", "Rectangle"}
MPP = 0.243  # µm/piksel, seviye 0; merkezler arasında ~0.226-0.25, alan ve çap yaklaşık


def read_tumor(xml_bytes):
    root = ET.fromstring(xml_bytes)
    tum, exc = [], []
    for a in root.iter("Annotation"):
        if a.get("Type") in SKIP_TYPES:
            continue
        pts = [(float(c.get("X")), float(c.get("Y"))) for c in a.iter("Coordinate")]
        if len(pts) < 3:
            continue
        p = shapely.make_valid(Polygon(pts))
        (exc if a.get("PartOfGroup") in EXCLUDE_GROUPS else tum).append(p)
    if not tum:
        return None
    t = unary_union(tum)
    if exc:
        t = t.difference(unary_union(exc))
    parts = [g for g in getattr(t, "geoms", [t]) if g.geom_type == "Polygon" and g.area > 0]
    return unary_union(parts) if parts else None


def slide_stats(t, coords, ps):
    x, y = coords[:, 0].astype(float), coords[:, 1].astype(float)
    boxes = shapely.box(x, y, x + ps, y + ps)
    shapely.prepare(t)
    hit = shapely.intersects(boxes, t)
    center = shapely.contains_xy(t, x + ps / 2, y + ps / 2)
    frac = np.zeros(len(boxes))
    if hit.any():
        frac[hit] = shapely.area(shapely.intersection(boxes[hit], t)) / ps ** 2
    parts = list(getattr(t, "geoms", [t]))
    long_side = []
    for g in parts:
        r = g.minimum_rotated_rectangle
        xs, ys = r.exterior.coords.xy
        e = np.hypot(np.diff(xs), np.diff(ys))
        long_side.append(e.max())
    um = MPP
    return {
        "n_patches": len(boxes),
        "tumor_any": int(hit.sum()),          # tümöre değen yama
        "tumor_center": int(center.sum()),    # merkezi tümörde olan yama
        "tumor_25": int((frac >= 0.25).sum()),  # en az %25'i tümör olan yama
        "n_foci": len(parts),
        "area_mm2": t.area * (um / 1000) ** 2,
        "largest_focus_mm": max(long_side) * um / 1000,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/lesion_stats.csv")
    ap.add_argument("--labels", default="itc,micro,macro,negative")
    ap.add_argument("--budget", type=float, default=0, help="saniye; >0 ise süre dolunca durur, tekrar çalıştırınca kaldığı yerden devam eder")
    a = ap.parse_args()
    import time
    t0 = time.time()
    want = set(a.labels.split(","))
    lab = pd.read_excel(LABELS_XLSX)
    lab["label"] = lab["label"].str.strip().str.lower()
    lab = lab.set_index("slide")["label"]
    h5 = {os.path.splitext(os.path.basename(f))[0]: f
          for f in glob.glob(os.path.join(H5_DIR, "**", "*.h5"), recursive=True)}
    part = a.out + ".partial"
    done = set(pd.read_csv(part).slide) if os.path.exists(part) else set()
    rows = []
    finished = True
    with zipfile.ZipFile(ANN_ZIP) as z:
        for n in z.namelist():
            if not n.endswith(".xml"):
                continue
            s = os.path.splitext(os.path.basename(n))[0]
            if s not in lab.index or s not in h5 or s in done or lab[s] not in want:
                continue
            if a.budget and time.time() - t0 > a.budget:
                finished = False
                break
            t = read_tumor(z.read(n))
            if t is None:
                continue
            with h5py.File(h5[s]) as h:
                c = h["coords"]
                ds = c.attrs.get("downsample", [2.0, 2.0])
                ps = int(round(int(c.attrs.get("patch_size", 256)) * float(ds[0])))
                coords = c[:]
            t = t.simplify(8)  # ~2 µm; 512 px kutular için sayımı değiştirmez, hızlandırır
            row = {"slide": s, "label": lab[s], "patch_px": ps, **slide_stats(t, coords, ps)}
            pd.DataFrame([row]).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
    df = pd.read_csv(part)
    print(f"işlenen: {len(df)} slayt" + ("" if finished else " (süre doldu, tekrar çalıştır)"))
    if not finished:
        return
    ps = int(df.patch_px.iloc[0])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)

    def q(v):
        return f"{np.median(v):.0f} [{np.percentile(v, 25):.0f}-{np.percentile(v, 75):.0f}]"
    print(f"Yama boyutu (seviye 0): {ps} px ≈ {ps * MPP / 1000:.3f} mm\n")
    for l in ["itc", "micro", "macro", "negative"]:
        d = df[df.label == l]
        if d.empty:
            continue
        print(f"[{l}] n={len(d)} slayt")
        for col in ["tumor_any", "tumor_center", "tumor_25", "n_foci"]:
            print(f"  {col:13s} medyan [IQR] {q(d[col])} | min {d[col].min()} maks {d[col].max()}")
        print(f"  en büyük odak (mm) medyan {d.largest_focus_mm.median():.2f} | toplam alan mm² medyan {d.area_mm2.median():.4f}")
        for k in [2, 6, 12, 32]:
            print(f"  tümöre değen yama < {k:2d}: %{100 * (d.tumor_any < k).mean():.0f}", end="")
        print(f"  | hiç değmeyen: {(d.tumor_any == 0).sum()}\n")
    print(f"kaydedildi: {a.out}")


if __name__ == "__main__":
    main()
