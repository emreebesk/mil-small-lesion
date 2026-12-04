"""Tümörlü slaytlarda yama düzeyinde tümör etiketleri (XML maskelerinden).

Her annotasyonlu tümörlü slayt için tümöre değen yamaları yazar:
    slide, label, idx (h5 koordinat satırı = öznitelik satırı), frac (yamanın tümörle kaplı oranı),
    center (yama merkezi tümörde mi)
Listede olmayan yamalar tümöre değmiyor demektir (frac = 0).
h5 koordinat sayısı ile öznitelik yama sayısı 1350 slaytın hepsinde eşit (results/patch_counts.csv ile kontrol edildi).

Kullanım (repo kökünden):
    python -m src.patch_labels --out meta/patch_labels.csv.gz --budget 150
--budget dolunca durur; tekrar çalıştırınca kaldığı yerden sürer.
"""
import argparse
import glob
import os
import time
import zipfile

import h5py
import numpy as np
import pandas as pd
import shapely

from src.lesion_stats import ANN_ZIP, H5_DIR, LABELS_XLSX, read_tumor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="meta/patch_labels.csv.gz")
    ap.add_argument("--budget", type=float, default=0, help="saniye; 0 = sınırsız")
    a = ap.parse_args()
    t0 = time.time()
    lab = pd.read_excel(LABELS_XLSX)
    lab["label"] = lab["label"].str.strip().str.lower()
    lab = lab.set_index("slide")["label"]
    h5 = {os.path.splitext(os.path.basename(f))[0]: f
          for f in glob.glob(os.path.join(H5_DIR, "**", "*.h5"), recursive=True)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    part, done_f = a.out + ".partial.csv", a.out + ".done.txt"
    done = set(open(done_f).read().split()) if os.path.exists(done_f) else set()
    finished = True
    with zipfile.ZipFile(ANN_ZIP) as z:
        for n in sorted(z.namelist()):
            if not n.endswith(".xml"):
                continue
            s = os.path.splitext(os.path.basename(n))[0]
            if s in done or s not in lab.index or s not in h5 or lab[s] not in {"itc", "micro", "macro"}:
                continue
            if a.budget and time.time() - t0 > a.budget:
                finished = False
                break
            t = read_tumor(z.read(n))
            if t is not None:
                t = t.simplify(8)  # ~2 µm; lesion_stats ile aynı
                with h5py.File(h5[s]) as h:
                    c = h["coords"]
                    ds = c.attrs.get("downsample", [2.0, 2.0])
                    ps = int(round(int(c.attrs.get("patch_size", 256)) * float(ds[0])))
                    coords = c[:]
                x, y = coords[:, 0].astype(float), coords[:, 1].astype(float)
                boxes = shapely.box(x, y, x + ps, y + ps)
                shapely.prepare(t)
                hit = np.where(shapely.intersects(boxes, t))[0]
                if len(hit):
                    frac = shapely.area(shapely.intersection(boxes[hit], t)) / ps ** 2
                    center = shapely.contains_xy(t, x[hit] + ps / 2, y[hit] + ps / 2)
                    pd.DataFrame({"slide": s, "label": lab[s], "idx": hit, "frac": np.round(frac, 4),
                                  "center": center.astype(int)}).to_csv(
                        part, mode="a", header=not os.path.exists(part), index=False)
            with open(done_f, "a") as f:
                f.write(s + "\n")
            done.add(s)
    print(f"işlenen slayt: {len(done)}" + ("" if finished else " (süre doldu, tekrar çalıştır)"))
    if not finished:
        return
    df = pd.read_csv(part)
    df.to_csv(a.out, index=False)
    core = (df.center == 1) | (df.frac >= 0.25)
    g = df.assign(core=core).groupby(["label", "slide"]).agg(any=("idx", "size"), core=("core", "sum"))
    for l in ["itc", "micro", "macro"]:
        d = g.loc[l] if l in g.index.get_level_values(0) else None
        if d is None:
            continue
        print(f"[{l}] slayt {len(d)} | değen yama medyan {d['any'].median():.0f} | "
              f"çekirdek yama medyan {d['core'].median():.0f} | çekirdek yaması olmayan slayt {(d['core'] == 0).sum()}")
    print(f"kaydedildi: {a.out} ({len(df)} satır)")


if __name__ == "__main__":
    main()
