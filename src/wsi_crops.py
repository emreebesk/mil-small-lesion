"""Harita şekli için H&E kırpmaları (Colab). Ham slaytlar AWS açık veri kovasından (s3://camelyon-dataset, hesap gerekmez).

Girdi: figures/crop_boxes.csv (src.figures üretir; şekildeki ızgarayla aynı kutular, seviye-0 pikseli).
Her slayt için: .tif indirilir, kutu openslide ile okunur, ~1400 px genişliğe ölçeklenip JPEG yazılır; tümör konturu
Camelyon+ piksel annotasyonundan (pixel-annotations.zip, etiketlerimizin kaynağı) ya da bulunamazsa özgün CAMELYON
XML'inden alınır (hangisi kullanıldıysa json'da `ann_source`). Kontur seviye-0 pikseli, kutuya göre.

Çıktı: $R/wsi_crops.zip (jpg + json). Yerelde: python -m src.figures --zip figdata.zip --wsi wsi_crops.zip

Kullanım (Colab, repo kökünden):
  pip install -q openslide-python openslide-bin boto3
  python -u -m src.wsi_crops            # yalnız şekildeki 3 slayt
  python -u -m src.wsi_crops --all      # 17 harita slaytının hepsi (~30-40 GB indirme)
"""
import argparse
import io
import json
import math
import os
import time
import zipfile

import pandas as pd

BUCKET = "camelyon-dataset"
T0 = time.time()


def say(m):
    print(f"[{(time.time() - T0) / 60:6.1f} dk] {m}", flush=True)


def s3_client():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", region_name="us-west-2", config=Config(signature_version=UNSIGNED))


def index_bucket(s3):
    keys = {}
    for prefix in ("CAMELYON16/", "CAMELYON17/"):
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            for o in page.get("Contents", []):
                base = os.path.basename(o["Key"])
                if base.endswith((".tif", ".xml")):
                    keys.setdefault(base, (o["Key"], o["Size"]))
    say(f"kovada {sum(k.endswith('.tif') for k in keys)} tif, {sum(k.endswith('.xml') for k in keys)} xml")
    return keys


def rings(geom, x0, y0):
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon" or g.is_empty:
            continue
        for r in [g.exterior, *g.interiors]:
            out.append([[round(x - x0, 1), round(y - y0, 1)] for x, y in r.coords])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", default="figures/crop_boxes.csv")
    ap.add_argument("--results", default="/content/drive/MyDrive/camelyonplus/results")
    ap.add_argument("--ann-zip", default=None, help="Camelyon+ pixel-annotations.zip; verilmezse olağan yerlere bakılır")
    ap.add_argument("--wsi-dir", default="/content/wsi")
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--keep", action="store_true", help="indirilen .tif'leri silme")
    a = ap.parse_args()

    import openslide
    import shapely
    from PIL import Image

    from .lesion_stats import read_tumor

    B = pd.read_csv(a.boxes)
    if not a.all:
        B = B[B.sekil == 1]
    base = os.path.dirname(a.results.rstrip("/"))
    cands = [a.ann_zip] if a.ann_zip else [os.path.join(base, "pixel-annotations.zip"),
                                           os.path.join(base, "data", "pixel-annotations.zip"),
                                           "data/pixel-annotations.zip"]
    ann_zip = next((c for c in cands if c and os.path.exists(c)), None)
    say(f"Camelyon+ annotasyonları: {ann_zip or 'bulunamadı, özgün CAMELYON XML kullanılacak'}")
    ann = {}
    if ann_zip:
        with zipfile.ZipFile(ann_zip) as z:
            for n in z.namelist():
                if n.endswith(".xml"):
                    ann[os.path.splitext(os.path.basename(n))[0]] = z.read(n)

    s3 = s3_client()
    keys = index_bucket(s3)
    os.makedirs(a.wsi_dir, exist_ok=True)
    out_zip = os.path.join(a.results, "wsi_crops.zip")
    with zipfile.ZipFile(out_zip, "w") as zout:
        for _, r in B.iterrows():
            tif = f"{r.origin}.tif"
            if tif not in keys:
                say(f"{r.slide}: kovada {tif} yok, atlandı")
                continue
            key, size = keys[tif]
            path = os.path.join(a.wsi_dir, tif)
            if not (os.path.exists(path) and os.path.getsize(path) == size):
                say(f"{r.slide}: {key} indiriliyor ({size / 1e9:.1f} GB)")
                from boto3.s3.transfer import TransferConfig
                s3.download_file(BUCKET, key, path, Config=TransferConfig(max_concurrency=16,
                                                                           multipart_chunksize=64 * 2**20))
            sl = openslide.OpenSlide(path)
            x0, y0, x1, y1 = int(r.x0), int(r.y0), int(r.x1), int(r.y1)
            w0, h0 = x1 - x0, y1 - y0
            level = sl.get_best_level_for_downsample(w0 / a.width)
            ds = sl.level_downsamples[level]
            reg = sl.read_region((x0, y0), level, (math.ceil(w0 / ds), math.ceil(h0 / ds)))
            bg = Image.new("RGBA", reg.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, reg).convert("RGB")
            img = img.resize((a.width, round(a.width * h0 / w0)), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            name = f"{r.slide}.jpg"
            zout.writestr(name, buf.getvalue())

            xml, src = ann.get(r.slide) or ann.get(r.origin), "Camelyon+"
            if xml is None:
                src = "CAMELYON (özgün)"
                xk = f"{r.origin}.xml"
                if xk in keys:
                    xml = s3.get_object(Bucket=BUCKET, Key=keys[xk][0])["Body"].read()
            polys = []
            if xml is not None:
                t = read_tumor(xml)
                if t is not None:
                    polys = rings(t.intersection(shapely.box(x0, y0, x1, y1)), x0, y0)
            mpp = sl.properties.get(openslide.PROPERTY_NAME_MPP_X)
            info = {"slide": r.slide, "origin": r.origin, "image": name, "box_l0": [x0, y0, x1, y1], "level": level,
                    "downsample": ds, "mpp_x": float(mpp) if mpp else None, "ann_source": src if polys else "yok",
                    "polygons": polys}
            zout.writestr(f"{r.slide}.json", json.dumps(info))
            say(f"{r.slide} ({r.origin}): seviye {level} (×{ds:.1f}), {img.size[0]}×{img.size[1]} px, mpp {mpp}, "
                f"kontur {len(polys)} halka [{info['ann_source']}]")
            sl.close()
            if not a.keep:
                os.remove(path)
    say(f"tamam: {out_zip} ({os.path.getsize(out_zip) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
