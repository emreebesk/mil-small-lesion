"""wsi_crops.zip'teki konturları Camelyon+ piksel annotasyonlarıyla (etiketlerimizin kaynağı) değiştirir. Yerelde çalışır,
indirme yok. Kullanım: python -m src.wsi_polys --crops wsi_crops.zip --ann pixel-annotations.zip --out wsi_crops_cp.zip"""
import argparse
import json
import os
import zipfile

import shapely

from .lesion_stats import read_tumor
from .wsi_crops import rings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ann = {}
    with zipfile.ZipFile(a.ann) as z:
        for n in z.namelist():
            if n.endswith(".xml"):
                ann[os.path.splitext(os.path.basename(n))[0]] = z.read(n)
    with zipfile.ZipFile(a.crops) as zi, zipfile.ZipFile(a.out, "w") as zo:
        for n in zi.namelist():
            data = zi.read(n)
            if n.endswith(".json"):
                info = json.loads(data)
                xml = ann.get(info["slide"]) or ann.get(info.get("origin", ""))
                old = info.get("ann_source"), len(info.get("polygons", []))
                if xml is not None:
                    x0, y0, x1, y1 = info["box_l0"]
                    t = read_tumor(xml)
                    info["polygons"] = rings(t.intersection(shapely.box(x0, y0, x1, y1)), x0, y0) if t is not None else []
                    info["ann_source"] = "Camelyon+" if info["polygons"] else "yok"
                print(f"{info['slide']}: {old[0]} ({old[1]} halka) → {info['ann_source']} ({len(info['polygons'])} halka)")
                data = json.dumps(info).encode()
            zo.writestr(n, data)


if __name__ == "__main__":
    main()
