"""h5 yama koordinatlarını küçük bir dosyaya çıkarır (Colab'da h5 gerekmesin diye).

meta/patch_coords.npz: slayt adı -> uint16 [N, 2], seviye-0 pikseli // 16. Satır sırası = öznitelik satırı.
Kullanım (data/h5 olan makinede, repo kökünden): python -m src.export_coords
"""
import glob
import os

import h5py
import numpy as np

from src.lesion_stats import H5_DIR


def main(out="meta/patch_coords.npz"):
    res = {}
    for f in sorted(glob.glob(os.path.join(H5_DIR, "**", "*.h5"), recursive=True)):
        with h5py.File(f) as h:
            x = h["coords"][:]
        assert x.min() >= 0 and x.max() // 16 < 65535
        res[os.path.splitext(os.path.basename(f))[0]] = (x // 16).astype(np.uint16)
    np.savez_compressed(out, **res)
    print(len(res), "slayt ->", out)


if __name__ == "__main__":
    main()
