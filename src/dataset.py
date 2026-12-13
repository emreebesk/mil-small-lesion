"""Slayt başına öznitelik torbası (bag) yükleyici.

Öznitelik dosyası formatı (.pt ya da .h5) CONCH.zip açılınca kesinleşecek; ikisi de destekleniyor.
"""
import glob
import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FEATURE_KEYS = ("features", "feats", "feature", "x")
NAME_MAP = "meta/name_convert.csv"  # özgün Camelyon16 adı -> Camelyon+ adı
_CACHE: dict = {}  # --cache-f16: yol -> float16 tensör (süreç içinde, bölünmeler arasında paylaşılır)
_COORDS: dict = {}  # npz yolu -> {slayt: [N, 2] uint16 koordinat}


def load_coords(path: str) -> dict:
    if path not in _COORDS:
        z = np.load(path)
        _COORDS[path] = {k: z[k] for k in z.files}
    return _COORDS[path]


def index_features(feat_dir: str) -> dict:
    """slayt adı -> öznitelik dosyası yolu."""
    paths = {}
    for ext in ("pt", "h5"):
        for f in glob.glob(os.path.join(feat_dir, "**", f"*.{ext}"), recursive=True):
            paths[os.path.splitext(os.path.basename(f))[0]] = f
    return paths


def load_features(path: str) -> torch.Tensor:
    if path.endswith(".pt"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            key = next((k for k in FEATURE_KEYS if k in obj), None)
            if key is None:
                raise KeyError(f"{path}: öznitelik anahtarı bulunamadı, anahtarlar: {list(obj)}")
            obj = obj[key]
        x = torch.as_tensor(obj)
    else:
        with h5py.File(path, "r") as h:
            key = next((k for k in FEATURE_KEYS if k in h), None)
            if key is None:
                raise KeyError(f"{path}: öznitelik anahtarı bulunamadı, anahtarlar: {list(h.keys())}")
            x = torch.from_numpy(h[key][:])
    x = x.float()
    return x.squeeze(0) if x.dim() == 3 else x  # [N, C]


class BagDataset(Dataset):
    def __init__(self, split_csv: str, split: str, feat_dir: str, max_patches: int | None = None, seed: int = 0,
                 cache: bool = False, coords: str | None = None):
        df = pd.read_csv(split_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        idx = index_features(feat_dir)
        missing = [s for s in self.df["slide"] if s not in idx]
        if missing and os.path.exists(NAME_MAP):
            nm = pd.read_csv(NAME_MAP).set_index("slide")["origin"]
            for s in missing:
                if nm.get(s) in idx:
                    idx[s] = idx[nm[s]]
            missing = [s for s in self.df["slide"] if s not in idx]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} slaytın özniteliği yok, ör. {missing[:3]}")
        self.paths = [idx[s] for s in self.df["slide"]]
        self.max_patches = max_patches
        self.rng = np.random.default_rng(seed)
        self.cache = cache
        # coords verilirse __getitem__ dördüncü öğe olarak yama koordinatlarını (öznitelik sırasıyla) döndürür
        self.xy = load_coords(coords) if coords else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        p = self.paths[i]
        if self.cache:
            # Büyük öznitelik kümeleri (UNI, GigaPath) disk önbelleğine sığmayınca her epoch diskten okunuyor;
            # ilk okumada RAM'de float16 tutulur, sonra float32'ye çevrilerek verilir.
            x = _CACHE.get(p)
            if x is None:
                x = load_features(p).half()
                _CACHE[p] = x
            x = x.float()
        else:
            x = load_features(p)
        slide = self.df.at[i, "slide"]
        sel = None
        if self.max_patches and x.shape[0] > self.max_patches:
            # Bellek için rastgele alt örnekleme (sadece eğitimde kullan, deney günlüğüne yaz).
            sel = np.sort(self.rng.choice(x.shape[0], self.max_patches, replace=False))
            x = x[torch.from_numpy(sel)]
        if self.xy is None:
            return x, int(self.df.at[i, "label"]), slide
        xy = self.xy[slide]
        xy = xy[sel] if sel is not None else xy
        if len(xy) != x.shape[0]:
            raise ValueError(f"{slide}: öznitelik {x.shape[0]} yama, koordinat {len(xy)}")
        return x, int(self.df.at[i, "label"]), slide, torch.from_numpy(xy.astype(np.float32))
