"""SizeMIL (P13): ABMIL + normalize edilmemiş kanıt başı + boyut dalı. docs/predictions.md P13.

ABMIL kolu değişmez: softmax dikkatiyle çanta temsili z, taban logit'ler ℓ (negatif, ITC, mikro, makro).
Kanıt başı: e_i = σ(w·h_i + b), her yama için 0-1 arası tümör kanıtı. Dikkatten ayrı; ağırlıkları toplamı 1'e
ölçeklenmez, bu yüzden lezyonun büyüklüğünü taşır. Eğitimde train.py iki zayıf denetim kaybı ekler (aux_loss):
tümörsüz slaytta bütün e_i -> 0, tümörlü slaytta max e_i -> 1. Piksel etiketi kullanılmaz.

Boyut öznitelikleri:
  sayım ("count", E2E-S): log(1 + Σ e_i) / 5
  geometri ("geo", E2E-G): sayım + e_i yama koordinatlarıyla 2B ızgarada; 3, 9, 17 hücrelik pencerelerde ortalama
      kanıtın en yüksek değeri (bir hücre = bir yama = 0,124 mm; 17 hücre ≈ 2,1 mm, mikro/makro sınırı).
Koşullu bağlantı: δ = MLP(öznitelikler); mikro logit'i ℓ - δ/2, makro ℓ + δ/2. Negatif ve ITC değişmez.
MLP'nin son katmanı sıfırla başlar: model eğitimin başında ABMIL ile aynıdır.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

UNIT = 16          # meta/patch_coords.npz: seviye-0 pikseli / 16
STEP = 512 // UNIT  # yama adımı (256 px @ seviye 1 = 512 px @ seviye 0)
MICRO, MACRO = 2, 3


class SizeMIL(nn.Module):
    needs_xy = True

    def __init__(self, dim_in: int, n_classes: int = 4, variant: str = "geo", windows=(3, 9, 17),
                 dim_hidden: int = 512, dim_attn: int = 256, dropout: float = 0.25):
        super().__init__()
        if variant not in ("count", "geo"):
            raise ValueError(variant)
        self.variant, self.windows = variant, tuple(windows)
        self.fc = nn.Sequential(nn.Linear(dim_in, dim_hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_V = nn.Sequential(nn.Linear(dim_hidden, dim_attn), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(dim_hidden, dim_attn), nn.Sigmoid())
        self.attn_w = nn.Linear(dim_attn, 1)
        self.classifier = nn.Linear(dim_hidden, n_classes)
        self.evid = nn.Linear(dim_hidden, 1)
        n_size = 1 + (len(self.windows) if variant == "geo" else 0)
        self.size_mlp = nn.Sequential(nn.Linear(n_size, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.size_mlp[-1].weight)
        nn.init.zeros_(self.size_mlp[-1].bias)
        shift = torch.zeros(n_classes)
        shift[MICRO], shift[MACRO] = -0.5, 0.5
        self.register_buffer("shift", shift)
        self.last = {}

    def grid_peaks(self, e: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """e: [N] kanıt, xy: [N, 2] koordinat (UNIT biriminde). Pencere başına en yüksek ortalama kanıt."""
        g = torch.round((xy - xy.min(0).values) / STEP).long()
        H, W = int(g[:, 1].max()) + 1, int(g[:, 0].max()) + 1
        flat = torch.zeros(H * W, device=e.device, dtype=e.dtype)
        flat = flat.scatter_reduce(0, g[:, 1] * W + g[:, 0], e, reduce="amax", include_self=True)
        E = flat.view(1, 1, H, W)
        return torch.stack([F.avg_pool2d(E, w, stride=1, padding=w // 2, count_include_pad=True).amax()
                            for w in self.windows])

    def forward(self, x: torch.Tensor, xy: torch.Tensor | None = None, return_attn: bool = False):
        if x.dim() == 3:
            x = x.squeeze(0)
        h = self.fc(x)
        a = self.attn_w(self.attn_V(h) * self.attn_U(h)).squeeze(-1)
        w = torch.softmax(a, dim=0)
        z = (w.unsqueeze(-1) * h).sum(dim=0)
        base = self.classifier(z)
        e = torch.sigmoid(self.evid(h).squeeze(-1))
        feats = [torch.log1p(e.sum()).unsqueeze(0) / 5]
        if self.variant == "geo":
            if xy is None:
                raise ValueError("geo dalı yama koordinatı ister")
            feats.append(self.grid_peaks(e, xy.to(e.device).float()))
        s = torch.cat(feats)
        delta = self.size_mlp(s).squeeze(-1)
        logits = (base + delta * self.shift).unsqueeze(0)
        self.last = {"e": e, "delta": delta, "s": s}
        return (logits, w) if return_attn else logits

    def aux_loss(self, y: int) -> torch.Tensor:
        """Zayıf denetim: tümörsüz slaytta bütün kanıtlar 0, tümörlü slaytta en yüksek kanıt 1."""
        e = self.last["e"].clamp(1e-6, 1 - 1e-6)
        if y == 0:
            return F.binary_cross_entropy(e, torch.zeros_like(e))
        m = e.max()
        return F.binary_cross_entropy(m, torch.ones_like(m))
