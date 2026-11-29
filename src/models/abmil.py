"""Gated attention ABMIL (Ilse ve ark., ICML 2018). Yamalar birbirinden bağımsız puanlanır."""
import torch
import torch.nn as nn


class ABMIL(nn.Module):
    def __init__(self, dim_in: int, n_classes: int = 4, dim_hidden: int = 512, dim_attn: int = 256, dropout: float = 0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim_in, dim_hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_V = nn.Sequential(nn.Linear(dim_hidden, dim_attn), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(dim_hidden, dim_attn), nn.Sigmoid())
        self.attn_w = nn.Linear(dim_attn, 1)
        self.classifier = nn.Linear(dim_hidden, n_classes)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        if x.dim() == 3:  # [1, N, C] -> [N, C]
            x = x.squeeze(0)
        h = self.fc(x)                                                # [N, H]
        a = self.attn_w(self.attn_V(h) * self.attn_U(h)).squeeze(-1)  # [N]
        a = torch.softmax(a, dim=0)
        z = (a.unsqueeze(-1) * h).sum(dim=0)                          # [H]
        logits = self.classifier(z).unsqueeze(0)                      # [1, n_classes]
        return (logits, a) if return_attn else logits
