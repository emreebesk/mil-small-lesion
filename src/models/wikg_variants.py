"""Resmi WiKG + tek tek açılıp kapatılabilen ablation bayrakları.

Varsayılan değerler resmi kodla birebir aynı davranır (mean_mix=True, fix_einsum=False, self_gate=False).
- mean_mix   : x = (x + x.mean) * 0.5 satırı.
- fix_einsum : dikkat skorunu makaledeki formülle hesaplar: u = t_jᵀ tanh(h_i + r_ij) (iç çarpım).
               Resmi kod 'ijkl,ijkm->ijk' yazıyor; bu (Σ Nb_h)·(Σ gate) demek, iç çarpım değil.
- ka_scale   : (bizim eklememiz, makalede yok) skoru 1/sqrt(C) ile ölçekler; softmax doygunluğunu azaltır.
- self_gate  : düğümün kendi temsilini (e_h) komşu karışımına karşı koruyan öğrenilen kapı.
- chunk      : >0 ise gradyan kapalıyken (değerlendirme) komşu hesabı satır parçalarıyla yapılır.
               Satırlar birbirinden bağımsız olduğu için sonuç aynıdır; N×N ve N×k×C tensörleri
               belleğe bir kerede sığmayan büyük slaytlar / büyük k için. Eğitim yolu değişmez.
Her forward'da self.last_diag teşhis değerlerini tutar (dikkat doygunluğu, self'in top-k'da olma oranı).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .wikg_official import WiKG


class WiKGVariant(WiKG):
    def __init__(self, *args, mean_mix: bool = True, fix_einsum: bool = False, ka_scale: bool = False, self_gate: bool = False,
                 chunk: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.mean_mix, self.fix_einsum, self.ka_scale, self.self_gate = mean_mix, fix_einsum, ka_scale, self_gate
        self.chunk = chunk
        dim_hidden = self.W_head.out_features
        if self_gate:
            self.gate_self = nn.Linear(2 * dim_hidden, dim_hidden)
        self.last_diag = {}

    def _neighbors(self, e_h, e_t):
        """Sorgu satırları e_h [1, c, C] için komşu seçimi ve bilgi-farkında birleştirme (resmi kodla aynı)."""
        attn_logit = (e_h * self.scale) @ e_t.transpose(-2, -1)
        topk_weight, topk_index = torch.topk(attn_logit, k=self.topk, dim=-1)
        del attn_logit
        topk_index = topk_index.to(torch.long)
        topk_index_expanded = topk_index.expand(e_t.size(0), -1, -1)
        batch_indices = torch.arange(e_t.size(0)).view(-1, 1, 1).to(topk_index.device)
        Nb_h = e_t[batch_indices, topk_index_expanded, :]

        topk_prob = F.softmax(topk_weight, dim=2)
        eh_r = torch.mul(topk_prob.unsqueeze(-1), Nb_h) + torch.matmul((1 - topk_prob).unsqueeze(-1), e_h.unsqueeze(2))
        e_h_expand = e_h.unsqueeze(2).expand(-1, -1, self.topk, -1)
        gate = torch.tanh(e_h_expand + eh_r)
        if self.fix_einsum:
            ka_weight = torch.einsum("ijkl,ijkl->ijk", Nb_h, gate)  # makaledeki formül
        else:
            ka_weight = torch.einsum("ijkl,ijkm->ijk", Nb_h, gate)  # resmi kod
        if self.ka_scale:
            ka_weight = ka_weight * self.scale
        ka_prob = F.softmax(ka_weight, dim=2).unsqueeze(dim=2)
        e_Nh = torch.matmul(ka_prob, Nb_h).squeeze(dim=2)
        return e_Nh, ka_prob, topk_index

    def forward(self, x):
        if isinstance(x, dict):
            x = x["feature"]
        x = self._fc1(x)  # [1, N, C]
        if self.mean_mix:
            x = (x + x.mean(dim=1, keepdim=True)) * 0.5

        e_h = self.W_head(x)
        e_t = self.W_tail(x)
        n = e_h.shape[1]
        step = self.chunk if (self.chunk and not torch.is_grad_enabled() and n > self.chunk) else n
        parts, ka_max, ka_ent, self_in = [], 0.0, 0.0, 0.0
        for s0 in range(0, n, step):
            e_Nh_c, ka_prob, topk_index = self._neighbors(e_h[:, s0:s0 + step], e_t)
            parts.append(e_Nh_c)
            with torch.no_grad():
                p = ka_prob.squeeze(2)[0]                                   # [c, k]
                self_idx = torch.arange(s0, s0 + p.shape[0], device=topk_index.device).unsqueeze(1)
                ka_max += p.max(-1).values.sum().item()
                ka_ent += (-(p.clamp_min(1e-12).log() * p).sum(-1)).sum().item()
                self_in += (topk_index[0] == self_idx).any(-1).float().sum().item()
        e_Nh = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        self.last_diag = {
            "ka_max_mean": ka_max / n,       # 1'e yakınsa dikkat tek komşuya kilitlenmiş
            "ka_entropy_mean": ka_ent / n,   # maks = log(k)
            "self_in_topk": self_in / n,
        }
        if self.agg_type == "gcn":
            embedding = self.activation(self.linear(e_h + e_Nh))
        elif self.agg_type == "sage":
            embedding = self.activation(self.linear(torch.cat([e_h, e_Nh], dim=2)))
        else:  # bi-interaction
            embedding = self.activation(self.linear1(e_h + e_Nh)) + self.activation(self.linear2(e_h * e_Nh))

        if self.self_gate:
            g = torch.sigmoid(self.gate_self(torch.cat([e_h, embedding], dim=-1)))
            embedding = g * e_h + (1 - g) * embedding

        h = self.message_dropout(embedding)
        h = self.readout(h.squeeze(0), batch=None)
        h = self.norm(h)
        return self.fc(h)
