"""
Temporal Encoder — Causal Transformer  ★ NEW
Input  : sequence of joint feature vectors over a causal window T=11
         (B, T, joint_feat_dim)
Output : 64-dim temporal embedding  →  (B, 64)

Design choices:
  • Causal mask — only past frames attend to current, no future leakage
  • Sinusoidal positional encoding — captures relative frame order
  • Single-head attention to keep latency low (real-time target)
"""

import math
import torch
import torch.nn as nn


class SinusoidalPE(nn.Module):
    """Fixed sinusoidal positional encoding for a causal window."""

    def __init__(self, d_model: int, max_len: int = 11):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(pos * div)
        else:
            pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model)"""
        return x + self.pe[:, : x.size(1)]


class CausalTransformerLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int = 1, ff_dim: int = 128):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model)  causal_mask: (T, T) additive mask"""
        attn_out, _ = self.attn(x, x, x, attn_mask=causal_mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x


class TemporalEncoder(nn.Module):
    """
    Projects joint features → d_model, adds positional encoding,
    passes through 2 causal transformer layers, then takes the
    last-frame token as the temporal embedding → 64-dim.
    """

    def __init__(
        self,
        joint_feat_dim: int = 128,   # output dim of HandGCN
        d_model:        int = 64,
        window:         int = 11,
        num_layers:     int = 2,
        out_dim:        int = 64,
    ):
        super().__init__()
        self.window    = window
        self.input_proj = nn.Linear(joint_feat_dim, d_model)
        self.pos_enc    = SinusoidalPE(d_model, max_len=window)
        self.layers     = nn.ModuleList(
            [CausalTransformerLayer(d_model) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, out_dim),
            nn.GELU(),
        )
        self._register_causal_mask(window, d_model)

    def _register_causal_mask(self, T: int, d: int):
        mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, joint_feats: torch.Tensor) -> torch.Tensor:
        """
        joint_feats : (B, T, joint_feat_dim)  T ≤ self.window
        returns     : (B, 64)
        """
        B, T, _ = joint_feats.shape
        x = self.input_proj(joint_feats)          # (B, T, d_model)
        x = self.pos_enc(x)
        mask = self.causal_mask[:T, :T]
        for layer in self.layers:
            x = layer(x, mask)
        last = x[:, -1, :]                         # last causal token
        return self.head(last)                      # (B, 64)
