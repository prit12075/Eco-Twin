"""
Contact Encoder — Improved MLP
Input  : 5 per-finger contact distances (raw, in [0,1])  →  (B, 5)
Output : 64-dim contact embedding  →  (B, 64)

Improvement over baseline: adds residual connection + layer norm so the
contact signal is preserved even when fingers are far from the object.
"""

import torch
import torch.nn as nn


class ContactEncoder(nn.Module):
    """
    Three-layer MLP with skip connection and LayerNorm.
    Operates on 5 per-finger distance scores produced by Phase 1.
    """

    def __init__(self, in_dim: int = 5, hidden: int = 64, out_dim: int = 64):
        super().__init__()
        self.fc1  = nn.Linear(in_dim, hidden)
        self.act1 = nn.GELU()
        self.fc2  = nn.Linear(hidden, hidden)
        self.act2 = nn.GELU()
        self.fc3  = nn.Linear(hidden, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        # project input to out_dim for residual
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, contact: torch.Tensor) -> torch.Tensor:
        """
        contact : (B, 5)  per-finger contact scores in [0,1]
        returns : (B, 64)
        """
        residual = self.proj(contact)               # (B, 64)
        h = self.act1(self.fc1(contact))            # (B, hidden)
        h = self.act2(self.fc2(h))                  # (B, hidden)
        h = self.fc3(h)                             # (B, out_dim)
        return self.norm(h + residual)              # (B, 64)
