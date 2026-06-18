"""
Object Encoder — Point Cloud Transformer (PCT)
Input  : object point cloud  (B, N, 3)   N = 1024
Output : 128-dim object embedding  (B, 128)

Based on: PCT: Point Cloud Transformer (Guo et al., 2021)
Local patch attention replaces convolution for permutation-invariant encoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointEmbedding(nn.Module):
    """Lift each point (3,) to a high-dim token via shared MLP."""

    def __init__(self, in_dim: int = 3, embed_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, 3) → (B, N, embed_dim)"""
        B, N, C = x.shape
        x_flat = x.view(B * N, C)
        out    = self.mlp(x_flat)
        return out.view(B, N, -1)


class SelfAttentionBlock(nn.Module):
    """Offset self-attention as used in PCT."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, dim) → (B, N, dim)"""
        res  = x
        attn, _ = self.attn(x, x, x)
        x    = self.norm1(res + attn)
        x    = self.norm2(x + self.ff(x))
        return x


class ObjectPCT(nn.Module):
    """
    Four stacked self-attention blocks on lifted point tokens.
    Global max-pool + MLP head → 128-dim.
    """

    def __init__(
        self,
        in_dim:    int = 3,
        embed_dim: int = 128,
        num_heads: int = 4,
        depth:     int = 4,
        out_dim:   int = 128,
    ):
        super().__init__()
        self.embed = PointEmbedding(in_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(embed_dim, num_heads) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, cloud: torch.Tensor) -> torch.Tensor:
        """
        cloud  : (B, N, 3)  — posed object point cloud
        returns: (B, 128)
        """
        x = self.embed(cloud)                 # (B, N, embed_dim)
        for blk in self.blocks:
            x = blk(x)                        # (B, N, embed_dim)
        x = x.max(dim=1).values              # global max-pool → (B, embed_dim)
        return self.head(x)                   # (B, 128)
