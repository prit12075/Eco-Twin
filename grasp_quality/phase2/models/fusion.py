"""
Geometry-Aware Cross-Attention Fusion  ★ NEW
Input : concatenated encoder outputs (384-dim)
         Q = hand (128)
         K/V = object (128) + contact (64) + temporal (64)  →  256-dim KV context
Output: Gaussian parameters (μ, log σ²)  →  score + calibrated uncertainty

3D relative positional encoding is injected into the attention bias so the
model knows the geometric relationship between hand tokens and object tokens.
"""

import torch
import torch.nn as nn


class RelativePositionBias(nn.Module):
    """
    Learnable scalar bias per relative 3D distance bucket.
    Used to make cross-attention geometry-aware.
    """

    def __init__(self, num_buckets: int = 32, max_dist: float = 0.5):
        super().__init__()
        self.max_dist  = max_dist
        self.num_buckets = num_buckets
        self.bias_table = nn.Embedding(num_buckets, 1)

    def _dist_to_bucket(self, dist: torch.Tensor) -> torch.Tensor:
        """dist: (B,) Euclidean distance in metres → bucket index (B,)"""
        frac = (dist / self.max_dist).clamp(0.0, 1.0)
        return (frac * (self.num_buckets - 1)).long()

    def forward(self, hand_pos: torch.Tensor, obj_pos: torch.Tensor) -> torch.Tensor:
        """
        hand_pos : (B, 3)  wrist position
        obj_pos  : (B, 3)  object centroid
        returns  : (B, 1)  scalar attention bias
        """
        dist    = torch.norm(hand_pos - obj_pos, dim=-1)   # (B,)
        bucket  = self._dist_to_bucket(dist)               # (B,)
        return self.bias_table(bucket)                     # (B, 1)


class GeometryAwareFusion(nn.Module):
    """
    Cross-attention where:
        Q  = hand embedding    (B, 128)
        KV = [object | contact | temporal]  (B, 256)

    Architecture:
        Concat 384 → MLP(256) → Gaussian head (μ, log σ²)
        Geometry bias added to Q·K^T before softmax.

    Output:
        mu     : (B,)  predicted quality score
        log_var: (B,)  log variance (for uncertainty / ECE calibration)
    """

    def __init__(
        self,
        hand_dim:    int = 128,
        obj_dim:     int = 128,
        contact_dim: int = 64,
        temporal_dim: int = 64,
        hidden:      int = 256,
    ):
        super().__init__()
        kv_dim  = obj_dim + contact_dim + temporal_dim    # 256
        cat_dim = hand_dim + kv_dim                       # 384

        # Project Q and KV to common attention space
        self.q_proj  = nn.Linear(hand_dim, hidden)
        self.kv_proj = nn.Linear(kv_dim,   hidden)

        # Post-attention MLP
        self.mlp = nn.Sequential(
            nn.Linear(cat_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 64),
            nn.GELU(),
        )

        # Gaussian head
        self.mu_head      = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
        self.log_var_head = nn.Linear(64, 1)

        # Geometry-aware positional bias
        self.geo_bias = RelativePositionBias()

    def forward(
        self,
        hand_feat:    torch.Tensor,   # (B, 128)
        obj_feat:     torch.Tensor,   # (B, 128)
        contact_feat: torch.Tensor,   # (B,  64)
        temporal_feat: torch.Tensor,  # (B,  64)
        hand_pos:     torch.Tensor,   # (B,   3) wrist world position
        obj_pos:      torch.Tensor,   # (B,   3) object centroid
    ) -> tuple:
        """
        Returns:
            mu      (B,)  — predicted quality score ∈ [0, 1]
            log_var (B,)  — log variance (calibrated uncertainty)
        """
        kv = torch.cat([obj_feat, contact_feat, temporal_feat], dim=-1)   # (B, 256)

        # Scaled dot-product attention (single-head, batch dimension = "heads")
        Q = self.q_proj(hand_feat)   # (B, hidden)
        K = self.kv_proj(kv)         # (B, hidden)
        scale = Q.shape[-1] ** 0.5
        attn_score = (Q * K).sum(dim=-1, keepdim=True) / scale             # (B, 1)

        # Geometry-aware bias
        geo = self.geo_bias(hand_pos, obj_pos)                              # (B, 1)
        attn_score = attn_score + geo

        attn_w = torch.sigmoid(attn_score)                                  # (B, 1)
        attended_kv = attn_w * kv                                           # (B, 256)

        # Fuse hand + attended context
        fused = torch.cat([hand_feat, attended_kv], dim=-1)                 # (B, 384)
        h     = self.mlp(fused)                                             # (B,  64)

        mu      = self.mu_head(h).squeeze(-1)         # (B,)
        log_var = self.log_var_head(h).squeeze(-1)    # (B,)

        return mu, log_var
