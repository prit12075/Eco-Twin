"""
Four Baselines — Reviewers Will Demand These

B1  Pose-only MLP       (EXISTING)  — 21 joints → score, no object/contact
B2  Physics Heuristic   (★ NEW)    — run Phase 1 heuristic at test time
B3  Temporal-Only ST-GCN (★ NEW)  — spatio-temporal graph on joints only
B4  Random Baseline                 — constant / random prediction
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from .models.hand_encoder import HandGCN, build_adjacency, MANO_EDGES, NUM_JOINTS


# ---------------------------------------------------------------------------
# B1 — Pose-only MLP
# ---------------------------------------------------------------------------

class PoseOnlyMLP(nn.Module):
    """
    Simplest possible baseline.
    Input : flattened 21 joints  (B, 63)
    Output: quality score        (B,)
    """

    def __init__(self, in_dim: int = 63, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        """joints: (B, 21, 3) → (B,)"""
        x = joints.view(joints.shape[0], -1)
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# B2 — Physics Heuristic (run at test time, no learning)
# ---------------------------------------------------------------------------

class PhysicsHeuristicBaseline:
    """
    Re-runs the Phase 1 feature formula with fixed equal weights.
    w = [0.30, 0.20, 0.20, 0.20, 0.10]  (contact, spread, wrap, opposition, penetration)
    These weights are intentionally naive — the learned model should beat this.
    """

    WEIGHTS = np.array([0.30, 0.20, 0.20, 0.20, 0.10], dtype=np.float32)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        features: (N, 5)  pre-computed from Phase 1 features
        returns : (N,)    quality scores
        """
        return (features * self.WEIGHTS).sum(axis=-1).clip(0.0, 1.0)

    def predict_batch(self, contact_batch: torch.Tensor) -> torch.Tensor:
        """contact_batch: (B, 5) tensor → (B,) tensor"""
        w = torch.tensor(self.WEIGHTS, device=contact_batch.device)
        return (contact_batch * w).sum(dim=-1).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# B3 — Temporal-Only ST-GCN
# ---------------------------------------------------------------------------

class STGCNBlock(nn.Module):
    """Spatio-temporal graph conv: spatial GCN + temporal 1-D conv."""

    def __init__(self, in_channels: int, out_channels: int, t_kernel: int = 3):
        super().__init__()
        self.spatial = nn.Linear(in_channels, out_channels)
        self.temporal = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=t_kernel,
            padding=t_kernel // 2,
        )
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, N, C)
        A : (N, N)
        → (B, T, N, out_channels)
        """
        B, T, N, C = x.shape
        # spatial
        h = self.spatial(A @ x.view(B * T, N, C)).view(B, T, N, -1)   # (B,T,N,out)
        h = F.gelu(h)
        # temporal
        out_c = h.shape[-1]
        h_t = h.permute(0, 2, 3, 1).reshape(B * N, out_c, T)   # (B*N, C, T)
        h_t = F.gelu(self.temporal(h_t))
        h   = h_t.reshape(B, N, out_c, T).permute(0, 3, 1, 2)   # (B,T,N,C)
        return self.norm(h)


class TemporalOnlySTGCN(nn.Module):
    """
    Spatio-temporal GCN on joint positions only — no object or contact encoder.
    Isolates temporal contribution for the ablation table.

    Input : (B, T, 21, 3)  — raw joints over window
    Output: (B,)           — quality score
    """

    def __init__(self, in_channels: int = 3, hidden: int = 64, window: int = 11):
        super().__init__()
        self.block1 = STGCNBlock(in_channels, hidden)
        self.block2 = STGCNBlock(hidden,      hidden)
        self.head   = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self.register_buffer(
            "_A", build_adjacency(NUM_JOINTS, MANO_EDGES)
        )

    def forward(self, joint_window: torch.Tensor) -> torch.Tensor:
        """joint_window: (B, T, 21, 3) → (B,)"""
        A = self._A.to(joint_window.device)
        h = self.block1(joint_window, A)    # (B, T, 21, hidden)
        h = self.block2(h, A)
        # pool over time and nodes
        h = h.mean(dim=(1, 2))              # (B, hidden)
        return self.head(h).squeeze(-1)     # (B,)


# ---------------------------------------------------------------------------
# B4 — Random Baseline
# ---------------------------------------------------------------------------

class RandomBaseline:
    """Predicts a uniform random score — lower bound for all other methods."""

    def predict(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.uniform(0.0, 1.0, size=n).astype(np.float32)


# ---------------------------------------------------------------------------
# Shared training utility for B1 and B3
# ---------------------------------------------------------------------------

def train_baseline(
    model: nn.Module,
    train_loader,
    epochs: int = 20,
    lr: float = 1e-3,
    device: str = "cpu",
) -> nn.Module:
    """Simple MSE training loop for MLP and ST-GCN baselines."""
    model = model.to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        n_batches  = 0
        for batch in train_loader:
            if isinstance(model, PoseOnlyMLP):
                joints = batch["joints"].to(device)
                pred   = model(joints)
            else:  # ST-GCN — needs (B, T, 21, 3) tensor
                jw = batch.get("joint_window_raw")
                if jw is None:
                    continue
                pred = model(jw.to(device))

            labels = batch["score"].to(device)
            loss   = F.mse_loss(pred, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches  += 1

        if (epoch + 1) % 5 == 0:
            print(f"  [baseline] epoch {epoch+1:3d}  loss={total_loss/max(n_batches,1):.4f}")

    return model
