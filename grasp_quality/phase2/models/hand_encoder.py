"""
Hand Encoder — Graph Convolutional Network (GCN)
Input  : 21 hand joints (x, y, z)  →  (B, 21, 3)
Output : 128-dim hand embedding     →  (B, 128)

Graph topology follows the MANO kinematic tree:
  wrist → {index, middle, ring, pinky, thumb} chains
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# MANO kinematic tree: edge list (undirected)
MANO_EDGES = [
    (0, 1), (1, 2),  (2, 3),  (3, 4),    # index
    (0, 5), (5, 6),  (6, 7),  (7, 8),    # middle
    (0, 9), (9, 10), (10, 11),(11, 12),  # ring
    (0, 13),(13, 14),(14, 15),(15, 16),  # pinky
    (0, 17),(17, 18),(18, 19),(19, 20),  # thumb
]
NUM_JOINTS = 21


def build_adjacency(num_nodes: int, edges, device="cpu") -> torch.Tensor:
    """Symmetric normalised adjacency matrix with self-loops."""
    A = torch.eye(num_nodes, device=device)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    # symmetric normalisation: D^{-1/2} A D^{-1/2}
    degree = A.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    A_hat  = A / degree.sqrt() / degree.sqrt().T
    return A_hat


class GraphConvLayer(nn.Module):
    """Single spectral graph conv: H' = σ(A_hat H W)"""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """x: (B, N, in_dim)  A: (N, N)  → (B, N, out_dim)"""
        return F.gelu(self.linear(A @ x))


class HandGCN(nn.Module):
    """
    Three stacked GCN layers followed by global mean-pool + MLP head.
    Output: 128-dim embedding.
    """

    def __init__(self, in_dim: int = 3, hidden: int = 64, out_dim: int = 128):
        super().__init__()
        self.gcn1 = GraphConvLayer(in_dim,  hidden)
        self.gcn2 = GraphConvLayer(hidden,  hidden)
        self.gcn3 = GraphConvLayer(hidden,  hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.register_buffer(
            "_A",
            build_adjacency(NUM_JOINTS, MANO_EDGES),
        )

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        """
        joints : (B, 21, 3)
        returns: (B, 128)
        """
        A = self._A.to(joints.device)
        h = self.gcn1(joints, A)          # (B, 21, hidden)
        h = self.gcn2(h, A)               # (B, 21, hidden)
        h = self.gcn3(h, A)               # (B, 21, hidden)
        h = h.mean(dim=1)                 # global pool → (B, hidden)
        return self.head(h)               # (B, 128)
