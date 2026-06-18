"""
Loss Functions for Phase 2

Three complementary signals:
    1. ApproxNDCG   — listwise ranking loss (stronger gradient than pairwise)
    2. SupContrast  — supervised contrastive loss (NeurIPS 2020, τ=0.07)
    3. Regression   — MSE against quality score label (λ=0.1)

Combined: L = L_ndcg + L_contrast + λ * L_mse
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ---------------------------------------------------------------------------
# 1. ApproxNDCG
# ---------------------------------------------------------------------------

class ApproxNDCGLoss(nn.Module):
    """
    Differentiable approximation of NDCG@K via the NeuralNDCG / LambdaLoss idea.
    We use the temperature-softmax approximation from Bruch et al. (2019).

    scores  : (B,)  predicted scores
    labels  : (B,)  ground-truth quality scores in [0,1]
    """

    def __init__(self, temperature: float = 1.0, k: Optional[int] = None):
        super().__init__()
        self.temperature = temperature
        self.k = k

    def forward(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B = scores.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=scores.device, requires_grad=True)

        # soft rank via softmax of scores
        soft_scores = scores / self.temperature
        # pairwise log-sum-exp trick for differentiable sort
        # Approx permutation matrix P: P[i,j] = softmax of (score_i - score_j)
        diff      = soft_scores.unsqueeze(1) - soft_scores.unsqueeze(0)   # (B, B)
        P_approx  = torch.softmax(diff, dim=-1)                            # (B, B)

        # ideal DCG ordering from labels
        ideal_order  = torch.argsort(labels, descending=True)
        ideal_labels = labels[ideal_order]

        # gains = (2^label - 1)
        gains = 2.0 ** ideal_labels - 1.0

        # discounts = 1 / log2(rank + 2)
        ranks     = torch.arange(B, dtype=torch.float32, device=scores.device)
        discounts = 1.0 / torch.log2(ranks + 2.0)

        ideal_dcg = (gains * discounts).sum()

        # Predicted DCG via soft permutation
        pred_gain = torch.mv(P_approx.T, 2.0 ** labels - 1.0)  # (B,)
        pred_dcg  = (pred_gain * discounts).sum()

        if ideal_dcg < 1e-8:
            return -pred_dcg

        ndcg  = pred_dcg / ideal_dcg
        return 1.0 - ndcg


# ---------------------------------------------------------------------------
# 2. Supervised Contrastive Loss
# ---------------------------------------------------------------------------

class SupContrastLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).
    Treats frames with similar quality scores as positives.

    embeddings : (B, D)
    labels     : (B,)  quality score in [0, 1]
    pos_thresh : frames within this score distance are positives
    """

    def __init__(self, temperature: float = 0.07, pos_thresh: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.pos_thresh  = pos_thresh

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B, D = embeddings.shape
        if B < 2:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        # L2-normalise
        z = F.normalize(embeddings, dim=-1)

        # similarity matrix
        sim = torch.mm(z, z.T) / self.temperature    # (B, B)

        # positive mask: |label_i - label_j| < thresh, exclude diagonal
        label_diff = torch.abs(labels.unsqueeze(1) - labels.unsqueeze(0))  # (B, B)
        pos_mask   = (label_diff < self.pos_thresh).float()
        pos_mask.fill_diagonal_(0.0)

        neg_mask   = (1.0 - pos_mask)
        neg_mask.fill_diagonal_(0.0)

        # numerator: mean over positives
        exp_sim  = torch.exp(sim)
        denom    = (exp_sim * neg_mask).sum(dim=-1) + 1e-8

        num_positives = pos_mask.sum(dim=-1).clamp(min=1)
        loss = -((torch.log(exp_sim / denom.unsqueeze(-1)) * pos_mask).sum(dim=-1) / num_positives)
        return loss.mean()


# ---------------------------------------------------------------------------
# 3. Combined Multi-Task Loss
# ---------------------------------------------------------------------------

class GraspQualityLoss(nn.Module):
    """
    L = L_ndcg + L_contrast + λ * L_mse

    Also computes NLL of the Gaussian for uncertainty calibration.
    """

    def __init__(self, lambda_mse: float = 0.1, contrast_pos_thresh: float = 0.1):
        super().__init__()
        self.approx_ndcg  = ApproxNDCGLoss(temperature=1.0)
        self.sup_contrast = SupContrastLoss(temperature=0.07, pos_thresh=contrast_pos_thresh)
        self.lambda_mse   = lambda_mse

    def forward(
        self,
        mu:         torch.Tensor,   # (B,)  predicted mean
        log_var:    torch.Tensor,   # (B,)  predicted log-variance
        labels:     torch.Tensor,   # (B,)  ground-truth quality score
        embeddings: torch.Tensor,   # (B, D)  fused representation for contrast
    ) -> dict:
        # Ranking
        l_ndcg = self.approx_ndcg(mu, labels)

        # Contrastive (on fused embedding)
        l_contrast = self.sup_contrast(embeddings, labels)

        # Regression
        l_mse = F.mse_loss(mu, labels)

        # Gaussian NLL (for calibration monitoring)
        var      = torch.exp(log_var).clamp(min=1e-4)
        l_nll    = (0.5 * (log_var + (mu - labels) ** 2 / var)).mean()

        total = l_ndcg + l_contrast + self.lambda_mse * l_mse

        return {
            "total":      total,
            "ndcg":       l_ndcg,
            "contrast":   l_contrast,
            "mse":        l_mse,
            "nll":        l_nll,
        }
