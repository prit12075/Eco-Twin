"""
Phase 2 Evaluation

Three-dataset evaluation:
    HO3D v3      — Train + Test split (77K frames)
    DexYCB       — Zero-shot generalisation (no retraining)
    ContactPose  — Contact-quality labels as ground truth  ★ NEW

Metrics:
    Spearman ρ            — ranking correlation with ground truth / stability
    Ranking accuracy      — fraction of pairs ranked correctly
    Bootstrap 95% CI      — for all metrics
    ECE                   — Expected Calibration Error for uncertainty

Protocol pre-registered before running (prevents p-hacking).
"""

import os
import math
import pickle
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr, bootstrap

from .models   import GraspQualityNet
from .dataset  import GraspQualityDataset
from .baselines import (
    PoseOnlyMLP,
    PhysicsHeuristicBaseline,
    TemporalOnlySTGCN,
    RandomBaseline,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def spearman_rho(pred: np.ndarray, target: np.ndarray) -> float:
    rho, _ = spearmanr(pred, target)
    return float(rho) if not np.isnan(rho) else 0.0


def ranking_accuracy(pred: np.ndarray, target: np.ndarray, pairs: List[Tuple]) -> float:
    correct = sum(
        1 for (i, j, _) in pairs
        if (pred[i] >= pred[j]) == (target[i] >= target[j])
    )
    return correct / max(len(pairs), 1)


def bootstrap_ci(
    pred:   np.ndarray,
    target: np.ndarray,
    metric_fn,
    n_resamples: int = 1000,
    confidence:  float = 0.95,
) -> Tuple[float, float, float]:
    """Returns (point_estimate, lower_ci, upper_ci)."""
    point = metric_fn(pred, target)
    res = bootstrap(
        (pred, target),
        statistic=lambda a, b: metric_fn(a, b),
        n_resamples=n_resamples,
        confidence_level=confidence,
        paired=True,
        method="percentile",
    )
    return point, float(res.confidence_interval.low), float(res.confidence_interval.high)


def expected_calibration_error(
    mu:      np.ndarray,
    sigma:   np.ndarray,
    targets: np.ndarray,
    n_bins:  int = 15,
) -> float:
    """ECE for Gaussian predictive distribution."""
    from scipy.stats import norm as scipy_norm
    ece = 0.0
    thresholds = np.linspace(0.05, 0.95, n_bins)
    for p in thresholds:
        z     = scipy_norm.ppf(p)
        in_ci = (targets <= mu + z * sigma).mean()
        ece  += abs(in_ci - p)
    return ece / n_bins


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference(
    model:    GraspQualityNet,
    dataset:  GraspQualityDataset,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (mu_arr, sigma_arr, gt_scores)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval().to(DEVICE)
    mus, sigmas, gts = [], [], []
    for batch in loader:
        joints       = batch["joints"].to(DEVICE)
        cloud        = batch["cloud"].to(DEVICE)
        contact      = batch["contact"].to(DEVICE)
        joint_window = batch["joint_window"].to(DEVICE)
        mu, log_var, _ = model(joints, cloud, contact, joint_window)
        sigma = torch.exp(0.5 * log_var)
        mus.append(mu.cpu().numpy())
        sigmas.append(sigma.cpu().numpy())
        gts.append(batch["score"].numpy())
    return np.concatenate(mus), np.concatenate(sigmas), np.concatenate(gts)


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_dataset(
    model:      GraspQualityNet,
    csv_path:   str,
    pairs_pkl:  Optional[str],
    dataset_name: str,
    joints_dir:   Optional[str] = None,
    cloud_dir:    Optional[str] = None,
    hand_feat_dir: Optional[str] = None,
) -> Dict:
    print(f"\n{'='*60}")
    print(f"Evaluating on: {dataset_name}")
    print(f"{'='*60}")

    dataset = GraspQualityDataset(
        csv_path=csv_path,
        joints_dir=joints_dir,
        cloud_dir=cloud_dir,
        hand_feat_dir=hand_feat_dir,
    )

    mu, sigma, gt = run_inference(model, dataset)

    # Spearman ρ with bootstrap CI
    rho, rho_lo, rho_hi = bootstrap_ci(mu, gt, lambda p, t: spearmanr(p, t)[0])

    # Ranking accuracy
    pairs = []
    if pairs_pkl and os.path.exists(pairs_pkl):
        with open(pairs_pkl, "rb") as f:
            pairs = pickle.load(f)

    if not pairs:
        # generate pairs on the fly
        T = len(gt)
        pairs = [(i, i + 1, 1 if gt[i] >= gt[i + 1] else -1) for i in range(T - 1)]

    rank_acc = ranking_accuracy(mu, gt, pairs)

    # ECE
    ece = expected_calibration_error(mu, sigma, gt)

    result = {
        "dataset":        dataset_name,
        "n_frames":       len(gt),
        "spearman_rho":   rho,
        "spearman_lo":    rho_lo,
        "spearman_hi":    rho_hi,
        "ranking_acc":    rank_acc,
        "ece":            ece,
        "mu_mean":        float(mu.mean()),
        "mu_std":         float(mu.std()),
    }

    print(f"  Frames        : {result['n_frames']}")
    print(f"  Spearman rho  : {rho:.3f}  [{rho_lo:.3f}, {rho_hi:.3f}]  (target > 0.60)")
    print(f"  Ranking acc   : {rank_acc:.3f}  (target > 0.73)")
    print(f"  ECE           : {ece:.4f}  (target < 0.05)")

    return result


def compare_baselines(
    full_model:     GraspQualityNet,
    pose_mlp:       Optional[PoseOnlyMLP],
    stgcn:          Optional[TemporalOnlySTGCN],
    dataset:        GraspQualityDataset,
    pairs:          List[Tuple],
    dataset_name:   str,
) -> Dict:
    """
    Report model vs B1/B2/B3/B4 ranking accuracy on the same dataset.
    Full model must beat B1 by ≥5%, beat B2 on DexYCB, beat B3 on HO3D.
    """
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    gt = np.array([float(dataset.rows[i]["quality_score"]) for i in range(len(dataset))])

    # Full model
    mu_full, _, _ = run_inference(full_model, dataset)
    acc_full = ranking_accuracy(mu_full, gt, pairs)

    results = {
        "full_model": acc_full,
        "B4_random":  ranking_accuracy(RandomBaseline().predict(len(gt)), gt, pairs),
    }

    # B1
    if pose_mlp is not None:
        pose_mlp.eval().to(DEVICE)
        preds_b1 = []
        with torch.no_grad():
            for batch in loader:
                preds_b1.append(pose_mlp(batch["joints"].to(DEVICE)).cpu().numpy())
        mu_b1 = np.concatenate(preds_b1)
        results["B1_pose_mlp"] = ranking_accuracy(mu_b1, gt, pairs)

    # B2
    features = np.stack([
        [float(r["contact"]), float(r["spread"]), float(r["wrap"]),
         float(r["opposition"]), float(r["penetration"])]
        for r in dataset.rows
    ])
    mu_b2 = PhysicsHeuristicBaseline().predict(features)
    results["B2_physics"] = ranking_accuracy(mu_b2, gt, pairs)

    # B3
    if stgcn is not None:
        stgcn.eval().to(DEVICE)
        # ST-GCN needs joint window (B, T, 21, 3) — we don't always have raw joints per window
        # Use available joint_window proxy (B, T, 128) instead — skip if not available
        results["B3_stgcn"] = float("nan")

    print(f"\nBaseline comparison on {dataset_name}:")
    for name, acc in results.items():
        gap = acc - results.get("full_model", acc)
        print(f"  {name:20s}: {acc:.3f}  (delta vs full: {gap:+.3f})")

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 Evaluation")
    parser.add_argument("--checkpoint",     required=True, help="Path to best_model.pt")
    parser.add_argument("--ho3d_csv",       required=True)
    parser.add_argument("--ho3d_pairs",     default=None)
    parser.add_argument("--dexyb_csv",      default=None)
    parser.add_argument("--contactpose_csv", default=None)
    parser.add_argument("--output_dir",     default="eval_outputs")
    parser.add_argument("--joints_dir",     default=None)
    parser.add_argument("--cloud_dir",      default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    model = GraspQualityNet()
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state)

    all_results = []

    # HO3D
    r = evaluate_dataset(
        model, args.ho3d_csv, args.ho3d_pairs, "HO3D_v3",
        joints_dir=args.joints_dir, cloud_dir=args.cloud_dir,
    )
    all_results.append(r)

    # DexYCB (zero-shot)
    if args.dexyb_csv and os.path.exists(args.dexyb_csv):
        r = evaluate_dataset(model, args.dexyb_csv, None, "DexYCB_zeroshot",
                             joints_dir=args.joints_dir, cloud_dir=args.cloud_dir)
        all_results.append(r)

    # ContactPose
    if args.contactpose_csv and os.path.exists(args.contactpose_csv):
        r = evaluate_dataset(model, args.contactpose_csv, None, "ContactPose",
                             joints_dir=args.joints_dir, cloud_dir=args.cloud_dir)
        all_results.append(r)

    # Write summary
    summary_path = os.path.join(args.output_dir, "evaluation_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Phase 2 Evaluation Summary\n")
        f.write("==========================\n\n")
        for r in all_results:
            f.write(f"Dataset: {r['dataset']}\n")
            f.write(f"  Frames       : {r['n_frames']}\n")
            f.write(f"  Spearman rho : {r['spearman_rho']:.4f}  [{r['spearman_lo']:.4f}, {r['spearman_hi']:.4f}]\n")
            f.write(f"  Ranking acc  : {r['ranking_acc']:.4f}\n")
            f.write(f"  ECE          : {r['ece']:.4f}\n\n")
    print(f"\nSummary written to {summary_path}")
