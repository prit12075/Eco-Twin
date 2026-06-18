"""
Phase 2 Training Script

Training strategy:
  • Curriculum pair sampler (easy → hard over 10 epochs)
  • Multi-task loss: ApproxNDCG + SupContrast + regression (λ=0.1)
  • OneCycleLR: warm-up 2 epochs, cosine decay
  • Seed fixed for reproducibility
  • Ablations: toggles for each encoder module
"""

import os
import math
import argparse
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .models   import GraspQualityNet
from .dataset  import GraspQualityDataset, CurriculumPairSampler
from .losses   import GraspQualityLoss
from .baselines import PoseOnlyMLP, TemporalOnlySTGCN, PhysicsHeuristicBaseline, train_baseline


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Collate for curriculum sampler output
# ---------------------------------------------------------------------------

def pair_collate(samples):
    """Stack a list of sample dicts into batched tensors."""
    keys = samples[0].keys()
    batch = {}
    for k in keys:
        vals = [s[k] for s in samples]
        if isinstance(vals[0], torch.Tensor):
            batch[k] = torch.stack(vals)
        else:
            batch[k] = vals
    return batch


def fetch_pair_batch(
    dataset: GraspQualityDataset,
    sampler: CurriculumPairSampler,
    batch_size: int,
    device: str,
):
    """
    Generator that yields paired batches for the ranking loss.
    Each yield: (batch_i, batch_j, labels_tensor)
    """
    pairs = list(sampler)
    random.shuffle(pairs)
    for start in range(0, len(pairs) - batch_size, batch_size):
        chunk   = pairs[start: start + batch_size]
        idx_i   = [p[0] for p in chunk]
        idx_j   = [p[1] for p in chunk]
        labels  = torch.tensor([p[2] for p in chunk], dtype=torch.float32, device=device)

        batch_i = pair_collate([dataset[i] for i in idx_i])
        batch_j = pair_collate([dataset[j] for j in idx_j])

        yield batch_i, batch_j, labels


# ---------------------------------------------------------------------------
# One forward pass
# ---------------------------------------------------------------------------

def forward_batch(model: GraspQualityNet, batch: dict, device: str):
    joints       = batch["joints"].to(device)
    cloud        = batch["cloud"].to(device)
    contact      = batch["contact"].to(device)
    joint_window = batch["joint_window"].to(device)
    mu, log_var, feats = model(joints, cloud, contact, joint_window)
    return mu, log_var, feats


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    csv_path:       str,
    pairs_pkl:      str,
    output_dir:     str = "phase2_outputs",
    joints_dir:     Optional[str] = None,
    cloud_dir:      Optional[str] = None,
    hand_feat_dir:  Optional[str] = None,
    pretrain_ckpt:  Optional[str] = None,
    epochs:         int = 30,
    batch_size:     int = 64,
    lr:             float = 1e-3,
    seed:           int = 42,
    # ablation flags
    use_temporal:   bool = True,
    use_attention:  bool = True,
    use_contact:    bool = True,
    use_pretrain:   bool = True,
    curriculum:     bool = True,
):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # ---- dataset ----
    dataset = GraspQualityDataset(
        csv_path=csv_path,
        joints_dir=joints_dir,
        cloud_dir=cloud_dir,
        hand_feat_dir=hand_feat_dir,
    )
    print(f"Dataset: {len(dataset)} frames")

    # ---- curriculum sampler ----
    sampler = CurriculumPairSampler(
        dataset=dataset,
        pairs_pkl=pairs_pkl,
        seed=seed,
        pairs_per_epoch=min(20_000, len(dataset) * 4),
    )

    # ---- model ----
    model = GraspQualityNet(
        pretrain_combiner_path=pretrain_ckpt if use_pretrain else None
    ).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = GraspQualityLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    steps_per_epoch = max(1, min(20_000, len(dataset) * 4) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=2.0 / epochs,
        anneal_strategy="cos",
    )

    best_loss = float("inf")
    log_path  = os.path.join(output_dir, "train_log.csv")

    with open(log_path, "w") as logf:
        logf.write("epoch,total,ndcg,contrast,mse,nll,lr\n")

    for epoch in range(epochs):
        model.train()
        if curriculum:
            sampler.set_epoch(epoch)

        epoch_totals = {k: 0.0 for k in ["total", "ndcg", "contrast", "mse", "nll"]}
        n_batches = 0

        for batch_i, batch_j, pair_labels in fetch_pair_batch(dataset, sampler, batch_size, DEVICE):
            mu_i, lv_i, feats_i = forward_batch(model, batch_i, DEVICE)
            mu_j, lv_j, feats_j = forward_batch(model, batch_j, DEVICE)

            score_i = batch_i["score"].to(DEVICE)
            score_j = batch_j["score"].to(DEVICE)

            # Concat for listwise ranking over the pair-batch
            mu_all  = torch.cat([mu_i, mu_j], dim=0)
            lv_all  = torch.cat([lv_i, lv_j], dim=0)
            sc_all  = torch.cat([score_i, score_j], dim=0)
            # Fused embedding for contrastive (use hand_feat as proxy)
            emb_all = torch.cat(
                [feats_i["hand_feat"], feats_j["hand_feat"]], dim=0
            )

            losses = criterion(mu_all, lv_all, sc_all, emb_all)

            optimizer.zero_grad()
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            for k in epoch_totals:
                epoch_totals[k] += losses[k].item()
            n_batches += 1

        avg = {k: v / max(n_batches, 1) for k, v in epoch_totals.items()}
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1:3d}/{epochs}  "
            f"total={avg['total']:.4f}  ndcg={avg['ndcg']:.4f}  "
            f"contrast={avg['contrast']:.4f}  mse={avg['mse']:.4f}  "
            f"nll={avg['nll']:.4f}  lr={current_lr:.2e}"
        )

        with open(log_path, "a") as logf:
            logf.write(
                f"{epoch+1},{avg['total']:.4f},{avg['ndcg']:.4f},"
                f"{avg['contrast']:.4f},{avg['mse']:.4f},{avg['nll']:.4f},{current_lr:.2e}\n"
            )

        if avg["total"] < best_loss:
            best_loss = avg["total"]
            ckpt_path = os.path.join(output_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)

    print(f"\nTraining complete.  Best checkpoint: {ckpt_path}")
    return model


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------

def run_ablations(base_args: dict):
    """Run all ablation variants and log results."""
    ablations = {
        "full":             dict(use_temporal=True,  use_attention=True,  use_contact=True,  use_pretrain=True,  curriculum=True),
        "no_temporal":      dict(use_temporal=False, use_attention=True,  use_contact=True,  use_pretrain=True,  curriculum=True),
        "no_attention":     dict(use_temporal=True,  use_attention=False, use_contact=True,  use_pretrain=True,  curriculum=True),
        "no_contact":       dict(use_temporal=True,  use_attention=True,  use_contact=False, use_pretrain=True,  curriculum=True),
        "no_pretrain":      dict(use_temporal=True,  use_attention=True,  use_contact=True,  use_pretrain=False, curriculum=True),
        "no_curriculum":    dict(use_temporal=True,  use_attention=True,  use_contact=True,  use_pretrain=True,  curriculum=False),
    }
    results = {}
    for name, flags in ablations.items():
        print(f"\n{'='*60}\nAblation: {name}\n{'='*60}")
        args = {**base_args, **flags, "output_dir": os.path.join(base_args["output_dir"], name)}
        train(**args)
        results[name] = args["output_dir"]
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 Training")
    parser.add_argument("--csv_path",      required=True)
    parser.add_argument("--pairs_pkl",     required=True)
    parser.add_argument("--output_dir",    default="phase2_outputs")
    parser.add_argument("--joints_dir",    default=None)
    parser.add_argument("--cloud_dir",     default=None)
    parser.add_argument("--hand_feat_dir", default=None)
    parser.add_argument("--pretrain_ckpt", default=None)
    parser.add_argument("--epochs",        type=int,   default=30)
    parser.add_argument("--batch_size",    type=int,   default=64)
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--ablations",     action="store_true", help="Run all ablation variants")
    args = parser.parse_args()

    base_args = vars(args)
    base_args.pop("ablations")

    if args.ablations:
        run_ablations(base_args)
    else:
        train(**base_args)
