"""
Dataset & Curriculum Pair Sampler
Loads Phase 1 outputs and exposes:
    GraspQualityDataset   — per-frame dataset (joints, cloud, contact, window, score)
    CurriculumPairSampler — yields (i, j, label) with curriculum easy→hard annealing
"""

import os
import csv
import math
import pickle
import random
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


# ---------------------------------------------------------------------------
# Per-frame dataset
# ---------------------------------------------------------------------------

class GraspQualityDataset(Dataset):
    """
    Loads quality_scores_final.csv and returns one sample per frame.

    Each sample:
        joints       (21, 3)   from mano_joints_npy/ or synthetic
        cloud        (N, 3)    object point cloud
        contact      (5,)      per-finger contact scores (from CSV)
        joint_window (T, 128)  pre-encoded hand-GCN features (optional, zeros if unavailable)
        score        ()        float quality score label
        stability    ()        float temporal stability
    """

    WINDOW = 11
    CLOUD_PTS = 1024

    def __init__(
        self,
        csv_path:   str,
        joints_dir: Optional[str] = None,   # npz per sequence
        cloud_dir:  Optional[str] = None,   # npz per sequence
        hand_feat_dir: Optional[str] = None,  # pre-computed GCN features
        transform=None,
    ):
        self.transform    = transform
        self.joints_dir   = joints_dir
        self.cloud_dir    = cloud_dir
        self.hand_feat_dir = hand_feat_dir

        self.rows: List[Dict] = []
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                self.rows.append(row)

        # group row indices by sequence for building temporal windows
        self.seq_to_indices: Dict[str, List[int]] = {}
        for idx, row in enumerate(self.rows):
            sid = row["sequence_id"]
            self.seq_to_indices.setdefault(sid, []).append(idx)

        # cache loaded arrays
        self._joint_cache: Dict[str, np.ndarray] = {}
        self._cloud_cache: Dict[str, np.ndarray] = {}
        self._feat_cache:  Dict[str, np.ndarray] = {}

    def _get_joints(self, seq_id: str) -> np.ndarray:
        if seq_id not in self._joint_cache:
            if self.joints_dir:
                path = os.path.join(self.joints_dir, f"{seq_id}.npz")
                if os.path.exists(path):
                    self._joint_cache[seq_id] = np.load(path)["joints"]
                    return self._joint_cache[seq_id]
            # synthetic fallback
            T = len(self.seq_to_indices.get(seq_id, []))
            self._joint_cache[seq_id] = np.random.randn(T, 21, 3).astype(np.float32) * 0.05
        return self._joint_cache[seq_id]

    def _get_cloud(self, seq_id: str) -> np.ndarray:
        if seq_id not in self._cloud_cache:
            if self.cloud_dir:
                path = os.path.join(self.cloud_dir, f"{seq_id}.npz")
                if os.path.exists(path):
                    self._cloud_cache[seq_id] = np.load(path)["cloud"]
                    return self._cloud_cache[seq_id]
            self._cloud_cache[seq_id] = np.random.randn(self.CLOUD_PTS, 3).astype(np.float32) * 0.05
        return self._cloud_cache[seq_id]

    def _get_hand_feats(self, seq_id: str) -> Optional[np.ndarray]:
        """Pre-computed (T, 128) GCN features; None if not available."""
        if seq_id not in self._feat_cache:
            if self.hand_feat_dir:
                path = os.path.join(self.hand_feat_dir, f"{seq_id}.npz")
                if os.path.exists(path):
                    self._feat_cache[seq_id] = np.load(path)["feats"]
                    return self._feat_cache[seq_id]
            self._feat_cache[seq_id] = None
        return self._feat_cache[seq_id]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row   = self.rows[idx]
        sid   = row["sequence_id"]
        t_idx = int(row["time_index"])

        joints_seq = self._get_joints(sid)
        t_safe = min(t_idx, len(joints_seq) - 1)
        joints = joints_seq[t_safe].astype(np.float32)   # (21, 3)

        cloud   = self._get_cloud(sid).astype(np.float32)   # (CLOUD_PTS, 3)
        contact = np.array(
            [float(row["contact"])] * 5, dtype=np.float32
        )  # (5,) — reuse scalar as uniform proxy if per-finger not in CSV

        # temporal window of GCN features
        hand_feats = self._get_hand_feats(sid)
        if hand_feats is not None:
            start = max(0, t_safe - self.WINDOW + 1)
            window = hand_feats[start: t_safe + 1]             # (≤11, 128)
            pad    = self.WINDOW - len(window)
            if pad > 0:
                window = np.pad(window, ((pad, 0), (0, 0)))    # (11, 128)
        else:
            window = np.zeros((self.WINDOW, 128), dtype=np.float32)

        score     = float(row["quality_score"])
        stability = float(row["stability"])

        sample = {
            "joints":       torch.tensor(joints,  dtype=torch.float32),
            "cloud":        torch.tensor(cloud,   dtype=torch.float32),
            "contact":      torch.tensor(contact, dtype=torch.float32),
            "joint_window": torch.tensor(window,  dtype=torch.float32),
            "score":        torch.tensor(score,   dtype=torch.float32),
            "stability":    torch.tensor(stability, dtype=torch.float32),
            "seq_id":       sid,
            "time_index":   t_idx,
        }

        if self.transform:
            sample = self.transform(sample)

        return sample


# ---------------------------------------------------------------------------
# Curriculum Pair Sampler
# ---------------------------------------------------------------------------

class CurriculumPairSampler(Sampler):
    """
    Yields index pairs (i, j) for the ranking loss with curriculum annealing.

    Epoch 0-2  : easy pairs   — |score_i - score_j| > 0.4
    Epoch 2-10 : annealed threshold decreasing linearly to 0.1
    Epoch 10+  : hard pairs   — |score_i - score_j| > 0.1

    Usage:
        sampler = CurriculumPairSampler(dataset, pairs_pkl)
        sampler.set_epoch(epoch)
        loader  = DataLoader(dataset, batch_sampler=sampler, ...)
    """

    def __init__(
        self,
        dataset: GraspQualityDataset,
        pairs_pkl: str,
        seed: int = 42,
        pairs_per_epoch: int = 50_000,
    ):
        self.dataset = dataset
        self.seed    = seed
        self.pairs_per_epoch = pairs_per_epoch
        self._epoch  = 0

        scores = np.array([float(r["quality_score"]) for r in dataset.rows], dtype=np.float32)
        self.scores = scores

        with open(pairs_pkl, "rb") as f:
            raw_pairs: List[Tuple[int, int, int]] = pickle.load(f)
        self.pairs = np.array(raw_pairs, dtype=np.int64)   # (P, 3)

        # pre-compute abs score gap for each pair
        self.gaps = np.abs(scores[self.pairs[:, 0]] - scores[self.pairs[:, 1]])

    def set_epoch(self, epoch: int):
        self._epoch = epoch

    def _threshold(self) -> float:
        if self._epoch < 2:
            return 0.4
        if self._epoch >= 10:
            return 0.1
        return 0.4 - 0.3 * (self._epoch - 2) / 8.0

    def __iter__(self):
        thresh = self._threshold()
        eligible = np.where(self.gaps > thresh)[0]
        rng = np.random.default_rng(self.seed + self._epoch)
        if len(eligible) == 0:
            eligible = np.arange(len(self.pairs))
        chosen = rng.choice(eligible, size=min(self.pairs_per_epoch, len(eligible)), replace=False)
        for idx in chosen:
            yield int(self.pairs[idx, 0]), int(self.pairs[idx, 1]), int(self.pairs[idx, 2])

    def __len__(self):
        thresh = self._threshold()
        eligible = (self.gaps > thresh).sum()
        return min(self.pairs_per_epoch, int(eligible))
