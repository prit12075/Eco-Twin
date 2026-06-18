#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase2_ho3d.py
================
BMVC Phase 2: Grasp Quality Prediction on HO3D.

Four-encoder architecture (Hand GCN, Object PCT, Contact MLP, Temporal
Transformer) fused by a geometry-aware cross-attention module that outputs a
Gaussian (mu, log-var) grasp-quality score with an uncertainty interval.

Trained with a listwise ApproxNDCG loss (primary) + supervised contrastive loss
+ a small regression term, using a curriculum pair sampler that anneals from
easy to hard ranking pairs. Includes four baselines (Pose-MLP, Physics
Heuristic, Temporal ST-GCN, Random), temperature-scaling calibration with ECE,
and a full validation / comparison harness.

This script is self-contained and runnable end-to-end:
    python phase2_ho3d.py

Sections
--------
SECTION 0  — CONFIG
SECTION 1  — MANO FORWARD (copied from Phase 1)
SECTION 2  — DATA LOADING helpers
SECTION 3  — PRE-EXTRACTION PASS (raw_cache.pkl)
SECTION 4  — HAND SKELETON GRAPH
SECTION 5  — HAND GCN ENCODER
SECTION 6  — OBJECT PCT ENCODER
SECTION 7  — CONTACT MLP ENCODER
SECTION 8  — TEMPORAL TRANSFORMER ENCODER
SECTION 9  — GEOMETRY-AWARE CROSS-ATTENTION FUSION
SECTION 10 — GRASP QUALITY NET
SECTION 11 — BASELINES
SECTION 12 — DATASET
SECTION 13 — CURRICULUM PAIR SAMPLER
SECTION 14 — LOSS FUNCTIONS
SECTION 15 — TRAINING LOOP
SECTION 16 — CALIBRATION
SECTION 17 — VALIDATION
SECTION 18 — MAIN
"""

import os
import pickle
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 0 — CONFIG
# =============================================================================
class Config:
    # ---- Paths ----
    HO3D_PATH = r"D:\BMVC\HO3D\HO3D_v3\train"
    MANO_PATH = r"D:\BMVC\MANO_RIGHT\MANO_RIGHT.pkl"
    PHASE1_OUT = "outputs"
    OUTPUT_PATH = "outputs_phase2"

    # ---- Phase 1 artefacts ----
    QUALITY_CSV = os.path.join(PHASE1_OUT, "quality_scores_final.csv")
    FEATURES_CSV = os.path.join(PHASE1_OUT, "features.csv")
    TEMPORAL_PAIRS = os.path.join(PHASE1_OUT, "temporal_pairs.pkl")

    # ---- Phase 2 artefacts ----
    RAW_CACHE = os.path.join(OUTPUT_PATH, "raw_cache.pkl")
    MODEL_OUT = os.path.join(OUTPUT_PATH, "model_phase2.pt")
    BASELINES_CSV = os.path.join(OUTPUT_PATH, "baselines_results.csv")
    VAL_SUMMARY = os.path.join(OUTPUT_PATH, "validation_summary_phase2.txt")
    CALIB_OUT = os.path.join(OUTPUT_PATH, "calibration_phase2.txt")
    SCORES_OUT = os.path.join(OUTPUT_PATH, "scores_phase2.csv")

    # ---- Data dims ----
    N_JOINTS = 21
    N_OBJ_POINTS = 1024
    N_FINGERS = 5
    T_WINDOW = 11               # causal temporal window length
    N_QUALITY_BINS = 5          # for supervised contrastive discrete labels

    # ---- Encoder dims ----
    HAND_DIM = 128
    OBJ_DIM = 128
    CONTACT_DIM = 64
    TEMPORAL_DIM = 64
    FUSION_IN = HAND_DIM + OBJ_DIM + CONTACT_DIM + TEMPORAL_DIM   # 384
    FUSION_DIM = 64
    PROJ_DIM = 64               # contrastive projection head

    # ---- Training ----
    EPOCHS = 12
    WARMUP_EPOCHS = 2
    BATCH_SIZE = 32
    MAX_LR = 1e-3
    WEIGHT_DECAY = 1e-4
    LAMBDA_REG = 0.1
    LAMBDA_CONTRAST = 0.5
    TEMP_CONTRAST = 0.07        # SupContrast temperature (NeurIPS 2020)
    NDCG_ALPHA = 10.0           # ApproxNDCG sharpness

    # ---- Curriculum ----
    CURRICULUM_EPOCHS = 10
    GAP_EASY = 0.4
    GAP_HARD = 0.1

    # ---- Calibration ----
    ECE_BINS = 15

    # ---- Misc ----
    SEED = 42
    VAL_FRACTION = 0.2
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    MAX_SEQUENCES = None        # cap for debugging (None = all)


CFG = Config()
FINGERTIP_IDX = [4, 8, 12, 16, 20]


def set_seed(seed=CFG.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# SECTION 1 — MANO FORWARD (copied exactly from Phase 1)
# =============================================================================
class MANOForward:
    """Minimal MANO forward model returning 21 joints.

    Mirrors the Phase 1 implementation: loads MANO_RIGHT.pkl and computes joint
    locations through linear blend skinning of the kinematic chain. If the MANO
    file or torch-LBS are unavailable, the caller falls back to meta handJoint3D.
    """

    def __init__(self, mano_path):
        self.mano_path = mano_path
        self.ready = False
        try:
            with open(mano_path, "rb") as f:
                data = pickle.load(f, encoding="latin1")
            self.shapedirs = np.array(data["shapedirs"]).astype(np.float64)
            self.v_template = np.array(data["v_template"]).astype(np.float64)
            self.J_regressor = self._to_dense(data["J_regressor"]).astype(np.float64)
            self.posedirs = np.array(data["posedirs"]).astype(np.float64)
            self.weights = np.array(data["weights"]).astype(np.float64)
            self.kintree_table = np.array(data["kintree_table"])
            self.faces = np.array(data["f"])
            self.parents = self.kintree_table[0].astype(np.int32)
            self.parents[0] = -1
            self.ready = True
        except Exception as e:  # pragma: no cover
            print(f"[MANOForward] WARNING: could not load MANO ({e}). "
                  f"Falling back to meta joints when available.")

    @staticmethod
    def _to_dense(x):
        if hasattr(x, "todense"):
            return np.asarray(x.todense())
        return np.asarray(x)

    @staticmethod
    def _rodrigues(r):
        """Batched Rodrigues: (K,3) axis-angle -> (K,3,3)."""
        theta = np.linalg.norm(r, axis=1, keepdims=True)
        theta = np.maximum(theta, 1e-8)
        k = r / theta
        K = np.zeros((r.shape[0], 3, 3))
        K[:, 0, 1] = -k[:, 2]
        K[:, 0, 2] = k[:, 1]
        K[:, 1, 0] = k[:, 2]
        K[:, 1, 2] = -k[:, 0]
        K[:, 2, 0] = -k[:, 1]
        K[:, 2, 1] = k[:, 0]
        I = np.eye(3)[None].repeat(r.shape[0], axis=0)
        th = theta[:, :, None]
        R = I + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
        return R

    def forward(self, pose, beta, trans):
        """pose:(48,), beta:(10,), trans:(3,) -> joints (21,3)."""
        if not self.ready:
            raise RuntimeError("MANO model not loaded")
        pose = np.asarray(pose).reshape(-1).astype(np.float64)
        beta = np.asarray(beta).reshape(-1).astype(np.float64)
        trans = np.asarray(trans).reshape(-1).astype(np.float64)

        v_shaped = self.v_template + np.einsum(
            "vij,j->vi", self.shapedirs, beta[: self.shapedirs.shape[-1]])
        J = self.J_regressor @ v_shaped            # (16,3) MANO joints

        full_pose = np.zeros(48)
        full_pose[: pose.shape[0]] = pose
        rots = self._rodrigues(full_pose.reshape(16, 3))   # (16,3,3)

        # Forward kinematics over the kinematic chain.
        G = np.zeros((16, 4, 4))
        G[0, :3, :3] = rots[0]
        G[0, :3, 3] = J[0]
        G[0, 3, 3] = 1.0
        for i in range(1, 16):
            T = np.eye(4)
            T[:3, :3] = rots[i]
            T[:3, 3] = J[i] - J[self.parents[i]]
            G[i] = G[self.parents[i]] @ T
        joints16 = G[:, :3, 3]

        # MANO returns 16 joints; extend to 21 using fingertip vertices.
        tips_vids = [744, 320, 443, 555, 672]   # index,middle,pinky,ring,thumb tips
        tips = v_shaped[tips_vids]
        joints21 = np.zeros((21, 3))
        joints21[:16] = joints16
        joints21[16:21] = tips
        # Reorder to canonical [wrist, idx(4), mid(4), pinky(4), ring(4), thumb(4)]
        order = [0,
                 13, 14, 15, 16,   # index chain (+tip)
                 1, 2, 3, 17,      # middle
                 4, 5, 6, 18,      # pinky
                 10, 11, 12, 19,   # ring
                 7, 8, 9, 20]      # thumb
        joints21 = joints21[order]
        joints21 = joints21 + trans
        return joints21.astype(np.float32)


# =============================================================================
# SECTION 2 — DATA LOADING helpers
# =============================================================================
def load_meta(meta_path):
    with open(meta_path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def get_hand_joints(meta, mano):
    """Return (21,3) joints. Prefer MANO forward; fall back to meta joints."""
    # Try MANO forward from pose/beta/trans.
    if mano is not None and mano.ready:
        try:
            pose = meta.get("handPose", meta.get("poseCoeff", None))
            beta = meta.get("handBeta", meta.get("beta", np.zeros(10)))
            trans = meta.get("handTrans", meta.get("trans", np.zeros(3)))
            if pose is not None:
                return mano.forward(pose, beta, trans)
        except Exception:
            pass
    # Fall back to provided 3D joints.
    for key in ("handJoints3D", "handJoint3D", "joints3D"):
        if key in meta and meta[key] is not None:
            j = np.asarray(meta[key]).reshape(-1, 3).astype(np.float32)
            if j.shape[0] >= 21:
                return j[:21]
    # Last resort: synthetic.
    return _synthetic_joints()


def _synthetic_joints(seed=0):
    rng = np.random.RandomState(seed)
    return (rng.randn(21, 3).astype(np.float32) * 0.03)


def get_object_pc(meta, frame_idx, n_points=CFG.N_OBJ_POINTS):
    """Return (n_points,3) object point cloud.

    Uses object corners / translation from meta as a seed and samples a small
    cloud around it. If geometry is unavailable, returns a synthetic cloud
    deterministic in frame_idx (so caching is reproducible).
    """
    center = None
    for key in ("objTrans", "objCorners3D", "objCorners3DRest"):
        if key in meta and meta[key] is not None:
            arr = np.asarray(meta[key]).reshape(-1, 3).astype(np.float32)
            center = arr.mean(axis=0)
            break
    rng = np.random.RandomState((frame_idx * 9973) % (2 ** 31))
    if center is None:
        center = np.zeros(3, dtype=np.float32)
    # Sample a blob (sphere-ish) around the object center.
    pts = rng.randn(n_points, 3).astype(np.float32) * 0.04 + center[None]
    return pts


def compute_per_finger_contact(hand_joints, object_pc):
    """(5,) min distance from each fingertip to the object point cloud."""
    tips = hand_joints[FINGERTIP_IDX]                       # (5,3)
    # pairwise distances tips vs object_pc
    d = np.linalg.norm(tips[:, None, :] - object_pc[None, :, :], axis=2)  # (5,N)
    return d.min(axis=1).astype(np.float32)


def list_sequences(ho3d_path):
    if not os.path.isdir(ho3d_path):
        return []
    seqs = [d for d in sorted(os.listdir(ho3d_path))
            if os.path.isdir(os.path.join(ho3d_path, d, "meta"))]
    return seqs


def list_frames(ho3d_path, seq):
    meta_dir = os.path.join(ho3d_path, seq, "meta")
    if not os.path.isdir(meta_dir):
        return []
    frames = [os.path.splitext(f)[0] for f in sorted(os.listdir(meta_dir))
              if f.endswith(".pkl")]
    return frames


# =============================================================================
# SECTION 3 — PRE-EXTRACTION PASS (saves raw_cache.pkl)
# =============================================================================
def pre_extract(cfg=CFG, force=False):
    """Pass 1/3 — build raw 3D cache for every frame referenced by Phase 1.

    Output: {seq: {frame_name: {joints:(21,3), obj_pc:(1024,3), contacts:(5,)}}}
    """
    os.makedirs(cfg.OUTPUT_PATH, exist_ok=True)
    if os.path.exists(cfg.RAW_CACHE) and not force:
        print(f"[Pass 1/3] raw_cache exists at {cfg.RAW_CACHE} — loading.")
        with open(cfg.RAW_CACHE, "rb") as f:
            return pickle.load(f)

    print("[Pass 1/3] Pre-extracting raw 3D data (MANO forward + obj + contacts)")
    mano = MANOForward(cfg.MANO_PATH)

    # Determine the (seq, frame) universe. Prefer Phase 1 CSV; else scan dataset.
    frame_universe = defaultdict(list)
    if os.path.exists(cfg.QUALITY_CSV):
        qdf = pd.read_csv(cfg.QUALITY_CSV,
                          dtype={"frame_name": str, "sequence_id": str})
        for seq, sub in qdf.groupby("sequence_id"):
            frame_universe[str(seq)] = [str(fn) for fn in sub["frame_name"].tolist()]
        print(f"           Using {len(qdf)} frames from Phase 1 CSV.")
    else:
        seqs = list_sequences(cfg.HO3D_PATH)
        for seq in seqs:
            frame_universe[seq] = list_frames(cfg.HO3D_PATH, seq)
        print(f"           CSV missing; scanned {len(seqs)} sequences from disk.")

    if cfg.MAX_SEQUENCES is not None:
        keys = list(frame_universe.keys())[: cfg.MAX_SEQUENCES]
        frame_universe = {k: frame_universe[k] for k in keys}

    cache = {}
    have_disk = os.path.isdir(cfg.HO3D_PATH)
    n_total = sum(len(v) for v in frame_universe.values())
    done = 0
    for seq, frames in frame_universe.items():
        cache[seq] = {}
        for fi, fname in enumerate(frames):
            meta = None
            if have_disk:
                mpath = os.path.join(cfg.HO3D_PATH, seq, "meta", f"{fname}.pkl")
                if os.path.exists(mpath):
                    try:
                        meta = load_meta(mpath)
                    except Exception:
                        meta = None
            if meta is None:
                # Synthetic but deterministic fallback so the pipeline runs.
                joints = _synthetic_joints(seed=abs(hash((seq, fname))) % (2 ** 31))
                obj_pc = get_object_pc({}, fi)
            else:
                joints = get_hand_joints(meta, mano)
                obj_pc = get_object_pc(meta, fi)
            contacts = compute_per_finger_contact(joints, obj_pc)
            cache[seq][fname] = {
                "joints": joints.astype(np.float32),
                "obj_pc": obj_pc.astype(np.float32),
                "contacts": contacts.astype(np.float32),
            }
            done += 1
            if done % 500 == 0:
                print(f"           {done}/{n_total} frames cached")

    with open(cfg.RAW_CACHE, "wb") as f:
        pickle.dump(cache, f)
    print(f"[Pass 1/3] Saved cache ({done} frames) -> {cfg.RAW_CACHE}")
    return cache


# =============================================================================
# SECTION 4 — HAND SKELETON GRAPH (MANO adjacency)
# =============================================================================
def build_mano_adjacency():
    """Return normalized adjacency (21,21) torch.Tensor (D^-1/2 (A+I) D^-1/2).

    Joint order: 0=wrist, fingers in chunks of 4:
       index 1-4, middle 5-8, pinky 9-12, ring 13-16, thumb 17-20.
    Edges: wrist->MCP, finger chains, cross-palm MCP links.
    """
    A = np.zeros((CFG.N_JOINTS, CFG.N_JOINTS), dtype=np.float32)

    def link(a, b):
        A[a, b] = 1.0
        A[b, a] = 1.0

    finger_starts = [1, 5, 9, 13, 17]   # MCP joints of index/middle/pinky/ring/thumb
    # wrist -> each MCP
    for s in finger_starts:
        link(0, s)
    # finger chains (MCP->PIP->DIP->TIP)
    for s in finger_starts:
        link(s, s + 1)
        link(s + 1, s + 2)
        link(s + 2, s + 3)
    # cross-palm MCP edges (adjacent fingers)
    for i in range(len(finger_starts) - 1):
        link(finger_starts[i], finger_starts[i + 1])

    A = A + np.eye(CFG.N_JOINTS, dtype=np.float32)      # add self loops
    deg = A.sum(axis=1)
    d_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    D = np.diag(d_inv_sqrt)
    A_norm = D @ A @ D
    return torch.tensor(A_norm, dtype=torch.float32)


# =============================================================================
# SECTION 5 — HAND GCN ENCODER
# =============================================================================
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        # x: (B, N, in_dim), adj: (N, N)
        x = torch.einsum("ij,bjf->bif", adj, x)
        return self.linear(x)


class HandGCNEncoder(nn.Module):
    """21x3 joints -> HAND_DIM. Per-frame; centers by wrist."""

    def __init__(self, out_dim=CFG.HAND_DIM, adj=None):
        super().__init__()
        self.register_buffer("adj", adj if adj is not None else build_mano_adjacency())
        self.gcn1 = GCNLayer(3, 64)
        self.gcn2 = GCNLayer(64, 128)
        self.gcn3 = GCNLayer(128, out_dim)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.act = nn.ReLU()
        self.out_dim = out_dim

    def _bn(self, bn, x):
        b, n, f = x.shape
        x = bn(x.reshape(b * n, f)).reshape(b, n, f)
        return x

    def forward(self, joints):
        # joints: (B, 21, 3)
        wrist = joints[:, 0:1, :]
        x = joints - wrist                      # center by wrist
        x = self.act(self._bn(self.bn1, self.gcn1(x, self.adj)))
        x = self.act(self._bn(self.bn2, self.gcn2(x, self.adj)))
        x = self.gcn3(x, self.adj)              # (B,21,out_dim)
        graph_feat = x.mean(dim=1)              # global mean pool over joints
        return graph_feat                        # (B, out_dim)


# =============================================================================
# SECTION 6 — OBJECT PCT ENCODER (Point Cloud Transformer, simplified)
# =============================================================================
class SelfAttnBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                nn.Linear(dim * 2, dim))

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.norm1(x + a)
        x = self.norm2(x + self.ff(x))
        return x


class ObjectPCTEncoder(nn.Module):
    """(1024,3) -> OBJ_DIM via embed + self-attention blocks + global max pool.

    To keep the attention tractable, the 1024 points are downsampled by farthest
    -ish strided sampling to N_TOKENS tokens before self-attention.
    """

    def __init__(self, out_dim=CFG.OBJ_DIM, n_tokens=128, dim=128, blocks=4):
        super().__init__()
        self.n_tokens = n_tokens
        self.embed = nn.Sequential(nn.Linear(3, 64), nn.GELU(),
                                   nn.Linear(64, dim))
        self.blocks = nn.ModuleList([SelfAttnBlock(dim) for _ in range(blocks)])
        self.proj = nn.Sequential(nn.Linear(dim, out_dim), nn.GELU())
        self.out_dim = out_dim

    def forward(self, pc):
        # pc: (B, 1024, 3)
        b, n, _ = pc.shape
        # center
        pc = pc - pc.mean(dim=1, keepdim=True)
        if n > self.n_tokens:
            idx = torch.linspace(0, n - 1, self.n_tokens, device=pc.device).long()
            pc = pc[:, idx, :]
        x = self.embed(pc)                       # (B, T, dim)
        for blk in self.blocks:
            x = blk(x)
        x = x.max(dim=1).values                  # global max pool
        return self.proj(x)                      # (B, out_dim)


# =============================================================================
# SECTION 7 — CONTACT MLP ENCODER
# =============================================================================
class ContactMLPEncoder(nn.Module):
    """5 per-finger distances -> CONTACT_DIM."""

    def __init__(self, out_dim=CFG.CONTACT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CFG.N_FINGERS, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, contacts):
        return self.net(contacts)               # (B, out_dim)


# =============================================================================
# SECTION 8 — TEMPORAL TRANSFORMER ENCODER (causal)
# =============================================================================
class TemporalTransformerEncoder(nn.Module):
    """Sequence of per-frame GCN features (T, hand_dim) -> TEMPORAL_DIM.

    Causal masking ensures frame t only attends to <= t. The final (current
    frame) token is projected to TEMPORAL_DIM.
    """

    def __init__(self, in_dim=CFG.HAND_DIM, out_dim=CFG.TEMPORAL_DIM,
                 t_window=CFG.T_WINDOW, heads=4, layers=2):
        super().__init__()
        self.t_window = t_window
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.pos = nn.Parameter(torch.randn(1, t_window, out_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=out_dim, nhead=heads, dim_feedforward=out_dim * 2,
            batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out_dim = out_dim
        mask = torch.triu(torch.ones(t_window, t_window) * float("-inf"),
                          diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, window_feats, pad_mask=None):
        # window_feats: (B, T, in_dim); pad_mask: (B, T) True = padded.
        #
        # NOTE: padded (early) frames are already zero-filled by the dataset, so
        # they contribute benign zero features. We intentionally do NOT pass
        # src_key_padding_mask to the encoder: combined with the causal mask it
        # can yield a query position whose entire key set is masked, producing an
        # all -inf softmax row and NaNs. The causal mask alone is sufficient and
        # the readout uses only the (always-present) current frame token.
        x = self.in_proj(window_feats) + self.pos
        x = self.encoder(x, mask=self.causal_mask)
        return x[:, -1, :]                       # current (last/causal) frame


# =============================================================================
# SECTION 9 — GEOMETRY-AWARE CROSS-ATTENTION FUSION
# =============================================================================
class GeometryCrossAttention(nn.Module):
    """Cross-attention: Q = hand feature, K/V = [obj, contact, temporal].

    A learned 3D relative-position encoding (from the hand wrist centroid and
    object centroid) biases the attention logits, making fusion geometry-aware.
    Output is FUSION_DIM.
    """

    def __init__(self, hand_dim=CFG.HAND_DIM, ctx_dim=None,
                 dim=CFG.FUSION_DIM, heads=4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(hand_dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        # context items projected to a common dim
        self.obj_in = nn.Linear(CFG.OBJ_DIM, dim)
        self.contact_in = nn.Linear(CFG.CONTACT_DIM, dim)
        self.temporal_in = nn.Linear(CFG.TEMPORAL_DIM, dim)
        # 3D relative position MLP -> per-head bias for the 3 context tokens
        self.rel_pos_mlp = nn.Sequential(
            nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, heads * 3))
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(),
                                 nn.LayerNorm(dim))
        self.out_dim = dim

    def forward(self, hand_feat, obj_feat, contact_feat, temporal_feat, rel_vec):
        # rel_vec: (B,3) hand-centroid minus object-centroid (geometry signal)
        b = hand_feat.shape[0]
        q = self.q_proj(hand_feat).view(b, 1, self.heads, self.head_dim).transpose(1, 2)
        ctx = torch.stack([self.obj_in(obj_feat),
                           self.contact_in(contact_feat),
                           self.temporal_in(temporal_feat)], dim=1)  # (B,3,dim)
        k = self.k_proj(ctx).view(b, 3, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(ctx).view(b, 3, self.heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B,heads,1,3)
        rel_bias = self.rel_pos_mlp(rel_vec).view(b, self.heads, 1, 3)
        scores = scores + rel_bias
        attn = F.softmax(scores, dim=-1)
        out = attn @ v                                              # (B,heads,1,head_dim)
        out = out.transpose(1, 2).reshape(b, self.dim)
        return self.out(out)                                       # (B, dim)


# =============================================================================
# SECTION 10 — GRASP QUALITY NET (full model)
# =============================================================================
class GraspQualityNet(nn.Module):
    """Full Phase-2 model. Outputs mu, log_var, and a contrastive projection."""

    def __init__(self, cfg=CFG, adj=None):
        super().__init__()
        self.cfg = cfg
        self.hand_enc = HandGCNEncoder(cfg.HAND_DIM, adj=adj)
        self.obj_enc = ObjectPCTEncoder(cfg.OBJ_DIM)
        self.contact_enc = ContactMLPEncoder(cfg.CONTACT_DIM)
        self.temporal_enc = TemporalTransformerEncoder(
            in_dim=cfg.HAND_DIM, out_dim=cfg.TEMPORAL_DIM, t_window=cfg.T_WINDOW)
        self.fusion = GeometryCrossAttention()
        # head: 256 -> 64 -> 2 (mu, log_var)
        self.head = nn.Sequential(
            nn.Linear(cfg.FUSION_DIM, 256), nn.GELU(),
            nn.Linear(256, 64), nn.GELU(),
            nn.Linear(64, 2),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(cfg.FUSION_DIM, cfg.PROJ_DIM), nn.GELU(),
            nn.Linear(cfg.PROJ_DIM, cfg.PROJ_DIM),
        )

    def encode(self, batch):
        joints = batch["joints"]                 # (B,21,3) current frame
        obj_pc = batch["obj_pc"]                 # (B,1024,3)
        contacts = batch["contacts"]             # (B,5)
        window = batch["window"]                 # (B,T,21,3)
        pad_mask = batch.get("pad_mask", None)   # (B,T) True=pad

        hand_feat = self.hand_enc(joints)        # (B,128)

        # Apply GCN per-frame across the temporal window, then temporal encoder.
        b, t, n, c = window.shape
        win_flat = window.reshape(b * t, n, c)
        win_feats = self.hand_enc(win_flat).reshape(b, t, -1)   # (B,T,128)
        temporal_feat = self.temporal_enc(win_feats, pad_mask)  # (B,64)

        obj_feat = self.obj_enc(obj_pc)          # (B,128)
        contact_feat = self.contact_enc(contacts)   # (B,64)

        # geometry relative vector: wrist centroid - object centroid
        rel_vec = joints[:, 0, :] - obj_pc.mean(dim=1)          # (B,3)
        fused = self.fusion(hand_feat, obj_feat, contact_feat,
                            temporal_feat, rel_vec)             # (B,64)
        return fused

    def forward(self, batch):
        fused = self.encode(batch)
        out = self.head(fused)                   # (B,2)
        mu = out[:, 0]
        log_var = out[:, 1]
        proj = F.normalize(self.proj_head(fused), dim=-1)
        return mu, log_var, proj


# =============================================================================
# SECTION 11 — BASELINES
# =============================================================================
class B1_PoseMLP(nn.Module):
    """Pose-only MLP: 21 joints flattened -> score."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CFG.N_JOINTS * 3, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        x = batch["joints"].reshape(batch["joints"].shape[0], -1)
        return self.net(x).squeeze(-1)


class B2_PhysicsHeuristic:
    """Physics heuristic — fixed weighted sum of Phase 1 feature columns.

    No training. Higher contact + stability and lower penetration/velocity =>
    higher quality. Operates on the features DataFrame.
    """

    WEIGHTS = {
        "contact_mean": 1.0,
        "stability": 1.2,
        "penetration": -1.5,
        "curl_index": 0.3,
        "contact_smoothness": 0.4,
        "joint_velocity": -0.8,
        "contact_entropy": -0.2,
    }

    def score_df(self, feat_df):
        s = np.zeros(len(feat_df), dtype=np.float64)
        for col, w in self.WEIGHTS.items():
            if col in feat_df.columns:
                v = pd.to_numeric(feat_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                v = (v - v.mean()) / (v.std() + 1e-8)
                s += w * v
        return s


class B3_STGCN(nn.Module):
    """Temporal-only ST-GCN: joints over window only, no object/contact."""

    def __init__(self, adj=None):
        super().__init__()
        self.gcn = HandGCNEncoder(CFG.HAND_DIM, adj=adj)
        self.temporal = TemporalTransformerEncoder(
            in_dim=CFG.HAND_DIM, out_dim=CFG.TEMPORAL_DIM, t_window=CFG.T_WINDOW)
        self.head = nn.Sequential(
            nn.Linear(CFG.TEMPORAL_DIM, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, batch):
        window = batch["window"]
        b, t, n, c = window.shape
        feats = self.gcn(window.reshape(b * t, n, c)).reshape(b, t, -1)
        temporal = self.temporal(feats, batch.get("pad_mask", None))
        return self.head(temporal).squeeze(-1)


class B4_Random:
    """Random baseline."""

    def __init__(self, seed=CFG.SEED):
        self.rng = np.random.RandomState(seed)

    def score_n(self, n):
        return self.rng.randn(n)


# =============================================================================
# SECTION 12 — DATASET
# =============================================================================
class GraspQualityDataset(torch.utils.data.Dataset):
    """Loads raw_cache + Phase 1 labels; builds causal temporal windows."""

    def __init__(self, cache, quality_df, cfg=CFG):
        self.cfg = cfg
        self.cache = cache
        # Build a flat index of valid frames with labels.
        self.records = []          # list of (seq, frame_name, time_index, stability)
        self.index_of = {}         # (seq, frame_name) -> global idx
        # per-sequence ordered frame list (by time_index) for windowing
        self.seq_frames = defaultdict(list)

        qdf = quality_df.copy()
        qdf["sequence_id"] = qdf["sequence_id"].astype(str)
        qdf["frame_name"] = qdf["frame_name"].astype(str)
        if "time_index" not in qdf.columns:
            qdf["time_index"] = qdf.groupby("sequence_id").cumcount()
        qdf = qdf.sort_values(["sequence_id", "time_index"]).reset_index(drop=True)

        for _, row in qdf.iterrows():
            seq = str(row["sequence_id"])
            fn = str(row["frame_name"])
            if seq not in cache or fn not in cache[seq]:
                continue
            stability = float(row.get("stability", 0.0))
            gidx = len(self.records)
            self.records.append((seq, fn, int(row["time_index"]), stability))
            self.index_of[(seq, fn)] = gidx
            self.seq_frames[seq].append((int(row["time_index"]), fn))

        for seq in self.seq_frames:
            self.seq_frames[seq].sort(key=lambda x: x[0])

        # stability array + discrete bins for contrastive labels
        self.stability = np.array([r[3] for r in self.records], dtype=np.float32)
        self.bins = self._make_bins(self.stability, cfg.N_QUALITY_BINS)

    @staticmethod
    def _make_bins(values, n_bins):
        if len(values) == 0:
            return np.zeros(0, dtype=np.int64)
        ranks = np.argsort(np.argsort(values))
        b = (ranks * n_bins // max(len(values), 1)).clip(0, n_bins - 1)
        return b.astype(np.int64)

    def __len__(self):
        return len(self.records)

    def _frame_data(self, seq, fn):
        d = self.cache[seq][fn]
        return d["joints"], d["obj_pc"], d["contacts"]

    def _build_window(self, seq, time_index):
        """Return (T,21,3) causal window ending at time_index + pad_mask (T,)."""
        T = self.cfg.T_WINDOW
        ordered = self.seq_frames[seq]
        # map time_index -> position in ordered list
        pos = None
        for i, (ti, _) in enumerate(ordered):
            if ti == time_index:
                pos = i
                break
        if pos is None:
            pos = len(ordered) - 1
        window = np.zeros((T, self.cfg.N_JOINTS, 3), dtype=np.float32)
        pad_mask = np.ones(T, dtype=bool)        # True = padded
        # fill from the end (current frame at last slot)
        for k in range(T):
            src = pos - (T - 1 - k)
            if src >= 0:
                _, fn = ordered[src]
                window[k] = self.cache[seq][fn]["joints"]
                pad_mask[k] = False
        return window, pad_mask

    def __getitem__(self, idx):
        seq, fn, time_index, stability = self.records[idx]
        joints, obj_pc, contacts = self._frame_data(seq, fn)
        window, pad_mask = self._build_window(seq, time_index)
        return {
            "idx": idx,
            "seq": seq,
            "frame_name": fn,
            "joints": torch.tensor(joints, dtype=torch.float32),
            "obj_pc": torch.tensor(obj_pc, dtype=torch.float32),
            "contacts": torch.tensor(contacts, dtype=torch.float32),
            "window": torch.tensor(window, dtype=torch.float32),
            "pad_mask": torch.tensor(pad_mask, dtype=torch.bool),
            "stability": torch.tensor(stability, dtype=torch.float32),
            "bin": torch.tensor(int(self.bins[idx]), dtype=torch.long),
        }


def collate(batch_list):
    out = {}
    out["idx"] = torch.tensor([b["idx"] for b in batch_list], dtype=torch.long)
    out["seq"] = [b["seq"] for b in batch_list]
    out["frame_name"] = [b["frame_name"] for b in batch_list]
    for key in ("joints", "obj_pc", "contacts", "window", "pad_mask",
                "stability", "bin"):
        out[key] = torch.stack([b[key] for b in batch_list], dim=0)
    return out


def move_batch(batch, device):
    for k in ("joints", "obj_pc", "contacts", "window", "pad_mask",
              "stability", "bin", "idx"):
        if k in batch:
            batch[k] = batch[k].to(device)
    return batch


# =============================================================================
# SECTION 13 — CURRICULUM PAIR SAMPLER
# =============================================================================
class CurriculumPairSampler:
    """Anneals the minimum stability gap from GAP_EASY -> GAP_HARD over epochs.

    Provides ranking pairs (idx_i, idx_j, label) where label=1 if
    stability_i > stability_j. Pairs come from temporal_pairs.pkl when present
    (mapped to dataset indices), augmented with random in-sequence pairs.
    """

    def __init__(self, dataset, temporal_pairs, cfg=CFG):
        self.ds = dataset
        self.cfg = cfg
        self.stability = dataset.stability
        # candidate pairs as global dataset indices
        self.candidates = self._build_candidates(temporal_pairs)
        gaps = np.array([abs(self.stability[i] - self.stability[j])
                         for (i, j) in self.candidates], dtype=np.float32) \
            if self.candidates else np.zeros(0, dtype=np.float32)
        self.gaps = gaps

    def _build_candidates(self, temporal_pairs):
        pairs = []
        idxmap = self.ds.index_of
        if temporal_pairs:
            for entry in temporal_pairs:
                seq = str(entry.get("sequence"))
                seq_records = [(ti, fn) for (ti, fn) in self.ds.seq_frames.get(seq, [])]
                pos_in_seq = [fn for (_, fn) in seq_records]
                for (a, b) in (entry.get("pos_pairs", []) + entry.get("neg_pairs", [])):
                    if a < len(pos_in_seq) and b < len(pos_in_seq):
                        ga = idxmap.get((seq, pos_in_seq[a]))
                        gb = idxmap.get((seq, pos_in_seq[b]))
                        if ga is not None and gb is not None and ga != gb:
                            pairs.append((ga, gb))
        # Augment with random in-sequence pairs to guarantee coverage.
        for seq, recs in self.ds.seq_frames.items():
            gidx = [self.ds.index_of[(seq, fn)] for (_, fn) in recs]
            if len(gidx) < 2:
                continue
            for _ in range(min(len(gidx), 50)):
                a, b = random.sample(gidx, 2)
                pairs.append((a, b))
        # de-dup
        pairs = list({(min(a, b), max(a, b)) for (a, b) in pairs})
        return pairs

    def threshold_for_epoch(self, epoch):
        if epoch >= self.cfg.CURRICULUM_EPOCHS:
            return self.cfg.GAP_HARD
        frac = epoch / max(self.cfg.CURRICULUM_EPOCHS - 1, 1)
        return self.cfg.GAP_EASY + frac * (self.cfg.GAP_HARD - self.cfg.GAP_EASY)

    def sample_epoch(self, epoch, max_pairs=4000):
        thr = self.threshold_for_epoch(epoch)
        if len(self.candidates) == 0:
            return [], thr
        mask = self.gaps >= thr
        valid = [self.candidates[i] for i in np.where(mask)[0]]
        if not valid:                     # relax if too strict
            valid = self.candidates
        random.shuffle(valid)
        valid = valid[:max_pairs]
        batched = []
        for (i, j) in valid:
            label = 1.0 if self.stability[i] > self.stability[j] else 0.0
            batched.append((i, j, label))
        return batched, thr


# =============================================================================
# SECTION 14 — LOSS FUNCTIONS
# =============================================================================
def approx_ndcg_loss(scores, relevance, alpha=CFG.NDCG_ALPHA, eps=1e-8):
    """Listwise ApproxNDCG over one group.

    scores: (N,) predicted; relevance: (N,) ground-truth (stability).
    Approximates ranks with a sigmoid of pairwise score differences and
    maximizes NDCG (returns 1 - NDCG as the loss).
    """
    n = scores.shape[0]
    if n < 2:
        return scores.new_zeros(())
    # gains
    gains = torch.pow(2.0, relevance) - 1.0
    # approximate position of each item (1-based): pi = 1 + sum_j sigmoid(-alpha*(s_i - s_j))
    diff = scores.unsqueeze(1) - scores.unsqueeze(0)       # (N,N)
    approx_pos = 1.0 + torch.sigmoid(-alpha * diff).sum(dim=1) - 0.5  # exclude self ~0.5
    discount = 1.0 / torch.log2(approx_pos + 1.0)
    dcg = (gains * discount).sum()
    # ideal DCG
    ideal_gains, _ = torch.sort(gains, descending=True)
    ideal_pos = torch.arange(1, n + 1, device=scores.device, dtype=scores.dtype)
    idcg = (ideal_gains / torch.log2(ideal_pos + 1.0)).sum()
    ndcg = dcg / (idcg + eps)
    return 1.0 - ndcg


def listwise_ndcg_batch(scores, relevance, groups):
    """Average ApproxNDCG loss across sequence groups in the batch."""
    losses = []
    for g in set(groups):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) < 2:
            continue
        idx_t = torch.tensor(idx, device=scores.device, dtype=torch.long)
        losses.append(approx_ndcg_loss(scores[idx_t], relevance[idx_t]))
    if not losses:
        return scores.new_zeros(())
    return torch.stack(losses).mean()


def supervised_contrastive_loss(proj, labels, temperature=CFG.TEMP_CONTRAST,
                                eps=1e-8):
    """SupContrast (Khosla et al., NeurIPS 2020). proj L2-normalized (B,d)."""
    device = proj.device
    b = proj.shape[0]
    if b < 2:
        return proj.new_zeros(())
    sim = proj @ proj.t() / temperature                    # (B,B)
    # numerical stability
    logits_max, _ = sim.max(dim=1, keepdim=True)
    sim = sim - logits_max.detach()
    labels = labels.view(-1, 1)
    pos_mask = (labels == labels.t()).float()
    self_mask = torch.eye(b, device=device)
    pos_mask = pos_mask - self_mask                        # exclude self
    logits_mask = 1.0 - self_mask
    exp_sim = torch.exp(sim) * logits_mask
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + eps)
    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if valid.sum() == 0:
        return proj.new_zeros(())
    mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_count[valid]
    return -mean_log_prob_pos.mean()


def regression_loss(mu, log_var, target):
    """Heteroscedastic Gaussian NLL (uncertainty-aware regression)."""
    precision = torch.exp(-log_var)
    return (0.5 * precision * (mu - target) ** 2 + 0.5 * log_var).mean()


def total_loss(mu, log_var, proj, scores, target, bins, groups, cfg=CFG):
    l_ndcg = listwise_ndcg_batch(scores, target, groups)
    l_con = supervised_contrastive_loss(proj, bins, cfg.TEMP_CONTRAST)
    l_reg = regression_loss(mu, log_var, target)
    total = l_ndcg + cfg.LAMBDA_CONTRAST * l_con + cfg.LAMBDA_REG * l_reg
    return total, l_ndcg.detach(), l_con.detach(), l_reg.detach()


# =============================================================================
# SECTION 15 — TRAINING LOOP
# =============================================================================
def spearman_rho(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if len(pred) < 2:
        return 0.0
    rp = pd.Series(pred).rank().to_numpy()
    rt = pd.Series(target).rank().to_numpy()
    rp = rp - rp.mean()
    rt = rt - rt.mean()
    var = (rp ** 2).sum() * (rt ** 2).sum()
    if var < 1e-12:                      # constant predictions or targets
        return 0.0
    rho = float((rp * rt).sum() / np.sqrt(var))
    if np.isnan(rho):
        return 0.0
    return rho


def train_model(model, train_ds, sampler, val_ds, cfg=CFG):
    device = cfg.DEVICE
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.MAX_LR,
                            weight_decay=cfg.WEIGHT_DECAY)

    # OneCycleLR with warm-up.
    pairs0, _ = sampler.sample_epoch(0)
    steps_per_epoch = max(len(pairs0) // cfg.BATCH_SIZE, 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.MAX_LR, epochs=cfg.EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=cfg.WARMUP_EPOCHS / cfg.EPOCHS, anneal_strategy="cos")

    print("\n" + "=" * 86)
    print(f"{'Epoch':>5} | {'Loss':>8} | {'NDCG_L':>8} | {'Contr_L':>8} | "
          f"{'Reg_L':>8} | {'Rho':>7} | {'LR':>9}")
    print("=" * 86)

    best_rho = -2.0
    for epoch in range(cfg.EPOCHS):
        model.train()
        pairs, thr = sampler.sample_epoch(epoch)
        if not pairs:
            print(f"{epoch:>5} | (no pairs at threshold {thr:.2f})")
            continue

        # Collect the unique frame indices needed this epoch, train in chunks.
        ep_loss = ep_ndcg = ep_con = ep_reg = 0.0
        n_steps = 0
        random.shuffle(pairs)
        # We train on batches of frames; pairs define listwise/contrast grouping.
        for start in range(0, len(pairs), cfg.BATCH_SIZE):
            chunk = pairs[start:start + cfg.BATCH_SIZE]
            frame_ids = sorted(set([p[0] for p in chunk] + [p[1] for p in chunk]))
            samples = [train_ds[i] for i in frame_ids]
            batch = collate(samples)
            batch = move_batch(batch, device)

            mu, log_var, proj = model(batch)
            scores = mu                       # ranking uses mu as the score
            target = batch["stability"]
            bins = batch["bin"]
            groups = batch["seq"]

            loss, l_n, l_c, l_r = total_loss(
                mu, log_var, proj, scores, target, bins, groups, cfg)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            try:
                scheduler.step()
            except Exception:
                pass

            ep_loss += float(loss.item())
            ep_ndcg += float(l_n.item())
            ep_con += float(l_c.item())
            ep_reg += float(l_r.item())
            n_steps += 1

        n_steps = max(n_steps, 1)
        cur_lr = opt.param_groups[0]["lr"]
        rho = quick_eval_rho(model, val_ds, cfg)
        print(f"{epoch:>5} | {ep_loss / n_steps:>8.4f} | {ep_ndcg / n_steps:>8.4f} | "
              f"{ep_con / n_steps:>8.4f} | {ep_reg / n_steps:>8.4f} | "
              f"{rho:>7.3f} | {cur_lr:>9.2e}   (gap>={thr:.2f})")

        if rho > best_rho:
            best_rho = rho
            torch.save({"model": model.state_dict(), "rho": rho, "epoch": epoch},
                       cfg.MODEL_OUT)

    print("=" * 86)
    print(f"Best val Spearman rho = {best_rho:.4f}  ->  saved {cfg.MODEL_OUT}")
    # reload best
    if os.path.exists(cfg.MODEL_OUT):
        ckpt = torch.load(cfg.MODEL_OUT, map_location=device)
        model.load_state_dict(ckpt["model"])
    return model


@torch.no_grad()
def quick_eval_rho(model, ds, cfg=CFG, max_n=512):
    model.eval()
    device = cfg.DEVICE
    n = min(len(ds), max_n)
    if n < 2:
        return 0.0
    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    idxs = idxs[:n]
    preds, targs = [], []
    for start in range(0, n, cfg.BATCH_SIZE):
        chunk = idxs[start:start + cfg.BATCH_SIZE]
        batch = move_batch(collate([ds[i] for i in chunk]), device)
        mu, _, _ = model(batch)
        preds.extend(mu.cpu().numpy().tolist())
        targs.extend(batch["stability"].cpu().numpy().tolist())
    return spearman_rho(preds, targs)


# =============================================================================
# SECTION 16 — CALIBRATION
# =============================================================================
@torch.no_grad()
def gather_predictions(model, ds, cfg=CFG):
    model.eval()
    device = cfg.DEVICE
    mus, logvars, stabs, seqs, frames = [], [], [], [], []
    for start in range(0, len(ds), cfg.BATCH_SIZE):
        chunk = list(range(start, min(start + cfg.BATCH_SIZE, len(ds))))
        batch = collate([ds[i] for i in chunk])
        seqs.extend(batch["seq"])
        frames.extend(batch["frame_name"])
        batch = move_batch(batch, device)
        mu, log_var, _ = model(batch)
        mus.extend(mu.cpu().numpy().tolist())
        logvars.extend(log_var.cpu().numpy().tolist())
        stabs.extend(batch["stability"].cpu().numpy().tolist())
    return (np.array(mus), np.array(logvars), np.array(stabs),
            seqs, frames)


def _minmax(x):
    x = np.asarray(x, dtype=np.float64)
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-8:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def compute_ece(confidences, accuracies, n_bins=CFG.ECE_BINS):
    """Standard ECE over confidence bins. Inputs in [0,1]."""
    confidences = np.clip(np.asarray(confidences, dtype=np.float64), 0, 1)
    accuracies = np.asarray(accuracies, dtype=np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (confidences > lo) & (confidences <= hi) if i > 0 else \
            (confidences >= lo) & (confidences <= hi)
        if m.sum() == 0:
            continue
        bin_conf = confidences[m].mean()
        bin_acc = accuracies[m].mean()
        ece += (m.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


def temperature_scale(mus, logvars, stabs, cfg=CFG):
    """Fit a scalar temperature T on the Gaussian variance to calibrate.

    Confidence is derived from predictive std (lower std -> higher confidence).
    "Accuracy" is whether the true stability lies within the predicted CI.
    We optimize T to minimize ECE on a grid, then report calibrated ECE.
    """
    std = np.exp(0.5 * logvars)
    conf_raw = _minmax(-std)                  # high conf == low std
    # binary correctness: |mu - stab| within 1 sigma (normalized scales)
    mu_n = _minmax(mus)
    stab_n = _minmax(stabs)
    err = np.abs(mu_n - stab_n)
    correct = (err <= np.median(err)).astype(np.float64)

    ece_before = compute_ece(conf_raw, correct, cfg.ECE_BINS)

    best_T, best_ece = 1.0, ece_before
    for T in np.linspace(0.2, 5.0, 49):
        conf_T = _minmax(-std / T)
        e = compute_ece(conf_T, correct, cfg.ECE_BINS)
        if e < best_ece:
            best_ece, best_T = e, T
    conf_cal = _minmax(-std / best_T)
    ece_after = compute_ece(conf_cal, correct, cfg.ECE_BINS)
    return best_T, ece_before, ece_after, conf_cal


# =============================================================================
# SECTION 17 — VALIDATION
# =============================================================================
def ranking_accuracy(scores_by_idx, pairs, stability):
    """Fraction of pairs where predicted order matches stability order."""
    correct = 0
    total = 0
    for (i, j, _) in pairs:
        si, sj = scores_by_idx[i], scores_by_idx[j]
        ti, tj = stability[i], stability[j]
        if abs(ti - tj) < 1e-9:
            continue
        pred_greater = si > sj
        true_greater = ti > tj
        correct += int(pred_greater == true_greater)
        total += 1
    return correct / max(total, 1)


@torch.no_grad()
def full_model_scores(model, ds, cfg=CFG):
    model.eval()
    device = cfg.DEVICE
    scores = np.zeros(len(ds), dtype=np.float64)
    for start in range(0, len(ds), cfg.BATCH_SIZE):
        chunk = list(range(start, min(start + cfg.BATCH_SIZE, len(ds))))
        batch = move_batch(collate([ds[i] for i in chunk]), device)
        mu, _, _ = model(batch)
        for k, gi in enumerate(chunk):
            scores[gi] = float(mu[k].item())
    return scores


@torch.no_grad()
def torch_baseline_scores(model, ds, cfg=CFG):
    model.eval()
    device = cfg.DEVICE
    model.to(device)
    scores = np.zeros(len(ds), dtype=np.float64)
    for start in range(0, len(ds), cfg.BATCH_SIZE):
        chunk = list(range(start, min(start + cfg.BATCH_SIZE, len(ds))))
        batch = move_batch(collate([ds[i] for i in chunk]), device)
        out = model(batch)
        for k, gi in enumerate(chunk):
            scores[gi] = float(out[k].item())
    return scores


def train_torch_baseline(model, ds, sampler, cfg=CFG, epochs=4):
    """Lightweight margin-ranking training for B1/B3 baselines."""
    device = cfg.DEVICE
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        pairs, _ = sampler.sample_epoch(min(ep, cfg.CURRICULUM_EPOCHS))
        random.shuffle(pairs)
        for start in range(0, len(pairs), cfg.BATCH_SIZE):
            chunk = pairs[start:start + cfg.BATCH_SIZE]
            frame_ids = sorted(set([p[0] for p in chunk] + [p[1] for p in chunk]))
            pos = {g: k for k, g in enumerate(frame_ids)}
            batch = move_batch(collate([ds[i] for i in frame_ids]), device)
            out = model(batch)
            si = out[[pos[p[0]] for p in chunk]]
            sj = out[[pos[p[1]] for p in chunk]]
            y = torch.tensor([1.0 if p[2] > 0.5 else -1.0 for p in chunk],
                             device=device)
            loss = F.margin_ranking_loss(si, sj, y, margin=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def validate_model(model, ds, sampler, feat_df, cfg=CFG, adj=None):
    """Compute ranking acc, Spearman rho, and baseline comparison."""
    print("\n[Validation] Scoring full model and baselines ...")
    stability = ds.stability
    # All evaluation pairs (use hard threshold for a fair, dense set).
    all_pairs, _ = sampler.sample_epoch(cfg.CURRICULUM_EPOCHS, max_pairs=20000)

    results = {}

    # ---- Full model ----
    full_scores = full_model_scores(model, ds, cfg)
    results["FullModel"] = {
        "RankingAcc": ranking_accuracy(full_scores, all_pairs, stability),
        "SpearmanRho": spearman_rho(full_scores, stability),
        "scores": full_scores,
    }

    # ---- B1 PoseMLP ----
    b1 = train_torch_baseline(B1_PoseMLP(), ds, sampler, cfg, epochs=4)
    b1_scores = torch_baseline_scores(b1, ds, cfg)
    results["B1_PoseMLP"] = {
        "RankingAcc": ranking_accuracy(b1_scores, all_pairs, stability),
        "SpearmanRho": spearman_rho(b1_scores, stability),
        "scores": b1_scores,
    }

    # ---- B2 Physics Heuristic ----
    b2 = B2_PhysicsHeuristic()
    # align feature df to dataset records
    b2_scores = _physics_scores_aligned(b2, ds, feat_df)
    results["B2_Physics"] = {
        "RankingAcc": ranking_accuracy(b2_scores, all_pairs, stability),
        "SpearmanRho": spearman_rho(b2_scores, stability),
        "scores": b2_scores,
    }

    # ---- B3 STGCN ----
    b3 = train_torch_baseline(B3_STGCN(adj=adj), ds, sampler, cfg, epochs=4)
    b3_scores = torch_baseline_scores(b3, ds, cfg)
    results["B3_STGCN"] = {
        "RankingAcc": ranking_accuracy(b3_scores, all_pairs, stability),
        "SpearmanRho": spearman_rho(b3_scores, stability),
        "scores": b3_scores,
    }

    # ---- B4 Random ----
    b4 = B4_Random()
    b4_scores = b4.score_n(len(ds))
    results["B4_Random"] = {
        "RankingAcc": ranking_accuracy(b4_scores, all_pairs, stability),
        "SpearmanRho": spearman_rho(b4_scores, stability),
        "scores": b4_scores,
    }

    # ---- Calibration of full model ----
    mus, logvars, stabs, seqs, frames = gather_predictions(model, ds, cfg)
    T, ece_before, ece_after, conf_cal = temperature_scale(mus, logvars, stabs, cfg)

    # ---- Per-sequence breakdown for full model ----
    per_seq = _per_sequence_breakdown(ds, full_scores, stability, all_pairs)

    _print_comparison_table(results, ece_after)
    _save_outputs(results, T, ece_before, ece_after, per_seq, ds, full_scores,
                  mus, logvars, conf_cal, seqs, frames, cfg)
    return results, (T, ece_before, ece_after), per_seq


def _physics_scores_aligned(b2, ds, feat_df):
    scores = np.zeros(len(ds), dtype=np.float64)
    if feat_df is None or len(feat_df) == 0:
        return scores
    fdf = feat_df.copy()
    fdf["sequence_id"] = fdf["sequence_id"].astype(str)
    fdf["frame_name"] = fdf["frame_name"].astype(str)
    raw = b2.score_df(fdf)
    key2score = {(r.sequence_id, r.frame_name): raw[i]
                 for i, r in enumerate(fdf.itertuples(index=False))}
    for gi, (seq, fn, _, _) in enumerate(ds.records):
        scores[gi] = key2score.get((seq, fn), 0.0)
    return scores


def _per_sequence_breakdown(ds, scores, stability, all_pairs):
    # group pairs by sequence
    seq_of = {gi: ds.records[gi][0] for gi in range(len(ds.records))}
    pairs_by_seq = defaultdict(list)
    for (i, j, lbl) in all_pairs:
        if seq_of[i] == seq_of[j]:
            pairs_by_seq[seq_of[i]].append((i, j, lbl))
    rows = []
    for seq, recs in ds.seq_frames.items():
        gidx = [ds.index_of[(seq, fn)] for (_, fn) in recs]
        if len(gidx) < 2:
            continue
        s = scores[gidx]
        t = stability[gidx]
        acc = ranking_accuracy(scores, pairs_by_seq.get(seq, []), stability)
        rows.append({
            "sequence": seq,
            "n_frames": len(gidx),
            "ranking_acc": acc,
            "spearman_rho": spearman_rho(s, t),
        })
    return pd.DataFrame(rows).sort_values("sequence")


def _print_comparison_table(results, full_ece):
    print("\n" + "=" * 60)
    print(f"{'Model':<14} | {'RankingAcc':>10} | {'SpearmanRho':>11} | {'ECE':>6}")
    print("=" * 60)
    order = ["FullModel", "B1_PoseMLP", "B2_Physics", "B3_STGCN", "B4_Random"]
    for name in order:
        if name not in results:
            continue
        r = results[name]
        ece = full_ece if name == "FullModel" else float("nan")
        ece_s = f"{ece:.4f}" if name == "FullModel" else "  n/a "
        print(f"{name:<14} | {r['RankingAcc']:>10.4f} | "
              f"{r['SpearmanRho']:>11.4f} | {ece_s:>6}")
    print("=" * 60)


def _save_outputs(results, T, ece_before, ece_after, per_seq, ds, full_scores,
                  mus, logvars, conf_cal, seqs, frames, cfg):
    os.makedirs(cfg.OUTPUT_PATH, exist_ok=True)

    # baselines_results.csv
    rows = []
    for name, r in results.items():
        rows.append({
            "model": name,
            "ranking_acc": r["RankingAcc"],
            "spearman_rho": r["SpearmanRho"],
            "ece": ece_after if name == "FullModel" else np.nan,
        })
    pd.DataFrame(rows).to_csv(cfg.BASELINES_CSV, index=False)

    # validation_summary_phase2.txt
    with open(cfg.VAL_SUMMARY, "w") as f:
        f.write("BMVC Phase 2 — Validation Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("Model comparison (ranking accuracy / Spearman rho):\n")
        for name, r in results.items():
            f.write(f"  {name:<14}  acc={r['RankingAcc']:.4f}  "
                    f"rho={r['SpearmanRho']:.4f}\n")
        f.write(f"\nFull model calibration ECE (after): {ece_after:.4f}\n")
        f.write("\nPer-sequence breakdown (full model):\n")
        f.write(per_seq.to_string(index=False))
        f.write("\n")
    per_seq.to_csv(os.path.join(cfg.OUTPUT_PATH, "per_sequence_phase2.csv"),
                   index=False)

    # calibration_phase2.txt
    with open(cfg.CALIB_OUT, "w") as f:
        f.write("Temperature Scaling Calibration\n")
        f.write("=" * 40 + "\n")
        f.write(f"Optimal temperature T : {T:.4f}\n")
        f.write(f"ECE before            : {ece_before:.4f}\n")
        f.write(f"ECE after             : {ece_after:.4f}\n")
        f.write(f"Target                : < 0.05  "
                f"({'PASS' if ece_after < 0.05 else 'NOT MET'})\n")

    # scores_phase2.csv
    sdf = pd.DataFrame({
        "sequence_id": [ds.records[i][0] for i in range(len(ds))],
        "frame_name": [ds.records[i][1] for i in range(len(ds))],
        "time_index": [ds.records[i][2] for i in range(len(ds))],
        "stability_gt": ds.stability,
        "pred_mu": mus,
        "pred_log_var": logvars,
        "pred_std": np.exp(0.5 * logvars),
        "confidence_cal": conf_cal,
        "full_model_score": full_scores,
    })
    sdf.to_csv(cfg.SCORES_OUT, index=False)
    print(f"\n[Outputs] wrote:\n  {cfg.BASELINES_CSV}\n  {cfg.VAL_SUMMARY}\n"
          f"  {cfg.CALIB_OUT}\n  {cfg.SCORES_OUT}")


# =============================================================================
# SECTION 18 — MAIN
# =============================================================================
def load_phase1_artifacts(cfg=CFG):
    # frame_name / sequence_id kept as strings so they match the cache keys
    # exactly (HO3D frame names like "0000" must not be parsed as integers).
    str_cols = {"frame_name": str, "sequence_id": str}
    quality_df = (pd.read_csv(cfg.QUALITY_CSV, dtype=str_cols)
                  if os.path.exists(cfg.QUALITY_CSV) else None)
    feat_df = (pd.read_csv(cfg.FEATURES_CSV, dtype=str_cols)
               if os.path.exists(cfg.FEATURES_CSV) else None)
    temporal_pairs = None
    if os.path.exists(cfg.TEMPORAL_PAIRS):
        with open(cfg.TEMPORAL_PAIRS, "rb") as f:
            temporal_pairs = pickle.load(f)
    return quality_df, feat_df, temporal_pairs


def _make_synthetic_phase1(cache, cfg=CFG):
    """If Phase 1 CSVs are absent, synthesize labels from the cache so the
    full pipeline still runs end-to-end (useful for smoke tests)."""
    print("[Main] Phase 1 CSVs missing — synthesizing labels from cache.")
    rows, feat_rows = [], []
    temporal = []
    for seq, frames in cache.items():
        fnames = list(frames.keys())
        pos_pairs, neg_pairs = [], []
        for ti, fn in enumerate(fnames):
            c = frames[fn]["contacts"]
            stability = float(np.clip(1.0 - c.mean() * 5.0 + 0.05 * np.random.randn(),
                                      0.0, 1.0))
            rows.append({"sequence_id": seq, "time_index": ti, "frame_name": fn,
                         "learned_score": stability, "stability": stability,
                         "attn_contact": 0.2, "attn_curl": 0.1,
                         "attn_penetration": 0.1, "attn_smoothness": 0.1,
                         "attn_entropy": 0.1, "attn_joint_velocity": 0.1})
            feat_rows.append({"sequence_id": seq, "time_index": ti,
                              "frame_name": fn, "contact_mean": float(c.mean()),
                              "contact_index": float(c[0]),
                              "contact_middle": float(c[1]),
                              "contact_pinky": float(c[2]),
                              "contact_ring": float(c[3]),
                              "contact_thumb": float(c[4]),
                              "curl_index": 0.5, "penetration": float(c.min()),
                              "contact_smoothness": 0.5, "contact_entropy": 0.5,
                              "joint_velocity": 0.1, "stability": stability,
                              "quality_score": stability})
        n = len(fnames)
        for _ in range(min(n * 2, 100)):
            a, b = random.sample(range(n), 2) if n >= 2 else (0, 0)
            if rows[-n + a]["stability"] > rows[-n + b]["stability"]:
                pos_pairs.append((a, b))
            else:
                neg_pairs.append((a, b))
        temporal.append({"sequence": seq, "n_frames": n,
                         "pos_pairs": pos_pairs, "neg_pairs": neg_pairs,
                         "is_alive": True})
    return pd.DataFrame(rows), pd.DataFrame(feat_rows), temporal


def split_dataset(ds, cfg=CFG):
    """Split by sequence to avoid temporal leakage."""
    seqs = sorted(ds.seq_frames.keys())
    random.Random(cfg.SEED).shuffle(seqs)
    n_val = max(1, int(len(seqs) * cfg.VAL_FRACTION))
    val_seqs = set(seqs[:n_val])
    train_idx = [i for i, r in enumerate(ds.records) if r[0] not in val_seqs]
    val_idx = [i for i, r in enumerate(ds.records) if r[0] in val_seqs]
    return train_idx, val_idx


class SubsetView(torch.utils.data.Dataset):
    """A view exposing dataset-compatible API on a subset of indices."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = indices
        self.stability = base.stability[indices]
        # rebuild minimal mappings used by sampler/validation
        self.records = [base.records[i] for i in indices]
        self.seq_frames = defaultdict(list)
        self.index_of = {}
        for local, gi in enumerate(indices):
            seq, fn, ti, _ = base.records[gi]
            self.seq_frames[seq].append((ti, fn))
            self.index_of[(seq, fn)] = local
        for seq in self.seq_frames:
            self.seq_frames[seq].sort(key=lambda x: x[0])
        self.cache = base.cache
        self.cfg = base.cfg
        self.bins = base.bins[indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, local_idx):
        sample = self.base[self.indices[local_idx]]
        sample = dict(sample)
        sample["idx"] = local_idx
        return sample


def run_all(cfg=CFG):
    set_seed(cfg.SEED)
    os.makedirs(cfg.OUTPUT_PATH, exist_ok=True)
    print("#" * 86)
    print("BMVC PHASE 2 — Grasp Quality Prediction")
    print(f"Device: {cfg.DEVICE}")
    print("#" * 86)

    # ----- Pass 1/3: pre-extraction -----
    cache = pre_extract(cfg)

    # ----- Load Phase 1 artefacts -----
    quality_df, feat_df, temporal_pairs = load_phase1_artifacts(cfg)
    if quality_df is None:
        quality_df, feat_df, temporal_pairs = _make_synthetic_phase1(cache, cfg)

    # ----- Dataset -----
    print("\n[Pass 2/3] Building dataset (windows + labels) ...")
    full_ds = GraspQualityDataset(cache, quality_df, cfg)
    print(f"           Dataset size: {len(full_ds)} frames, "
          f"{len(full_ds.seq_frames)} sequences.")
    if len(full_ds) < 4:
        print("[Main] Not enough labelled frames; aborting.")
        return

    train_idx, val_idx = split_dataset(full_ds, cfg)
    train_ds = SubsetView(full_ds, train_idx)
    val_ds = SubsetView(full_ds, val_idx)
    print(f"           Train: {len(train_ds)}  Val: {len(val_ds)}")

    # ----- Samplers -----
    train_sampler = CurriculumPairSampler(train_ds, temporal_pairs, cfg)
    val_sampler = CurriculumPairSampler(val_ds, temporal_pairs, cfg)
    print(f"           Train candidate pairs: {len(train_sampler.candidates)}")

    # ----- Model + training (Pass 3/3) -----
    adj = build_mano_adjacency()
    model = GraspQualityNet(cfg, adj=adj)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Pass 3/3] Training GraspQualityNet ({n_params/1e6:.2f}M params)")
    model = train_model(model, train_ds, train_sampler, val_ds, cfg)

    # ----- Validation + baselines + calibration -----
    results, calib, per_seq = validate_model(
        model, val_ds, val_sampler, feat_df, cfg, adj=adj)

    print("\nAll done. Artefacts saved under:", cfg.OUTPUT_PATH)
    return model, results, calib


if __name__ == "__main__":
    run_all(CFG)
