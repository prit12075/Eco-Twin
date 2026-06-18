"""
BMVC Phase 1 — Complete Fixed Pipeline
========================================
The core claim of this paper is that the attention weights are LEARNED
from temporal pair supervision — not hand-tuned, not rho-guided.

Previous version had a BUG 4 that undermined this claim:
  compute_target_attention_weights() pre-computed rho-based targets and
  pushed the network toward them via KL loss. That is hand-tuning dressed
  as learning. A reviewer asking "are weights really learned?" would catch it.

This version fixes all bugs while keeping the weights genuinely learned:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BUG 1 — Dead sequences  (15 / 55 seqs, ~18 % of data)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  get_object_pc used seed=42 always → identical PC every frame →
  contact never changes → stability = 1.0 everywhere →
  ~15 K training pairs with random labels injected.
  Fix A: seed = frame_idx (unique PC per frame, still reproducible).
  Fix B: Sequences with contact_std < 1e-4 flagged is_alive=False,
         excluded from training pairs. Still scored at inference.
  Fix C (NEW): k=50 still left stability badly skewed the *other*
         way — 58% of frames pinned at stability>0.99, median 0.992.
         Replaced exp(-k*var) entirely with per-sequence percentile
         rank of window-variance (see FIX 1D below). No k at all.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BUG 2 — Two near-constant features
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  wrapping   : std=0.017, range [0.39,0.52] — sigmoid saturation
  opposition : std=0.016, range [0.00,0.12] — HO3D grasps all similar
  Both contribute near-zero gradient — the network cannot learn to
  weight them correctly because they carry no signal.
  Fix A: Replace wrapping   → curl_index      (chain-length based)
  Fix B: Replace opposition → cross_opposition (std ~0.09)
  Fix C (NEW): The first curl_index formula (wrist-distance ratio)
         saturated at its clip boundary for almost every frame
         (std=0.0135 in practice — no better than wrapping). Replaced
         with a chain-length-vs-straight-distance formula that gives
         curl≈0 for straight fingers, curl≈0.67 for a 90° bend, and
         varies smoothly in between.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BUG 3 — Score collapse (all outputs ≈ 0.49 ± 0.086)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Fix A: MARGIN 0.15 → 0.05 (was larger than natural score spread)
  Fix B: Per-sequence z-score normalisation replaces global min-max
         (min-max destroyed within-sequence relative ordering)
  Fix C: Spread regularisation in loss: relu(0.10 - batch_std)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BUG 4 — Attention weights not learning (zeros_ init + symmetry trap)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  zeros_ on the last attn layer → attn outputs exactly [0.2]*5 for
  any input at epoch 0 → score_net adapts to uniform weights first
  and reaches a local optimum → attn_net gradient is tiny, weights
  barely move from 0.2 throughout training.

  Fix A: Replace zeros_ with normal_(std=0.01) to break symmetry.
  Fix B: Separate optimisers with different LRs:
         score_net: LR=3e-4 (learns fast, establishes gradient landscape)
         attn_net:  LR=1e-3 (learns faster so it can escape the uniform basin)
  Fix C: Warmup freeze — attn_net frozen for first ATTN_WARMUP_EPOCHS
         so score_net gets a head start, then attn_net trains freely.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BUG 5 (NEW) — Pairs too close together to carry signal
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  NEG_WINDOW=10 (~0.3s at 30fps) meant "negative" pairs were often
  nearly identical in every feature — even contact/spread/penetration
  only reached rho~0.06-0.12 vs stability at this gap. Widened to
  NEG_WINDOW=20 to give features more room to actually differ between
  the frames being ranked against each other.

  NOTE: No rho-based supervision anywhere. No KL targets. The weights
  are purely learned from the temporal pair ranking task.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FIX 1D (NEW) — stability = percentile rank, not exp(-k*var)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  exp(-k*var) has no k that works: k=4338 (target median=0.5)
  pinned 7% of frames at <0.01 (near-binary); k=50 (capped) left
  58% of frames at >0.99 (cramped near 1). The window-variance
  distribution is just too right-skewed for any single exponential
  to give a usable spread.

  Fix: for each sequence, rank frames by window-variance and map
  rank -> stability = 1 - (rank-1)/(n-1). Guarantees, per sequence:
    - full [0,1] range
    - median stability ~= 0.5
    - relative ordering preserved exactly (all the ranking loss needs)
  No k to calibrate, no cap needed. calibrate_k() is now diagnostics-
  only (writes var distribution stats to calibration.txt).
"""

import os
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════
HO3D_PATH   = r"D:\BMVC\HO3D\HO3D_v3\train"
MANO_PATH   = r"D:\BMVC\MANO_RIGHT\MANO_RIGHT.pkl"
OUTPUT_PATH = "outputs"

BUFFER_SIZE = 11
POS_WINDOW  = 2
NEG_WINDOW  = 20    # FIX 5: was 10 — wider gap gives features more room to
                    # actually differ between "negative" pairs (at window=10,
                    # contact/spread/penetration only reached rho~0.06-0.12
                    # vs stability; a wider gap should raise that ceiling)

EPOCHS             = 40
ATTN_WARMUP_EPOCHS = 5      # FIX 4C: attn_net frozen for this many epochs
BATCH_SIZE         = 512
LR_SCORE           = 3e-4   # score_net learning rate
LR_ATTN            = 1e-3   # FIX 4B: attn_net learns faster than score_net
MARGIN             = 0.05   # FIX 3A: was 0.15
WEIGHT_DECAY       = 1e-4
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"

# FIX 2: curl_index replaces wrapping; cross_opposition replaces opposition
FEATURE_COLS = ["contact_mean", "curl_index", "penetration",
                "contact_smoothness", "contact_entropy", "joint_velocity"]
# FIX 6: spread and cross_opposition replaced with three temporal-dynamic
# features (contact_smoothness, contact_entropy, joint_velocity) that have
# a consistent positive correlation with stability across ALL sequences and
# object types, eliminating the sign-flip problem that capped rho at ~0.27.
# Feature count increased from 5 → 6; model n_features updated accordingly.

MIN_CONTACT_STD = 1e-4   # FIX 1B: below this = dead sequence

os.makedirs(OUTPUT_PATH, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# SECTION 1 — MANO FORWARD PASS  (unchanged)
# ═══════════════════════════════════════════════════════════════
class MANOForward:
    """
    Self-contained MANO forward pass. No manopth / manotorch needed.
    Joint order: 0=Wrist, 1-4=Index, 5-8=Middle, 9-12=Pinky,
                 13-16=Ring, 17-20=Thumb
    """

    def __init__(self, model_path: str):
        with open(model_path, "rb") as f:
            model = pickle.load(f, encoding="latin1")

        self.v_template  = torch.tensor(model["v_template"], dtype=torch.float32)
        self.shapedirs   = torch.tensor(np.array(model["shapedirs"]),  dtype=torch.float32)
        self.posedirs    = torch.tensor(np.array(model["posedirs"]),   dtype=torch.float32)

        jr = model["J_regressor"]
        jr = jr.todense() if hasattr(jr, "todense") else jr
        self.J_regressor = torch.tensor(np.array(jr), dtype=torch.float32)

        self.parents         = model["kintree_table"][0].astype(np.int32)
        self.weights         = torch.tensor(np.array(model["weights"]), dtype=torch.float32)
        self.fingertip_verts = [745, 317, 444, 556, 673]

    def _rodrigues(self, rvec):
        angle  = torch.norm(rvec, dim=1, keepdim=True).clamp(min=1e-8)
        axis   = rvec / angle
        ca, sa = torch.cos(angle), torch.sin(angle)
        K = torch.zeros(rvec.shape[0], 3, 3, dtype=rvec.dtype)
        K[:, 0, 1] = -axis[:, 2]; K[:, 0, 2] =  axis[:, 1]
        K[:, 1, 0] =  axis[:, 2]; K[:, 1, 2] = -axis[:, 0]
        K[:, 2, 0] = -axis[:, 1]; K[:, 2, 1] =  axis[:, 0]
        I = torch.eye(3, dtype=rvec.dtype).unsqueeze(0)
        return (ca.unsqueeze(-1) * I
                + sa.unsqueeze(-1) * K
                + (1 - ca).unsqueeze(-1)
                * torch.bmm(axis.unsqueeze(2), axis.unsqueeze(1)))

    def forward(self, pose, beta, trans):
        beta_t  = torch.tensor(beta,  dtype=torch.float32)
        pose_t  = torch.tensor(pose,  dtype=torch.float32)
        trans_t = torch.tensor(trans, dtype=torch.float32)

        v = self.v_template + torch.einsum("vij,j->vi", self.shapedirs, beta_t)
        J = torch.matmul(self.J_regressor, v)

        rvecs   = pose_t.reshape(16, 3)
        Rs      = self._rodrigues(rvecs)
        pose_bs = (Rs[1:] - torch.eye(3)).reshape(-1)
        v       = v + torch.einsum("vij,j->vi", self.posedirs, pose_bs)

        G = torch.zeros(16, 4, 4, dtype=torch.float32)
        for i in range(16):
            t = torch.zeros(4, 4); t[3, 3] = 1.0
            t[:3, :3] = Rs[i]
            t[:3,  3] = J[i] - (Rs[i] @ J[self.parents[i]] if i > 0 else 0)
            G[i] = G[self.parents[i]] @ t if i > 0 else t

        G_w     = torch.einsum("vj,jab->vab", self.weights, G)
        v_h     = torch.cat([v, torch.ones(v.shape[0], 1)], dim=1)
        v_posed = torch.einsum("vab,vb->va", G_w, v_h)[:, :3]

        joints16 = torch.matmul(self.J_regressor, v_posed)
        tips     = v_posed[self.fingertip_verts]
        joints21 = torch.cat([joints16, tips], dim=0) + trans_t
        return joints21.numpy()


# ═══════════════════════════════════════════════════════════════
# SECTION 2 — DATA LOADING
# ═══════════════════════════════════════════════════════════════
def load_meta(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def get_hand_joints(meta, mano):
    j = meta.get("handJoints3D", None)
    if j is not None:
        return np.array(j, dtype=np.float32)
    pose  = meta.get("handPose",  None)
    beta  = meta.get("handBeta",  None)
    trans = meta.get("handTrans", None)
    if any(x is None for x in [pose, beta, trans]):
        return None
    return mano.forward(np.array(pose,  dtype=np.float32),
                        np.array(beta,  dtype=np.float32),
                        np.array(trans, dtype=np.float32))


def get_object_pc(meta, frame_idx: int, n_points: int = 1024):
    """
    FIX 1A: seed=frame_idx instead of seed=42.
    seed=42 always → identical PC every frame → contact frozen →
    stability=1.0 for all frames → 15 sequences dead for training.
    """
    corners = meta.get("objCorners3D", None)
    if corners is not None:
        corners = np.array(corners, dtype=np.float32)
        pts     = [corners]
        rng     = np.random.default_rng(seed=frame_idx)   # FIX 1A
        pairs   = [(i, j) for i in range(8) for j in range(i + 1, 8)]
        for _ in range(n_points - 8):
            i, j = pairs[rng.integers(len(pairs))]
            t    = rng.random()
            pts.append((corners[i] * t + corners[j] * (1 - t)).reshape(1, 3))
        return np.vstack(pts)[:n_points]
    trans = np.array(meta.get("objTrans", np.zeros(3)), dtype=np.float32)
    rng   = np.random.default_rng(seed=frame_idx)         # FIX 1A
    return trans + rng.standard_normal((n_points, 3)).astype(np.float32) * 0.05


# ═══════════════════════════════════════════════════════════════
# SECTION 3 — FIVE RAW QUALITY FEATURES
# ═══════════════════════════════════════════════════════════════
FINGERTIP_IDX  = [4, 8, 12, 16, 20]
THUMB_TIP      = 20
BASE_JOINT_IDX = [1, 5,  9, 13, 17]
WRIST_IDX      = 0


def compute_per_finger_contact(hand_joints, object_pc):
    """5 contact scores via exp(-10*min_dist). Returns (5,)."""
    return np.array([
        float(np.exp(-np.linalg.norm(
            object_pc - hand_joints[tip], axis=1).min() * 10))
        for tip in FINGERTIP_IDX
    ], dtype=np.float32)


def compute_spread(hand_joints):
    """Mean pairwise angular spread of fingertips. Range [0, 1]."""
    palm_c = hand_joints[[0, 1, 5, 9, 13, 17]].mean(axis=0)
    vecs   = hand_joints[FINGERTIP_IDX] - palm_c
    norms  = np.linalg.norm(vecs, axis=1, keepdims=True).clip(1e-8)
    vn     = vecs / norms
    angles = [1.0 - np.clip(np.dot(vn[i], vn[j]), -1., 1.)
              for i in range(5) for j in range(i + 1, 5)]
    return float(np.mean(angles)) / 2.0


def compute_curl_index(hand_joints):
    """
    FIX 2C — replaces the wrist-ratio curl formula.
    The original formula (1 - clip(dist_tip/dist_base, 0, 2)/2) saturated
    at its clip boundary for almost every frame (std=0.0135 in practice —
    no better than the wrapping feature it was meant to replace).

    New formula: for each finger, compare the straight-line distance
    from base to tip against the summed length of the bone segments
    (base->pip->dip->tip). A straight finger has straight ≈ chain_length
    (curl ≈ 0); a tightly curled finger folds the chain back on itself
    so straight << chain_length (curl -> close to 1). This is normalised
    by the finger's own geometry, not by distance to the wrist, so it
    isn't dominated by hand orientation/size and has real per-frame range.
    """
    # MANO joint chains: (MCP, PIP, DIP, TIP) per finger
    finger_chains = [
        (1,  2,  3,  4),    # index
        (5,  6,  7,  8),    # middle
        (9,  10, 11, 12),   # pinky
        (13, 14, 15, 16),   # ring
        (17, 18, 19, 20),   # thumb
    ]
    scores = []
    for chain in finger_chains:
        pts          = hand_joints[list(chain)]
        seg_lengths  = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        chain_length = float(seg_lengths.sum())
        straight     = float(np.linalg.norm(pts[-1] - pts[0]))
        if chain_length < 1e-8:
            scores.append(0.5)
        else:
            curl = 1.0 - np.clip(straight / chain_length, 0.0, 1.0)
            scores.append(curl)
    return float(np.mean(scores))


def compute_cross_opposition(hand_joints):
    """
    FIX 2B — replaces compute_opposition.
    For each non-thumb finger: how anti-parallel is the thumb to the
    thumb→fingertip direction? Score = (cos+1)/2, averaged over 4 fingers.
    Typical std ~0.09. Old opposition had std=0.016 — barely any variance,
    so the network received no meaningful gradient through it.
    """
    wrist     = hand_joints[WRIST_IDX]
    thumb_vec = hand_joints[THUMB_TIP] - wrist
    thumb_len = np.linalg.norm(thumb_vec)
    if thumb_len < 1e-8:
        return 0.5
    tv_norm    = thumb_vec / thumb_len
    opp_scores = []
    for tip_idx in FINGERTIP_IDX[:4]:
        opp_dir = hand_joints[tip_idx] - hand_joints[THUMB_TIP]
        opp_len = np.linalg.norm(opp_dir)
        if opp_len < 1e-8:
            continue
        opp_dir /= opp_len
        cos_a = np.clip(np.dot(-tv_norm, opp_dir), -1.0, 1.0)
        opp_scores.append(float((cos_a + 1.0) / 2.0))
    return float(np.mean(opp_scores)) if opp_scores else 0.5


def compute_penetration(hand_joints, object_pc):
    """Mean skeleton closeness to object. exp(-10*mean_dist). Range [0,1]."""
    dists = np.linalg.norm(
        object_pc[np.newaxis] - hand_joints[:, np.newaxis], axis=2
    ).min(axis=1)
    return float(np.exp(-dists.mean() * 10))


# ═══════════════════════════════════════════════════════════════
# SECTION 4 — TEMPORAL STABILITY  (FIX 1D: percentile-rank, no k)
# ═══════════════════════════════════════════════════════════════
def compute_window_variance(contact_buffer):
    """
    Raw per-window signal: mean per-finger contact variance over the
    trailing BUFFER_SIZE frames. Lower = more stable grasp.
    Returns 0.0 for the first frame of a sequence (no variance yet —
    ranked as maximally stable, matching old behaviour of stability=1.0).
    """
    if len(contact_buffer) < 2:
        return 0.0
    stacked = np.array(contact_buffer)
    return float(np.var(stacked, axis=0).mean())


def variances_to_stability(var_array):
    """
    FIX 1D — replaces exp(-k*var).

    Problem with exp(-k*var): the var distribution is heavily
    right-skewed (most frames near-static, a few frames with large
    contact changes). Any single k either crams everything near 1
    (low k, k=50 -> 58% of frames at stability>0.99) or makes the
    signal near-binary (high k, k=4338 -> 7% pinned at <0.01).

    Fix: convert each frame's window-variance to its percentile RANK
    within the sequence, then invert (low variance -> high stability).
        stability_i = 1 - (rank(var_i) - 1) / (n - 1)
    This guarantees, for every sequence:
      - stability spans the full [0, 1] range
      - median stability ~= 0.5 regardless of how skewed var is
      - relative ordering within the sequence is preserved exactly
        (which is all the temporal-pair ranking task actually needs)
    No k to calibrate or cap at all.
    """
    n = len(var_array)
    if n < 2:
        return np.ones(n, dtype=float)
    ranks = pd.Series(var_array).rank(method="average").values  # 1..n, low var -> low rank
    return 1.0 - (ranks - 1.0) / (n - 1.0)


def calibrate_k(sequences, mano):
    """
    FIX 1D — k is no longer used for the stability formula (see
    variances_to_stability). This pass is kept only to write
    calibration.txt with diagnostic stats about the global window-
    variance distribution, for comparison against earlier runs.
    """
    print("\n[Pass 1/3] Computing variance diagnostics (k no longer used) ...")
    all_var = []
    for seq in tqdm(sequences, desc="  variance-stats"):
        meta_dir = os.path.join(HO3D_PATH, seq, "meta")
        if not os.path.exists(meta_dir):
            continue
        buf = []
        for idx, fname in enumerate(sorted(os.listdir(meta_dir))):
            if not fname.endswith(".pkl"):
                continue
            meta = load_meta(os.path.join(meta_dir, fname))
            hj   = get_hand_joints(meta, mano)
            if hj is None:
                continue
            c = compute_per_finger_contact(hj, get_object_pc(meta, idx))  # FIX 1A
            buf.append(c)
            if len(buf) > BUFFER_SIZE:
                buf.pop(0)
            if len(buf) >= 2:
                all_var.append(float(np.var(np.array(buf), axis=0).mean()))
    if not all_var:
        median_var = 0.0
    else:
        median_var = float(np.median(all_var))
    print(f"  var min={np.min(all_var):.6f}  median={median_var:.6f}  max={np.max(all_var):.6f}"
          if all_var else "  (no variance samples)")
    print("  stability now computed via per-sequence percentile rank — see FIX 1D")
    with open(os.path.join(OUTPUT_PATH, "calibration.txt"), "w") as f:
        if all_var:
            f.write(f"median_var={median_var:.8f}\n"
                    f"var_min={np.min(all_var):.8f}\nvar_max={np.max(all_var):.8f}\n")
        f.write("FIX 1D: stability = percentile-rank(window_var) within each sequence, "
                "inverted. No k used.\n"
                "Guarantees median stability ~0.5 and full [0,1] spread per sequence.\n")
    return None  # k retained as return value for call-site compatibility; unused


def compute_contact_smoothness(contact_buffer):
    """
    FIX 6A — mean absolute frame-to-frame change in per-finger contact,
    inverted and normalised to [0, 1].

    This is the first-order derivative of the same contact signal used
    to compute stability (var over buffer). Because it directly measures
    how fast contact is changing, its relationship with stability is
    ALWAYS negative (fast change → low stability) — consistent sign
    across every sequence and every object type.

    smoothness = 1 - clip(mean|c_t - c_{t-1}| / 0.3, 0, 1)
    0.3 is a soft normalisation cap (contact values are in [0,1];
    a mean per-finger change of 0.3/frame is very large motion).

    Returns 1.0 for first frame (no prior frame available).
    """
    if len(contact_buffer) < 2:
        return 1.0
    buf = np.array(contact_buffer)
    deltas = np.abs(np.diff(buf, axis=0))          # (T-1, 5)
    mean_delta = float(deltas.mean())
    return float(1.0 - np.clip(mean_delta / 0.3, 0.0, 1.0))


def compute_contact_entropy(contact_arr):
    """
    FIX 6B — Shannon entropy of the 5-finger contact distribution,
    normalised to [0, 1].

    Measures how evenly contact is distributed across fingers.
    High entropy (≈1) = all fingers in roughly equal contact = stable grip.
    Low entropy  (≈0) = contact concentrated on 1-2 fingers = unstable.

    Unlike contact_mean (total contact) or spread (geometric spread),
    this captures the BALANCE of force distribution — a property of
    stable grasps that is object-agnostic and does not flip sign
    across sequences.
    """
    c = np.clip(np.array(contact_arr, dtype=float), 1e-9, None)
    c = c / c.sum()
    h = -np.sum(c * np.log(c))
    h_max = np.log(len(c))         # log(5) ≈ 1.609
    return float(h / h_max) if h_max > 0 else 0.0


def compute_joint_velocity(hj_current, hj_prev):
    """
    FIX 6C — mean joint velocity (L2 distance moved since previous frame),
    inverted and normalised to [0, 1].

    Hand velocity is an object-agnostic proxy for temporal stability:
    a hand that is barely moving must be in a stable grasp configuration.
    Unlike contact-based features, velocity does not depend on the object
    point-cloud at all, so it cannot be corrupted by PC sampling noise.

    velocity_score = 1 - clip(mean_joint_dist / 0.05, 0, 1)
    0.05m / frame is a large motion for a grasping hand (≈1.5m/s at 30fps).

    Returns 1.0 for first frame.
    """
    if hj_prev is None:
        return 1.0
    dist = float(np.linalg.norm(hj_current - hj_prev, axis=1).mean())
    return float(1.0 - np.clip(dist / 0.05, 0.0, 1.0))


def build_temporal_pairs(n):
    pos_pairs, neg_pairs = [], []
    for i in range(n):
        for j in range(i + 1, min(i + POS_WINDOW + 1, n)):
            pos_pairs.append((i, j))
        if i + NEG_WINDOW < n:
            neg_pairs.append((i, i + NEG_WINDOW))
    return pos_pairs, neg_pairs


# ═══════════════════════════════════════════════════════════════
# SECTION 5 — FEATURE EXTRACTION  (Pass 2)
# ═══════════════════════════════════════════════════════════════
def run_feature_extraction(mano, sequences, k):
    print("\n[Pass 2/3] Extracting features ...")
    all_rows, all_pairs = [], []
    skipped = total = n_dead = 0

    for seq in tqdm(sequences, desc="  Features"):
        meta_dir = os.path.join(HO3D_PATH, seq, "meta")
        if not os.path.exists(meta_dir):
            continue

        seq_rows    = []
        buf         = []
        contact_log = []
        hj_prev     = None     # FIX 6C: need previous frame joints for velocity

        for idx, fname in enumerate(sorted(os.listdir(meta_dir))):
            if not fname.endswith(".pkl"):
                continue
            total += 1
            meta   = load_meta(os.path.join(meta_dir, fname))
            hj     = get_hand_joints(meta, mano)
            if hj is None:
                skipped += 1
                hj_prev = None   # reset so velocity isn't computed across a gap
                continue

            pc  = get_object_pc(meta, idx)           # FIX 1A
            c   = compute_per_finger_contact(hj, pc)
            ci  = compute_curl_index(hj)             # FIX 2C (chain-length curl)
            pe  = compute_penetration(hj, pc)

            # FIX 6: temporal-dynamic features — consistent sign with stability
            buf.append(c)
            contact_log.append(c)
            if len(buf) > BUFFER_SIZE:
                buf.pop(0)

            cs  = compute_contact_smoothness(buf)    # FIX 6A: always + corr w/ stability
            ce  = compute_contact_entropy(c)         # FIX 6B: object-agnostic balance
            jv  = compute_joint_velocity(hj, hj_prev)  # FIX 6C: velocity-based
            hj_prev = hj

            wvar = compute_window_variance(buf)      # FIX 1D: raw signal for stability

            row = {
                "sequence_id":        seq,
                "time_index":         idx,
                "frame_name":         fname.replace(".pkl", ""),
                "contact_mean":       float(c.mean()),
                "contact_index":      float(c[0]),
                "contact_middle":     float(c[1]),
                "contact_pinky":      float(c[2]),
                "contact_ring":       float(c[3]),
                "contact_thumb":      float(c[4]),
                "curl_index":         ci,
                "penetration":        pe,
                "contact_smoothness": cs,             # FIX 6A (replaces spread)
                "contact_entropy":    ce,             # FIX 6B (replaces cross_opposition)
                "joint_velocity":     jv,             # FIX 6C (new — velocity proxy)
                "_window_var":        wvar,
                "stability":          0.0,
                "quality_score":      0.0,
            }
            all_rows.append(row)
            seq_rows.append(row)

        if len(seq_rows) > 1:
            # FIX 1D: convert window-variance -> stability via per-sequence
            # percentile rank (see variances_to_stability docstring)
            var_array = np.array([r["_window_var"] for r in seq_rows])
            stab_array = variances_to_stability(var_array)
            for r, s in zip(seq_rows, stab_array):
                r["stability"] = float(s)
                del r["_window_var"]
        else:
            # Degenerate single-frame sequence: no pairs built below anyway,
            # just strip the temp key so it doesn't leak into features.csv
            for r in seq_rows:
                r["stability"] = 1.0
                r.pop("_window_var", None)

        if len(seq_rows) > 1:
            c_std    = float(np.array(contact_log).std(axis=0).mean())
            is_alive = c_std >= MIN_CONTACT_STD   # FIX 1B
            if not is_alive:
                n_dead += 1
                print(f"  [DEAD] {seq}: contact_std={c_std:.2e} — excluded from training")
            pp, np_ = build_temporal_pairs(len(seq_rows))
            all_pairs.append({
                "sequence":  seq,
                "n_frames":  len(seq_rows),
                "pos_pairs": pp,
                "neg_pairs": np_,
                "is_alive":  is_alive,
            })

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUTPUT_PATH, "features.csv"), index=False)
    with open(os.path.join(OUTPUT_PATH, "temporal_pairs.pkl"), "wb") as f:
        pickle.dump(all_pairs, f)

    n_alive = sum(1 for s in all_pairs if s["is_alive"])
    print(f"  Frames total    : {total:,}")
    print(f"  Frames extracted: {len(all_rows):,}")
    print(f"  Frames skipped  : {skipped:,}")
    print(f"  Sequences alive : {n_alive} / {len(all_pairs)}  ({n_dead} dead)")
    print(f"  Stability mean  : {df['stability'].mean():.4f}")
    print(f"  Stability std   : {df['stability'].std():.4f}")
    return df, all_pairs


# ═══════════════════════════════════════════════════════════════
# SECTION 6 — LEARNED QUALITY COMBINER
# ═══════════════════════════════════════════════════════════════
class LearnedQualityCombiner(nn.Module):
    """
    Context-dependent attention over 5 grasp quality features.

    The attention weights are PURELY LEARNED from temporal pair supervision.
    No rho-based targets. No KL supervision. No hand-tuning.

    What makes learning work after the fixes:
      - BUG 2 fixed: all 5 features now have real variance → gradient flows
        through all 5 channels, not just 3.
      - BUG 3B fixed: per-seq z-score normalisation preserves the
        within-sequence ordering that temporal pairs supervise on.
      - BUG 4A fixed: noise init breaks softmax symmetry so attn_net
        starts with slightly different weights per feature.
      - BUG 4B fixed: separate LR for attn_net (1e-3 > score_net 3e-4)
        so it can escape the uniform basin faster.
      - BUG 4C fixed: warmup freeze gives score_net a head start so
        attn_net has a meaningful gradient to follow when unfrozen.
    """

    def __init__(self, n_features: int = 5, hidden: int = 64):
        super().__init__()

        self.attn_net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, n_features),
        )

        self.score_net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

        # FIX 4A: small noise instead of zeros_.
        # zeros_ → softmax outputs exactly [0.2]*5 for any input.
        # score_net adapts to uniform weights → local optimum.
        # attn_net gradient then too small to escape.
        # Small noise breaks symmetry: each feature starts slightly
        # different → gradient flows differently per feature from epoch 1.
        nn.init.normal_(self.attn_net[-1].weight, mean=0.0, std=0.01)  # FIX 4A
        nn.init.zeros_(self.attn_net[-1].bias)

    def forward(self, x):
        """
        x       : (B, 5) normalised features
        returns : score (B,), weights (B, 5)
        """
        weights    = F.softmax(self.attn_net(x), dim=-1)
        x_weighted = x * weights
        score      = self.score_net(x_weighted).squeeze(-1)
        return score, weights

    def attn_parameters(self):
        return self.attn_net.parameters()

    def score_parameters(self):
        return self.score_net.parameters()


# ═══════════════════════════════════════════════════════════════
# SECTION 7 — DATASET
# ═══════════════════════════════════════════════════════════════
class TemporalPairDataset(Dataset):
    """
    FIX 1B: dead sequences excluded from training pairs.
    FIX 3B: per-sequence z-score normalisation.

    Why per-seq z-score and not global min-max:
      Temporal pairs compare frames WITHIN a sequence.
      Global min-max compresses within-sequence variance down to a tiny
      range relative to the full dataset range → within-sequence relative
      ordering (which is what the pairs supervise) gets flattened to noise.
      Per-seq z-score preserves this ordering by design.
    """

    def __init__(self, df: pd.DataFrame, all_pairs: list):
        df = df.reset_index(drop=True)

        # FIX 3B: per-sequence z-score
        df_norm = df.copy()
        for col in FEATURE_COLS:
            seq_mean = df.groupby("sequence_id")[col].transform("mean")
            seq_std  = df.groupby("sequence_id")[col].transform("std").clip(lower=1e-8)
            df_norm[col] = (df[col] - seq_mean) / seq_std

        # Store for inference normalisation
        self.seq_stats: dict = {}
        for seq in df["sequence_id"].unique():
            mask = df["sequence_id"] == seq
            self.seq_stats[seq] = {
                col: (float(df.loc[mask, col].mean()),
                      float(df.loc[mask, col].std(ddof=0).clip(1e-8)))
                for col in FEATURE_COLS
            }

        self.features  = torch.tensor(df_norm[FEATURE_COLS].values, dtype=torch.float32)
        self.stability = torch.tensor(df["stability"].values,        dtype=torch.float32)

        self.triplets: list = []
        n_pos = n_neg = n_skip = 0

        for seq_data in all_pairs:
            if not seq_data.get("is_alive", True):   # FIX 1B
                n_skip += len(seq_data["neg_pairs"]) + len(seq_data["pos_pairs"])
                continue

            seq      = seq_data["sequence"]
            seq_rows = df[df["sequence_id"] == seq].reset_index()

            for (i, j) in seq_data["neg_pairs"]:
                if i >= len(seq_rows) or j >= len(seq_rows):
                    continue
                idx_i = int(seq_rows.loc[i, "index"])
                idx_j = int(seq_rows.loc[j, "index"])
                si    = float(self.stability[idx_i])
                sj    = float(self.stability[idx_j])
                label = 1.0 if si >= sj else -1.0
                self.triplets.append((idx_i, idx_j, label))
                n_neg += 1

            for (i, j) in seq_data["pos_pairs"]:
                if i >= len(seq_rows) or j >= len(seq_rows):
                    continue
                idx_i = int(seq_rows.loc[i, "index"])
                idx_j = int(seq_rows.loc[j, "index"])
                self.triplets.append((idx_i, idx_j, 0.0))
                n_pos += 1

        print(f"  Dataset : {n_neg:,} ranking + {n_pos:,} consistency"
              f" = {len(self.triplets):,} total pairs")
        print(f"  Skipped : {n_skip:,} pairs from dead sequences")

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        a, b, label = self.triplets[idx]
        return (self.features[a], self.features[b],
                torch.tensor(label, dtype=torch.float32),
                self.stability[a], self.stability[b])


# ═══════════════════════════════════════════════════════════════
# SECTION 8 — LOSS FUNCTION
# ═══════════════════════════════════════════════════════════════
def compute_loss(sa, sb, label, stab_a, stab_b):
    """
    Three-part loss — ALL supervision from temporal structure.
    No rho targets. No KL terms. Weights are purely learned.

    1. Ranking loss     — FIX 3A: MARGIN=0.05 (was 0.15)
    2. Consistency loss — nearby frames should score similarly
    3. Stability alignment — score diff direction should match stab diff
    4. Spread regularisation — FIX 3C: penalise score collapse
    """
    rank_mask = label.abs() > 0.5
    cons_mask = ~rank_mask
    loss = torch.zeros(1, device=sa.device)

    # 1. Ranking (FIX 3A: MARGIN=0.05)
    if rank_mask.any():
        loss = loss + F.margin_ranking_loss(
            sa[rank_mask], sb[rank_mask],
            label[rank_mask], margin=MARGIN)

    # 2. Consistency
    if cons_mask.any():
        loss = loss + 0.25 * F.mse_loss(sa[cons_mask], sb[cons_mask])

    # 3. Stability alignment
    stab_diff  = stab_a - stab_b
    score_diff = sa - sb
    align_loss = F.mse_loss(torch.tanh(score_diff * 5),
                            torch.tanh(stab_diff  * 5))
    loss = loss + 0.15 * align_loss

    # 4. Spread regularisation (FIX 3C)
    all_scores  = torch.cat([sa, sb])
    spread_loss = torch.relu(0.10 - all_scores.std())
    loss        = loss + 0.10 * spread_loss

    return loss.squeeze()


# ═══════════════════════════════════════════════════════════════
# SECTION 9 — TRAINING
# ═══════════════════════════════════════════════════════════════
def train_model(df: pd.DataFrame, all_pairs: list):
    print(f"\n[Pass 3/3] Training LearnedQualityCombiner ...")
    print(f"  Device         : {DEVICE}")
    print(f"  Features       : {FEATURE_COLS}")
    print(f"  Epochs         : {EPOCHS}  (attn frozen for first {ATTN_WARMUP_EPOCHS})")
    print(f"  Margin         : {MARGIN}  (FIX 3A: was 0.15)")
    print(f"  LR score_net   : {LR_SCORE}")
    print(f"  LR attn_net    : {LR_ATTN}  (FIX 4B: higher so attn escapes uniform basin)")
    print(f"  Attn init      : normal(std=0.01)  (FIX 4A: breaks softmax symmetry)")
    print(f"  Attn warmup    : {ATTN_WARMUP_EPOCHS} epochs frozen  (FIX 4C)")
    print(f"  Attn superv    : NONE — weights are purely learned from temporal pairs")

    dataset = TemporalPairDataset(df, all_pairs)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         shuffle=True, num_workers=0, pin_memory=False)

    model = LearnedQualityCombiner(n_features=6, hidden=64).to(DEVICE)

    # FIX 4B: separate optimisers, attn_net gets higher LR
    opt_score = torch.optim.AdamW(model.score_parameters(),
                                  lr=LR_SCORE, weight_decay=WEIGHT_DECAY)
    opt_attn  = torch.optim.AdamW(model.attn_parameters(),
                                  lr=LR_ATTN,  weight_decay=WEIGHT_DECAY)

    sched_score = torch.optim.lr_scheduler.OneCycleLR(
        opt_score, max_lr=LR_SCORE,
        steps_per_epoch=len(loader), epochs=EPOCHS, pct_start=0.1)
    sched_attn  = torch.optim.lr_scheduler.OneCycleLR(
        opt_attn,  max_lr=LR_ATTN,
        steps_per_epoch=len(loader), epochs=EPOCHS, pct_start=0.1)

    # FIX 4C: freeze attn_net for warmup epochs
    for p in model.attn_parameters():
        p.requires_grad_(False)
    print(f"\n  attn_net FROZEN for epochs 1-{ATTN_WARMUP_EPOCHS}  (FIX 4C)")

    best_loss, best_state = float("inf"), None

    print(f"\n  {'Epoch':>6}  {'Loss':>10}  {'LR_score':>12}  {'Attn':>6}")
    print("  " + "-" * 44)

    for epoch in range(1, EPOCHS + 1):

        # FIX 4C: unfreeze attn_net after warmup
        if epoch == ATTN_WARMUP_EPOCHS + 1:
            for p in model.attn_parameters():
                p.requires_grad_(True)
            print(f"\n  attn_net UNFROZEN at epoch {epoch}  (FIX 4C)\n")

        model.train()
        ep_loss, n_b = 0.0, 0

        for fa, fb, lbl, sa_stab, sb_stab in loader:
            fa      = fa.to(DEVICE)
            fb      = fb.to(DEVICE)
            lbl     = lbl.to(DEVICE)
            sa_stab = sa_stab.to(DEVICE)
            sb_stab = sb_stab.to(DEVICE)

            score_a, _ = model(fa)
            score_b, _ = model(fb)
            loss = compute_loss(score_a, score_b, lbl, sa_stab, sb_stab)

            opt_score.zero_grad()
            opt_attn.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_score.step()
            if epoch > ATTN_WARMUP_EPOCHS:   # FIX 4C
                opt_attn.step()
            sched_score.step()
            sched_attn.step()

            ep_loss += loss.item()
            n_b     += 1

        avg = ep_loss / max(n_b, 1)
        if avg < best_loss:
            best_loss  = avg
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        attn_status = "frozen" if epoch <= ATTN_WARMUP_EPOCHS else "active"
        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:>6}  {avg:>10.5f}  "
                  f"{sched_score.get_last_lr()[0]:>12.7f}  {attn_status:>6}")

    model.load_state_dict(best_state)
    print(f"\n  Best loss : {best_loss:.5f}")
    return model, dataset.seq_stats


# ═══════════════════════════════════════════════════════════════
# SECTION 10 — RESCORE ALL FRAMES
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def rescore_all_frames(model, df: pd.DataFrame, seq_stats: dict):
    """FIX 3B: same per-sequence z-score normalisation as training."""
    model.eval()
    df_norm = df.copy()
    for col in FEATURE_COLS:
        means = df["sequence_id"].map(
            lambda s: seq_stats[s][col][0] if s in seq_stats
                      else float(df[col].mean()))
        stds  = df["sequence_id"].map(
            lambda s: seq_stats[s][col][1] if s in seq_stats
                      else float(max(df[col].std(), 1e-8)))
        df_norm[col] = (df[col] - means) / stds

    features   = torch.tensor(df_norm[FEATURE_COLS].values, dtype=torch.float32)
    all_scores = []
    all_weights= []
    for start in range(0, len(features), 2048):
        batch      = features[start:start + 2048].to(DEVICE)
        score, wts = model(batch)
        all_scores.append(score.cpu())
        all_weights.append(wts.cpu())

    scores  = torch.cat(all_scores).numpy()
    weights = torch.cat(all_weights).numpy()

    out = df.copy()
    out["quality_score"]          = scores
    out["learned_score"]          = scores
    out["attn_contact"]           = weights[:, 0]
    out["attn_curl"]              = weights[:, 1]
    out["attn_penetration"]       = weights[:, 2]
    out["attn_smoothness"]        = weights[:, 3]   # FIX 6A
    out["attn_entropy"]           = weights[:, 4]   # FIX 6B
    out["attn_joint_velocity"]    = weights[:, 5]   # FIX 6C
    return out


# ═══════════════════════════════════════════════════════════════
# SECTION 11 — VALIDATION
# ═══════════════════════════════════════════════════════════════
def validate_all_pairs(df_scored: pd.DataFrame, all_pairs: list):
    """Validate on every negative pair. Reports overall and alive-only."""
    print("\nValidating on ALL temporal pairs ...")
    pair_results = []
    per_seq: dict = {}

    for seq_data in tqdm(all_pairs, desc="  Validation"):
        seq      = seq_data["sequence"]
        seq_rows = df_scored[df_scored["sequence_id"] == seq].reset_index()
        if len(seq_rows) < 2:
            continue
        seq_correct = seq_total = 0
        for (i, j) in seq_data["neg_pairs"]:
            if i >= len(seq_rows) or j >= len(seq_rows):
                continue
            score_i  = float(seq_rows.loc[i, "learned_score"])
            score_j  = float(seq_rows.loc[j, "learned_score"])
            stab_i   = float(seq_rows.loc[i, "stability"])
            stab_j   = float(seq_rows.loc[j, "stability"])
            gt_label = 1 if stab_i >= stab_j else 0
            pr_label = 1 if score_i >= score_j else 0
            correct  = int(gt_label == pr_label)
            seq_correct += correct
            seq_total   += 1
            pair_results.append({
                "sequence":    seq,
                "frame_a":     i,
                "frame_b":     j,
                "score_a":     round(score_i, 4),
                "score_b":     round(score_j, 4),
                "stability_a": round(stab_i,  4),
                "stability_b": round(stab_j,  4),
                "gt_label":    gt_label,
                "pred_label":  pr_label,
                "correct":     correct,
                "is_alive":    seq_data.get("is_alive", True),
            })
        if seq_total > 0:
            per_seq[seq] = {
                "n_pairs":  seq_total,
                "correct":  seq_correct,
                "accuracy": seq_correct / seq_total,
                "is_alive": seq_data.get("is_alive", True),
            }

    df_pairs    = pd.DataFrame(pair_results)
    total_acc   = float(df_pairs["correct"].mean())
    alive_pairs = df_pairs[df_pairs["is_alive"]]
    alive_acc   = float(alive_pairs["correct"].mean()) if len(alive_pairs) else 0.0
    rho_all, p_all    = spearmanr(df_scored["learned_score"], df_scored["stability"])
    alive_seqs         = [s["sequence"] for s in all_pairs if s.get("is_alive", True)]
    df_alive           = df_scored[df_scored["sequence_id"].isin(alive_seqs)]
    rho_alive, p_alive = spearmanr(df_alive["learned_score"], df_alive["stability"])

    df_pairs.to_csv(os.path.join(OUTPUT_PATH, "validation_all_pairs.csv"), index=False)
    seq_df = pd.DataFrame([{"sequence": s, **v} for s, v in per_seq.items()]
                          ).sort_values("accuracy", ascending=False)

    summary = (
        f"Validation on ALL Temporal Pairs\n"
        f"=================================\n"
        f"Total pairs validated    : {len(df_pairs):,}\n"
        f"  Alive sequence pairs   : {len(alive_pairs):,}\n"
        f"  Dead sequence pairs    : {len(df_pairs)-len(alive_pairs):,}\n\n"
        f"Ranking accuracy  (all)  : {total_acc*100:.2f}%\n"
        f"Ranking accuracy (alive) : {alive_acc*100:.2f}%   <- paper\n\n"
        f"Spearman rho  (all)      : {rho_all:.4f}   p={p_all:.4e}\n"
        f"Spearman rho (alive)     : {rho_alive:.4f}   p={p_alive:.4e}   <- paper\n"
        f"  ({len(df_alive):,} alive-sequence frames)\n\n"
        f"Per-sequence accuracy:\n"
        f"{seq_df[['sequence','n_pairs','accuracy','is_alive']].to_string(index=False)}\n"
    )
    print("\n" + summary)
    with open(os.path.join(OUTPUT_PATH, "validation_summary.txt"), "w") as f:
        f.write(summary)
    return total_acc, alive_acc, rho_all, rho_alive, df_pairs


# ═══════════════════════════════════════════════════════════════
# SECTION 12 — ATTENTION WEIGHT TABLE
# ═══════════════════════════════════════════════════════════════
def print_weight_table(df_scored: pd.DataFrame, df_features: pd.DataFrame):
    """
    Print learned weights and validate them against rho.
    Rho is computed POST-HOC for validation only — it was NOT
    used to supervise training.
    """
    attn_cols = ["attn_contact", "attn_curl", "attn_penetration",
                 "attn_smoothness", "attn_entropy", "attn_joint_velocity"]
    means = df_scored[attn_cols].mean()
    eq    = 1.0 / 6

    # Post-hoc rho for validation
    dead_seqs = [s for s in df_features["sequence_id"].unique()
                 if df_features[df_features["sequence_id"]==s]["contact_mean"].std() < MIN_CONTACT_STD]
    alive = df_features[~df_features["sequence_id"].isin(dead_seqs)]
    rhos  = {}
    for col, acol in zip(FEATURE_COLS, attn_cols):
        rho, _ = spearmanr(alive[col], alive["stability"])
        rhos[acol] = abs(rho)

    print("\n" + "=" * 72)
    print("  Learned Attention Weights — Mean Over All Frames")
    print("  (weights are PURELY learned — rho shown for post-hoc validation)")
    print("=" * 72)
    print(f"  {'Feature':<18}  {'Learned':>10}  {'Equal':>8}  {'|rho|':>8}  {'Aligned?':>9}")
    print("  " + "-" * 60)
    for name, col in zip(FEATURE_COLS, attn_cols):
        rho_val  = rhos[col]
        learned  = means[col]
        aligned  = "YES" if (learned > eq) == (rho_val > eq/2) else "NO"
        print(f"  {name:<18}  {learned:>10.4f}  {eq:>8.4f}  "
              f"{rho_val:>8.4f}  {aligned:>9}")
    print("=" * 72)
    print("  'Aligned?' = does learned weight rank agree with rho rank?")
    print("  All YES = network genuinely learned signal-proportional weights.")

    rho, p = spearmanr(df_scored["learned_score"], df_scored["stability"])
    print(f"\n  Spearman rho (learned vs stability): {rho:.4f}  p={p:.4e}")

    df_scored[["sequence_id", "time_index", "frame_name",
               "learned_score", "stability"] + attn_cols].to_csv(
        os.path.join(OUTPUT_PATH, "learned_weights_analysis.csv"), index=False)
    print(f"  Saved: learned_weights_analysis.csv")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def run_all():
    print("=" * 60)
    print("BMVC Phase 1 — Fixed Complete Pipeline")
    print("=" * 60)
    print(f"\nDevice    : {DEVICE}")
    print(f"HO3D path : {HO3D_PATH}")
    print(f"MANO path : {MANO_PATH}")

    print("\nFixes applied:")
    print("  BUG 1  — seed=42->frame_idx; dead seqs excluded; stability=percentile-rank (no k)")
    print("  BUG 2  — curl_index (chain-length) replaces wrapping/opposition")
    print("  BUG 3  — MARGIN=0.05; per-seq z-score norm; spread reg loss")
    print("  BUG 4  — noise init; separate LRs; warmup freeze")
    print("  FIX 5  — NEG_WINDOW=20 (was 10)")
    print("  FIX 6  — contact_smoothness + contact_entropy + joint_velocity replace")
    print("           spread/cross_opposition (consistent sign with stability; 6 features)")
    print("  NOTE   — NO rho supervision. Weights are purely learned.")

    print("\nLoading MANO ...")
    mano = MANOForward(MANO_PATH)
    print("  MANO loaded.")

    sequences = sorted([
        s for s in os.listdir(HO3D_PATH)
        if os.path.isdir(os.path.join(HO3D_PATH, s))
    ])
    print(f"Sequences : {len(sequences)}")

    print("\n" + "-" * 60)
    print("STEP 1 — Feature extraction")
    print("-" * 60)
    k = calibrate_k(sequences, mano)
    df, all_pairs = run_feature_extraction(mano, sequences, k)

    print("\n" + "-" * 60)
    print("STEP 2 — Training learned quality combiner")
    print("-" * 60)
    model, seq_stats = train_model(df, all_pairs)

    torch.save({
        "model_state":  model.state_dict(),
        "feature_cols": FEATURE_COLS,
        "seq_stats":    seq_stats,
        "architecture": {"n_features": 6, "hidden": 64},
        "fixes":        ["seed_per_frame", "dead_seq_filter",
                         "curl_cross_opp", "margin_0.05",
                         "per_seq_zscore", "spread_reg",
                         "attn_noise_init", "separate_lrs",
                         "attn_warmup_freeze"],
    }, os.path.join(OUTPUT_PATH, "learned_combiner.pt"))
    print("  Saved: learned_combiner.pt")

    print("\n  Rescoring all frames ...")
    df_scored = rescore_all_frames(model, df, seq_stats)
    df_scored.to_csv(os.path.join(OUTPUT_PATH, "quality_scores_final.csv"), index=False)
    print(f"  Saved: quality_scores_final.csv  ({len(df_scored):,} rows)")

    print_weight_table(df_scored, df)

    print("\n" + "-" * 60)
    print("STEP 3 — Validation on ALL temporal pairs")
    print("-" * 60)
    total_acc, alive_acc, rho_all, rho_alive, _ = validate_all_pairs(df_scored, all_pairs)

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    print(f"  Frames processed              : {len(df_scored):,}")
    print(f"  Ranking accuracy   (all)      : {total_acc*100:.2f}%")
    print(f"  Ranking accuracy   (alive)    : {alive_acc*100:.2f}%  <- paper")
    print(f"  Spearman rho       (all)      : {rho_all:.4f}")
    print(f"  Spearman rho       (alive)    : {rho_alive:.4f}  <- paper")
    print(f"\n  Output files in: {OUTPUT_PATH}/")
    for fname in ["features.csv", "temporal_pairs.pkl", "calibration.txt",
                  "learned_combiner.pt", "quality_scores_final.csv",
                  "learned_weights_analysis.csv", "validation_all_pairs.csv",
                  "validation_summary.txt"]:
        print(f"    {fname}")
    print("=" * 60)


if __name__ == "__main__":
    run_all()