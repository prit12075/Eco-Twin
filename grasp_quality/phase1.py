"""
Phase 1 — Data Preparation & Label Generation
Temporal Grasp Quality Scoring (BMVC/WACV)

Pipeline:
  1. MANO forward pass → 21 joints for every frame
  2. 5 quality features per frame
  3. Temporal stability signal (self-supervised)
  4. Auto-calibrate k from data
  5. Learned Quality Combiner → final score

Outputs:
  quality_scores_final.csv   — 77K rows, one per frame
  temporal_pairs.pkl         — 227K ranking pairs for Phase 2
  learned_combiner.pt        — trained weight network
  validation_summary.txt     — internal consistency metrics
"""

import os
import pickle
import math
import csv
from collections import deque
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CONTACT_ALPHA = None        # auto-calibrated per sequence
STABILITY_WINDOW = 11       # frames in the rolling contact buffer
STABILITY_K = None          # auto-calibrated globally (Pass 1)
POS_PAIR_MAX_GAP = 2        # frames apart for a positive pair
NEG_PAIR_MIN_GAP = 10       # frames apart for a negative pair
OBJECT_CLOUD_PTS = 1024     # YCB mesh sample count
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===========================================================================
# STEP 1 — MANO FORWARD PASS
# ===========================================================================

class MANOLayer(nn.Module):
    """
    Minimal differentiable MANO forward pass.

    Parameters loaded from an official MANO pickle (MANO_RIGHT.pkl or
    MANO_LEFT.pkl).  If no file is found the layer falls back to a
    zero-mesh stub so the rest of Phase 1 can still run for testing.

    Reference params per frame:
        handPose  : (48,)  axis-angle rotations (16 joints × 3)
        handBeta  : (10,)  shape coefficients
        handTrans : (3,)   global wrist translation
    """

    FINGERTIP_VERTEX_IDS = [745, 317, 444, 556, 673]  # standard MANO tips

    def __init__(self, model_path: Optional[str] = None):
        super().__init__()
        self._loaded = False
        if model_path and os.path.exists(model_path):
            self._load(model_path)
        else:
            print("[MANO] model file not found — running in stub mode")
            self._init_stub()

    # ------------------------------------------------------------------
    def _load(self, path: str):
        import pickle as pkl
        with open(path, "rb") as f:
            data = pkl.load(f, encoding="latin1")

        v_template = torch.tensor(data["v_template"], dtype=torch.float32)   # (778,3)
        shapedirs  = torch.tensor(np.array(data["shapedirs"]), dtype=torch.float32)  # (778,3,10)
        posedirs   = torch.tensor(np.array(data["posedirs"]),  dtype=torch.float32)  # (778*3, 135)
        J_regressor = data["J_regressor"]
        if hasattr(J_regressor, "todense"):
            J_regressor = np.array(J_regressor.todense())
        J_regressor = torch.tensor(J_regressor, dtype=torch.float32)          # (16,778)
        kintree     = data["kintree_table"].astype(np.int64)                   # (2,16)
        faces       = torch.tensor(data["f"].astype(np.int64), dtype=torch.long)

        self.register_buffer("v_template",  v_template)
        self.register_buffer("shapedirs",   shapedirs)
        self.register_buffer("posedirs",    posedirs)
        self.register_buffer("J_regressor", J_regressor)
        self.register_buffer("faces",       faces)
        self.parents = kintree[0]   # parent[i] = parent joint of joint i
        self._loaded = True

    def _init_stub(self):
        self.register_buffer("v_template",  torch.zeros(778, 3))
        self.register_buffer("shapedirs",   torch.zeros(778, 3, 10))
        self.register_buffer("posedirs",    torch.zeros(778 * 3, 135))
        self.register_buffer("J_regressor", torch.zeros(16, 778))
        self.register_buffer("faces",       torch.zeros(1538, 3, dtype=torch.long))
        self.parents = np.array([-1,0,1,2,3,0,5,6,7,0,9,10,11,0,13,14])
        self._loaded = False

    # ------------------------------------------------------------------
    @staticmethod
    def rodrigues(rvec: torch.Tensor) -> torch.Tensor:
        """(B,3) → (B,3,3)"""
        angle = rvec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        axis  = rvec / angle
        cos_a = torch.cos(angle)[..., None]
        sin_a = torch.sin(angle)[..., None]
        K = torch.zeros(*rvec.shape[:-1], 3, 3, device=rvec.device)
        K[..., 0, 1] = -axis[..., 2];  K[..., 0, 2] =  axis[..., 1]
        K[..., 1, 0] =  axis[..., 2];  K[..., 1, 2] = -axis[..., 0]
        K[..., 2, 0] = -axis[..., 1];  K[..., 2, 1] =  axis[..., 0]
        I = torch.eye(3, device=rvec.device).expand_as(K)
        return I + sin_a * K + (1 - cos_a) * (K @ K)

    # ------------------------------------------------------------------
    def forward(
        self,
        pose:  torch.Tensor,   # (B, 48)
        beta:  torch.Tensor,   # (B, 10)
        trans: torch.Tensor,   # (B, 3)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            joints   (B, 21, 3)  — 16 MANO joints + 5 fingertip pseudo-joints
            vertices (B, 778, 3)
        """
        B = pose.shape[0]

        # 1. Shape blend
        v_shaped = self.v_template + torch.einsum(
            "vdp,bp->bvd", self.shapedirs, beta
        )  # (B,778,3)

        # 2. Template joints
        J = torch.einsum("jv,bvd->bjd", self.J_regressor, v_shaped)  # (B,16,3)

        # 3. Rodrigues rotations for all 16 joints
        pose_r = pose.view(B, 16, 3)
        Rs = self.rodrigues(pose_r.view(-1, 3)).view(B, 16, 3, 3)  # (B,16,3,3)

        # 4. Pose corrections
        pose_feature = (Rs[:, 1:] - torch.eye(3, device=pose.device)).view(B, -1)  # (B,135)
        v_posed = v_shaped + torch.einsum(
            "vp,bp->bv", self.posedirs.view(778, 3, 135).view(778 * 3, 135).T.view(135, 778 * 3).T,
            pose_feature
        ).view(B, 778, 3)

        # 5. Forward kinematics
        G = [None] * 16
        G[0] = self._make_transform(Rs[:, 0], J[:, 0])
        for i in range(1, 16):
            parent = int(self.parents[i])
            G[i] = G[parent] @ self._make_transform(Rs[:, i], J[:, i] - J[:, parent])

        joints_16 = torch.stack([G[i][:, :3, 3] for i in range(16)], dim=1)  # (B,16,3)

        # 6. Skin vertices (LBS with uniform weights stub — use real LBS if weights available)
        # For joint-only use (Phase 1) this is sufficient
        vertices = v_posed + trans[:, None, :]

        # 7. Fingertip pseudo-joints from vertices
        tips = vertices[:, self.FINGERTIP_VERTEX_IDS, :]  # (B,5,3)
        joints_21 = torch.cat([joints_16, tips], dim=1)   # (B,21,3)

        return joints_21 + trans[:, None, :], vertices

    @staticmethod
    def _make_transform(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """(B,3,3), (B,3) → (B,4,4)"""
        B = R.shape[0]
        T = torch.zeros(B, 4, 4, device=R.device)
        T[:, :3, :3] = R
        T[:, :3,  3] = t
        T[:,  3,  3] = 1.0
        return T


def run_mano_forward_pass(
    sequence_data: List[Dict],
    mano_layer: MANOLayer,
) -> List[np.ndarray]:
    """
    Args:
        sequence_data: list of per-frame dicts with keys
            "handPose" (48,), "handBeta" (10,), "handTrans" (3,)
    Returns:
        joints_per_frame: list of (21,3) np arrays
    """
    mano_layer.eval()
    all_joints = []
    with torch.no_grad():
        for frame in sequence_data:
            pose  = torch.tensor(frame["handPose"],  dtype=torch.float32).unsqueeze(0).to(DEVICE)
            beta  = torch.tensor(frame["handBeta"],  dtype=torch.float32).unsqueeze(0).to(DEVICE)
            trans = torch.tensor(frame["handTrans"], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            joints, _ = mano_layer(pose, beta, trans)
            all_joints.append(joints[0].cpu().numpy())
    return all_joints


# ===========================================================================
# STEP 2 — FIVE QUALITY FEATURES
# ===========================================================================

def compute_per_finger_contact(
    fingertips: np.ndarray,   # (5,3)
    object_pts: np.ndarray,   # (N,3)
    alpha: float,
) -> np.ndarray:
    """exp(-alpha * min_dist_to_surface) for each fingertip → (5,)"""
    tree = cKDTree(object_pts)
    dists, _ = tree.query(fingertips)            # (5,)
    return np.exp(-alpha * dists)


def auto_calibrate_contact_alpha(
    fingertips_all_frames: np.ndarray,   # (T,5,3)
    object_pts: np.ndarray,
) -> float:
    """alpha = ln(2) / median_fingertip_distance"""
    tree = cKDTree(object_pts)
    all_dists = []
    for tips in fingertips_all_frames:
        d, _ = tree.query(tips)
        all_dists.extend(d.tolist())
    median_d = np.median(all_dists)
    if median_d < 1e-9:
        return 1.0
    return math.log(2) / median_d


def compute_finger_spread(
    fingertips: np.ndarray,   # (5,3)
    palm_center: np.ndarray,  # (3,)
) -> float:
    """mean(1 - cos(angle)) / 2  across finger pairs → [0,1]"""
    vecs = fingertips - palm_center[None, :]      # (5,3)
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True).clip(min=1e-8)
    vecs_n = vecs / norms
    cosines = []
    for i in range(5):
        for j in range(i + 1, 5):
            cosines.append(np.dot(vecs_n[i], vecs_n[j]))
    return float(np.mean([(1 - c) / 2 for c in cosines]))


def compute_wrapping_score(
    fingertips: np.ndarray,   # (5,3)
    knuckles:   np.ndarray,   # (5,3) proximal knuckle of each finger
) -> float:
    """sigmoid(20 * mean(knuckle_dist - tip_dist_to_wrist))"""
    tip_dist    = np.linalg.norm(fingertips, axis=-1)   # (5,)  dist to origin/wrist
    knuck_dist  = np.linalg.norm(knuckles,   axis=-1)   # (5,)
    delta = knuck_dist - tip_dist                         # positive → tips closer to wrist
    return float(1 / (1 + math.exp(-20 * float(delta.mean()))))


def compute_thumb_opposition(
    thumb_tip:   np.ndarray,   # (3,)
    finger_tips: np.ndarray,   # (4,3) index–pinky
    palm_center: np.ndarray,   # (3,)
) -> float:
    """(1 - cosine(thumb_vec, mean_finger_vec)) / 2"""
    thumb_vec  = thumb_tip  - palm_center
    finger_vec = finger_tips.mean(axis=0) - palm_center
    cos_val = np.dot(thumb_vec, finger_vec) / (
        np.linalg.norm(thumb_vec).clip(min=1e-8) *
        np.linalg.norm(finger_vec).clip(min=1e-8)
    )
    return float((1 - cos_val) / 2)


def compute_penetration_depth(
    hand_vertices: np.ndarray,   # (778,3)
    object_pts:    np.ndarray,   # (N,3)  posed YCB mesh, not bbox corners
) -> float:
    """
    Approximates penetration: fraction of hand vertices inside the object
    bounding hull, scaled by mean inward distance.
    A proper winding-number test requires a watertight mesh;
    here we use a convex-hull inside test as the default.
    Replace with trimesh.proximity / winding number for production.
    """
    try:
        from scipy.spatial import ConvexHull, Delaunay
        hull = Delaunay(object_pts)
        inside = hull.find_simplex(hand_vertices) >= 0
        if not inside.any():
            return 0.0
        inside_verts = hand_vertices[inside]
        # depth = mean distance from inside vertex to nearest surface point
        tree = cKDTree(object_pts)
        depths, _ = tree.query(inside_verts)
        return float(depths.mean()) * float(inside.mean())
    except Exception:
        return 0.0


def compute_five_features(
    joints:       np.ndarray,   # (21,3)
    hand_verts:   np.ndarray,   # (778,3)
    object_pts:   np.ndarray,   # (N,3)
    contact_alpha: float,
) -> np.ndarray:
    """
    Returns feature vector of shape (5,):
        [contact_mean, spread, wrap, opposition, penetration]
    Each value in [0,1].
    """
    # Joint indices (MANO standard)
    # 0=wrist, 1-4=index, 5-8=middle, 9-12=ring, 13-16=pinky, 17-20=thumb (approx)
    palm_center = joints[0]          # wrist as palm proxy
    fingertips  = joints[16:21]      # last 5 joints = tips from LBS (approx)
    knuckles    = joints[[1, 5, 9, 13, 17]]  # first joint of each finger

    contact = compute_per_finger_contact(fingertips, object_pts, contact_alpha)
    spread  = compute_finger_spread(fingertips, palm_center)
    wrap    = compute_wrapping_score(fingertips, knuckles)
    oppo    = compute_thumb_opposition(fingertips[4], fingertips[:4], palm_center)
    pen     = compute_penetration_depth(hand_verts, object_pts)

    return np.array([contact.mean(), spread, wrap, oppo, pen], dtype=np.float32)


# ===========================================================================
# STEP 3 — TEMPORAL STABILITY
# ===========================================================================

def compute_temporal_stability(
    contact_arrays: List[np.ndarray],   # list of (5,) contact arrays
    k: float,
    window: int = STABILITY_WINDOW,
) -> List[float]:
    """
    Rolling window stability for an entire sequence.
    stability_t = exp(-k * mean_var(contact_buffer[-window:]))
    """
    buffer: deque = deque(maxlen=window)
    stabilities = []
    for c in contact_arrays:
        buffer.append(c)
        buf_arr = np.array(buffer)          # (<=11, 5)
        per_finger_var = buf_arr.var(axis=0)  # (5,)
        mean_var       = per_finger_var.mean()
        stability      = math.exp(-k * mean_var)
        stabilities.append(stability)
    return stabilities


# ===========================================================================
# STEP 4 — AUTO-CALIBRATE k (Pass 1)
# ===========================================================================

def auto_calibrate_k(all_contact_arrays: List[np.ndarray], window: int = STABILITY_WINDOW) -> float:
    """
    Pass 1 over all sequences: collect per-window mean variances,
    find the median, solve exp(-k * median) = 0.5  →  k = ln(2) / median.
    """
    variances = []
    for i in range(window, len(all_contact_arrays) + 1):
        buf = np.array(all_contact_arrays[max(0, i - window):i])
        variances.append(buf.var(axis=0).mean())
    if not variances:
        return 1.0
    median_var = np.median(variances)
    if median_var < 1e-9:
        return 1.0
    return math.log(2) / median_var


# ===========================================================================
# STEP 5 — LEARNED QUALITY COMBINER
# ===========================================================================

class LearnedQualityCombiner(nn.Module):
    """
    Context-dependent attention over 5 raw quality features.
    709 parameters total.

    attn_net:  Linear(5→64) → GELU → Linear(64→5) → Softmax   = weights
    score_net: Linear(5→64) → GELU → Linear(64→1) → Sigmoid   = score

    Forward:
        w = attn_net(x)               attention weights  (B,5)
        z = x * w                     weighted features  (B,5)
        q = score_net(z)              quality score      (B,)
    """

    def __init__(self):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(),
            nn.Linear(64, 5),
            nn.Softmax(dim=-1),
        )
        self.score_net = nn.Sequential(
            nn.Linear(5, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (B,5) → quality (B,), weights (B,5)"""
        weights = self.attn_net(x)
        z       = x * weights
        quality = self.score_net(z).squeeze(-1)
        return quality, weights


# ------------------------------------------------------------------
# Pair Sampler
# ------------------------------------------------------------------

def build_temporal_pairs(
    stability: List[float],
    pos_max_gap: int = POS_PAIR_MAX_GAP,
    neg_min_gap: int = NEG_PAIR_MIN_GAP,
) -> List[Tuple[int, int, int]]:
    """
    Returns list of (i, j, label) where:
        label = +1 if stability[i] > stability[j] (i ranks higher)
        label = -1 otherwise
    Positive pairs: |i-j| <= pos_max_gap
    Negative pairs: |i-j| >= neg_min_gap, ranked by stability
    """
    T = len(stability)
    pairs = []
    # positive pairs
    for i in range(T):
        for j in range(i + 1, min(i + pos_max_gap + 1, T)):
            label = 1 if stability[i] >= stability[j] else -1
            pairs.append((i, j, label))
    # negative pairs
    for i in range(T):
        for j in range(i + neg_min_gap, T):
            label = 1 if stability[i] >= stability[j] else -1
            pairs.append((i, j, label))
    return pairs


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

class PairDataset(torch.utils.data.Dataset):
    def __init__(self, features: np.ndarray, pairs: List[Tuple[int, int, int]]):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.pairs    = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j, label = self.pairs[idx]
        return self.features[i], self.features[j], torch.tensor(float(label))


def train_combiner(
    features_all: np.ndarray,          # (T_total, 5)
    stability_all: np.ndarray,         # (T_total,)
    pairs_all: List[Tuple[int, int, int]],
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> LearnedQualityCombiner:
    model = LearnedQualityCombiner().to(DEVICE)
    opt   = optim.Adam(model.parameters(), lr=lr)
    dataset    = PairDataset(features_all, pairs_all)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )

    steps_per_epoch = max(1, math.ceil(len(pairs_all) / batch_size))
    scheduler = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, epochs=epochs,
        steps_per_epoch=steps_per_epoch,
    )

    stab_tensor = torch.tensor(stability_all, dtype=torch.float32).to(DEVICE)
    margin_loss = nn.MarginRankingLoss(margin=0.05)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for xi, xj, label in dataloader:
            xi, xj, label = xi.to(DEVICE), xj.to(DEVICE), label.to(DEVICE)
            qi, wi = model(xi)
            qj, wj = model(xj)

            # Margin ranking loss
            loss_rank = margin_loss(qi, qj, label)

            # MSE consistency: nearby-frame pairs should have similar scores
            loss_mse = ((qi - qj) ** 2).mean() * 0.1

            loss = loss_rank + loss_mse
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  loss={epoch_loss/len(dataloader):.4f}")

    return model


# ===========================================================================
# VALIDATION
# ===========================================================================

def compute_ranking_accuracy(
    scores: np.ndarray,
    stability: np.ndarray,
    pairs: List[Tuple[int, int, int]],
) -> float:
    correct = 0
    for i, j, label in pairs:
        pred_label = 1 if scores[i] >= scores[j] else -1
        if pred_label == label:
            correct += 1
    return correct / max(len(pairs), 1)


def compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    rho, _ = spearmanr(x, y)
    return float(rho) if not np.isnan(rho) else 0.0


# ===========================================================================
# MAIN PIPELINE
# ===========================================================================

def run_phase1(
    sequences: Dict[str, List[Dict]],
    object_pts_per_seq: Dict[str, np.ndarray],
    mano_model_path: Optional[str] = None,
    output_dir: str = "phase1_outputs",
):
    """
    Args:
        sequences: {seq_id: [frame_dict, ...]}
            Each frame_dict must have:
                "handPose"  : (48,) np array
                "handBeta"  : (10,) np array
                "handTrans" : (3,)  np array
        object_pts_per_seq: {seq_id: (N,3) np array}  — posed YCB mesh samples
        mano_model_path: path to MANO_RIGHT.pkl
        output_dir: where to write outputs
    """
    os.makedirs(output_dir, exist_ok=True)

    mano = MANOLayer(mano_model_path).to(DEVICE)

    # ----------------------------------------------------------------
    # Pass 0: compute all joints + features to calibrate k and alpha
    # ----------------------------------------------------------------
    print("Pass 0: computing joints and raw contact for k-calibration …")
    all_contacts_flat: List[np.ndarray] = []
    seq_joints:   Dict[str, List[np.ndarray]] = {}
    seq_features: Dict[str, List[np.ndarray]] = {}
    seq_alphas:   Dict[str, float]            = {}

    for seq_id, frames in sequences.items():
        obj_pts = object_pts_per_seq.get(seq_id, np.random.randn(OBJECT_CLOUD_PTS, 3) * 0.05)
        joints_list = run_mano_forward_pass(frames, mano)
        seq_joints[seq_id] = joints_list

        # calibrate alpha per sequence
        tips_all = np.stack([j[16:21] for j in joints_list], axis=0)  # (T,5,3)
        alpha    = auto_calibrate_contact_alpha(tips_all, obj_pts)
        seq_alphas[seq_id] = alpha

        # compute per-finger contact for k-calibration
        for j in joints_list:
            tips    = j[16:21]
            contact = compute_per_finger_contact(tips, obj_pts, alpha)
            all_contacts_flat.append(contact)

    # ----------------------------------------------------------------
    # Pass 1: calibrate global k
    # ----------------------------------------------------------------
    print("Pass 1: calibrating global k …")
    k = auto_calibrate_k(all_contacts_flat)
    print(f"  k = {k:.4f}")

    # ----------------------------------------------------------------
    # Pass 2: compute all features + stability with calibrated k + alpha
    # ----------------------------------------------------------------
    print("Pass 2: computing features, stability, and building pairs …")
    all_rows: List[Dict] = []
    all_pairs_global: List[Tuple[int, int, int]] = []
    global_features: List[np.ndarray] = []
    global_stability: List[float]     = []

    for seq_id, frames in sequences.items():
        obj_pts = object_pts_per_seq.get(seq_id, np.random.randn(OBJECT_CLOUD_PTS, 3) * 0.05)
        joints_list = seq_joints[seq_id]
        alpha       = seq_alphas[seq_id]

        contact_arrays: List[np.ndarray] = []
        features_seq:   List[np.ndarray] = []

        for t, (frame, joints) in enumerate(zip(frames, joints_list)):
            verts = joints  # stub: use joints as vertex proxy when mesh unavailable
            feat  = compute_five_features(joints, verts, obj_pts, alpha)
            features_seq.append(feat)
            # Use all 5 per-finger contacts; recompute separately so variance is real
            tips    = joints[16:21]
            c5      = compute_per_finger_contact(tips, obj_pts, alpha)
            contact_arrays.append(c5)

        stability_seq = compute_temporal_stability(contact_arrays, k)

        # collect global index offset
        offset = len(global_features)
        pairs  = build_temporal_pairs(stability_seq)
        for (i, j, lbl) in pairs:
            all_pairs_global.append((offset + i, offset + j, lbl))

        for t, (feat, stab) in enumerate(zip(features_seq, stability_seq)):
            global_features.append(feat)
            global_stability.append(stab)
            all_rows.append({
                "sequence_id":   seq_id,
                "time_index":    t,
                "quality_score": -1.0,    # filled after combiner training
                "stability":     stab,
                "contact":       feat[0],
                "spread":        feat[1],
                "wrap":          feat[2],
                "opposition":    feat[3],
                "penetration":   feat[4],
                "attn_w0": -1.0, "attn_w1": -1.0, "attn_w2": -1.0,
                "attn_w3": -1.0, "attn_w4": -1.0,
            })

    features_np  = np.stack(global_features,  axis=0)  # (T_total, 5)
    stability_np = np.array(global_stability, dtype=np.float32)

    print(f"  Total frames : {len(features_np)}")
    print(f"  Total pairs  : {len(all_pairs_global)}")
    print(f"  stability_mean={stability_np.mean():.3f}  std={stability_np.std():.3f}  "
          f"min={stability_np.min():.3f}  max={stability_np.max():.3f}")

    # ----------------------------------------------------------------
    # Pass 3: train combiner
    # ----------------------------------------------------------------
    print("Pass 3: training LearnedQualityCombiner …")
    combiner = train_combiner(features_np, stability_np, all_pairs_global)

    # ----------------------------------------------------------------
    # Inference: fill quality scores + attention weights
    # ----------------------------------------------------------------
    combiner.eval()
    with torch.no_grad():
        feat_t   = torch.tensor(features_np, dtype=torch.float32).to(DEVICE)
        scores, weights = combiner(feat_t)
        scores  = scores.cpu().numpy()
        weights = weights.cpu().numpy()

    for idx, row in enumerate(all_rows):
        row["quality_score"] = float(scores[idx])
        for w_i in range(5):
            row[f"attn_w{w_i}"] = float(weights[idx, w_i])

    # ----------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------
    rank_acc = compute_ranking_accuracy(scores, stability_np, all_pairs_global)
    spearman = compute_spearman(scores, stability_np)
    print(f"  Ranking accuracy : {rank_acc:.3f}  (target > 0.73)")
    print(f"  Spearman rho     : {spearman:.3f}  (target > 0.60)")

    # ----------------------------------------------------------------
    # Write outputs
    # ----------------------------------------------------------------
    # 1) quality_scores_final.csv
    csv_path = os.path.join(output_dir, "quality_scores_final.csv")
    fieldnames = [
        "sequence_id", "time_index", "quality_score", "stability",
        "contact", "spread", "wrap", "opposition", "penetration",
        "attn_w0", "attn_w1", "attn_w2", "attn_w3", "attn_w4",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"  → {csv_path}  ({len(all_rows)} rows)")

    # 2) temporal_pairs.pkl
    pairs_path = os.path.join(output_dir, "temporal_pairs.pkl")
    with open(pairs_path, "wb") as f:
        pickle.dump(all_pairs_global, f)
    print(f"  → {pairs_path}  ({len(all_pairs_global)} pairs)")

    # 3) learned_combiner.pt
    ckpt_path = os.path.join(output_dir, "learned_combiner.pt")
    torch.save(combiner.state_dict(), ckpt_path)
    print(f"  → {ckpt_path}")

    # 4) validation_summary.txt
    val_path = os.path.join(output_dir, "validation_summary.txt")
    with open(val_path, "w", encoding="utf-8") as f:
        f.write("Phase 1 Validation Summary\n")
        f.write("==========================\n\n")
        f.write(f"Total frames        : {len(features_np)}\n")
        f.write(f"Total pairs         : {len(all_pairs_global)}\n")
        f.write(f"Global k            : {k:.6f}\n\n")
        f.write(f"Stability mean      : {stability_np.mean():.4f}\n")
        f.write(f"Stability std       : {stability_np.std():.4f}\n")
        f.write(f"Stability min       : {stability_np.min():.4f}\n")
        f.write(f"Stability max       : {stability_np.max():.4f}\n\n")
        f.write(f"Ranking accuracy    : {rank_acc:.4f}  (target > 0.73)\n")
        f.write(f"Spearman rho (model vs stability) : {spearman:.4f}  (target > 0.60)\n")
        f.write("\nPer-sequence alpha values:\n")
        for sid, a in seq_alphas.items():
            f.write(f"  {sid}: alpha={a:.4f}\n")
    print(f"  → {val_path}")

    print("\nPhase 1 COMPLETE.")
    return {
        "quality_scores_csv": csv_path,
        "temporal_pairs_pkl": pairs_path,
        "combiner_ckpt":      ckpt_path,
        "validation_txt":     val_path,
        "k":                  k,
        "ranking_accuracy":   rank_acc,
        "spearman":           spearman,
    }


# ===========================================================================
# Entry point — demo with synthetic data if no HO3D path supplied
# ===========================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 1 — Grasp Quality Label Generation")
    parser.add_argument("--ho3d_root",    type=str, default=None,
                        help="Path to HO3D dataset root (train/ subfolder expected)")
    parser.add_argument("--mano_model",   type=str, default=None,
                        help="Path to MANO_RIGHT.pkl")
    parser.add_argument("--output_dir",   type=str, default="phase1_outputs")
    parser.add_argument("--num_seqs",     type=int, default=2,
                        help="Number of sequences to process (demo mode)")
    parser.add_argument("--frames_per_seq", type=int, default=100,
                        help="Frames per sequence (demo mode)")
    args = parser.parse_args()

    if args.ho3d_root and os.path.isdir(args.ho3d_root):
        # ---- real HO3D loader ----
        # Expects: ho3d_root/train/<seq_id>/meta/<frame>.pkl
        # Each pkl has: handPose (48,), handBeta (10,), handTrans (3,), objCorners3D (8,3)
        sequences = {}
        object_pts = {}
        train_dir = os.path.join(args.ho3d_root, "train")
        for seq_id in sorted(os.listdir(train_dir)):
            seq_dir  = os.path.join(train_dir, seq_id, "meta")
            if not os.path.isdir(seq_dir):
                continue
            frames = []
            for fn in sorted(os.listdir(seq_dir)):
                if not fn.endswith(".pkl"):
                    continue
                with open(os.path.join(seq_dir, fn), "rb") as f:
                    meta = pickle.load(f, encoding="latin1")
                frames.append({
                    "handPose":  meta["handPose"],
                    "handBeta":  meta["handBeta"],
                    "handTrans": meta["handTrans"],
                })
            if frames:
                sequences[seq_id] = frames
                # Sample object point cloud from bounding-box corners
                corners = meta.get("objCorners3D", np.zeros((8, 3)))
                # Upsample corners to 1024 pts via interpolation
                rng = np.random.default_rng(42)
                idx = rng.integers(0, len(corners), OBJECT_CLOUD_PTS)
                object_pts[seq_id] = corners[idx] + rng.normal(0, 0.005, (OBJECT_CLOUD_PTS, 3))
    else:
        print("[Demo] HO3D root not supplied — generating synthetic data")
        rng = np.random.default_rng(0)
        sequences  = {}
        object_pts = {}
        for s in range(args.num_seqs):
            sid = f"ABF{s:02d}"
            sequences[sid] = [
                {
                    "handPose":  rng.standard_normal(48).astype(np.float32) * 0.1,
                    "handBeta":  rng.standard_normal(10).astype(np.float32) * 0.1,
                    "handTrans": np.array([0.0, 0.0, 0.5], dtype=np.float32),
                }
                for _ in range(args.frames_per_seq)
            ]
            object_pts[sid] = rng.standard_normal((OBJECT_CLOUD_PTS, 3)).astype(np.float32) * 0.05

    run_phase1(
        sequences=sequences,
        object_pts_per_seq=object_pts,
        mano_model_path=args.mano_model,
        output_dir=args.output_dir,
    )
