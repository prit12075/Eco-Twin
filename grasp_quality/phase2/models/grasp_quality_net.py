"""
GraspQualityNet — Full Model
Wires the four encoders and the fusion module into a single nn.Module.

Forward signature:
    joints        (B, 21, 3)
    cloud         (B, N,  3)
    contact       (B,  5)
    joint_window  (B, T, 128)   pre-computed hand-GCN features over T frames
    hand_pos      (B, 3)        wrist world position (joints[:,0,:])
    obj_pos       (B, 3)        object centroid

Returns:
    mu      (B,)  quality score ∈ [0,1]
    log_var (B,)  log variance (uncertainty)
    weights  dict of intermediate tensors for inspection / ablation
"""

import torch
import torch.nn as nn

from .hand_encoder    import HandGCN
from .object_encoder  import ObjectPCT
from .contact_encoder import ContactEncoder
from .temporal_encoder import TemporalEncoder
from .fusion           import GeometryAwareFusion


class GraspQualityNet(nn.Module):

    def __init__(
        self,
        temporal_window: int = 11,
        hand_out_dim:    int = 128,
        obj_out_dim:     int = 128,
        contact_out_dim: int = 64,
        temporal_out_dim: int = 64,
        pretrain_combiner_path: str = None,
    ):
        super().__init__()

        self.hand_enc    = HandGCN(out_dim=hand_out_dim)
        self.obj_enc     = ObjectPCT(out_dim=obj_out_dim)
        self.contact_enc = ContactEncoder(out_dim=contact_out_dim)
        self.temporal_enc = TemporalEncoder(
            joint_feat_dim=hand_out_dim,
            window=temporal_window,
            out_dim=temporal_out_dim,
        )
        self.fusion = GeometryAwareFusion(
            hand_dim=hand_out_dim,
            obj_dim=obj_out_dim,
            contact_dim=contact_out_dim,
            temporal_dim=temporal_out_dim,
        )

        if pretrain_combiner_path:
            self._load_pretrain(pretrain_combiner_path)

    def _load_pretrain(self, path: str):
        """Optionally initialise from Phase 1 learned_combiner.pt weights."""
        import os
        if not os.path.exists(path):
            print(f"[GraspQualityNet] pretrain checkpoint not found: {path}")
            return
        state = torch.load(path, map_location="cpu")
        # Only load matching keys (combiner has 5-dim layers; reuse as init for contact_enc)
        own_state = self.contact_enc.state_dict()
        matched   = {k: v for k, v in state.items() if k in own_state and own_state[k].shape == v.shape}
        if matched:
            own_state.update(matched)
            self.contact_enc.load_state_dict(own_state)
            print(f"[GraspQualityNet] loaded {len(matched)} weights from Phase 1 checkpoint")

    def encode_hand(self, joints: torch.Tensor) -> torch.Tensor:
        """(B, 21, 3) → (B, 128)  — exposed for building temporal window outside."""
        return self.hand_enc(joints)

    def forward(
        self,
        joints:       torch.Tensor,   # (B, 21, 3)
        cloud:        torch.Tensor,   # (B, N,  3)
        contact:      torch.Tensor,   # (B,  5)
        joint_window: torch.Tensor,   # (B, T, 128)
        hand_pos:     torch.Tensor = None,  # (B, 3)  default = joints[:,0,:]
        obj_pos:      torch.Tensor = None,  # (B, 3)  default = cloud.mean(dim=1)
    ):
        if hand_pos is None:
            hand_pos = joints[:, 0, :]
        if obj_pos is None:
            obj_pos = cloud.mean(dim=1)

        hand_feat    = self.hand_enc(joints)         # (B, 128)
        obj_feat     = self.obj_enc(cloud)           # (B, 128)
        contact_feat = self.contact_enc(contact)     # (B,  64)
        temporal_feat = self.temporal_enc(joint_window)  # (B,  64)

        mu, log_var = self.fusion(
            hand_feat, obj_feat, contact_feat, temporal_feat,
            hand_pos, obj_pos,
        )

        return mu, log_var, {
            "hand_feat":    hand_feat,
            "obj_feat":     obj_feat,
            "contact_feat": contact_feat,
            "temporal_feat": temporal_feat,
        }
