"""
lib/models/fusekin_sf.py -- FuseKin Skeleton-First (SF, 2026-12-06, nguoi dung duyet; thiet ke: 03_MODEL_ARCHITECTURE_IDEA.md).
  Kien truc moi so voi v11 (§69b), GIU NGUYEN lifter, so tang (4), bo loss (base.py) va augmentation de so sanh truc tiep.
    GD 1  SkeletonFirst     : (KHONG dung anh) cham (r3D, r2D) -> GCN cay xuong co cong r3D -> j3d_init -> token khop
                              thuan xuong LN(MLP([j3d_init, r3D, std3]) + joint_id + cam_j).
    GD 2  4 tang x [SFFusionBlock (self-attn qpos_3d | cross-attn qpos_2d) -> SFRefineStep (HyperGCN sach + 6 cap doi
                              xung, cap nhat j3d)]; diem doc anh = hinh chieu weak-perspective cua j3d (detach).
    GD 3  PhysOrderHead     : chay MOT lan sau tang cuoi: Root -> Pose (j3d xoay ve he chuan bang R_root^T) -> Shape
                              (do dai xuong + doc mem2d) -> Camera (neo chieu (s, tx, ty) + doc mem2d).
                              Luc TRAIN: cung head (chung trong so) ap them len 3 tang dau chi de tinh loss SMPL trung gian
                              (refine_history, giong §69b).
    GD 4  VPoser dong bang + SMPL.
  Dau ra dung dung cac key cua V11Head -> base.py / test dung lai nguyen ven.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import cfg
from models.backbones.resnet import ResNetBackbone
from models.fusekin_v8 import EncLayer, DecLayer, V8Head, rot6d_to_rotmat
from models.fusekin_v10 import (
    V10Head, VPoserDecoder, AdaptiveHyperGCNLayer, _corrupt_hyp_limbs, _wp_reproj_residual,
    SMPL_MEAN_PARAMS, N_SMPL_TOK, N_JOINT, VPOSER_DIM,
)
from models.fusekin_v11 import (
    CLIFFCamEmbed, F16Sampler, CrossAttnBlock, ReliabilityRouter, V11Head, V11Net, TORSO_HIP_IDX,
)
from models.hybrik_smpl import rotmat_to_aa_safe
from models.img_lifter import H36M_BONES

# 6 cap doi xung trai <-> phai H36M-17: hong, goi, co chan, vai, khuyu, co tay
SYM_PAIRS = ((1, 4), (2, 5), (3, 6), (11, 14), (12, 15), (13, 16))


def sym_partner():
    """Chi so khop doi xung (17,) va mask (17, 1): khop khong co cap (truc than) -> mask 0."""
    idx = list(range(N_JOINT))
    m = [0.0] * N_JOINT
    for a, b in SYM_PAIRS:
        idx[a], idx[b] = b, a
        m[a] = m[b] = 1.0
    return torch.tensor(idx, dtype=torch.long), torch.tensor(m).reshape(N_JOINT, 1)


def skeleton_adjacency():
    """Ke (17, 17) khong duong cheo: 16 xuong cha <-> con + 6 cap doi xung."""
    A = torch.zeros(N_JOINT, N_JOINT)
    for p, c in H36M_BONES:
        A[p, c] = A[c, p] = 1.0
    for a, b in SYM_PAIRS:
        A[a, b] = A[b, a] = 1.0
    return A


def sine_pos_pts(xy, dim, h, w, temperature=10000.0):
    """PE sin 2D cho diem lien tuc xy (B, N, 2) in [-1, 1], CUNG ham / thang do voi sine_pos_2d (luoi h x w) cua mpos2d:
    o (i) tam (i + 0.5) / w  <->  gia tri (i + 1) / w * 2 pi. Tra (B, N, dim)."""
    npf = dim // 2
    u = (xy[..., 0].float() + 1.0) * 0.5 * w                                        # toa do theo o (0..w)
    v = (xy[..., 1].float() + 1.0) * 0.5 * h
    gx = (u + 0.5) / w * 2 * math.pi
    gy = (v + 0.5) / h * 2 * math.pi
    dim_t = torch.arange(npf, device=xy.device, dtype=torch.float32)
    dim_t = temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / npf)
    px = gx[..., None] / dim_t
    py = gy[..., None] / dim_t
    px = torch.stack([px[..., 0::2].sin(), px[..., 1::2].cos()], dim=-1).flatten(-2)
    py = torch.stack([py[..., 0::2].sin(), py[..., 1::2].cos()], dim=-1).flatten(-2)
    return torch.cat([py, px], dim=-1)


def wp_fit(P, x, w):
    """Fit weak-perspective dong kin (giong _wp_reproj_residual cua v11): P (B, 17, 2) xy 3D, x (B, 17, 2) 2D [-1, 1],
    w (B, 17) trong so. Tra s (B, 1, 1) > 0, t (B, 1, 2)."""
    P, x, w = P.float(), x.float(), w.float()
    ws = w.sum(1, keepdim=True).clamp_min(1e-6)[..., None]
    Pm = (w[..., None] * P).sum(1, keepdim=True) / ws
    xm = (w[..., None] * x).sum(1, keepdim=True) / ws
    Pc, xc = P - Pm, x - xm
    s = (w * (Pc * xc).sum(-1)).sum(1) / (w * (Pc ** 2).sum(-1)).sum(1).clamp_min(1e-8)
    s = s.clamp_min(1e-3)[:, None, None]
    return s, xm - s * Pm


# ============================================================================================================
# GD 1: Skeleton-First (khong dung anh)
# ============================================================================================================
class SkeletonFirst(nn.Module):
    """Cham (r3D, r2D) tu tin hieu KHONG phai anh -> GCN cay xuong co cong r3D -> j3d_init -> token khop thuan xuong."""
    _sample_keep3d = ReliabilityRouter._sample_keep3d       # cung co che drop3d (keep_s, v11_test_drop3d) voi v11

    def __init__(self, dim, drop3d_sample=0.2, drop3d_joint=0.1, rr_corrupt_prob=0.3, n_gcn=2):
        super().__init__()
        self.drop3d_sample = float(drop3d_sample)
        self.drop3d_joint = float(drop3d_joint)
        self.rr_corrupt_prob = float(rr_corrupt_prob)

        # Buoc 2: cham diem (r3D, r2D) -- 15 dac trung khong-anh nhu JRE v11 (bo F16) + nhan dien khop
        self.jre_jid = nn.Embedding(N_JOINT, 16)
        self.jre_head = nn.Sequential(
            nn.Linear(15 + 16, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, 2),
        )

        # Buoc 3: GCN cay xuong (+ doi xung) co cong r3D
        A = skeleton_adjacency()
        self.register_buffer('adj', A, persistent=False)                              # (17, 17)
        self.node_in = nn.Sequential(nn.Linear(7, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.gcn_jid = nn.Embedding(N_JOINT, dim)
        self.miss3d_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.gcn_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(int(n_gcn))])
        self.gcn_msg = nn.ModuleList([nn.Linear(dim, dim) for _ in range(int(n_gcn))])
        self.gcn_upd = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(int(n_gcn))
        ])
        self.delta_init = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 3))
        nn.init.normal_(self.delta_init[-1].weight, std=1e-3)                          # luc dau j3d_init ~ lift
        nn.init.zeros_(self.delta_init[-1].bias)

        # Buoc 4: embed token khop thuan xuong
        self.content = nn.Sequential(nn.Linear(7, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.joint_id = nn.Embedding(N_JOINT, dim)
        self.init_norm = nn.LayerNorm(dim)

    def forward(self, op_xy, op_mask, lift, hyp, ref_xy, ref_logb, cam_j, is_train=True, keep_s=None):
        B = lift.shape[0]
        dtype = torch.float32
        dev = lift.device

        # 1) Augmentation giong v11: lam hong chuoi chi tren hyp + drop3d (keep3d)
        if is_train and self.rr_corrupt_prob > 0.0:
            lift, hyp = _corrupt_hyp_limbs(hyp, self.rr_corrupt_prob)
        keep3d = self._sample_keep3d(B, dev, dtype, is_train, keep_s=keep_s)        # (B, 17, 1)
        std3 = hyp.float().std(dim=1, unbiased=False) * 10.0                         # (B, 17, 3)

        # 2) Cham (r3D, r2D) khong dung anh (cung 15 dac trung khong-anh voi JRE v11)
        vis = (op_mask > 0).float()
        xy_det = op_xy.float() * vis
        feat_lift = torch.cat([lift.float(), std3, ref_xy.float(), ref_logb.float()[..., None]], dim=-1)   # (B,17,9)
        diff_2d = ((xy_det - ref_xy.float()) * vis) * keep3d
        reproj = _wp_reproj_residual(lift, ref_xy, ref_logb, keep3d).float() * 10.0 * keep3d
        jre_in = torch.cat([xy_det, op_mask.float(), feat_lift * keep3d, diff_2d, reproj,
                            self.jre_jid.weight[None].expand(B, -1, -1)], dim=-1)   # (B, 17, 31)
        jre_pred = torch.sigmoid(self.jre_head(jre_in))                              # (B, 17, 2) = (r3D, r2D)
        w3d = keep3d * jre_pred[..., 0:1].detach()                                   # r3D (khop drop3d -> 0)

        # 3) GCN cay xuong: phat tin x w3D (khop sai khong lan rac), nhan tin x (1 + (1 - w3D)) (khop yeu duoc do)
        lift_m = lift.float() * keep3d
        h = (self.node_in(torch.cat([lift_m, std3 * keep3d, keep3d], dim=-1))
             + self.gcn_jid.weight[None] + (1.0 - keep3d) * self.miss3d_tok)          # (B, 17, D)
        A = self.adj.to(h.dtype)
        for norm, msg, upd in zip(self.gcn_norm, self.gcn_msg, self.gcn_upd):
            hn = norm(h)
            m = msg(hn) * w3d                                                        # (B, 17, D)
            num = torch.einsum('ji,bid->bjd', A, m)
            den = torch.einsum('ji,bi->bj', A, w3d[..., 0])[..., None] + 1e-3
            agg = (num / den) * (1.0 + (1.0 - w3d))
            h = h + upd(torch.cat([hn, agg], dim=-1))
        j3d_init = lift_m + self.delta_init(h)
        j3d_init = j3d_init - j3d_init[:, 0:1]                                       # (B, 17, 3) met, root-relative

        # 4) Token khop thuan xuong: LN(MLP([j3d_init, r3D, std3]) + joint_id + cam_j)
        joint_tok = self.init_norm(
            self.content(torch.cat([j3d_init, w3d, std3 * keep3d], dim=-1))
            + self.joint_id.weight[None] + cam_j
        )
        aux = {'jre_pred': jre_pred, 'lift_used': lift, 'keep3d': keep3d, 'xy_det': xy_det, 'vis': vis, 'w3d': w3d}
        return j3d_init, joint_tok, aux


# ============================================================================================================
# GD 2: Fusion tach 2 position + HyperGCN sach
# ============================================================================================================
class DecLayer2(DecLayer):
    """DecLayer v11 (cung tham so) nhung tach position: qpos_sa cho self-attn, qpos_ca cho cross-attn."""

    def forward(self, tgt, qpos_sa, qpos_ca, mem, mpos):
        q = k = tgt + qpos_sa
        tgt = self.n1(tgt + self.d1(self.sa(q, k, tgt, need_weights=False)[0]))
        tgt = self.n2(tgt + self.d2(self.ca(tgt + qpos_ca, mem + mpos, mem, need_weights=False)[0]))
        tgt = self.n3(tgt + self.d3(self.l2(self.d0(F.relu(self.l1(tgt))))))
        return tgt


class SFFusionBlock(nn.Module):
    """5a: [3 SMPL | 17 khop] self-attn (qpos_3d) -> cross-attn doc [64 o F8 | 17 diem F16] (qpos_2d) -> F8 doc nguoc khop."""

    def __init__(self, dim, num_heads=8, use_bi_attn=True):
        super().__init__()
        self.use_bi_attn = bool(use_bi_attn)
        self.joint_from_img = DecLayer2(dim, nhead=num_heads)
        self.joint_norm = nn.LayerNorm(dim)
        if self.use_bi_attn:
            self.img_from_joint = CrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=2.0, layer_scale=1e-2)

    def forward(self, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d, sample_feat, sample_pos):
        tgt = torch.cat([smpl_tok, joint_tok], dim=1)
        q_sa = torch.cat([smpl_pos, qpos_3d], dim=1)
        q_ca = torch.cat([smpl_pos, qpos_2d], dim=1)
        mem = torch.cat([mem2d, sample_feat], dim=1)
        mpos = torch.cat([mpos2d, sample_pos], dim=1)
        tgt = self.joint_norm(self.joint_from_img(tgt, q_sa, q_ca, mem, mpos))
        smpl_tok, joint_tok = tgt[:, :N_SMPL_TOK], tgt[:, N_SMPL_TOK:]
        if self.use_bi_attn:
            mem2d = self.img_from_joint(mem2d, mpos2d, joint_tok, qpos_2d)          # key pos = qpos_2d
        return smpl_tok, joint_tok, mem2d


class CleanHyperGCNLayer(AdaptiveHyperGCNLayer):
    """HyperGCN ban sach: giu nguyen 3 nhanh (16 xuong, 10 bo phan, 5 chuoi chi) cua AdaptiveHyperGCNLayer;
    cong g = sigmoid(MLP([LN(token), j3d])) (bo uvd / conf2d / r_rel); them nhanh 6 cap doi xung trai <-> phai."""

    def __init__(self, dim, num_heads=4):
        super().__init__(dim, num_heads=num_heads, use_rr_hgcn=False)
        self.conf_gate = nn.Sequential(nn.Linear(dim + 3, dim // 2), nn.SiLU(inplace=True), nn.Linear(dim // 2, dim))
        nn.init.zeros_(self.conf_gate[-1].weight)
        nn.init.constant_(self.conf_gate[-1].bias, 1.0)
        idx, msk = sym_partner()
        self.register_buffer('sym_idx', idx, persistent=False)
        self.register_buffer('sym_mask', msk, persistent=False)
        self.sym_v = nn.Linear(dim, dim)
        self.fuse_out = nn.Sequential(nn.LayerNorm(4 * dim), nn.Linear(4 * dim, dim))

    def forward(self, jt, j3d):
        B, J, D = jt.shape
        h = self.norm_in(jt)
        g = torch.sigmoid(self.conf_gate(torch.cat([h, j3d.to(h.dtype)], dim=-1)))   # (B, 17, D)
        g_scalar = g.mean(dim=-1, keepdim=True)
        hg = h * g

        q = self.q_bone(hg).reshape(B, J, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_bone(hg).reshape(B, J, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_bone(hg).reshape(B, J, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(~self.bone_mask[None, None], float('-inf'))
        w_dyn = torch.sigmoid(self.alpha_dyn)
        attn = (1.0 - w_dyn) * self.bone_adj[None, None].to(h.dtype) + w_dyn * torch.softmax(scores, dim=-1)
        out_bone = (attn @ v).transpose(1, 2).reshape(B, J, D)

        wp = self.Hp_mask[None].to(h.dtype) * (g_scalar + 1e-3)
        wp_norm = wp / wp.sum(dim=1, keepdim=True).clamp_min(1e-6)
        part_tok = torch.einsum('bje,bjd->bed', wp_norm, self.part_in(hg))
        part_tok = part_tok + self.part_mlp(part_tok)
        hp_back = self.Hp_mask.to(h.dtype) / self.Hp_mask.sum(dim=-1, keepdim=True).clamp_min(1.0).to(h.dtype)
        out_part = torch.einsum('je,bed->bjd', hp_back, part_tok)

        wb = self.Hb_mask[None].to(h.dtype) * (g_scalar + 1e-3)
        wb_norm = wb / wb.sum(dim=1, keepdim=True).clamp_min(1e-6)
        body_tok = torch.einsum('bje,bjd->bed', wb_norm, self.body_in(hg))
        body_tok = body_tok + self.body_mlp(body_tok)
        hb_back = self.Hb_mask.to(h.dtype) / self.Hb_mask.sum(dim=-1, keepdim=True).clamp_min(1.0).to(h.dtype)
        out_body = torch.einsum('je,bed->bjd', hb_back, body_tok)

        # (moi) doi xung: khop nhan tin tu khop cung ten ben kia (da qua cong g ben gui)
        out_sym = self.sym_v(hg)[:, self.sym_idx] * self.sym_mask.to(h.dtype)

        boost = 1.0 + 0.5 * (1.0 - g)
        merged = self.fuse_out(torch.cat([out_bone, out_part * boost, out_body * boost, out_sym * boost], dim=-1))
        jt = jt + self.gamma1 * merged
        jt = jt + self.gamma2 * self.ffn(self.norm_ffn(jt))
        return jt, body_tok, part_tok


class SFRefineStep(nn.Module):
    """5b: HyperGCN sach -> j3d = j3d + delta (khong detach) -> phan hoi hinh hoc vao token."""

    def __init__(self, dim):
        super().__init__()
        self.hyper_gcn = CleanHyperGCNLayer(dim)
        self.delta_3d_head = nn.Sequential(nn.Linear(dim + 3, dim // 2), nn.GELU(), nn.Linear(dim // 2, 3))
        nn.init.normal_(self.delta_3d_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.delta_3d_head[-1].bias)
        self.geom_feedback = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.geom_feedback[-1].weight)
        nn.init.zeros_(self.geom_feedback[-1].bias)

    def forward(self, joint_tok, j3d):
        joint_tok, body_tok, _ = self.hyper_gcn(joint_tok, j3d.detach())             # cong chi doc j3d (detach)
        j3d = j3d + self.delta_3d_head(torch.cat([joint_tok.float(), j3d], dim=-1))
        j3d = j3d - j3d[:, 0:1]
        joint_tok = joint_tok + self.geom_feedback(j3d.detach().to(joint_tok.dtype))
        return joint_tok, body_tok, j3d


# ============================================================================================================
# GD 3: Head SMPL phan tach theo thu tu vat ly (1 lan; luc train ap phu o tang giua)
# ============================================================================================================
class PhysOrderHead(nn.Module):
    """Root -> Pose (R_root^T x j3d, + doc [joint_tok | mem2d]) -> Shape (do dai xuong + doc mem2d) -> Camera (neo chieu)."""

    def __init__(self, dim, vposer_ckpt=''):
        super().__init__()
        import numpy as np
        n_bones = len(H36M_BONES)
        self.register_buffer('bone_p_idx', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('bone_c_idx', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('torso_idx', torch.tensor(TORSO_HIP_IDX, dtype=torch.long), persistent=False)
        self.vposer = VPoserDecoder(vposer_ckpt)

        mean = np.load(SMPL_MEAN_PARAMS)
        self.register_buffer('init_root6d', torch.from_numpy(mean['pose'][:6].astype('float32')).reshape(1, 6))
        self.register_buffer('init_shape', torch.from_numpy(mean['shape'][:].astype('float32')).reshape(1, 10))

        nt = len(TORSO_HIP_IDX)
        # (1) Root: 5 khop than-hong [j3d, joint_tok] + pose_tok + cam_r
        self.root_readout = nn.Sequential(nn.LayerNorm(nt * dim), nn.Linear(nt * dim, dim))
        self.torso_to_root = nn.Sequential(nn.Linear(nt * 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.root_out = nn.Linear(dim, 6)
        # (2) Pose: j3d he chuan + huong xuong chuan + body_tok + cross-attn doc [joint_tok | mem2d]
        self.body_readout = nn.Sequential(nn.LayerNorm(5 * dim), nn.Linear(5 * dim, dim))
        self.canon_to_vposer = nn.Sequential(nn.Linear((N_JOINT + n_bones) * 3, dim), nn.LayerNorm(dim), nn.GELU(),
                                             nn.Linear(dim, dim))
        self.pose_read = CrossAttnBlock(dim, num_heads=8, mlp_ratio=2.0, layer_scale=1e-2)
        self.vposer_out = nn.Linear(dim, VPOSER_DIM)
        # (3) Shape: 16 do dai xuong + shape_tok doc 64 o mem2d
        self.len_to_shape = nn.Sequential(nn.Linear(n_bones, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.shape_read = CrossAttnBlock(dim, num_heads=8, mlp_ratio=2.0, layer_scale=1e-2)
        self.shape_out = nn.Linear(dim, 10)
        # (4) Camera: neo (log s, tx, ty) + cam_tok doc nhe mem2d + cam_c
        self.wp_to_cam = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.cam_read = CrossAttnBlock(dim, num_heads=8, mlp_ratio=2.0, layer_scale=1e-2)
        self.cam_out = nn.Linear(dim, 3)

        for m in (self.torso_to_root[-1], self.canon_to_vposer[-1], self.len_to_shape[-1], self.wp_to_cam[-1]):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        for m in (self.root_out, self.vposer_out, self.shape_out, self.cam_out):     # luc dau ~ SMPL trung binh, z = 0
            nn.init.normal_(m.weight, std=1e-3)
            nn.init.zeros_(m.bias)

    def forward(self, smpl_tok, smpl_pos, joint_tok, qpos_2d, body_tok, j3d, mem2d, mpos2d, wp_feat, cam_r, cam_c):
        B = j3d.shape[0]
        pose_tok, shape_tok, cam_tok = smpl_tok[:, 0:1], smpl_tok[:, 1:2], smpl_tok[:, 2:3]
        pp, sp, cp = smpl_pos[:, 0:1], smpl_pos[:, 1:2], smpl_pos[:, 2:3]

        # (1) Root tu cum 5 khop than-hong
        root_h = (pose_tok[:, 0]
                  + self.root_readout(joint_tok[:, self.torso_idx].flatten(1))
                  + self.torso_to_root(j3d[:, self.torso_idx].float().flatten(1))
                  + cam_r)
        root_6d = self.init_root6d + self.root_out(root_h)                           # (B, 6)
        R = rot6d_to_rotmat(root_6d.float()).reshape(B, 3, 3)                        # (B, 3, 3), KHONG detach

        # (2) Pose: xoay nguoc j3d ve he chuan bang R_root^T (R vua doan o buoc 1, cung luot)
        j3d_c = torch.einsum('bji,bkj->bki', R, j3d.float())                         # (B, 17, 3) = (R^T j)
        bvec = j3d_c[:, self.bone_c_idx] - j3d_c[:, self.bone_p_idx]
        blen = torch.norm(bvec, dim=-1, keepdim=True).clamp_min(1e-6)
        bdir = bvec / blen
        kv = torch.cat([joint_tok, mem2d], dim=1)
        kv_pos = torch.cat([qpos_2d, mpos2d], dim=1)
        pose_r = self.pose_read(pose_tok, pp, kv, kv_pos)[:, 0]
        vz_h = pose_r + self.body_readout(body_tok.flatten(1)) + self.canon_to_vposer(torch.cat([j3d_c, bdir], 1).flatten(1))
        vposer_z = self.vposer_out(vz_h)                                             # (B, 32)

        # (3) Shape: do dai xuong (detach nhu v11) + doc mem2d da fuse
        shape_r = self.shape_read(shape_tok, sp, mem2d, mpos2d)[:, 0]
        shape = self.init_shape + self.shape_out(shape_r + self.len_to_shape(blen.squeeze(-1).detach()))

        # (4) Camera: neo chieu weak-perspective (detach) + doc nhe mem2d + cam_c
        cam_rd = self.cam_read(cam_tok, cp, mem2d, mpos2d)[:, 0]
        cam = self.cam_out(cam_rd + self.wp_to_cam(wp_feat.detach()) + cam_c)       # (B, 3) = [tx, ty, gamma]
        return root_6d, vposer_z, shape, cam

    def decode(self, owner, params, is_train, cam_bbox=None):
        root_6d, vposer_z, shape, cam_raw = params
        B = root_6d.shape[0]
        root_aa = rotmat_to_aa_safe(rot6d_to_rotmat(root_6d.float())).reshape(B, 1, 3)
        body_aa = self.vposer(vposer_z)                                              # (B, 23, 3)
        out = owner.smpl_from_aa_v10(torch.cat([root_aa, body_aa], dim=1), shape, cam_raw, is_train, cam_bbox)
        out['v10_vposer_z'] = vposer_z
        return out


# ============================================================================================================
# Mang chinh
# ============================================================================================================
class SFHead(nn.Module):
    get_camera_trans = V8Head.get_camera_trans
    get_coord = V8Head.get_coord
    smpl_from_aa = V8Head.smpl_from_aa
    smpl_from_aa_v10 = V10Head.smpl_from_aa_v10
    encode_image = V11Head.encode_image

    def __init__(self, dim=256, n_enc=3, n_dec=4, img_ch=2048, f16_ch=1024, vposer_ckpt='',
                 use_cam_bbox=True, proj_grad=True, use_bi_attn=True,
                 drop3d_sample=0.2, drop3d_joint=0.1, rr_corrupt_prob=0.3, n_gcn=2):
        super().__init__()
        self.dim = int(dim)
        self.n_dec = int(n_dec)
        self.use_cam_bbox = bool(use_cam_bbox)
        self.proj_grad = bool(proj_grad)

        self.img_proj = nn.Conv2d(img_ch, dim, 1)
        self.img_enc = nn.ModuleList([EncLayer(dim) for _ in range(int(n_enc))])
        self.f16_proj = nn.Conv2d(f16_ch, dim, 1)
        self.f16_sampler = F16Sampler(dim)
        self.cam_embed = CLIFFCamEmbed(dim) if self.use_cam_bbox else None

        self.stage1 = SkeletonFirst(dim, drop3d_sample=drop3d_sample, drop3d_joint=drop3d_joint,
                                    rr_corrupt_prob=rr_corrupt_prob, n_gcn=n_gcn)

        self.smpl_tgt = nn.Parameter(torch.zeros(1, N_SMPL_TOK, dim))
        self.smpl_qpos = nn.Embedding(N_SMPL_TOK, dim)
        self.joint_qpos = nn.Embedding(N_JOINT, dim)
        self.pos3d_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.fusion_blocks = nn.ModuleList([SFFusionBlock(dim, use_bi_attn=use_bi_attn) for _ in range(self.n_dec)])
        self.refine_steps = nn.ModuleList([SFRefineStep(dim) for _ in range(self.n_dec)])

        self.head = PhysOrderHead(dim, vposer_ckpt=vposer_ckpt)
        self.vposer = self.head.vposer

        for m in list(self.img_enc) + [b.joint_from_img for b in self.fusion_blocks]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

        from utils.smpl import SMPL as SMPLModel
        self.human_model = SMPLModel()
        self.human_model_layer = self.human_model.layer['neutral']
        self.register_buffer('joint_regressor_t', torch.from_numpy(self.human_model.joint_regressor).float())

    def project(self, j3d, ref_xy, w_ref):
        """Diem doc anh = hinh chieu weak-perspective cua j3d (DETACH) khop vao 2D Refiner (trong so 1 / b^2).
        Tra xy (B, 17, 2) [-1, 1] va dac trung neo camera (B, 3) = (log s, tx, ty)."""
        P = j3d.detach()[..., :2]
        s, t = wp_fit(P, ref_xy.detach(), w_ref)
        xy = (s * P.float() + t).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        wp_feat = torch.cat([torch.log(s[:, 0]), t[:, 0]], dim=-1)                   # (B, 3)
        return xy, wp_feat

    def qpos3d(self, j3d):
        return self.joint_qpos.weight[None] + self.pos3d_mlp(j3d.detach().float())

    def forward(self, fmap, f16, op_xy, op_mask, is_train=True, cam_bbox=None,
                lift=None, hyp=None, ref_xy=None, ref_logb=None, keep_s=None):
        assert lift is not None and hyp is not None and ref_xy is not None and ref_logb is not None
        B, _, h, w = fmap.shape
        D = self.dim

        mem2d, mpos2d, f16_feat = self.encode_image(fmap, f16)
        if self.cam_embed is not None:
            assert cam_bbox is not None, 'v10_cam_bbox can cam_bbox (B, 3)'
            cam_j, cam_r, cam_c = self.cam_embed(cam_bbox, fmap.dtype)
        else:
            cam_j = cam_r = cam_c = 0.0

        # GD 1: Skeleton-First (khong dung anh)
        j3d_init, joint_tok, aux = self.stage1(op_xy, op_mask, lift, hyp, ref_xy, ref_logb, cam_j,
                                               is_train=is_train, keep_s=keep_s)
        w_ref = 1.0 / torch.exp(ref_logb.float()).clamp_min(0.25) ** 2              # (B, 17) nhu _wp_reproj_residual

        # GD 2: 4 tang [5a fusion | 5b HyperGCN sach + cap nhat j3d]
        smpl_tok = self.smpl_tgt.expand(B, -1, -1)
        smpl_pos = self.smpl_qpos.weight[None].expand(B, -1, -1)
        j3d = j3d_init
        xy, wp_feat = self.project(j3d, ref_xy, w_ref)
        rp_xys = [xy]
        j17_layers, hist_params = [], []
        params = None
        for i in range(self.n_dec):
            sample_feat, sample_pos = self.f16_sampler(f16_feat, (xy + 1.0) * 0.5)  # F16 tai chieu_2D(j3d)
            qpos_2d = sine_pos_pts(xy, D, h, w).to(joint_tok.dtype)
            smpl_tok, joint_tok, mem2d = self.fusion_blocks[i](
                smpl_tok, joint_tok, smpl_pos, self.qpos3d(j3d), qpos_2d, mem2d, mpos2d, sample_feat, sample_pos)
            joint_tok, body_tok, j3d = self.refine_steps[i](joint_tok, j3d)
            j17_layers.append(j3d)
            xy, wp_feat = self.project(j3d, ref_xy, w_ref)
            rp_xys.append(xy)
            last = (i == self.n_dec - 1)
            if last or is_train:
                # GD 3: head 1 lan o tang cuoi; luc train ap phu (chung trong so) o tang giua chi de tinh loss
                qpos_2d_new = sine_pos_pts(xy, D, h, w).to(joint_tok.dtype)
                p_i = self.head(smpl_tok, smpl_pos, joint_tok, qpos_2d_new, body_tok, j3d, mem2d, mpos2d,
                                wp_feat, cam_r, cam_c)
                if last:
                    params = p_i
                else:
                    hist_params.append(p_i)

        # GD 4: VPoser + SMPL
        result = self.head.decode(self, params, is_train=is_train, cam_bbox=cam_bbox)
        result['refine_history'] = [self.head.decode(self, p, is_train=is_train, cam_bbox=cam_bbox)
                                    for p in hist_params] if is_train else []
        result['ctx_3d'] = j17_layers[-1]
        result['privileged_3d'] = j17_layers[-1]
        result['lifted_joints_3d'] = lift.detach()
        result['feat_joint'] = joint_tok
        result['feat_global'] = smpl_tok.mean(dim=1)
        result['sf_j3d_init'] = j3d_init
        result['sf_j3d_layers'] = j17_layers
        if is_train:
            # v9_reproj: tinh tren diem doc anh (= chieu j3d detach) -> chi de log, khong co gradient
            result['v9_rp_xy'] = torch.stack(rp_xys[1:], dim=1)                      # (B, L, 17, 2)
            result['v9_rp_ref'] = rp_xys[0].detach()
            result['v10_j17_layers'] = [j3d_init] + j17_layers                       # j3d_init o slot j3d_vis0 cua v11
            result['v10_jre_pred'] = aux['jre_pred']
            result['v10_lift_used'] = aux['lift_used'].detach()
            result['v10_keep3d'] = aux['keep3d'].detach()
            result['v10_op_xy'] = aux['xy_det'].detach()
            result['v10_op_vis'] = aux['vis'].detach()
            result['v10_w3d'] = aux['w3d'].detach()
        return result


class SFNet(nn.Module):
    """Vo boc: Backbone ResNet-50 + Refiner2D / ImgLifter dong bang (giong V11Net) + SFHead."""
    lift = V11Net.lift
    forward = V11Net.forward

    def train(self, mode=True):
        # Viet lai (khong muon V11Net.train vi ham do goi super() gan voi lop V11Net)
        super().train(mode)
        self.smpl_model.vposer.eval()
        self.img_lifter.eval()
        self.refiner2d.eval()
        return self

    def __init__(self):
        super().__init__()
        self.mode = 'v11'                # dung chung nhanh nap checkpoint V8..V12 trong base.py (khong loc key legacy)
        self.backbone = ResNetBackbone(cfg.MODEL.resnet_type)
        self.backbone.enable_heatmap_fusion(N_JOINT)
        bb_src = cfg.MODEL.get('backbone_pretrained', '')
        if bb_src:
            self.backbone.load_pretrained(
                bb_src, spin_checkpoint=cfg.MODEL.get('spin_checkpoint',
                                                      'data_final/base_data/spin_model_checkpoint.pth.tar'),
                pose2d_checkpoint=cfg.MODEL.get('pose2d_checkpoint', ''))
        else:
            print('[CANH BAO] SF: backbone KHONG nap pretrain -> dac trung anh ngau nhien.')

        from utils.img_lifter_tools import load_img_lifter, load_frozen_refiner
        assert cfg.MODEL.imglift_checkpoint, 'FuseKin SF can MODEL.imglift_checkpoint'
        cpu = torch.device('cpu')
        self.img_lifter, ck = load_img_lifter(cfg.MODEL.imglift_checkpoint, cpu)
        self.refiner2d = load_frozen_refiner(
            cfg.MODEL.get('imglift_refiner_checkpoint', '') or ck['refiner_ckpt'], cpu)
        for p in self.img_lifter.parameters():
            p.requires_grad = False
        self.img_lifter.eval()

        self.drop3d_sample = float(cfg.MODEL.get('v11_drop3d_sample', 0.2))
        self.ref_heatmap = bool(cfg.MODEL.get('v11_ref_heatmap', False))
        self.joint_drop = float(cfg.MODEL.v11_joint_drop)
        self.smpl_model = SFHead(
            dim=int(cfg.MODEL.v11_dim),
            n_enc=int(cfg.MODEL.v11_enc_layers),
            n_dec=int(cfg.MODEL.v11_dec_layers),
            vposer_ckpt=str(cfg.MODEL.get('v10_vposer_ckpt', '')),
            use_cam_bbox=bool(cfg.MODEL.get('v10_cam_bbox', False)),
            proj_grad=bool(cfg.MODEL.get('v10_proj_grad', False)),
            use_bi_attn=bool(cfg.MODEL.get('v11_bi_attn', False)),
            drop3d_sample=self.drop3d_sample,
            drop3d_joint=float(cfg.MODEL.get('v11_drop3d_joint', 0.1)),
            rr_corrupt_prob=float(cfg.MODEL.get('v11_rr_corrupt_prob', 0.3)),
            n_gcn=int(cfg.MODEL.get('sf_gcn_rounds', 2)),
        )
        n_par = sum(p.numel() for p in self.smpl_model.parameters() if p.requires_grad) / 1e6
        print(f'===> FuseKin SF (Skeleton-First): dim {cfg.MODEL.v11_dim} | dec {cfg.MODEL.v11_dec_layers} | '
              f'gcn {cfg.MODEL.get("sf_gcn_rounds", 2)} | bi_attn {cfg.MODEL.get("v11_bi_attn", False)} | '
              f'corrupt_p {cfg.MODEL.get("v11_rr_corrupt_prob", 0.3)} | drop3d ({self.drop3d_sample}, '
              f'{cfg.MODEL.get("v11_drop3d_joint", 0.1)}) | head train {n_par:.2f}M | lifter {cfg.MODEL.imglift_checkpoint}')
