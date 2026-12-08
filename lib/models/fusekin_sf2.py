"""
lib/models/fusekin_sf2.py -- (2026-12-08, nguoi dung duyet) hai mo hinh moi theo 03_MODEL_ARCHITECTURE_IDEA.md muc 10 (F, G, H):
  [sf2_e2e] Mo hinh 1 "SF-K" (de xuat chung nguoi dung + Claude):
      GD1 Skeleton-First (SkeletonFirst, sf_gcn_mode 'kin_attn') -> L tang [fusion CHI khop <-> anh (bo smpl_tok)
      | HyperGCN sach + r moi tang (sf_layer_rr)] -> fused' kieu CAU (doc anh' tai chieu j3d moi) -> dcam -> Head G.
  [hvf_e2e] Mo hinh 2 "HVF" (Claude de xuat): chon gia thuyet theo chuoi chi bang anh (HypSelect, thay GD1)
      -> L tang fusion nhu tren (khong fused') -> Head G.
  Head G (dung chung, GHead): Root (5 khop than-hong + body_tok than) -> vposer_z (j3d he chuan + body_tok + part_tok)
      -> beta (query doc anh' + vector xuong 33 so co trong so r) -> camera = fit weak-perspective DANG DONG (khong mang;
      + dcam tu fused' o mo hinh 1) -> vong sua theo sai lech J_mesh - j3d (sf2_fix_iters lan, j3d detach).
  Loss: GIU NGUYEN bo loss §69b / §76 (base.py khong doi). Key output tuong thich SF / v11.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import cfg
from models.backbones.resnet import ResNetBackbone
from models.fusekin_v8 import EncLayer, rot6d_to_rotmat
from models.fusekin_v10 import (
    VPoserDecoder, _corrupt_hyp_limbs, view_rot_torch, SMPL_MEAN_PARAMS, N_JOINT, VPOSER_DIM,
)
from models.fusekin_v11 import (
    CLIFFCamEmbed, F16Sampler, CrossAttnBlock, ReliabilityRouter, V11Head, V11Net, TORSO_HIP_IDX,
)
from models.fusekin_sf import SkeletonFirst, SFRefineStep, SFHead, DecLayer2, sine_pos_pts, wp_fit
from models.hybrik_smpl import rotmat_to_aa_safe
from models.img_lifter import H36M_BONES

# 6 cap xuong doi xung (chi so trong H36M_BONES): hong, dui, cang chan, vai, canh tay, cang tay
BONE_SYM = ((0, 3), (1, 4), (2, 5), (10, 13), (11, 14), (12, 15))
# 5 chuoi chi cho HVF: than, chan P, chan T, tay T, tay P (khop dau = goc chuoi)
HVF_CHAINS = ((0, 7, 8, 9, 10), (0, 1, 2, 3), (0, 4, 5, 6), (8, 11, 12, 13), (8, 14, 15, 16))
# chuoi so huu tung khop (pelvis 0 va co 8 thuoc chuoi than)
HVF_OWNER = (0, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 3, 3, 3, 4, 4, 4)


# ============================================================================================================
# Khoi dung chung
# ============================================================================================================
class JointFusionBlock(nn.Module):
    """5a ban 'chi khop <-> anh' (bo smpl_tok): self-attn 17 khop (qpos_3d) -> cross-attn doc [64 o F8 | 17 diem F16]
    (qpos_2d) -> 64 o F8 doc nguoc 17 khop (bi_attn)."""

    def __init__(self, dim, num_heads=8, use_bi_attn=True):
        super().__init__()
        self.use_bi_attn = bool(use_bi_attn)
        self.joint_from_img = DecLayer2(dim, nhead=num_heads)
        self.joint_norm = nn.LayerNorm(dim)
        if self.use_bi_attn:
            self.img_from_joint = CrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=2.0, layer_scale=1e-2)

    def forward(self, joint_tok, qpos_3d, qpos_2d, mem2d, mpos2d, sample_feat, sample_pos):
        mem = torch.cat([mem2d, sample_feat], dim=1)
        mpos = torch.cat([mpos2d, sample_pos], dim=1)
        joint_tok = self.joint_norm(self.joint_from_img(joint_tok, qpos_3d, qpos_2d, mem, mpos))
        if self.use_bi_attn:
            mem2d = self.img_from_joint(mem2d, mpos2d, joint_tok, qpos_2d)          # key pos = qpos_2d
        return joint_tok, mem2d


class RefineStep2(SFRefineStep):
    """SFRefineStep (HyperGCN sach + r moi tang + cap nhat j3d) nhung tra them part_tok (Head G doc part_tok)."""

    def forward(self, joint_tok, j3d, r_prev=None):
        r, r_use = None, None
        if self.layer_rr:
            rp = r_prev.float().clamp(1e-3, 1.0 - 1e-3)
            logit = torch.log(rp) - torch.log1p(-rp)
            r = torch.sigmoid(logit + self.rr_head(
                torch.cat([self.rr_norm(joint_tok).float(), j3d.detach().float()], dim=-1)))   # (B, 17, 1)
            r_use = r.detach()
        joint_tok, body_tok, part_tok = self.hyper_gcn(joint_tok, j3d.detach(), r=r_use)
        delta = self.delta_3d_head(torch.cat([joint_tok.float(), j3d], dim=-1))
        if self.layer_rr:
            delta = (1.0 - r_use) * delta
        j3d = j3d + delta
        j3d = j3d - j3d[:, 0:1]
        joint_tok = joint_tok + self.geom_feedback(j3d.detach().to(joint_tok.dtype))
        return joint_tok, body_tok, part_tok, j3d, r


class FusedCAU(nn.Module):
    """[mo hinh 1] fused' kieu CAU: z = [joint', anh'@chieu(j3d moi)] -> h = CAU1(z) -> fused' = CAU2([z, h])
    (noi tat kieu concat nhu hinh CAMF). CAU = LayerNorm -> Linear -> ReLU (LN thay BN vi la token)."""

    def __init__(self, dim):
        super().__init__()
        self.cau1 = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.ReLU(inplace=True))
        self.cau2 = nn.Sequential(nn.LayerNorm(3 * dim), nn.Linear(3 * dim, dim), nn.ReLU(inplace=True),
                                  nn.Linear(dim, dim))

    def forward(self, joint_tok, mem2d, xy, h, w):
        B, _, D = mem2d.shape
        grid = mem2d.transpose(1, 2).reshape(B, D, h, w)                             # anh' (64 o) -> luoi h x w
        a = F.grid_sample(grid.float(), xy.float()[:, :, None, :], mode='bilinear', align_corners=False)
        a = a.squeeze(-1).transpose(1, 2).to(joint_tok.dtype)                        # (B, 17, D) anh' tai chieu j3d moi
        z = torch.cat([joint_tok, a], dim=-1)
        return self.cau2(torch.cat([z, self.cau1(z)], dim=-1))                       # (B, 17, D)


# ============================================================================================================
# Head G (dung chung 2 mo hinh)
# ============================================================================================================
class GHead(nn.Module):
    """Head G (03_MODEL_ARCHITECTURE_IDEA.md muc 10G):
      Root   : 5 khop than-hong (j3d) + body_tok than + cam_r -> root_6d.
      Pose   : R_root^T x j3d + huong xuong chuan + body_tok (5) + part_tok (10) -> vposer_z (VPoser giu nguyen).
      Shape  : query doc anh' (do day) + vector xuong 33 so [log ref, 16 ty le, 16 w] (ty le chi, w = min r 2 dau xuong).
      Camera : fit weak-perspective dang dong tu 17 khop mesh sang 2D Refiner (trong so 1 / b^2), KHONG detach
               (+ dcam tu fused' neu co).
      Sua    : n_fix lan: e = J_mesh - j3d (j3d detach) + r -> MLP chung -> (d_root, d_z, d_beta); camera fit lai."""

    def __init__(self, dim, vposer_ckpt='', n_fix=2):
        super().__init__()
        n_bones = len(H36M_BONES)
        self.n_fix = int(n_fix)
        self.register_buffer('bone_p_idx', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('bone_c_idx', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('torso_idx', torch.tensor(TORSO_HIP_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('sym_a', torch.tensor([a for a, _ in BONE_SYM], dtype=torch.long), persistent=False)
        self.register_buffer('sym_b', torch.tensor([b for _, b in BONE_SYM], dtype=torch.long), persistent=False)
        reg_path = os.path.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')
        self.register_buffer('j_h36m', torch.from_numpy(np.load(reg_path).astype(np.float32)), persistent=False)
        self.vposer = VPoserDecoder(vposer_ckpt)

        mean = np.load(SMPL_MEAN_PARAMS)
        self.register_buffer('init_root6d', torch.from_numpy(mean['pose'][:6].astype('float32')).reshape(1, 6))
        self.register_buffer('init_shape', torch.from_numpy(mean['shape'][:].astype('float32')).reshape(1, 10))

        nt = len(TORSO_HIP_IDX)
        # (1) Root
        self.torso_to_root = nn.Sequential(nn.Linear(nt * 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.body0_to_root = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.root_out = nn.Linear(dim, 6)
        # (2) Pose
        self.canon_to_vposer = nn.Sequential(nn.Linear((N_JOINT + n_bones) * 3, dim), nn.LayerNorm(dim), nn.GELU(),
                                             nn.Linear(dim, dim))
        self.body_readout = nn.Sequential(nn.LayerNorm(5 * dim), nn.Linear(5 * dim, dim))
        self.part_readout = nn.Sequential(nn.LayerNorm(10 * dim), nn.Linear(10 * dim, dim))
        self.vposer_out = nn.Linear(dim, VPOSER_DIM)
        # (3) Shape
        self.shape_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.shape_qpos = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.shape_read = CrossAttnBlock(dim, num_heads=8, mlp_ratio=2.0, layer_scale=1e-2)
        self.bone_to_shape = nn.Sequential(nn.Linear(1 + 2 * n_bones, dim), nn.LayerNorm(dim), nn.GELU(),
                                           nn.Linear(dim, dim))
        self.shape_out = nn.Linear(dim, 10)
        # (4) Vong sua theo khung xuong
        self.n_par = 6 + VPOSER_DIM + 10
        self.fix_mlp = nn.Sequential(nn.Linear(N_JOINT * 4 + self.n_par, dim), nn.LayerNorm(dim), nn.GELU(),
                                     nn.Linear(dim, dim), nn.GELU())
        self.fix_out = nn.Linear(dim, self.n_par)
        nn.init.zeros_(self.fix_out.weight)                                          # luc dau khong sua
        nn.init.zeros_(self.fix_out.bias)

        for m in (self.torso_to_root[-1], self.canon_to_vposer[-1], self.bone_to_shape[-1]):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        for m in (self.root_out, self.vposer_out, self.shape_out):                    # luc dau ~ SMPL trung binh, z = 0
            nn.init.normal_(m.weight, std=1e-3)
            nn.init.zeros_(m.bias)

    def bone_vec(self, j3d, r):
        """Vector xuong 33 so [log ref, 16 L / ref, 16 w]: w_b = min(r_cha, r_con), ref = sum w L / sum w,
        cap doi xung lay trung binh theo w (chi bi che muon ty le chi ben kia). j3d, r detach."""
        j = j3d.detach().float()
        rr = r.detach().float()
        L = torch.norm(j[:, self.bone_c_idx] - j[:, self.bone_p_idx], dim=-1)          # (B, 16) met
        w = torch.minimum(rr[:, self.bone_p_idx], rr[:, self.bone_c_idx])              # (B, 16)
        a, b = self.sym_a, self.sym_b
        wab = w[:, a] + w[:, b]
        ls = (w[:, a] * L[:, a] + w[:, b] * L[:, b]) / wab.clamp_min(1e-3)
        ls = torch.where(wab < 1e-3, 0.5 * (L[:, a] + L[:, b]), ls)
        L = L.clone()
        L[:, a] = ls
        L[:, b] = ls
        ws = w.sum(dim=1)
        ref = (w * L).sum(dim=1) / ws.clamp_min(1e-3)
        ref = torch.where(ws < 1e-3, L.mean(dim=1), ref).clamp_min(1e-3)
        return torch.cat([torch.log(ref)[:, None], L / ref[:, None], w], dim=1)      # (B, 33)

    def decode(self, owner, root_6d, vposer_z, shape, ref_xy, w_ref, cam_bbox, is_train, dcam=None):
        """VPoser + SMPL; camera = fit weak-perspective dang dong (khong mang) roi doi sang tinh tien phoi canh.
        Tra (dict output kieu V8Head.smpl_from_aa, j17 mesh root-relative tai pelvis H36M (B, 17, 3))."""
        B = root_6d.shape[0]
        root_aa = rotmat_to_aa_safe(rot6d_to_rotmat(root_6d.float())).reshape(B, 1, 3)
        body_aa = self.vposer(vposer_z)                                              # (B, 23, 3)
        aa = torch.cat([root_aa, body_aa.float()], dim=1)
        aa = torch.cat([aa[:, :22], torch.zeros_like(aa[:, 22:])], dim=1).reshape(B, 72)   # ban tay = 0 (nhu V8Head)
        shape = shape.float()
        mesh0, _ = owner.human_model_layer(aa, shape, torch.zeros(B, 3, device=aa.device, dtype=aa.dtype))
        jc0 = torch.bmm(owner.joint_regressor_t[None].expand(B, -1, -1), mesh0)         # khop SMPL, chua tinh tien
        root0 = jc0[:, owner.human_model.root_joint_idx][:, None]                      # (B, 1, 3) root SMPL
        j17 = torch.einsum('jv,bvc->bjc', self.j_h36m, mesh0)                          # (B, 17, 3) H36M-17

        # Fit weak-perspective trong he camera crop (xoay than quanh root SMPL bang view_rot(-dx, -dy) nhu v10_proj_grad)
        q = j17 - root0
        R_inv = None
        if cam_bbox is not None:
            cb = cam_bbox.float()
            R_inv = view_rot_torch(-cb[:, 0], -cb[:, 1]).to(q.dtype)
            q = torch.einsum('bij,bkj->bki', R_inv, q)
        s, t = wp_fit(q[..., :2], ref_xy.detach(), w_ref)                            # s (B, 1, 1), t (B, 1, 2)
        if dcam is not None:                                                         # [mo hinh 1] sua nho tu fused'
            s = s * torch.exp(dcam[:, 0].float())[:, None, None]
            t = t + dcam[:, None, 1:3].float()
        # x_chuan = f / (W / 2) * X / Z ~ s * X_rel + t  =>  Z_root = (f / (W / 2)) / s, X_root = t / s
        fx = float(cfg.DATASET.focal[0]) / (float(cfg.input_img_shape[1]) / 2.0)
        s0 = s[:, 0, 0]
        root_abs = torch.stack([t[:, 0, 0] / s0, t[:, 0, 1] / s0, fx / s0], dim=-1)[:, None]   # (B, 1, 3)
        trans = (root_abs - root0)[:, 0]                                             # (B, 3) tinh tien SMPL
        mesh_render = mesh0 + trans[:, None]
        jabs = jc0 + trans[:, None]
        x = jabs[..., 0] / (jabs[..., 2] + 1e-4) * cfg.DATASET.focal[0] + cfg.DATASET.princpt[0]
        y = jabs[..., 1] / (jabs[..., 2] + 1e-4) * cfg.DATASET.focal[1] + cfg.DATASET.princpt[1]
        x = x / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        y = y / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
        if is_train and R_inv is not None and owner.proj_grad:
            mesh_det = torch.einsum('bij,bvj->bvi', R_inv, mesh0 - root0) + root_abs   # mesh he camera crop
        else:
            mesh_det = mesh_render
        out = {'joint_proj': torch.stack((x, y), 2), 'joint_cam': jc0 - root0, 'smpl_mesh_cam': mesh0 - root0,
               'smpl_mesh_cam_render': mesh_render, 'smpl_mesh_cam_render_det': mesh_det,
               'smpl_pose': aa, 'smpl_shape': shape, 'cam_param': trans, 'v10_vposer_z': vposer_z}
        return out, j17 - j17[:, 0:1]

    def forward(self, owner, body_tok, part_tok, j3d, mem2d, mpos2d, r, ref_xy, w_ref, cam_r, cam_bbox, is_train,
                dcam=None):
        B = j3d.shape[0]
        j = j3d.float()
        rr = r.float().reshape(B, N_JOINT)

        # (1) Root
        root_h = (self.torso_to_root(j[:, self.torso_idx].flatten(1))
                  + self.body0_to_root(body_tok[:, 0]).float() + cam_r)
        root_6d = self.init_root6d + self.root_out(root_h)                           # (B, 6)
        R = rot6d_to_rotmat(root_6d.float()).reshape(B, 3, 3)                        # KHONG detach

        # (2) Pose: j3d ve he chuan + body_tok + part_tok
        j_c = torch.einsum('bji,bkj->bki', R, j)                                     # R^T j
        bvec = j_c[:, self.bone_c_idx] - j_c[:, self.bone_p_idx]
        bdir = bvec / torch.norm(bvec, dim=-1, keepdim=True).clamp_min(1e-6)
        vz_h = (self.canon_to_vposer(torch.cat([j_c, bdir], dim=1).flatten(1))
                + self.body_readout(body_tok.flatten(1)).float()
                + self.part_readout(part_tok.flatten(1)).float())
        vposer_z = self.vposer_out(vz_h)                                             # (B, 32)

        # (3) Shape: anh' (do day) + vector xuong (ty le chi)
        q = self.shape_q.expand(B, -1, -1).to(mem2d.dtype)
        qp = self.shape_qpos.expand(B, -1, -1).to(mem2d.dtype)
        shape_r = self.shape_read(q, qp, mem2d, mpos2d)[:, 0]
        shape = self.init_shape + self.shape_out(shape_r.float() + self.bone_to_shape(self.bone_vec(j3d, rr)))

        # (4) Camera dang dong + (5) vong sua theo khung xuong
        out, j17 = self.decode(owner, root_6d, vposer_z, shape, ref_xy, w_ref, cam_bbox, is_train, dcam)
        for _ in range(self.n_fix):
            e = (j17 - j3d.detach().float()) * 10.0                                  # (B, 17, 3) dm
            d = self.fix_out(self.fix_mlp(torch.cat([e.flatten(1), rr.detach(), root_6d, vposer_z, shape], dim=1)))
            root_6d = root_6d + d[:, :6]
            vposer_z = vposer_z + d[:, 6:6 + VPOSER_DIM]
            shape = shape + d[:, 6 + VPOSER_DIM:]
            out, j17 = self.decode(owner, root_6d, vposer_z, shape, ref_xy, w_ref, cam_bbox, is_train, dcam)
        return out


# ============================================================================================================
# Mo hinh 2: chon gia thuyet theo chuoi chi bang anh (thay GD1)
# ============================================================================================================
class HypSelect(nn.Module):
    """[hvf_e2e] 5 chuoi chi x K gia thuyet = K*5 token: MLP(toa do chi tuong doi goc chi + lech chieu 2D so Refiner)
    + F16 lay mau tai hinh chieu chi + embedding chi -> cross-attn mem2d -> self-attn giua K gia thuyet cung chi
    -> diem -> softmax theo K -> tron mem -> ghep j3d_0 (chi gan vao goc chi da tron). Diem khoi tao 0 -> j3d_0 = mean.
    r3D (va r2D) doan rieng, giam sat bang loss v10_rr co san (lift_used = j3d_0). Khong loss moi."""
    _sample_keep3d = ReliabilityRouter._sample_keep3d       # cung co che drop3d (keep_s, v11_test_drop3d) voi v11 / SF

    def __init__(self, dim, drop3d_sample=0.2, drop3d_joint=0.1, rr_corrupt_prob=0.3, num_heads=8):
        super().__init__()
        self.drop3d_sample = float(drop3d_sample)
        self.drop3d_joint = float(drop3d_joint)
        self.rr_corrupt_prob = float(rr_corrupt_prob)
        C, P = len(HVF_CHAINS), max(len(c) for c in HVF_CHAINS)
        idx = torch.zeros(C, P, dtype=torch.long)
        msk = torch.zeros(C, P)
        for ci, ch in enumerate(HVF_CHAINS):
            idx[ci, :len(ch)] = torch.tensor(ch)
            msk[ci, :len(ch)] = 1.0
        self.C, self.P = C, P
        self.register_buffer('ch_idx', idx, persistent=False)                       # (C, P)
        self.register_buffer('ch_msk', msk, persistent=False)                       # (C, P)
        self.register_buffer('owner', torch.tensor(HVF_OWNER, dtype=torch.long), persistent=False)

        self.coord_in = nn.Sequential(nn.Linear(P * 5, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.f16_in = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.chain_emb = nn.Embedding(C, dim)
        self.tok_norm = nn.LayerNorm(dim)
        self.read_img = CrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=2.0, layer_scale=1e-1)
        self.cmp_hyp = CrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=2.0, layer_scale=1e-1)
        self.score = nn.Linear(dim, 1)
        nn.init.zeros_(self.score.weight)                                            # luc dau tron deu = mean
        nn.init.zeros_(self.score.bias)
        self.mean_pose = nn.Parameter(torch.zeros(1, N_JOINT, 3))                    # khop mat 3D (drop3d)

        # r3D tu [token chuoi so huu (da tron), std 3 truc, max w chuoi, keep]; r2D tu dac trung 2D khong anh (nhu JRE)
        self.r3d_head = nn.Sequential(nn.Linear(dim + 5, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(),
                                      nn.Linear(dim // 2, 1))
        self.jid16 = nn.Embedding(N_JOINT, 16)
        self.r2d_head = nn.Sequential(nn.Linear(2 + 1 + 2 + 1 + 2 + 16, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(),
                                      nn.Linear(dim // 2, 1))

        # token khop: LN(MLP([j3d_0, r3D, std3]) + joint_id + cam_j + token chuoi so huu)
        self.content = nn.Sequential(nn.Linear(7, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.chain_to_joint = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.joint_id = nn.Embedding(N_JOINT, dim)
        self.init_norm = nn.LayerNorm(dim)

    def forward(self, op_xy, op_mask, lift, hyp, ref_xy, ref_logb, w_ref, cam_j, f16_feat, f16_sampler, mem2d, mpos2d,
                is_train=True, keep_s=None):
        B, K = hyp.shape[0], hyp.shape[1]
        C, P = self.C, self.P
        dev = lift.device
        dtype = mem2d.dtype

        # 1) Augmentation giong SF: lam hong chuoi chi tren hyp + drop3d (keep3d)
        if is_train and self.rr_corrupt_prob > 0.0:
            lift, hyp = _corrupt_hyp_limbs(hyp, self.rr_corrupt_prob)
        keep3d = self._sample_keep3d(B, dev, torch.float32, is_train, keep_s=keep_s)  # (B, 17, 1)
        hyp = hyp.float() * keep3d[:, None]
        lift = lift.float() * keep3d
        std3 = hyp.std(dim=1, unbiased=False) * 10.0                                  # (B, 17, 3)

        # 2) Chieu moi gia thuyet len crop: 1 phep fit weak-perspective tu mean (detach) sang 2D Refiner
        s, t = wp_fit(lift.detach()[..., :2], ref_xy.detach(), w_ref * keep3d[..., 0] + 1e-6)
        xy_h = (s[:, None] * hyp[..., :2] + t[:, None]).clamp(-1.0 + 1e-4, 1.0 - 1e-4)   # (B, K, 17, 2)

        # 3) Token (gia thuyet k, chuoi c): toa do chi tuong doi goc chi + lech chieu 2D so Refiner
        m = self.ch_msk[None, None, :, :, None]                                       # (1, 1, C, P, 1)
        hc = hyp[:, :, self.ch_idx]                                                   # (B, K, C, P, 3)
        rel = (hc - hc[:, :, :, 0:1]) * m
        d2 = (xy_h[:, :, self.ch_idx] - ref_xy.float()[:, None, self.ch_idx]) * m * 10.0   # (B, K, C, P, 2)
        tok = self.coord_in(torch.cat([rel, d2], dim=-1).flatten(-2))                 # (B, K, C, D)
        f16s, _ = f16_sampler(f16_feat, ((xy_h.reshape(B, K * N_JOINT, 2) + 1.0) * 0.5))
        f16s = f16s.reshape(B, K, N_JOINT, -1).float()[:, :, self.ch_idx]             # (B, K, C, P, D)
        f16c = (f16s * m).sum(3) / m.sum(3).clamp_min(1.0)                           # (B, K, C, D) TB theo chuoi
        tok = self.tok_norm(tok + self.f16_in(f16c) + self.chain_emb.weight[None, None]).to(dtype)

        # 4) Doc anh (mem2d) roi so sanh K gia thuyet cung chuoi
        cpos = self.chain_emb.weight[None, None].expand(B, K, -1, -1).reshape(B, K * C, -1).to(dtype)
        tok = self.read_img(tok.reshape(B, K * C, -1), cpos, mem2d, mpos2d).reshape(B, K, C, -1)
        tc = tok.permute(0, 2, 1, 3).reshape(B * C, K, -1)                            # (B*C, K, D)
        zpos = torch.zeros_like(tc)
        tc = self.cmp_hyp(tc, zpos, tc, zpos).reshape(B, C, K, -1)

        # 5) Diem -> softmax theo K -> tron mem theo chuoi -> ghep j3d_0
        wsel = torch.softmax(self.score(tc).squeeze(-1).float(), dim=-1)             # (B, C, K)
        j_torso = torch.einsum('bk,bkjc->bjc', wsel[:, 0], hyp)                       # than: tron toan khop (goc = 0)
        j3d = j_torso.clone()
        for ci, ch in enumerate(HVF_CHAINS[1:], start=1):
            base, rest = ch[0], list(ch[1:])
            relk = hyp[:, :, rest] - hyp[:, :, base:base + 1]                         # (B, K, n, 3)
            j3d[:, rest] = j_torso[:, base:base + 1] + torch.einsum('bk,bknc->bnc', wsel[:, ci], relk)
        j3d = keep3d * j3d + (1.0 - keep3d) * self.mean_pose
        j3d_0 = j3d - j3d[:, 0:1]                                                     # (B, 17, 3) met

        # 6) r3D / r2D
        chain_tok = torch.einsum('bck,bckd->bcd', wsel.to(tc.dtype), tc)               # (B, C, D) token chuoi da tron
        jt_chain = chain_tok[:, self.owner]                                           # (B, 17, D)
        wmax = wsel.max(dim=-1).values[:, self.owner][..., None]                     # (B, 17, 1)
        r3d = torch.sigmoid(self.r3d_head(torch.cat([jt_chain.float(), std3, wmax, keep3d], dim=-1)))
        vis = (op_mask > 0).float()
        xy_det = op_xy.float() * vis
        diff_2d = (xy_det - ref_xy.float()) * vis
        r2d_in = torch.cat([xy_det, op_mask.float(), ref_xy.float(), ref_logb.float()[..., None], diff_2d,
                            self.jid16.weight[None].expand(B, -1, -1)], dim=-1)
        r2d = torch.sigmoid(self.r2d_head(r2d_in))
        jre_pred = torch.cat([r3d, r2d], dim=-1)                                      # (B, 17, 2)
        w3d = keep3d * r3d.detach()

        # 7) Token khop khoi tao (dung lai token chuoi da doc anh)
        joint_tok = self.init_norm(
            self.content(torch.cat([j3d_0, w3d, std3 * keep3d], dim=-1)).to(dtype)
            + self.chain_to_joint(jt_chain) + self.joint_id.weight[None].to(dtype) + cam_j
        )
        aux = {'jre_pred': jre_pred, 'lift_used': j3d_0, 'keep3d': keep3d, 'xy_det': xy_det, 'vis': vis,
               'w3d': w3d, 'hvf_w': wsel}
        return j3d_0, joint_tok, aux


# ============================================================================================================
# Mang chinh (2 mo hinh)
# ============================================================================================================
class SF2Head(nn.Module):
    encode_image = V11Head.encode_image
    project = SFHead.project
    qpos3d = SFHead.qpos3d

    def __init__(self, mode, dim=256, n_enc=3, n_dec=4, img_ch=2048, f16_ch=1024, vposer_ckpt='',
                 use_cam_bbox=True, proj_grad=True, use_bi_attn=True, drop3d_sample=0.2, drop3d_joint=0.1,
                 rr_corrupt_prob=0.3, n_gcn=2, gcn_mode='plain', layer_rr=False, fused_cam=False, n_fix=2):
        super().__init__()
        assert mode in ('sf2', 'hvf'), mode
        self.mode = mode
        self.dim = int(dim)
        self.n_dec = int(n_dec)
        self.use_cam_bbox = bool(use_cam_bbox)
        self.proj_grad = bool(proj_grad)

        self.img_proj = nn.Conv2d(img_ch, dim, 1)
        self.img_enc = nn.ModuleList([EncLayer(dim) for _ in range(int(n_enc))])
        self.f16_proj = nn.Conv2d(f16_ch, dim, 1)
        self.f16_sampler = F16Sampler(dim)
        self.cam_embed = CLIFFCamEmbed(dim) if self.use_cam_bbox else None

        if mode == 'sf2':
            self.stage1 = SkeletonFirst(dim, drop3d_sample=drop3d_sample, drop3d_joint=drop3d_joint,
                                        rr_corrupt_prob=rr_corrupt_prob, n_gcn=n_gcn, gcn_mode=gcn_mode)
        else:
            self.stage1 = HypSelect(dim, drop3d_sample=drop3d_sample, drop3d_joint=drop3d_joint,
                                    rr_corrupt_prob=rr_corrupt_prob)

        self.joint_qpos = nn.Embedding(N_JOINT, dim)
        self.pos3d_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.fusion_blocks = nn.ModuleList([JointFusionBlock(dim, use_bi_attn=use_bi_attn) for _ in range(self.n_dec)])
        self.refine_steps = nn.ModuleList([RefineStep2(dim, layer_rr=layer_rr) for _ in range(self.n_dec)])
        self.fused = None
        if fused_cam:
            assert mode == 'sf2', "sf2_fused_cam chi dung cho mo hinh 1 (sf2_e2e)"
            self.fused = FusedCAU(dim)
            self.dcam_head = nn.Linear(dim, 3)                                       # (d log s, d tx, d ty)
            nn.init.zeros_(self.dcam_head.weight)
            nn.init.zeros_(self.dcam_head.bias)

        self.head = GHead(dim, vposer_ckpt=vposer_ckpt, n_fix=n_fix)
        self.vposer = self.head.vposer

        for m in list(self.img_enc) + [b.joint_from_img for b in self.fusion_blocks]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

        from utils.smpl import SMPL as SMPLModel
        self.human_model = SMPLModel()
        self.human_model_layer = self.human_model.layer['neutral']
        self.register_buffer('joint_regressor_t', torch.from_numpy(self.human_model.joint_regressor).float())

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
        w_ref = 1.0 / torch.exp(ref_logb.float()).clamp_min(0.25) ** 2              # (B, 17) nhu SF

        # Buoc 1: GD1 Skeleton-First (mo hinh 1) | chon gia thuyet theo chuoi chi (mo hinh 2)
        if self.mode == 'sf2':
            j3d_init, joint_tok, aux = self.stage1(op_xy, op_mask, lift, hyp, ref_xy, ref_logb, cam_j,
                                                   is_train=is_train, keep_s=keep_s)
        else:
            j3d_init, joint_tok, aux = self.stage1(op_xy, op_mask, lift, hyp, ref_xy, ref_logb, w_ref, cam_j,
                                                   f16_feat, self.f16_sampler, mem2d, mpos2d,
                                                   is_train=is_train, keep_s=keep_s)

        # Buoc 2: L tang [fusion chi khop <-> anh | HyperGCN + r + cap nhat j3d] (+ fused' mo hinh 1) -> Head G
        j3d = j3d_init
        r_cur = aux['w3d']
        xy, _ = self.project(j3d, ref_xy, w_ref)
        rp_xys = [xy]
        j17_layers, hist = [], []
        rr_layers, rr_j3d_in = [], []
        result = None
        for i in range(self.n_dec):
            sample_feat, sample_pos = self.f16_sampler(f16_feat, (xy + 1.0) * 0.5)  # F16 tai chieu_2D(j3d)
            qpos_2d = sine_pos_pts(xy, D, h, w).to(joint_tok.dtype)
            joint_tok, mem2d = self.fusion_blocks[i](joint_tok, self.qpos3d(j3d), qpos_2d, mem2d, mpos2d,
                                                     sample_feat, sample_pos)
            j3d_in = j3d
            joint_tok, body_tok, part_tok, j3d, r_new = self.refine_steps[i](joint_tok, j3d, r_cur)
            if r_new is not None:
                rr_layers.append(r_new[..., 0])
                rr_j3d_in.append(j3d_in.detach())
                r_cur = r_new.detach()
            j17_layers.append(j3d)
            xy, _ = self.project(j3d, ref_xy, w_ref)
            rp_xys.append(xy)
            last = (i == self.n_dec - 1)
            if last or is_train:
                dcam = None
                if self.fused is not None:
                    dcam = self.dcam_head(self.fused(joint_tok, mem2d, xy, h, w).mean(dim=1)).float()
                out_i = self.head(self, body_tok, part_tok, j3d, mem2d, mpos2d, r_cur, ref_xy, w_ref, cam_r,
                                  cam_bbox, is_train, dcam=dcam)
                if last:
                    result = out_i
                else:
                    hist.append(out_i)

        result['refine_history'] = hist if is_train else []
        result['ctx_3d'] = j17_layers[-1]
        result['privileged_3d'] = j17_layers[-1]
        result['lifted_joints_3d'] = lift.detach()
        result['feat_joint'] = joint_tok
        result['feat_global'] = joint_tok.mean(dim=1)
        result['sf_j3d_init'] = j3d_init
        result['sf_j3d_layers'] = j17_layers
        if 'hvf_w' in aux:
            result['hvf_w'] = aux['hvf_w']
        if is_train:
            result['v9_rp_xy'] = torch.stack(rp_xys[1:], dim=1)                      # (B, L, 17, 2), khong grad
            result['v9_rp_ref'] = rp_xys[0].detach()
            result['v10_j17_layers'] = [j3d_init] + j17_layers                       # j3d_init o slot j3d_vis0
            result['v10_jre_pred'] = aux['jre_pred']
            result['v10_lift_used'] = aux['lift_used'].detach()
            result['v10_keep3d'] = aux['keep3d'].detach()
            result['v10_op_xy'] = aux['xy_det'].detach()
            result['v10_op_vis'] = aux['vis'].detach()
            result['v10_w3d'] = aux['w3d'].detach()
            if rr_layers:
                result['sf_rr_layers'] = torch.stack(rr_layers, dim=1)
                result['sf_rr_j3d_in'] = torch.stack(rr_j3d_in, dim=1)
        return result


class SF2Net(nn.Module):
    """Vo boc: Backbone ResNet-50 + Refiner2D / ImgLifter dong bang (giong V11Net / SFNet) + SF2Head (mode 'sf2' | 'hvf')."""
    lift = V11Net.lift
    forward = V11Net.forward

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.smpl_model.vposer.eval()
        self.img_lifter.eval()
        self.refiner2d.eval()
        return self

    def __init__(self, mode):
        super().__init__()
        self.mode = 'v11'                # dung chung nhanh nap checkpoint V8..V12 trong base.py
        self.backbone = ResNetBackbone(cfg.MODEL.resnet_type)
        self.backbone.enable_heatmap_fusion(N_JOINT)
        bb_src = cfg.MODEL.get('backbone_pretrained', '')
        if bb_src:
            self.backbone.load_pretrained(
                bb_src, spin_checkpoint=cfg.MODEL.get('spin_checkpoint',
                                                      'data_final/base_data/spin_model_checkpoint.pth.tar'),
                pose2d_checkpoint=cfg.MODEL.get('pose2d_checkpoint', ''))
        else:
            print('[CANH BAO] SF2: backbone KHONG nap pretrain -> dac trung anh ngau nhien.')

        from utils.img_lifter_tools import load_img_lifter, load_frozen_refiner
        assert cfg.MODEL.imglift_checkpoint, 'FuseKin SF2 / HVF can MODEL.imglift_checkpoint'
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
        self.smpl_model = SF2Head(
            mode,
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
            gcn_mode=str(cfg.MODEL.get('sf_gcn_mode', 'plain')),
            layer_rr=bool(cfg.MODEL.get('sf_layer_rr', False)),
            fused_cam=bool(cfg.MODEL.get('sf2_fused_cam', False)),
            n_fix=int(cfg.MODEL.get('sf2_fix_iters', 0)),
        )
        n_par = sum(p.numel() for p in self.smpl_model.parameters() if p.requires_grad) / 1e6
        print(f'===> FuseKin {"SF2 (mo hinh 1)" if mode == "sf2" else "HVF (mo hinh 2)"}: dim {cfg.MODEL.v11_dim} | '
              f'dec {cfg.MODEL.v11_dec_layers} | gcn {cfg.MODEL.get("sf_gcn_mode", "plain")} | '
              f'layer_rr {cfg.MODEL.get("sf_layer_rr", False)} | fused_cam {cfg.MODEL.get("sf2_fused_cam", False)} | '
              f'fix_iters {cfg.MODEL.get("sf2_fix_iters", 0)} | head train {n_par:.2f}M | lifter {cfg.MODEL.imglift_checkpoint}')
