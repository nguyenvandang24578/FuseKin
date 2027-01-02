"""
lib/models/fusekin_if.py -- FuseKin IF-Gate (2026-12-25, nguoi dung duyet):
  Image-First + Occlusion-Gated 3D Skeleton Prior + 4-tang Cascade SMPL Decoder.
  Dao nguoc luong Skeleton-First cu (khong con neo cung j3d_init = lift va khong con tach 2 the gioi ctx vs mesh):
    1) Nhanh anh: ResNet-50 SimpleBaseline (+ heat_fuse) -> img_enc (3 EncLayer tren 8x8) -> CCFF (N8, N16, N32)
       -> FrontSurfHead tren N16 du doan V_own (nguoi dich vs vat che), D_front (do sau mat truoc), P_part (15 lop).
    2) OcclusionGatedPrior:
       - Khoi tao tok_img truc tiep tu N16 tai diem 2D da loc (ref_xy / op_xy) + bang chung be mat lo ro co cong V_own.
       - Dieu che prior 3D (lift + huong xuong + do bat dinh std3 tu diffusion lifter) theo tung khop bang cong
         g_j = keep3d * sigmoid(MLP([V_own, P_match, z_lift - D_front, std3, r3D, r2D, ref_conf, vis])).
       - Khop lo ro -> anh quyet dinh chinh (khong bi LIFT-PA kem ghim tran); khop khuat & lifter tu tin -> muon prior 3D.
    3) 4 tang Cascade SMPL Decoder:
       - Moi tang: [smpl_tok (3) | joint_tok (17)] self-attn + cross-attn doc CA N8 (64 o) lan N16/N32 (33 diem: 17 khop
         + 16 trung diem xuong) -> CleanHyperGCNLayer (17 khop <-> 5 chuoi chi body_tok) -> cap nhat cong don
         (R_root @ dR, vposer_z + dz, shape + dshape, cam + dcam) -> VPoser dong bang + SMPL.
       - Diem chieu 2D lay mau N16/N32 o tang i+1 lay truc tiep tu khop H36M-17 cua chinh mesh SMPL tang i (he crop).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import cfg
from models.ARTS import make_heatmaps
from models.backbones.resnet import ResNetBackbone
from models.fusekin_sf import (
    CCFF, CleanHyperGCNLayer, FrontSurfHead, N_SURF_PARTS, SFFusionBlock,
    build_smpl_vert_part_id, sine_pos_pts, wp_fit,
)
from models.fusekin_v8 import EncLayer, V8Head, rot6d_to_rotmat, sine_pos_2d
from models.fusekin_v10 import (
    N_JOINT, N_SMPL_TOK, SMPL_MEAN_PARAMS, V10Head, VPOSER_DIM, VPoserDecoder,
    _corrupt_hyp_limbs, _wp_reproj_residual, view_rot_torch,
)
from models.fusekin_v11 import (
    CLIFFCamEmbed, F16Sampler, ReliabilityRouter, TORSO_HIP_IDX, V11Head, V11Net,
    _batch_occ_paste, _lift_depth_noise, _lift_depth_noise_all,
)
from models.hybrik_smpl import rotmat_to_aa_safe
from models.img_lifter import H36M_BONES

# Moi khop H36M-17 (0..16) khop voi cac lop bo phan giai phau (1..14) tren ban do P_part cua FrontSurfHead:
#   0 Pelvis, 1 RHip, 2 RKnee, 3 RAnkle, 4 LHip, 5 LKnee, 6 LAnkle, 7 Torso, 8 Neck, 9 Nose, 10 Head,
#   11 LShoulder, 12 LElbow, 13 LWrist, 14 RShoulder, 15 RElbow, 16 RWrist
H36M_JOINT_PARTS = (
    (1,), (1, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (1,),
    (1, 2), (2,), (2,), (1, 9), (9, 10), (10, 11), (1, 12), (12, 13), (13, 14),
)


def build_joint_part_mask():
    """Ma tran nhi phan (17, 15): hang khop j bat 1.0 o cac lop bo phan thuoc khop j."""
    m = torch.zeros(N_JOINT, N_SURF_PARTS, dtype=torch.float32)
    for j, pids in enumerate(H36M_JOINT_PARTS):
        for pid in pids:
            m[j, pid] = 1.0
    return m


class OcclusionGatedPrior(nn.Module):
    """Khoi tao joint_tok theo huong Image-First va bom 3D Skeleton Prior mem qua cong che khuat g_j in [0, 1]."""
    _sample_keep3d = ReliabilityRouter._sample_keep3d

    def __init__(self, dim, drop3d_sample=0.35, drop3d_joint=0.15, rr_corrupt_prob=0.3, surf_evid=True):
        super().__init__()
        self.drop3d_sample = float(drop3d_sample)
        self.drop3d_joint = float(drop3d_joint)
        self.rr_corrupt_prob = float(rr_corrupt_prob)
        self.surf_evid = bool(surf_evid)

        par = [0] * N_JOINT
        has_par = [0.0] * N_JOINT
        for pa, ch in H36M_BONES:
            par[ch] = pa
            has_par[ch] = 1.0
        self.register_buffer('par17', torch.tensor(par, dtype=torch.long), persistent=False)
        self.register_buffer('has_par17', torch.tensor(has_par, dtype=torch.float32).reshape(1, N_JOINT, 1),
                             persistent=False)
        self.register_buffer('joint_part_mask', build_joint_part_mask(), persistent=False)

        # JRE cham (r3D, r2D) giu cung 15+16 dac trung nhu SF de tuong thich _v10_jre_loss
        self.jre_jid = nn.Embedding(N_JOINT, 16)
        self.jre_head = nn.Sequential(
            nn.Linear(15 + 16, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, 2),
        )

        # Nhanh anh + 2D (truc chinh): [xy0(2), ref_conf(1), xy_det(2), vis(1), r2d(1)] = 7 chieu
        self.emb2d = nn.Sequential(
            nn.Linear(7, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim),
        )
        if self.surf_evid:
            self.surf_mlp = nn.Sequential(
                nn.Linear(2 + 1 + N_SURF_PARTS, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
            )
            nn.init.normal_(self.surf_mlp[-1].weight, std=0.02)
            nn.init.zeros_(self.surf_mlp[-1].bias)
        self.joint_id = nn.Embedding(N_JOINT, dim)

        # Nhanh prior 3D tu diffusion lifter: [lift_crop(3), lift_cam(3), bdir_crop(3), std3(3)] = 12 chieu
        self.prior3d_mlp = nn.Sequential(
            nn.Linear(12, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim),
        )
        nn.init.normal_(self.prior3d_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.prior3d_mlp[-1].bias)

        # Cong che khuat g_j: [v_own(1), p_match(1), dz_surf(1), std3(3), r3d(1), r2d(1), ref_conf(1), vis(1), keep3d(1)] + id(16) = 27
        self.gate_jid = nn.Embedding(N_JOINT, 16)
        self.gate_mlp = nn.Sequential(
            nn.Linear(11 + 16, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.02)
        nn.init.constant_(self.gate_mlp[-1].bias, -0.5)   # khoi tao g ~ 0.38: anh dan dat, xuong ho tro mem

        self.init_norm = nn.LayerNorm(dim)

    def forward(self, f16_feat, sampler, front_cat, op_xy, op_mask, lift, hyp, ref_xy, ref_logb,
                cam_bbox, cam_j, is_train=True, keep_s=None, std3_ext=None):
        B = lift.shape[0]
        dev = lift.device

        # 1) Augmentation lam hong chuoi chi tren hyp + drop3d
        if is_train and self.rr_corrupt_prob > 0.0:
            lift, hyp = _corrupt_hyp_limbs(hyp, self.rr_corrupt_prob)
        keep3d = self._sample_keep3d(B, dev, torch.float32, is_train, keep_s=keep_s)     # (B, 17, 1)
        if std3_ext is not None:
            std3 = std3_ext.float()
        else:
            std3 = hyp.float().std(dim=1, unbiased=False) * 10.0                          # (B, 17, 3)

        # 2) Cham (r3D, r2D)
        vis = (op_mask > 0).float()                                                       # (B, 17, 1)
        xy_det = op_xy.float() * vis                                                      # (B, 17, 2)
        feat_lift = torch.cat([lift.float(), std3, ref_xy.float(), ref_logb.float()[..., None]], dim=-1)
        diff_2d = ((xy_det - ref_xy.float()) * vis) * keep3d
        reproj = _wp_reproj_residual(lift, ref_xy, ref_logb, keep3d).float() * 10.0 * keep3d
        jre_in = torch.cat([xy_det, op_mask.float(), feat_lift * keep3d, diff_2d, reproj,
                            self.jre_jid.weight[None].expand(B, -1, -1)], dim=-1)
        jre_pred = torch.sigmoid(self.jre_head(jre_in))                                   # (B, 17, 2)
        r3d = jre_pred[..., 0:1].detach()
        r2d = jre_pred[..., 1:2].detach()
        w3d = keep3d * r3d

        # 3) Neo 2D ban dau & lay mau truc tiep N16 (Image-First)
        ref_conf = torch.exp(-ref_logb.float().clamp_min(0.0))[..., None]                 # (B, 17, 1)
        alpha_2d = vis * r2d
        xy0 = (alpha_2d * xy_det + (1.0 - alpha_2d) * ref_xy.float()).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        uv0 = ((xy0 + 1.0) * 0.5).clamp(1e-4, 1.0 - 1e-4)
        img_j, _ = sampler(f16_feat, uv0)                                                 # (B, 17, D)
        e2d = self.emb2d(torch.cat([xy0, ref_conf, xy_det, vis, r2d], dim=-1))            # (B, 17, D)

        # 4) Xoay lift ve he camera crop de doi chieu truc tiep voi D_front tren N16
        lift_f = lift.float() - lift[:, 0:1].float()
        if cam_bbox is not None:
            cb = cam_bbox.float()
            r_inv = view_rot_torch(-cb[:, 0], -cb[:, 1])
            lift_crop = torch.einsum('bij,bkj->bki', r_inv, lift_f)
        else:
            lift_crop = lift_f

        if front_cat is not None:
            fc = F.grid_sample(front_cat, xy0[:, :, None, :], mode='bilinear', align_corners=False)
            fc = fc.squeeze(-1).transpose(1, 2)                                           # (B, 17, 17)
            v_own_j = fc[..., 0:1].clamp(0.0, 1.0)
            d_front_j = fc[..., 1:2].clamp(-1.5, 1.5)
            p_part_j = fc[..., 2:]
            p_match_j = (p_part_j * self.joint_part_mask[None]).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        else:
            v_own_j = xy0.new_ones(B, N_JOINT, 1)
            d_front_j = lift_crop[..., 2:3]
            p_part_j = xy0.new_zeros(B, N_JOINT, N_SURF_PARTS)
            p_match_j = v_own_j

        surf_tok = 0.0
        if self.surf_evid:
            surf_tok = v_own_j * self.surf_mlp(torch.cat([xy0, d_front_j, p_part_j], dim=-1))

        # 5) Token prior 3D & cong che khuat g_j
        bvec = lift_crop - lift_crop[:, self.par17]
        bdir = (bvec / torch.norm(bvec, dim=-1, keepdim=True).clamp_min(1e-6)) * self.has_par17
        tok_3d = self.prior3d_mlp(torch.cat([lift_crop, lift_f, bdir, std3], dim=-1)) * keep3d

        dz_surf = ((lift_crop[..., 2:3] - d_front_j) * keep3d).clamp(-1.0, 1.0)
        gate_in = torch.cat([
            v_own_j, p_match_j, dz_surf, std3 * keep3d, r3d * keep3d, r2d,
            ref_conf, vis, keep3d, self.gate_jid.weight[None].expand(B, -1, -1),
        ], dim=-1)
        g_raw = torch.sigmoid(self.gate_mlp(gate_in))                                     # (B, 17, 1)
        g = keep3d * g_raw

        cam_jf = cam_j.float() if torch.is_tensor(cam_j) else 0.0
        tok_img = img_j.float() + e2d + surf_tok + self.joint_id.weight[None] + cam_jf
        joint_tok = self.init_norm(tok_img + g * tok_3d).to(f16_feat.dtype)               # (B, 17, D)

        with torch.no_grad():
            k_sum = keep3d.sum().clamp_min(1.0)
            m_vis = ((v_own_j > 0.5).float() * keep3d)
            m_occ = ((v_own_j <= 0.5).float() * keep3d)
            g_det = g.detach()
            gate_stats = {
                'if_gate_mean': float((g_det * keep3d).sum().item() / k_sum.item()),
                'if_gate_vis': float((g_det * m_vis).sum().item() / m_vis.sum().clamp_min(1.0).item()),
                'if_gate_occ': float((g_det * m_occ).sum().item() / m_occ.sum().clamp_min(1.0).item()),
            }

        aux = {
            'jre_pred': jre_pred,
            'lift_used': lift,
            'lift_crop': lift_crop,
            'std3': std3,
            'g': g,
            'keep3d': keep3d,
            'xy_det': xy_det,
            'vis': vis,
            'w3d': w3d,
            'gate_stats': gate_stats,
        }
        return joint_tok, xy0, aux


class ImageFirstInit(nn.Module):
    """[if_internal_j3d] Khoi tao joint_tok thuan Image-First (khong can ImgLifter 3D roi va khong can JRE):
    ket hop xy_det & ref_xy -> lay mau N16 + emb2d + bang chung be mat FrontSurfHead + joint_id + cam_j."""

    def __init__(self, dim, surf_evid=True):
        super().__init__()
        self.surf_evid = bool(surf_evid)
        self.blend_jid = nn.Embedding(N_JOINT, 16)
        # Tron mem xy_det va ref_xy khi vis=1: [xy_det(2), ref_xy(2), diff_2d(2), ref_conf(1), op_mask(1), jid(16)] = 24
        self.blend2d = nn.Sequential(
            nn.Linear(8 + 16, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, 1),
        )
        nn.init.normal_(self.blend2d[-1].weight, std=0.02)
        nn.init.zeros_(self.blend2d[-1].bias)

        # Nhanh 2D: [xy0(2), ref_xy(2), ref_conf(1), xy_det(2), vis(1), diff_2d(2)] = 10 chieu
        self.emb2d = nn.Sequential(
            nn.Linear(10, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim),
        )
        if self.surf_evid:
            self.surf_mlp = nn.Sequential(
                nn.Linear(2 + 1 + N_SURF_PARTS, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
            )
            nn.init.normal_(self.surf_mlp[-1].weight, std=0.02)
            nn.init.zeros_(self.surf_mlp[-1].bias)
        self.joint_id = nn.Embedding(N_JOINT, dim)
        self.init_norm = nn.LayerNorm(dim)

    def forward(self, f16_feat, sampler, front_cat, op_xy, op_mask, ref_xy, ref_logb, cam_j):
        B = f16_feat.shape[0]
        vis = (op_mask > 0).float()                                                       # (B, 17, 1)
        xy_det = op_xy.float() * vis                                                      # (B, 17, 2)
        ref_f = ref_xy.float()                                                            # (B, 17, 2)
        ref_conf = torch.exp(-ref_logb.float().clamp_min(0.0))[..., None]                 # (B, 17, 1)
        diff_2d = (xy_det - ref_f) * vis                                                  # (B, 17, 2)

        b_in = torch.cat([xy_det, ref_f, diff_2d, ref_conf, op_mask.float(),
                          self.blend_jid.weight[None].expand(B, -1, -1)], dim=-1)
        alpha_2d = vis * torch.sigmoid(self.blend2d(b_in))                                # vis=0 -> 100% ref_xy
        xy0 = (alpha_2d * xy_det + (1.0 - alpha_2d) * ref_f).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        uv0 = ((xy0 + 1.0) * 0.5).clamp(1e-4, 1.0 - 1e-4)
        img_j, _ = sampler(f16_feat, uv0)                                                 # (B, 17, D)
        e2d = self.emb2d(torch.cat([xy0, ref_f, ref_conf, xy_det, vis, diff_2d], dim=-1))

        surf_tok = 0.0
        if self.surf_evid and front_cat is not None:
            fc = F.grid_sample(front_cat, xy0[:, :, None, :], mode='bilinear', align_corners=False)
            fc = fc.squeeze(-1).transpose(1, 2)
            v_own_j = fc[..., 0:1].clamp(0.0, 1.0)
            d_front_j = fc[..., 1:2].clamp(-1.5, 1.5)
            p_part_j = fc[..., 2:]
            surf_tok = v_own_j * self.surf_mlp(torch.cat([xy0, d_front_j, p_part_j], dim=-1))

        cam_jf = cam_j.float() if torch.is_tensor(cam_j) else 0.0
        tok_img = img_j.float() + e2d + surf_tok + self.joint_id.weight[None] + cam_jf
        joint_tok = self.init_norm(tok_img).to(f16_feat.dtype)
        return joint_tok, xy0


class InternalJ3DHead(nn.Module):
    """[if_internal_j3d] Du doan 17 khop 3D noi bo o moi tang L0..L3 (khong dung 3D Volume):
      - (x_j, y_j) lien tuc (phan du quanh j17_prev[..., :2].detach()), Pelvis = 0.
      - Phan bo do sau 1D z_logits (B, 17, zbins) tren [-zrange, +zrange] met -> z_exp va do bat dinh z_std.
      - Tu J17_pred tinh 16 huong xuong don vi bdir va 16 do dai xuong blen, bom co gradient vao h_root, h_pose, h_shape."""

    def __init__(self, dim, n_dec=4, zbins=64, zrange=1.0):
        super().__init__()
        self.dim = int(dim)
        self.n_dec = int(n_dec)
        self.zbins = int(zbins)
        self.zrange = float(zrange)
        self.register_buffer('centers', torch.linspace(-self.zrange, self.zrange, self.zbins), persistent=False)
        self.register_buffer('rd_p', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('rd_c', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)
        non_root = torch.ones(1, N_JOINT, 1, dtype=torch.float32)
        non_root[:, 0, :] = 0.0
        self.register_buffer('non_root', non_root, persistent=False)

        self.xy_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, 2)) for _ in range(self.n_dec)
        ])
        self.z_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, self.zbins)) for _ in range(self.n_dec)
        ])
        for h_xy in self.xy_heads:
            nn.init.normal_(h_xy[-1].weight, std=1e-2)
            nn.init.zeros_(h_xy[-1].bias)
        for h_z in self.z_heads:
            nn.init.normal_(h_z[-1].weight, std=1e-2)
            nn.init.zeros_(h_z[-1].bias)

        in_pose3d = N_JOINT * 3 + N_JOINT + len(H36M_BONES) * 3   # 51 + 17 + 48 = 116
        in_blen = len(H36M_BONES)                                 # 16
        self.j3d_to_pose = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(in_pose3d), nn.Linear(in_pose3d, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(self.n_dec)
        ])
        self.j3d_to_root = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(in_pose3d), nn.Linear(in_pose3d, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(self.n_dec)
        ])
        self.blen_to_shape = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(in_blen), nn.Linear(in_blen, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
            for _ in range(self.n_dec)
        ])
        for group in (self.j3d_to_pose, self.j3d_to_root, self.blen_to_shape):
            for mod in group:
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)

    def step(self, i, joint_tok, j17_prev):
        jt = joint_tok.float()
        xy_i = (j17_prev[..., :2].detach().float() + self.xy_heads[i](jt)) * self.non_root
        z_logits = self.z_heads[i](jt)                                                    # (B, 17, zbins)
        p_z = F.softmax(z_logits, dim=-1)
        z_exp = (p_z * self.centers[None, None, :]).sum(dim=-1, keepdim=True)             # (B, 17, 1)
        z_var = (p_z * (self.centers[None, None, :] - z_exp) ** 2).sum(dim=-1, keepdim=True)
        z_std = torch.sqrt(z_var.clamp_min(1e-6)) * self.non_root                         # (B, 17, 1), Pelvis = 0
        j3d_pred = torch.cat([xy_i, z_exp * self.non_root], dim=-1)                       # (B, 17, 3), Pelvis = (0,0,0)

        bvec = j3d_pred[:, self.rd_c] - j3d_pred[:, self.rd_p]                            # (B, 16, 3)
        blen = torch.sqrt((bvec ** 2).sum(dim=-1, keepdim=True) + 1e-8)                   # (B, 16, 1)
        bdir = bvec / blen                                                                # (B, 16, 3)

        feat_pose = torch.cat([j3d_pred.flatten(1), z_std.flatten(1), bdir.flatten(1)], dim=-1)
        d_pose = self.j3d_to_pose[i](feat_pose)
        d_root = self.j3d_to_root[i](feat_pose)
        d_shape = self.blen_to_shape[i](blen.flatten(1))
        return j3d_pred, z_logits, z_std, d_root, d_pose, d_shape


class LiftGeom4Injector(nn.Module):
    """[if_lift_geom4] Bom hinh hoc xuong 3D cua lifter roi (lift_crop, std3, bdir, blen, g)
    co cong keep3d vao h_root / h_pose / h_shape o ca 4 tang L0..L3 (khoi tao zero-init)."""

    def __init__(self, dim, n_dec=4):
        super().__init__()
        self.dim = int(dim)
        self.n_dec = int(n_dec)
        self.register_buffer('rd_p', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('rd_c', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)

        in_pose = N_JOINT * 3 + N_JOINT * 3 + len(H36M_BONES) * 3 + N_JOINT   # 51 + 51 + 48 + 17 = 167
        in_blen = len(H36M_BONES)                                             # 16
        self.to_root = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(in_pose), nn.Linear(in_pose, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(self.n_dec)
        ])
        self.to_pose = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(in_pose), nn.Linear(in_pose, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(self.n_dec)
        ])
        self.to_shape = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(in_blen), nn.Linear(in_blen, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim))
            for _ in range(self.n_dec)
        ])
        for group in (self.to_root, self.to_pose, self.to_shape):
            for mod in group:
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)

    def prepare(self, lift_crop, std3, g, keep3d):
        k = keep3d.float()
        lc = lift_crop.float() * k
        st = std3.float() * k
        gf = g.float() * k
        bvec = lift_crop.float()[:, self.rd_c] - lift_crop.float()[:, self.rd_p]
        blen = torch.sqrt((bvec ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        bdir = (bvec / blen) * (k[:, self.rd_c] * k[:, self.rd_p])
        blen_k = blen * (k[:, self.rd_c] * k[:, self.rd_p])
        feat_pose = torch.cat([lc.flatten(1), st.flatten(1), bdir.flatten(1), gf.flatten(1)], dim=-1)
        feat_shape = blen_k.flatten(1)
        return feat_pose, feat_shape

    def step(self, i, feat_pose, feat_shape):
        return self.to_root[i](feat_pose), self.to_pose[i](feat_pose), self.to_shape[i](feat_shape)


class IFHead(nn.Module):
    """IF-Gate Head: img_enc + CCFF + FrontSurfHead + OcclusionGatedPrior + 4-tang Cascade SMPL Decoder."""
    get_camera_trans = V8Head.get_camera_trans
    get_coord = V8Head.get_coord
    smpl_from_aa = V8Head.smpl_from_aa
    smpl_from_aa_v10 = V10Head.smpl_from_aa_v10
    encode_image = V11Head.encode_image

    def __init__(self, dim=256, n_enc=3, n_dec=4, img_ch=2048, f16_ch=1024, vposer_ckpt='',
                 use_cam_bbox=True, proj_grad=True, use_bi_attn=True,
                 drop3d_sample=0.35, drop3d_joint=0.15, rr_corrupt_prob=0.3,
                 ccff=True, ccff_n32_layer=2, ccff_csp_n=2, front_aux=True, surf_evid=True,
                 n16_enc_layers=0, hgcn_all=False, internal_j3d=False, zbins=64, zrange=1.0,
                 lift_geom4=False):
        super().__init__()
        self.dim = int(dim)
        self.n_dec = int(n_dec)
        self.use_cam_bbox = bool(use_cam_bbox)
        self.proj_grad = bool(proj_grad)
        self.ccff = bool(ccff)
        self.ccff_n32_layer = int(ccff_n32_layer)
        self.front_aux = bool(front_aux)
        self.surf_evid = bool(surf_evid)
        self.n16_enc_layers = int(n16_enc_layers)
        self.hgcn_all = bool(hgcn_all)
        self.internal_j3d = bool(internal_j3d)
        self.lift_geom4 = bool(lift_geom4) and (not self.internal_j3d)

        # 1) Nhanh anh da ti le
        self.img_proj = nn.Conv2d(img_ch, dim, 1)
        self.img_enc = nn.ModuleList([EncLayer(dim) for _ in range(int(n_enc))])
        self.f16_proj = nn.Conv2d(f16_ch, dim, 1)
        self.f16_sampler = F16Sampler(dim)
        if self.ccff:
            self.ccff_mod = CCFF(dim, c32=512, n=ccff_csp_n)
            self.f32_sampler = F16Sampler(dim)
        # Global self-attention tren N16 (16x16) sau CCFF, truoc FrontSurfHead / sampler / DINOv3 KD
        self.n16_enc = nn.ModuleList([EncLayer(dim, ff=dim * 4) for _ in range(self.n16_enc_layers)])
        if self.front_aux:
            self.front_head = FrontSurfHead(dim)
        self.cam_embed = CLIFFCamEmbed(dim) if self.use_cam_bbox else None

        # 2) Khoi tao Image-First (+ Occlusion-Gated 3D Prior hoac Internal 3D Joint)
        if self.internal_j3d:
            self.prior_stage = ImageFirstInit(dim, surf_evid=surf_evid)
            self.int_j3d_head = InternalJ3DHead(dim, n_dec=self.n_dec, zbins=zbins, zrange=zrange)
            self.lift_geom4_inj = None
        else:
            self.prior_stage = OcclusionGatedPrior(
                dim, drop3d_sample=drop3d_sample, drop3d_joint=drop3d_joint,
                rr_corrupt_prob=rr_corrupt_prob, surf_evid=surf_evid,
            )
            self.int_j3d_head = None
            self.lift_geom4_inj = LiftGeom4Injector(dim, n_dec=self.n_dec) if self.lift_geom4 else None
        if self.surf_evid and self.front_aux:
            self.surf_step_mlp = nn.Sequential(
                nn.Linear(2 + 1 + N_SURF_PARTS, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
            )
            nn.init.zeros_(self.surf_step_mlp[-1].weight)
            nn.init.zeros_(self.surf_step_mlp[-1].bias)

        # 3) 4 tang Cascade SMPL Decoder
        self.smpl_tgt = nn.Parameter(torch.zeros(1, N_SMPL_TOK, dim))
        self.smpl_qpos = nn.Embedding(N_SMPL_TOK, dim)
        self.joint_qpos = nn.Embedding(N_JOINT, dim)
        self.pos3d_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))

        self.fusion_blocks = nn.ModuleList([
            SFFusionBlock(dim, use_bi_attn=use_bi_attn, dist_bias=False, smpl_in_fusion=True)
            for _ in range(self.n_dec)
        ])
        # Chi bat HyperGCN o L0 va L3 (mac dinh), hoac ca L0..L3 khi hgcn_all=True de cap nhat body_tok moi tang
        self.hgcn_layers = nn.ModuleList([
            CleanHyperGCNLayer(dim) if (self.hgcn_all or i == 0 or i == self.n_dec - 1) else None
            for i in range(self.n_dec)
        ])

        self.register_buffer('rd_p', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('rd_c', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('torso_idx', torch.tensor(TORSO_HIP_IDX, dtype=torch.long), persistent=False)
        self.register_buffer('ident_root6d', torch.eye(3, dtype=torch.float32)[:, :2].reshape(1, 6), persistent=False)

        nt = len(TORSO_HIP_IDX)
        self.cam_anchor_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.normal_(self.cam_anchor_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.cam_anchor_mlp[-1].bias)

        self.root_j_read = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(nt * dim), nn.Linear(nt * dim, dim)) for _ in range(self.n_dec)
        ])
        self.body_read = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(5 * dim), nn.Linear(5 * dim, dim)) for _ in range(self.n_dec)
        ])
        self.pose_j_read = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(N_JOINT * dim), nn.Linear(N_JOINT * dim, dim)) for _ in range(self.n_dec)
        ])
        self.shape_j_read = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(N_JOINT * dim), nn.Linear(N_JOINT * dim, dim)) for _ in range(self.n_dec)
        ])

        self.z_ctx = nn.ModuleList([nn.Linear(VPOSER_DIM + 6, dim) for _ in range(self.n_dec)])
        self.shape_ctx = nn.ModuleList([nn.Linear(10, dim) for _ in range(self.n_dec)])
        self.cam_ctx = nn.ModuleList([nn.Linear(3, dim) for _ in range(self.n_dec)])

        self.delta_root = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, 6)) for _ in range(self.n_dec)
        ])
        self.delta_z = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, VPOSER_DIM)) for _ in range(self.n_dec)
        ])
        self.delta_shape = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, 10)) for _ in range(self.n_dec)
        ])
        self.delta_cam = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, 3)) for _ in range(self.n_dec)
        ])
        for heads in (self.delta_root, self.delta_z, self.delta_shape, self.delta_cam):
            for h_mod in heads:
                nn.init.normal_(h_mod[-1].weight, std=1e-3)
                nn.init.zeros_(h_mod[-1].bias)

        for m in list(self.img_enc) + list(self.n16_enc) + [b.joint_from_img for b in self.fusion_blocks]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

        # 4) VPoser dong bang & SMPL
        self.vposer = VPoserDecoder(vposer_ckpt)
        mean = np.load(SMPL_MEAN_PARAMS)
        self.register_buffer('init_root6d', torch.from_numpy(mean['pose'][:6].astype('float32')).reshape(1, 6))
        self.register_buffer('init_shape', torch.from_numpy(mean['shape'][:].astype('float32')).reshape(1, 10))

        from utils.smpl import SMPL as SMPLModel
        self.human_model = SMPLModel()
        self.human_model_layer = self.human_model.layer['neutral']
        self.register_buffer('joint_regressor_t', torch.from_numpy(self.human_model.joint_regressor).float())
        reg_path = os.path.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')
        self.register_buffer('j_h36m', torch.from_numpy(np.load(reg_path).astype('float32')), persistent=False)
        if self.front_aux:
            self.register_buffer('vert_part_id', build_smpl_vert_part_id(self.human_model_layer), persistent=False)

        with torch.no_grad():
            r0 = rotmat_to_aa_safe(rot6d_to_rotmat(self.init_root6d)).reshape(1, 1, 3)
            b0 = self.vposer(torch.zeros(1, VPOSER_DIM))
            aa0 = torch.cat([r0, b0[:, :21], torch.zeros(1, 2, 3)], dim=1).reshape(1, 72)
            m0, _ = self.human_model_layer(aa0, self.init_shape, torch.zeros(1, 3))
            j0 = torch.einsum('jv,bvc->bjc', self.j_h36m, m0.float())
            j0 = j0 - j0[:, 0:1]
        self.register_buffer('init_j17', j0, persistent=False)

    @torch.no_grad()
    def project_mesh_wp(self, out_i, cam_bbox, ref_xy, w_ref):
        """Chieu khop H36M-17 cua mesh SMPL (he crop) va neo weak-perspective vao ref_xy (nhu SFHead.project)
        de diem doc N16/N32 o L1..L3 khong bi truot khi cam tu doan lech."""
        mesh_render = out_i['smpl_mesh_cam_render'].float()
        mesh_cam = out_i['smpl_mesh_cam'].float()
        if cam_bbox is not None:
            root_abs = mesh_render[:, :1] - mesh_cam[:, :1]
            cb = cam_bbox.float()
            r_inv = view_rot_torch(-cb[:, 0], -cb[:, 1])
            mesh_crop = torch.einsum('bij,bvj->bvi', r_inv, mesh_render - root_abs) + root_abs
        else:
            mesh_crop = mesh_render
        j = torch.einsum('jv,bvc->bjc', self.j_h36m, mesh_crop)
        P = j[..., :2]
        s, t = wp_fit(P, ref_xy.detach(), w_ref)
        xy = (s * P + t).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        return xy

    def read_pts33(self, xy):
        """33 diem doc anh: 17 khop + 16 trung diem xuong trong [-1, 1]^2."""
        mid = 0.5 * (xy[:, self.rd_p] + xy[:, self.rd_c])
        return torch.cat([xy, mid], dim=1)

    def qpos3d(self, j17):
        return self.joint_qpos.weight[None] + self.pos3d_mlp(j17.detach().float())

    def forward(self, fmap, f16, op_xy, op_mask, is_train=True, cam_bbox=None,
                lift=None, hyp=None, ref_xy=None, ref_logb=None, keep_s=None, f32=None, std3_ext=None):
        assert ref_xy is not None and ref_logb is not None
        if not self.internal_j3d:
            assert lift is not None and hyp is not None
        B, _, h, w = fmap.shape
        D = self.dim

        # 1) Ma hoa anh + CCFF + FrontSurfHead
        mem2d, mpos2d, f16_feat = self.encode_image(fmap, f16)
        f32_feat = None
        if self.ccff:
            assert f32 is not None, 'sf_ccff can layer2 (f32) tu backbone'
            n8, n16, f32_feat = self.ccff_mod(mem2d.transpose(1, 2).reshape(B, D, h, w), f16_feat, f32)
            mem2d = n8.flatten(2).transpose(1, 2).to(mem2d.dtype)
            f16_feat = n16.to(f16_feat.dtype)

        if len(self.n16_enc) > 0:
            _, _, h16, w16 = f16_feat.shape
            t16 = f16_feat.flatten(2).transpose(1, 2)
            pos16 = sine_pos_2d(h16, w16, D, t16.device, t16.dtype)[None]
            for enc16 in self.n16_enc:
                t16 = enc16(t16, pos16)
            f16_feat = t16.transpose(1, 2).reshape(B, D, h16, w16)

        front_vown = front_depth = front_part = front_cat = None
        if self.front_aux:
            front_vown, front_depth, front_part = self.front_head(f16_feat)
            front_cat = torch.cat([
                torch.sigmoid(front_vown.detach()),
                front_depth.detach(),
                torch.softmax(front_part.detach(), dim=1),
            ], dim=1)                                                                     # (B, 17, 16, 16)

        if self.cam_embed is not None:
            assert cam_bbox is not None, 'v10_cam_bbox can cam_bbox (B, 3)'
            cam_j, cam_r, cam_c = self.cam_embed(cam_bbox, fmap.dtype)
        else:
            cam_j = cam_r = cam_c = 0.0

        # 2) Khoi tao Image-First (+ Occlusion-Gated 3D Skeleton Prior khi khong bat internal_j3d)
        if self.internal_j3d:
            joint_tok, xy0 = self.prior_stage(
                f16_feat, self.f16_sampler, front_cat, op_xy, op_mask, ref_xy, ref_logb, cam_j,
            )
            aux = None
            lg4_pose = lg4_shape = None
        else:
            joint_tok, xy0, aux = self.prior_stage(
                f16_feat, self.f16_sampler, front_cat, op_xy, op_mask, lift, hyp, ref_xy, ref_logb,
                cam_bbox, cam_j, is_train=is_train, keep_s=keep_s, std3_ext=std3_ext,
            )
            if self.lift_geom4_inj is not None:
                lg4_pose, lg4_shape = self.lift_geom4_inj.prepare(
                    aux['lift_crop'], aux['std3'], aux['g'], aux['keep3d'],
                )
            else:
                lg4_pose = lg4_shape = None

        # Neo camera ban dau tu phan bo 2D xy0 (khong phu thuoc lift -> van hoat dong khi drop3d)
        xy_mean = xy0.detach().mean(dim=1)                                                # (B, 2)
        xy_span = (xy0.detach() - xy_mean[:, None]).norm(dim=-1).mean(dim=1, keepdim=True).clamp_min(0.05).log()
        cam_cf = cam_c.float() if torch.is_tensor(cam_c) else 0.0
        cam_rf = cam_r.float() if torch.is_tensor(cam_r) else 0.0
        cam_anchor = self.cam_anchor_mlp(torch.cat([xy_span, xy_mean], dim=-1)) + cam_cf

        # 3) 4 tang Cascade SMPL Decoder
        smpl_tok = self.smpl_tgt.expand(B, -1, -1).to(mem2d.dtype)
        smpl_pos = self.smpl_qpos.weight[None].expand(B, -1, -1).to(mem2d.dtype)

        R_root = rot6d_to_rotmat(self.init_root6d.expand(B, -1)).reshape(B, 3, 3)
        vposer_z = fmap.new_zeros(B, VPOSER_DIM, dtype=torch.float32)
        shape = self.init_shape.expand(B, -1).clone()
        cam = fmap.new_zeros(B, 3, dtype=torch.float32)

        w_ref = 1.0 / torch.exp(ref_logb.float()).clamp_min(0.25) ** 2
        xy = xy0.detach()
        j17_prev = self.init_j17.expand(B, -1, -1)
        body_tok = None
        rp_xys = [xy]
        layer_outs = []
        j17_layers = []
        j3d_int_layers = []
        z_logits_layers = []
        z_std_last = None

        for i in range(self.n_dec):
            use_n32 = self.ccff and (i == self.ccff_n32_layer)
            sampler_i = self.f32_sampler if use_n32 else self.f16_sampler
            fmap_i = f32_feat if use_n32 else f16_feat

            uv33 = ((self.read_pts33(xy) + 1.0) * 0.5).clamp(1e-4, 1.0 - 1e-4)
            sample_feat, sample_pos = sampler_i(fmap_i, uv33)                             # (B, 33, D)

            if i > 0 and self.surf_evid and front_cat is not None:
                fc_i = F.grid_sample(front_cat, xy[:, :, None, :], mode='bilinear', align_corners=False)
                fc_i = fc_i.squeeze(-1).transpose(1, 2)
                v_i = fc_i[..., 0:1].clamp(0.0, 1.0)
                d_i = fc_i[..., 1:2].clamp(-1.5, 1.5)
                p_i = fc_i[..., 2:]
                joint_tok = joint_tok + (v_i * self.surf_step_mlp(torch.cat([xy, d_i, p_i], dim=-1))).to(joint_tok.dtype)

            qpos_2d = sine_pos_pts(xy, D, h, w).to(joint_tok.dtype)
            qpos_3d = self.qpos3d(j17_prev).to(joint_tok.dtype)
            smpl_tok, joint_tok, mem2d = self.fusion_blocks[i](
                smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d, sample_feat, sample_pos,
                xy=xy, hw=(h, w),
            )
            if self.hgcn_layers[i] is not None:
                joint_tok, body_tok = self.hgcn_layers[i](joint_tok)

            d_root3d = d_pose3d = d_shape3d = 0.0
            j3d_int_i = None
            if self.internal_j3d:
                j3d_int_i, z_log_i, z_std_i, d_root3d, d_pose3d, d_shape3d = self.int_j3d_head.step(
                    i, joint_tok, j17_prev,
                )
                j3d_int_layers.append(j3d_int_i)
                z_logits_layers.append(z_log_i)
                z_std_last = z_std_i
            elif self.lift_geom4_inj is not None:
                d_root3d, d_pose3d, d_shape3d = self.lift_geom4_inj.step(i, lg4_pose, lg4_shape)

            pose_tok = smpl_tok[:, 0].float()
            shape_tok = smpl_tok[:, 1].float()
            cam_tok = smpl_tok[:, 2].float()

            # Cap nhat cong don (Cascade Residual)
            h_root = (pose_tok
                      + self.root_j_read[i](joint_tok[:, self.torso_idx].flatten(1).float())
                      + d_root3d
                      + (cam_rf if i == 0 else 0.0))
            dR = rot6d_to_rotmat(self.ident_root6d + self.delta_root[i](h_root)).reshape(B, 3, 3)
            R_root = torch.bmm(R_root, dR)
            root_6d = R_root[:, :, :2].reshape(B, 6)

            h_pose = (pose_tok
                      + self.body_read[i](body_tok.flatten(1).float())
                      + self.pose_j_read[i](joint_tok.flatten(1).float())
                      + d_pose3d
                      + self.z_ctx[i](torch.cat([vposer_z, root_6d.detach()], dim=-1)))
            vposer_z = vposer_z + self.delta_z[i](h_pose)

            h_shape = (shape_tok
                       + self.shape_j_read[i](joint_tok.flatten(1).float())
                       + d_shape3d
                       + self.shape_ctx[i](shape))
            shape = shape + self.delta_shape[i](h_shape)

            h_cam = cam_tok + (cam_anchor if i == 0 else 0.0) + self.cam_ctx[i](cam)
            cam = cam + self.delta_cam[i](h_cam)

            # Giai ma VPoser + SMPL tai tang i
            root_aa = rotmat_to_aa_safe(R_root).reshape(B, 1, 3)
            body_aa = self.vposer(vposer_z)
            out_i = self.smpl_from_aa_v10(torch.cat([root_aa, body_aa], dim=1), shape, cam, is_train, cam_bbox)
            out_i['v10_vposer_z'] = vposer_z
            layer_outs.append(out_i)

            j17_cam = torch.einsum('jv,bvc->bjc', self.j_h36m, out_i['smpl_mesh_cam'].float())
            j17_i = j17_cam - j17_cam[:, 0:1]
            j17_layers.append(j17_i)
            j17_prev = j3d_int_i.detach() if self.internal_j3d else j17_i

            xy = self.project_mesh_wp(out_i, cam_bbox, ref_xy, w_ref)
            rp_xys.append(xy)

        result = layer_outs[-1]
        result['refine_history'] = layer_outs[:-1] if is_train else []
        result['ctx_3d'] = j17_layers[-1]
        result['privileged_3d'] = j17_layers[-1]
        if self.internal_j3d:
            result['lifted_joints_3d'] = j3d_int_layers[-1].detach()
            result['if_j3d_int'] = j3d_int_layers[-1].detach()
            result['if_z_std'] = z_std_last.detach()
        else:
            result['lifted_joints_3d'] = lift.detach()
        result['feat_joint'] = joint_tok
        result['feat_global'] = smpl_tok.mean(dim=1)

        if is_train:
            result['sf_n16'] = f16_feat
            if self.front_aux:
                result['sf_front_vown'] = front_vown
                result['sf_front_depth'] = front_depth
                result['sf_front_part'] = front_part
            result['v9_rp_xy'] = torch.stack(rp_xys[1:], dim=1)
            result['v9_rp_ref'] = rp_xys[0].detach()
            result['v10_j17_layers'] = j17_layers
            if self.internal_j3d:
                result['if_j3d_int_layers'] = torch.stack(j3d_int_layers, dim=1)
                result['if_z_logits_layers'] = torch.stack(z_logits_layers, dim=1)
            else:
                result['v10_jre_pred'] = aux['jre_pred']
                result['v10_lift_used'] = aux['lift_used'].detach()
                result['v10_keep3d'] = aux['keep3d'].detach()
                result['v10_op_xy'] = aux['xy_det'].detach()
                result['v10_op_vis'] = aux['vis'].detach()
                result['v10_w3d'] = aux['w3d'].detach()
                result['if_gate_stats'] = aux['gate_stats']
        return result


class IFNet(nn.Module):
    """Vo boc FuseKin IF-Gate: Backbone ResNet-50 SimpleBaseline + Refiner2D / ImgLifter dong bang + IFHead."""
    lift = V11Net.lift

    @torch.no_grad()
    def refine2d_only(self, image, p2, jm):
        """[if_internal_j3d] Chi chay Refiner2D dong bang de lay ref_xy, ref_logb (khong chay ImgLifter 3D)."""
        B = image.shape[0]
        m = (jm.reshape(B, N_JOINT, 1).float() > 0).float()
        xy_in = p2[..., :2].float() * m
        out = self.refiner2d(image, xy_in, m, return_feats=False)
        return out['xy'].float()[:, :N_JOINT], out['log_b'].float()[:, :N_JOINT]

    @torch.no_grad()
    def lift_direct(self, image, p2, jm, cam_bbox):
        """[DirectImgLifter] 1 buoc forward lay (lift, hyp, ref_xy, ref_logb, std3_ext)."""
        from models.img_lifter import ImgLifter
        from utils.img_lifter_tools import lifter_det, refiner_inputs
        B = image.shape[0]
        jm = jm.reshape(B, N_JOINT).float()
        nc = int(getattr(self.img_lifter, 'num_ctx', 0))
        xy, log_b, f8, fj = refiner_inputs(self.refiner2d, image, p2[..., :2].float(), jm, N_JOINT + nc)
        cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(jm, nc), cam_bbox.float())
        pred, log_sigma, _, z_std = self.img_lifter(cond7, fj, f8, return_sigma=True, return_zbin=True)
        lift = pred.float() - pred[:, 0:1].float()
        if z_std is not None:
            std3 = torch.cat([torch.exp(log_sigma[..., :2].float()), z_std.float()], dim=-1) * 10.0
        else:
            std3 = torch.exp(log_sigma.float()) * 10.0
        return lift, lift[:, None], xy[:, :N_JOINT], log_b[:, :N_JOINT], std3

    def forward(self, image, joints, is_train=True, joints_mask=None, pose_2d=None, cam_bbox=None,
                joints30=None, joints30_mask=None, jpose=None, vrot_flag=None, lnoise_flag=None):
        assert cam_bbox is not None, "FuseKin IF-Gate can inputs['cam_bbox']"
        B = image.shape[0]
        p2 = joints[:, 0] if joints.dim() == 4 else joints
        if joints_mask is None:
            m = (p2[..., 2:3] > 0).float() if p2.shape[-1] >= 3 else torch.ones_like(p2[..., :1])
        else:
            m = joints_mask.reshape(B, N_JOINT, 1).float()

        std3_ext = None
        if self.internal_j3d:
            lift = hyp = None
            ref_xy, ref_logb = self.refine2d_only(image, p2, m)
        else:
            if getattr(self.img_lifter, 'direct_mode', False):
                lift, hyp, ref_xy, ref_logb, std3_ext = self.lift_direct(image, p2, m, cam_bbox)
            else:
                lift, hyp, ref_xy, ref_logb = self.lift(image, p2, m, cam_bbox, jpose)
            if self.training and bool(cfg.MODEL.get('sf_lift_noise_all', False)):
                PP = _lift_depth_noise_all(
                    torch.cat([lift[:, None], hyp], dim=1), lnoise_flag,
                    cfg.MODEL.get('sf_lift_noise_prob', 0.7), cfg.MODEL.get('sf_lift_noise_other_prob', 0.45),
                    cfg.MODEL.get('sf_lift_noise_bone_p', 0.25), cfg.MODEL.get('sf_lift_noise_tilt_std', 0.20),
                    cfg.MODEL.get('sf_lift_noise_rot_deg', 15.0))
                lift, hyp = PP[:, 0], PP[:, 1:]
            elif self.training and lnoise_flag is not None and bool(cfg.MODEL.get('sf_lift_noise_h36m', False)):
                PP = _lift_depth_noise(torch.cat([lift[:, None], hyp], dim=1), lnoise_flag,
                                       cfg.MODEL.get('sf_lift_noise_prob', 0.7), cfg.MODEL.get('sf_lift_noise_bone_p', 0.25),
                                       cfg.MODEL.get('sf_lift_noise_rot_deg', 15.0))
                lift, hyp = PP[:, 0], PP[:, 1:]

        occ_frac16 = None
        img_bb = image
        occ_prob = float(cfg.TRAIN.get('sf_occ_paste_prob', 0.0))
        if self.training and is_train and occ_prob > 0.0:
            img_bb, m, occ_frac16 = _batch_occ_paste(image, p2, m, occ_prob)
            if not self.internal_j3d:
                # Va lech train/test cua cong g_j: khop bi dan che occ_paste cung bi nhieu manh lift/hyp (+ tang std3)
                with torch.no_grad():
                    occ_at_j = F.grid_sample(occ_frac16.float(), ref_xy.float()[:, :, None, :].clamp(-1.0 + 1e-4, 1.0 - 1e-4),
                                             mode='bilinear', align_corners=False).squeeze(-1).squeeze(1)   # (B, 17)
                    occ_m = (occ_at_j >= 0.35).float()[:, :, None]                                         # (B, 17, 1)
                    if bool((occ_m > 0).any()):
                        occ_m[:, 0] = 0.0                                  # khong them nhieu vao Pelvis (goc)
                        sc = lift.new_tensor([0.02, 0.02, 0.08])           # sai chu yeu theo do sau
                        n_sh = torch.randn_like(lift) * sc                 # nhieu CHUNG cho moi gia thuyet
                        bump = (torch.rand(B, 1, 1, 1, device=lift.device) < 0.5).to(hyp.dtype)
                        n_k = torch.randn_like(hyp) * sc * 0.5 * bump      # chi 50% mau tang them std3
                        n_k = n_k - n_k.mean(dim=1, keepdim=True)          # giu nguyen trung binh hyp == lift
                        lift = lift + occ_m * n_sh
                        hyp = hyp + occ_m[:, None] * (n_sh[:, None] + n_k)
                        if std3_ext is not None:
                            std3_ext = std3_ext + occ_m * (sc * 5.0 * bump.squeeze(1))

        if self.training and self.joint_drop > 0:
            m = m * (torch.rand_like(m) >= self.joint_drop).float()

        heat = make_heatmaps(p2, m, size=image.shape[-1] // 4, sigma=float(cfg.MODEL.v3_heatmap_sigma))
        if self.ccff:
            fmap, _, f16, f32 = self.backbone(img_bb, heatmap=heat, return_f16=True, return_f32=True)
            out = self.smpl_model(fmap, f16, p2[..., :2].float(), m, is_train=is_train,
                                  cam_bbox=cam_bbox.float(),
                                  lift=lift, hyp=hyp, ref_xy=ref_xy, ref_logb=ref_logb, keep_s=None, f32=f32,
                                  std3_ext=std3_ext)
        else:
            fmap, _, f16 = self.backbone(img_bb, heatmap=heat, return_f16=True)
            out = self.smpl_model(fmap, f16, p2[..., :2].float(), m, is_train=is_train,
                                  cam_bbox=cam_bbox.float(),
                                  lift=lift, hyp=hyp, ref_xy=ref_xy, ref_logb=ref_logb, keep_s=None,
                                  std3_ext=std3_ext)
        if occ_frac16 is not None:
            out['sf_occ_frac16'] = occ_frac16
        return out

    def train(self, mode=True):
        super().train(mode)
        self.smpl_model.vposer.eval()
        if self.img_lifter is not None:
            self.img_lifter.eval()
        self.refiner2d.eval()
        return self

    def __init__(self):
        super().__init__()
        self.mode = 'v11'
        self.internal_j3d = bool(cfg.MODEL.get('if_internal_j3d', False))
        self.backbone = ResNetBackbone(cfg.MODEL.resnet_type)
        self.heatmap_30 = bool(cfg.MODEL.get('heatmap_30', False))
        if self.heatmap_30:
            assert not bool(cfg.MODEL.get('v11_ref_heatmap', False)), 'heatmap_30 khong dung chung v11_ref_heatmap'
        self.backbone.enable_heatmap_fusion(30 if self.heatmap_30 else N_JOINT)
        bb_src = cfg.MODEL.get('backbone_pretrained', '')
        if bb_src:
            self.backbone.load_pretrained(
                bb_src,
                spin_checkpoint=cfg.MODEL.get('spin_checkpoint',
                                              'data_final/base_data/spin_model_checkpoint.pth.tar'),
                pose2d_checkpoint=cfg.MODEL.get('pose2d_checkpoint', ''),
                crowdnet_checkpoint=cfg.MODEL.get('crowdnet_checkpoint', ''),
            )
        else:
            print('[CANH BAO] IF-Gate: backbone KHONG nap pretrain -> dac trung anh ngau nhien.')

        from utils.img_lifter_tools import load_frozen_refiner, load_img_lifter
        cpu = torch.device('cpu')
        if self.internal_j3d:
            self.img_lifter = None
            ref_ckpt = str(cfg.MODEL.get('imglift_refiner_checkpoint', '') or '')
            if not ref_ckpt:
                assert cfg.MODEL.imglift_checkpoint, \
                    'if_internal_j3d can MODEL.imglift_refiner_checkpoint hoac MODEL.imglift_checkpoint de tim Refiner2D'
                ck_meta = torch.load(cfg.MODEL.imglift_checkpoint, map_location='cpu', weights_only=False)
                ref_ckpt = ck_meta['refiner_ckpt']
                del ck_meta
            self.refiner2d = load_frozen_refiner(ref_ckpt, cpu)
            lift_tag = f'internal_j3d (zbins={cfg.MODEL.get("if_internal_zbins", 64)}, ref2d={ref_ckpt})'
        else:
            assert cfg.MODEL.imglift_checkpoint, 'FuseKin IF-Gate can MODEL.imglift_checkpoint'
            self.img_lifter, ck = load_img_lifter(cfg.MODEL.imglift_checkpoint, cpu)
            self.refiner2d = load_frozen_refiner(
                cfg.MODEL.get('imglift_refiner_checkpoint', '') or ck['refiner_ckpt'], cpu)
            for p in self.img_lifter.parameters():
                p.requires_grad = False
            self.img_lifter.eval()
            lift_tag = str(cfg.MODEL.imglift_checkpoint)

        self.drop3d_sample = float(cfg.MODEL.get('if_drop3d_sample', 0.35))
        drop3d_joint = float(cfg.MODEL.get('if_drop3d_joint', 0.15))
        self.ref_heatmap = bool(cfg.MODEL.get('v11_ref_heatmap', False))
        self.joint_drop = float(cfg.MODEL.v11_joint_drop)
        self.ccff = bool(cfg.MODEL.get('sf_ccff', True))
        self.smpl_model = IFHead(
            dim=int(cfg.MODEL.v11_dim),
            n_enc=int(cfg.MODEL.v11_enc_layers),
            n_dec=int(cfg.MODEL.v11_dec_layers),
            vposer_ckpt=str(cfg.MODEL.get('v10_vposer_ckpt', '')),
            use_cam_bbox=bool(cfg.MODEL.get('v10_cam_bbox', False)),
            proj_grad=bool(cfg.MODEL.get('v10_proj_grad', False)),
            use_bi_attn=bool(cfg.MODEL.get('v11_bi_attn', False)),
            drop3d_sample=self.drop3d_sample,
            drop3d_joint=drop3d_joint,
            rr_corrupt_prob=float(cfg.MODEL.get('v11_rr_corrupt_prob', 0.3)),
            ccff=self.ccff,
            ccff_n32_layer=int(cfg.MODEL.get('sf_ccff_n32_layer', 2)),
            ccff_csp_n=int(cfg.MODEL.get('sf_ccff_csp_n', 2)),
            front_aux=bool(cfg.MODEL.get('sf_front_aux', True)),
            surf_evid=bool(cfg.MODEL.get('if_surf_evid', False)),
            n16_enc_layers=int(cfg.MODEL.get('if_n16_enc_layers', 0)),
            hgcn_all=bool(cfg.MODEL.get('if_hgcn_all', False)),
            internal_j3d=self.internal_j3d,
            zbins=int(cfg.MODEL.get('if_internal_zbins', 64)),
            zrange=float(cfg.MODEL.get('if_internal_zrange', 1.0)),
            lift_geom4=bool(cfg.MODEL.get('if_lift_geom4', False)),
        )
        n_par = sum(p.numel() for p in self.smpl_model.parameters() if p.requires_grad) / 1e6
        print(f'===> FuseKin IF-Gate (Image-First + Occlusion-Gated Prior + Cascade SMPL): '
              f'dim {cfg.MODEL.v11_dim} | enc {cfg.MODEL.v11_enc_layers} | dec {cfg.MODEL.v11_dec_layers} | '
              f'ccff {self.ccff}/L{cfg.MODEL.get("sf_ccff_n32_layer", 2)} | '
              f'n16_enc {int(cfg.MODEL.get("if_n16_enc_layers", 0))} | hgcn_all {bool(cfg.MODEL.get("if_hgcn_all", False))} | '
              f'int_j3d {self.internal_j3d} | lift_geom4 {bool(cfg.MODEL.get("if_lift_geom4", False))} | '
              f'front_aux {cfg.MODEL.get("sf_front_aux", True)} | surf_evid {cfg.MODEL.get("if_surf_evid", False)} | '
              f'bi_attn {cfg.MODEL.get("v11_bi_attn", False)} | '
              f'corrupt_p {cfg.MODEL.get("v11_rr_corrupt_prob", 0.3)} | '
              f'drop3d ({self.drop3d_sample}, {drop3d_joint}) | '
              f'head train {n_par:.2f}M | lifter {lift_tag}')
