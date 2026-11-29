"""
lib/models/fusekin_v12.py -- FuseKin v12 (2026-11-29, nguoi dung duyet):
  Cross-Modal Part-Surface Hypergraph Transformer (CM-PSHT) -- 100% thuan mang no-ron:
    - KHONG IK giai tich, KHONG Gauss-Newton, KHONG VPoser dong bang, KHONG do thi xuong cung,
      KHONG _corrupt_hyp_limbs be chi gia tao, KHONG cong tron toa do tay lam co xuong.
    - Cau truc 5 khoi nn.Module doc lap, ro rang:
        1) SharedFourierPE2D & CLIFFCamEmbed : Ma hoa vi tri 2D Fourier dung chung & goc nhin CLIFF.
        2) PosteriorLatentTokenizer          : Cau noi phan bo an Diffusion (h_diff 512 chieu + dam may K gia thuyet).
        3) DenseSurfaceEncoder               : Ma hoa 64 o anh F8 + 65 diem be mat/khop F16 dieu bien do bat dinh.
        4) CrossModalHypergraphBlock         : Sieu do thi Bo phan-Be mat hoc mem (Gather -> Gated Fusion -> Evolve -> Scatter).
        5) V12Head & V12Net                  : Hoi quy truc tiep 6D tren SO(3) co phan hoi tu kiem chung vong kin (Self-Check).
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.config import cfg
from models.ARTS import make_heatmaps
from models.backbones.resnet import ResNetBackbone
from models.fusekin_v8 import V8Head, rot6d_to_rotmat
from models.fusekin_v10 import SMPL_MEAN_PARAMS, view_rot_torch
from models.hybrik_smpl import rotmat_to_aa_safe
from models.hypergraph_smpl import SMPL24_PARTS
from models.teacher_student import V7_PARTS

N_JOINT = 17
N_SMPL_ALL = 24
N_SMPL_BODY = 22                  # 0..21 du doan truc tiep; 22..23 (2 ban tay) co dinh = I_3
N_SMPL_QUERY = 26                 # 24 khop xoay SMPL (0..23) + 1 Shape (24) + 1 Camera (25)
N_ANAT_PARTS = 10                 # 10 bo phan co the tuong ung 1-1 giua V7_PARTS (H36M-17) va SMPL24_PARTS


class SharedFourierPE2D(nn.Module):
    """Ma hoa vi tri 2D Fourier lien tuc dung chung cho tam o F8, diem be mat F16 va token Pose."""

    def __init__(self, dim, num_freq=8):
        super().__init__()
        freqs = (2.0 ** torch.arange(num_freq, dtype=torch.float32)) * math.pi
        self.register_buffer('freqs', freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(4 * num_freq, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    @staticmethod
    def grid_centers(h, w, device, dtype):
        """Tam cac o luoi h x w trong [-1, 1], thu tu khop flatten(2) (hang * w + cot) -> (1, h*w, 2)."""
        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / float(h) * 2.0 - 1.0
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / float(w) * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        return torch.stack([gx, gy], dim=-1).reshape(1, h * w, 2).to(dtype)

    def forward(self, xy):
        ang = xy.float().unsqueeze(-1) * self.freqs                                 # (..., 2, F)
        feat = torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)                # (..., 4F)
        return self.mlp(feat.to(self.mlp[0].weight.dtype)).to(xy.dtype)


class CLIFFCamEmbed(nn.Module):
    """Ma hoa thong tin bbox lech tam cam_bbox = (dx, dy, s) kieu CLIFF."""

    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU())
        self.to_pose = nn.Linear(dim, dim)
        self.to_root = nn.Linear(dim, dim)
        self.to_cam = nn.Linear(dim, dim)
        for m in (self.to_pose, self.to_root, self.to_cam):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, cam_bbox, dtype):
        feat = self.mlp(cam_bbox.to(dtype))
        return self.to_pose(feat)[:, None], self.to_root(feat), self.to_cam(feat)


class FeedForward(nn.Module):
    """MLP 2 tang chuan voi GELU va Dropout."""

    def __init__(self, dim, mlp_ratio=2.0, drop=0.1):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttnBias(nn.Module):
    """Multi-Head Attention tong quat ho tro logit bias mem (cho Sieu do thi & dieu bien bat dinh)."""

    def __init__(self, dim, num_heads=8, drop=0.1):
        super().__init__()
        assert dim % num_heads == 0, f'dim ({dim}) phai chia het cho num_heads ({num_heads})'
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(drop)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, q_in, k_in, v_in, attn_bias=None):
        B, Nq, D = q_in.shape
        Nk = k_in.shape[1]
        H, dh = self.num_heads, self.head_dim

        q = self.q_proj(q_in).reshape(B, Nq, H, dh).transpose(1, 2)                 # (B, H, Nq, dh)
        k = self.k_proj(k_in).reshape(B, Nk, H, dh).transpose(1, 2)                 # (B, H, Nk, dh)
        v = self.v_proj(v_in).reshape(B, Nk, H, dh).transpose(1, 2)                 # (B, H, Nk, dh)

        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # (B, H, Nq, Nk)
        if attn_bias is not None:
            logits = logits + attn_bias.float()
        attn = torch.softmax(logits, dim=-1)
        attn = self.attn_drop(attn).to(v.dtype)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Nq, D)
        return self.proj_drop(self.out_proj(out))


class PreNormSelfAttnBlock(nn.Module):
    """Khoi Transformer Pre-Norm Self-Attention + FFN dung cho Encoder anh F8 & Sieu canh."""

    def __init__(self, dim, num_heads=8, mlp_ratio=2.0, drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttnBias(dim, num_heads=num_heads, drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x, pos=None):
        xn = self.norm1(x)
        qp = xn if pos is None else (xn + pos)
        x = x + self.attn(qp, qp, xn)
        x = x + self.ffn(self.norm2(x))
        return x


class PreNormCrossAttnBlock(nn.Module):
    """Khoi Cross-Attention 1 chieu co LayerScale de cap nhat nhe ngu canh giua cac tang."""

    def __init__(self, dim, num_heads=8, mlp_ratio=2.0, drop=0.1, layer_scale=1e-2):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = MultiHeadAttnBias(dim, num_heads=num_heads, drop=drop)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.ls1 = nn.Parameter(layer_scale * torch.ones(dim))
        self.ls2 = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, q, q_pos, kv, kv_pos, attn_bias=None):
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        qp = qn if q_pos is None else (qn + q_pos)
        kp = kvn if kv_pos is None else (kvn + kv_pos)
        q = q + self.ls1 * self.attn(qp, kp, kvn, attn_bias=attn_bias)
        q = q + self.ls2 * self.ffn(self.norm_ffn(q))
        return q


class PosteriorLatentTokenizer(nn.Module):
    """Khoi 1: Ma hoa phan bo hau nghiem cua Diffusion Lifter thanh 17 Posterior Pose Tokens (B, 17, D).
      - Bat bien hoan vi tren K gia thuyet (DeepSets mean + max pooling) -> chay duoc voi moi K luc test.
      - Ket hop truc tiep vector an buoc khu nhieu cuoi h_diff (mean + std) de pha vo nut co chai toa do 3 chieu.
    """

    def __init__(self, dim, lifter_dim=512, use_lifter_lat=True):
        super().__init__()
        self.dim = dim
        self.lifter_dim = int(lifter_dim)
        self.use_lifter_lat = bool(use_lifter_lat)

        # DeepSets tren K gia thuyet 3D: [hyp_k (3), (hyp_k - mean) * 10 (3)] -> D // 2, gop [mean, max] -> D
        half_d = dim // 2
        self.hyp_point_mlp = nn.Sequential(
            nn.Linear(6, half_d),
            nn.GELU(),
            nn.Linear(half_d, half_d),
        )
        self.geom_mlp = nn.Sequential(
            nn.Linear(dim + 10, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        if self.use_lifter_lat:
            self.lat_proj = nn.Sequential(
                nn.LayerNorm(2 * self.lifter_dim),
                nn.Linear(2 * self.lifter_dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
        else:
            self.lat_proj = None

        self.miss3d_tok = nn.Parameter(torch.zeros(1, 1, dim))
        self.joint_id = nn.Embedding(N_JOINT, dim)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, lift, hyp, h_diff, xy_17, logb_17, pe2d, cam_pose, keep_s):
        """lift (B,17,3), hyp (B,K,17,3), h_diff (B,K,17,Dl)|None, xy_17 (B,17,2), logb_17 (B,17), keep_s (B,1,1)."""
        dtype = self.joint_id.weight.dtype
        p_mean = lift.float()                                                       # (B, 17, 3)
        p_std = hyp.float().std(dim=1, unbiased=False) * 10.0                       # (B, 17, 3)
        rel_hyp = (hyp.float() - p_mean[:, None]) * 10.0                            # (B, K, 17, 3)

        hyp_in = torch.cat([hyp.float(), rel_hyp], dim=-1).to(dtype)                # (B, K, 17, 6)
        hyp_feat = self.hyp_point_mlp(hyp_in)                                       # (B, K, 17, D//2)
        hyp_set = torch.cat([hyp_feat.mean(dim=1), hyp_feat.amax(dim=1)], dim=-1)   # (B, 17, D)

        lb = logb_17.float().clamp(-6.0, 6.0)
        conf_17 = torch.exp(-lb.clamp_min(0.0))[..., None]                          # (B, 17, 1)
        geom_in = torch.cat([
            hyp_set.float(),
            p_mean,
            p_std,
            xy_17.float(),
            lb[..., None],
            conf_17,
        ], dim=-1).to(dtype)                                                        # (B, 17, D + 10)
        tok = self.geom_mlp(geom_in)

        if self.lat_proj is not None:
            assert h_diff is not None, 'v12_use_lifter_lat=True can h_diff tu ImgLifter.sample(return_hidden=True)'
            h_mean = h_diff.float().mean(dim=1)                                     # (B, 17, Dl)
            h_std = h_diff.float().std(dim=1, unbiased=False)                       # (B, 17, Dl)
            tok = tok + self.lat_proj(torch.cat([h_mean, h_std], dim=-1).to(dtype))

        ks = keep_s.to(dtype)                                                       # (B, 1, 1)
        tok = ks * tok + (1.0 - ks) * self.miss3d_tok
        jid = self.joint_id.weight[None]                                            # (1, 17, D)
        pose_pos = jid + pe2d(xy_17.to(dtype))                                      # (B, 17, D)
        pose_tok = self.out_norm(tok + jid + cam_pose)                              # (B, 17, D)
        return pose_tok, pose_pos


class DenseSurfaceEncoder(nn.Module):
    """Khoi 2: Ma hoa 64 o anh F8 toan cuc + P diem Be mat day & Khop tren F16 (P = 65 hoac 17)."""

    def __init__(self, dim, n_enc=3, num_heads=8, mlp_ratio=2.0, drop=0.1,
                 img_ch=2048, f16_ch=1024, max_pts=65):
        super().__init__()
        self.dim = dim
        self.img_proj = nn.Conv2d(img_ch, dim, 1)
        self.img_enc = nn.ModuleList([
            PreNormSelfAttnBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop)
            for _ in range(int(n_enc))
        ])
        self.img_norm = nn.LayerNorm(dim)

        self.f16_proj = nn.Conv2d(f16_ch, dim, 1)
        self.surf_id = nn.Embedding(max_pts, dim)
        self.unc_mlp = nn.Sequential(
            nn.Linear(4, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
        )
        self.surf_norm = nn.LayerNorm(dim)

    def forward(self, fmap, f16, xy_pts, logb_pts, pe2d, valid_pts=None):
        """fmap (B,2048,8,8), f16 (B,1024,16,16), xy_pts (B,P,2) [-1,1], logb_pts (B,P), valid_pts (B,P,1)|None."""
        B, _, h, w = fmap.shape
        P = xy_pts.shape[1]
        dtype = fmap.dtype

        # 1) 64 Global Image Tokens tu F8
        f8_tok = self.img_proj(fmap).flatten(2).transpose(1, 2)                     # (B, 64, D)
        f8_pos = pe2d(SharedFourierPE2D.grid_centers(h, w, fmap.device, dtype)).expand(B, -1, -1)
        for blk in self.img_enc:
            f8_tok = blk(f8_tok, pos=f8_pos)
        f8_tok = self.img_norm(f8_tok)
        n_f8 = f8_tok.shape[1]

        # 2) P Dense-Surface & Joint Tokens cham lay mau tren F16
        f16_feat = self.f16_proj(f16)                                               # (B, D, 16, 16)
        grid = xy_pts.float().clamp(-1.0 + 1e-4, 1.0 - 1e-4)[:, :, None, :]         # (B, P, 1, 2)
        sampled = F.grid_sample(f16_feat.float(), grid, mode='bilinear',
                                align_corners=False).squeeze(-1).transpose(1, 2).to(dtype)   # (B, P, D)

        lb = logb_pts.float().clamp(-6.0, 6.0)
        conf = torch.exp(-lb.clamp_min(0.0))[..., None]                             # (B, P, 1)
        if valid_pts is not None:
            conf = conf * valid_pts.float()
            lb = torch.where(valid_pts.squeeze(-1) > 0.5, lb, torch.full_like(lb, 6.0))

        unc_in = torch.cat([xy_pts.float(), lb[..., None], conf], dim=-1).to(dtype) # (B, P, 4)
        sid = self.surf_id.weight[:P][None]                                         # (1, P, D)
        surf_tok = self.surf_norm(
            sampled * (0.5 + 0.5 * conf.to(dtype)) + self.unc_mlp(unc_in) + sid
        )
        if valid_pts is not None:
            surf_tok = surf_tok * valid_pts.to(dtype)
        surf_pos = pe2d(xy_pts.to(dtype)) + sid                                     # (B, P, D)

        vis_tok = torch.cat([f8_tok, surf_tok], dim=1)                              # (B, 64 + P, D)
        vis_pos = torch.cat([f8_pos, surf_pos], dim=1)                              # (B, 64 + P, D)

        # Do bat dinh >= 0 cho logit bias trong Sieu do thi (64 o F8 = 0; diem bi mask valid=0 dat +1e4 de bo qua)
        lb_pos = lb.clamp_min(0.0)
        if valid_pts is not None:
            lb_pos = torch.where(valid_pts.squeeze(-1) > 0.5, lb_pos, torch.full_like(lb_pos, 1e4))
        vis_unc = torch.cat([torch.zeros(B, n_f8, device=fmap.device, dtype=torch.float32), lb_pos], dim=1)
        return vis_tok, vis_pos, vis_unc, n_f8


class CrossModalHypergraphBlock(nn.Module):
    """Khoi 3: 1 tang Sieu do thi Da phuong thuc Bo phan-Be mat (CM-PSHT):
      (a) Gather: M sieu canh gom dong thoi luong Pose 3D & luong Anh-Be mat (co Soft Anatomical Bias & Uncertainty Bias).
      (b) Fusion & Evolve: Cong no-ron cap Sieu canh tron Anh-Pose -> Hyperedge Self-Attention dieu phoi 16 bo phan.
      (c) Scatter & Fine Readout: 26 SMPL Queries doc dong thoi [M Sieu canh | 17 Pose | Anh-Be mat].
      (d) Bidirectional Update: Cap nhat nguoc ngu canh cho 17 Pose Nodes & 64 Global Image Nodes.
    """

    def __init__(self, dim, num_hyperedges=16, num_heads=8, mlp_ratio=2.0, drop=0.1, use_hyper=True):
        super().__init__()
        self.dim = dim
        self.num_hyperedges = int(num_hyperedges)
        self.use_hyper = bool(use_hyper)

        if self.use_hyper:
            # Khoi tao Soft Anatomical Prior Bias (hoc mem qua Softmax, tong hang luon = 1, khong bao gio no so hoc)
            p_bias = torch.zeros(1, 1, self.num_hyperedges, N_JOINT, dtype=torch.float32)
            s_bias = torch.zeros(1, 1, N_SMPL_QUERY, self.num_hyperedges, dtype=torch.float32)
            n_anat = min(self.num_hyperedges, N_ANAT_PARTS)
            for e in range(n_anat):
                p_bias[0, 0, e, V7_PARTS[e]] = 1.5
                s_bias[0, 0, SMPL24_PARTS[e], e] = 1.5
            self.pose_prior_bias = nn.Parameter(p_bias)
            self.smpl_prior_bias = nn.Parameter(s_bias)
            self.unc_scale = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))  # softplus(-1.5) ~ 0.20

            self.norm_he_q = nn.LayerNorm(dim)
            self.norm_pose_kv = nn.LayerNorm(dim)
            self.norm_vis_kv = nn.LayerNorm(dim)
            self.gather_pose = MultiHeadAttnBias(dim, num_heads=num_heads, drop=drop)
            self.gather_vis = MultiHeadAttnBias(dim, num_heads=num_heads, drop=drop)

            self.hyper_gate = nn.Sequential(
                nn.LayerNorm(2 * dim),
                nn.Linear(2 * dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            self.hyper_fuse_proj = nn.Linear(dim, dim)
            self.ls_gather = nn.Parameter(0.1 * torch.ones(dim))
            self.hyper_evolve = PreNormSelfAttnBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop)

            self.norm_smpl_macro = nn.LayerNorm(dim)
            self.norm_he_kv = nn.LayerNorm(dim)
            self.scatter_smpl = MultiHeadAttnBias(dim, num_heads=num_heads, drop=drop)
            self.ls_macro = nn.Parameter(0.1 * torch.ones(dim))

        # SMPL Self-Attention + Fine-Grained Cross-Attention + FFN
        self.smpl_sa = PreNormSelfAttnBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop)
        self.norm_smpl_micro = nn.LayerNorm(dim)
        self.norm_fine_kv = nn.LayerNorm(dim)
        self.fine_smpl = MultiHeadAttnBias(dim, num_heads=num_heads, drop=drop)
        self.ls_micro = nn.Parameter(0.1 * torch.ones(dim))

        self.norm_smpl_ffn = nn.LayerNorm(dim)
        self.smpl_ffn = FeedForward(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.ls_ffn = nn.Parameter(0.1 * torch.ones(dim))

        # Cap nhat 2 chieu cho Pose Nodes & Global Image Nodes F8
        self.pose_upd = PreNormCrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop, layer_scale=1e-2)
        self.img_upd = PreNormCrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop, layer_scale=1e-2)

    def forward(self, smpl_tok, smpl_pos, hyper_tok, hyper_pos,
                pose_tok, pose_pos, vis_tok, vis_pos, vis_unc, n_f8, keep_s):
        B = smpl_tok.shape[0]
        dtype = smpl_tok.dtype

        # 1) Dong bo dong hoc noi bo giua 26 SMPL Queries
        smpl_tok = self.smpl_sa(smpl_tok, pos=smpl_pos)

        # 2) Sieu do thi Bo phan-Be mat: Gather -> Uncertainty-Gated Fusion -> Evolve -> Scatter
        h_macro = 0.0
        if self.use_hyper:
            hq = self.norm_he_q(hyper_tok)
            pkv = self.norm_pose_kv(pose_tok)
            vkv = self.norm_vis_kv(vis_tok)

            e_pose = self.gather_pose(hq + hyper_pos, pkv + pose_pos, pkv, attn_bias=self.pose_prior_bias)
            alpha_unc = F.softplus(self.unc_scale)
            # Chan diem co vis_unc >= 1e3 (48 diem day bi an khi drop3d) bang -1e4, con lai nhan -alpha_unc * log_b
            v_bias = torch.where(vis_unc > 500.0, torch.full_like(vis_unc, -1e4), -alpha_unc * vis_unc)
            e_vis = self.gather_vis(hq + hyper_pos, vkv + vis_pos, vkv, attn_bias=v_bias[:, None, None, :])

            gate = torch.sigmoid(self.hyper_gate(torch.cat([e_pose, e_vis], dim=-1))) * keep_s.to(dtype)
            e_fused = gate * e_pose + (1.0 - gate) * e_vis
            hyper_tok = hyper_tok + self.ls_gather * self.hyper_fuse_proj(e_fused)
            hyper_tok = self.hyper_evolve(hyper_tok, pos=hyper_pos)

            sq_m = self.norm_smpl_macro(smpl_tok)
            hkv = self.norm_he_kv(hyper_tok)
            h_macro = self.ls_macro * self.scatter_smpl(
                sq_m + smpl_pos, hkv + hyper_pos, hkv, attn_bias=self.smpl_prior_bias
            )

        # 3) Chi tiet vi mo: 26 SMPL Queries doc [17 Pose | 64 F8 + P Surface] (che 17 Pose khi keep_s = 0)
        fine_kv = torch.cat([pose_tok, vis_tok], dim=1)                             # (B, 17 + N_vis, D)
        fine_pos = torch.cat([pose_pos, vis_pos], dim=1)
        pose_mask = (1.0 - keep_s.float()).reshape(B, 1) * (-1e4)                   # (B, 1): 0 hoac -1e4
        pose_bias = pose_mask.expand(B, N_JOINT)
        vis_mask_bias = torch.where(vis_unc > 500.0, torch.full_like(vis_unc, -1e4), torch.zeros_like(vis_unc))
        fine_bias = torch.cat([pose_bias, vis_mask_bias], dim=1)[:, None, None, :]  # (B, 1, 1, 17 + N_vis)

        sq_f = self.norm_smpl_micro(smpl_tok)
        fkv = self.norm_fine_kv(fine_kv)
        h_micro = self.ls_micro * self.fine_smpl(sq_f + smpl_pos, fkv + fine_pos, fkv, attn_bias=fine_bias)

        smpl_tok = smpl_tok + h_macro + h_micro
        smpl_tok = smpl_tok + self.ls_ffn * self.smpl_ffn(self.norm_smpl_ffn(smpl_tok))

        # 4) Cap nhat nguoc ngu canh cho 17 Pose Nodes & 64 Global F8 Nodes
        if self.use_hyper:
            ctx_kv = torch.cat([hyper_tok, smpl_tok[:, :N_SMPL_ALL]], dim=1)
            ctx_pos = torch.cat([hyper_pos, smpl_pos[:, :N_SMPL_ALL]], dim=1)
            img_kv, img_kv_pos = hyper_tok, hyper_pos
        else:
            ctx_kv, ctx_pos = smpl_tok[:, :N_SMPL_ALL], smpl_pos[:, :N_SMPL_ALL]
            img_kv, img_kv_pos = smpl_tok[:, :N_SMPL_ALL], smpl_pos[:, :N_SMPL_ALL]

        pose_tok = self.pose_upd(pose_tok, pose_pos, ctx_kv, ctx_pos)
        f8_new = self.img_upd(vis_tok[:, :n_f8], vis_pos[:, :n_f8], img_kv, img_kv_pos)
        vis_tok = torch.cat([f8_new, vis_tok[:, n_f8:]], dim=1)
        return smpl_tok, hyper_tok, pose_tok, vis_tok


class IterativeNeural6DHead(nn.Module):
    """Khoi 4: Cap nhat tich luy truc tiep 22 ma tran xoay 6D tren SO(3) + Shape (10) + Camera (3) KHONG VPoser."""

    def __init__(self, dim, n_dec):
        super().__init__()
        self.n_dec = int(n_dec)
        mean = np.load(SMPL_MEAN_PARAMS)
        init_pose6d = torch.from_numpy(mean['pose'][:].astype('float32')).reshape(1, N_SMPL_ALL, 6)
        init_rot22 = rot6d_to_rotmat(init_pose6d[:, :N_SMPL_BODY].reshape(-1, 6)).reshape(1, N_SMPL_BODY, 3, 3)
        init_shape = torch.from_numpy(mean['shape'][:].astype('float32')).reshape(1, 10)
        ident_6d = torch.eye(3, dtype=torch.float32)[:, :2].reshape(1, 1, 6)        # [[1, 0, 0, 1, 0, 0]]

        self.register_buffer('init_pose6d', init_pose6d)
        self.register_buffer('init_rot22', init_rot22)
        self.register_buffer('init_shape', init_shape)
        self.register_buffer('ident_6d', ident_6d, persistent=False)

        self.pose_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim + 9), nn.Linear(dim + 9, dim // 2), nn.GELU(), nn.Linear(dim // 2, 6))
            for _ in range(self.n_dec)
        ])
        self.shape_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim + 10), nn.Linear(dim + 10, dim // 2), nn.GELU(), nn.Linear(dim // 2, 10))
            for _ in range(self.n_dec)
        ])
        self.cam_heads = nn.ModuleList([
            nn.Linear(dim, 3) if i == 0 else nn.Linear(dim + 3, 3)
            for i in range(self.n_dec)
        ])

        for ph in self.pose_heads:
            nn.init.normal_(ph[-1].weight, std=1e-3)
            nn.init.zeros_(ph[-1].bias)
        for sh in self.shape_heads:
            nn.init.normal_(sh[-1].weight, std=1e-3)
            nn.init.zeros_(sh[-1].bias)
        for ch in self.cam_heads:
            nn.init.normal_(ch.weight, std=1e-3)
            nn.init.zeros_(ch.bias)

    def init_state(self, B, device):
        R = self.init_rot22.expand(B, -1, -1, -1).contiguous()                      # (B, 22, 3, 3)
        shape = self.init_shape.expand(B, -1).contiguous()                          # (B, 10)
        cam = None
        return R, shape, cam

    def step(self, layer_idx, smpl_tok, cam_r, cam_c, prev_state):
        B = smpl_tok.shape[0]
        dtype = smpl_tok.dtype
        R_prev, shape_prev, cam_prev = prev_state

        # 22 khop xoay than/chi (khop goc 0 cong them cam_r cua CLIFF)
        q_pose = smpl_tok[:, :N_SMPL_BODY]
        if torch.is_tensor(cam_r):
            q_pose = torch.cat([q_pose[:, :1] + cam_r[:, None], q_pose[:, 1:]], dim=1)
        pose_in = torch.cat([q_pose, R_prev.reshape(B, N_SMPL_BODY, 9).to(dtype)], dim=-1)
        d6d = self.ident_6d + self.pose_heads[layer_idx](pose_in).float()           # (B, 22, 6)
        dR = rot6d_to_rotmat(d6d.reshape(-1, 6)).reshape(B, N_SMPL_BODY, 3, 3)
        R_curr = torch.matmul(R_prev, dR)                                           # (B, 22, 3, 3) khong detach!

        # Shape (10) & Camera (3)
        q_shape = smpl_tok[:, 24]
        d_shape = self.shape_heads[layer_idx](torch.cat([q_shape, shape_prev.to(dtype)], dim=-1)).float()
        shape_curr = shape_prev + d_shape

        q_cam = smpl_tok[:, 25] + (cam_c if torch.is_tensor(cam_c) else 0.0)
        if layer_idx == 0:
            cam_curr = self.cam_heads[0](q_cam).float()
        else:
            cam_curr = cam_prev + self.cam_heads[layer_idx](torch.cat([q_cam, cam_prev.to(dtype)], dim=-1)).float()

        return R_curr, shape_curr, cam_curr


class SelfCheckFeedback(nn.Module):
    """Phan hoi tu kiem chung vong kin giua tang l -> l+1 (chay o ca Train va Test):
      Nhung trang thai Mesh M^(l) + sai lech 3D so voi Lifter + sai lech chieu 2D so voi Refiner2D vao Queries tang sau.
    """

    def __init__(self, dim):
        super().__init__()
        self.pose_fb = nn.Sequential(
            nn.Linear(8, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
        )
        self.smpl_joint_fb = nn.Sequential(
            nn.Linear(12, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
        )
        self.smpl_shape_fb = nn.Sequential(
            nn.Linear(N_JOINT * 6 + 10, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
        )
        self.smpl_cam_fb = nn.Sequential(
            nn.Linear(N_JOINT * 2 + 3, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim),
        )
        for m in (self.pose_fb[-1], self.smpl_joint_fb[-1], self.smpl_shape_fb[-1], self.smpl_cam_fb[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, smpl_tok, pose_tok, out_l, j_h36m, lift_clean, xy_17, logb_17, keep_s):
        B = smpl_tok.shape[0]
        dtype = smpl_tok.dtype

        with torch.no_grad():
            mesh_cam = out_l['smpl_mesh_cam'].float()
            mesh_crop = out_l['smpl_mesh_crop'].float()
            j17_m = torch.matmul(j_h36m[None], mesh_cam)                            # (B, 17, 3)
            j17_m = j17_m - j17_m[:, 0:1]

            j17_crop = torch.matmul(j_h36m[None], mesh_crop)                        # (B, 17, 3)
            px = j17_crop[..., 0] / j17_crop[..., 2].clamp_min(1e-2) * cfg.DATASET.focal[0] + cfg.DATASET.princpt[0]
            py = j17_crop[..., 1] / j17_crop[..., 2].clamp_min(1e-2) * cfg.DATASET.focal[1] + cfg.DATASET.princpt[1]
            proj_xy = torch.stack([
                px / cfg.input_img_shape[1] * 2.0 - 1.0,
                py / cfg.input_img_shape[0] * 2.0 - 1.0,
            ], dim=-1).clamp(-2.0, 2.0)                                             # (B, 17, 2)

            conf_17 = torch.exp(-logb_17.float().clamp(0.0, 6.0))[..., None]        # (B, 17, 1)
            err_3d = ((j17_m - lift_clean.float()) * keep_s.float()).clamp(-1.0, 1.0)
            err_2d = ((proj_xy - xy_17.float()) * conf_17).clamp(-1.0, 1.0)

            j24_m = out_l['joint_cam'][:, :N_SMPL_ALL].float()                      # (B, 24, 3)
            rot24_flat = out_l['smpl_rotmat'].float().reshape(B, N_SMPL_ALL, 9)     # (B, 24, 9)
            shape_v = out_l['smpl_shape'].float()                                   # (B, 10)
            cam_v = out_l['cam_param'].float()                                      # (B, 3)

        pose_in = torch.cat([j17_m, err_3d, err_2d], dim=-1).to(dtype)              # (B, 17, 8)
        pose_tok = pose_tok + self.pose_fb(pose_in)

        d_joint = self.smpl_joint_fb(torch.cat([j24_m, rot24_flat], dim=-1).to(dtype))                  # (B, 24, D)
        d_shape = self.smpl_shape_fb(torch.cat([j17_m.flatten(1), err_3d.flatten(1), shape_v], dim=-1).to(dtype))[:, None]
        d_cam = self.smpl_cam_fb(torch.cat([err_2d.flatten(1), cam_v], dim=-1).to(dtype))[:, None]
        smpl_tok = smpl_tok + torch.cat([d_joint, d_shape, d_cam], dim=1)
        return smpl_tok, pose_tok


class V12Head(nn.Module):
    """Mang chinh FuseKin v12 (CM-PSHT): Sieu do thi Bo phan-Be mat + Hoi quy truc tiep 6D vong kin."""
    get_camera_trans = V8Head.get_camera_trans
    get_coord = V8Head.get_coord

    def __init__(self, dim=512, num_heads=8, mlp_ratio=2.0, drop=0.1,
                 n_enc=3, n_dec=4, num_hyperedges=16, lifter_dim=512, max_surf_pts=65,
                 use_hyper=True, use_lifter_lat=True, use_dense_surf=True, use_self_check=True,
                 use_cam_bbox=True, proj_grad=True):
        super().__init__()
        self.dim = int(dim)
        self.n_dec = int(n_dec)
        self.num_hyperedges = int(num_hyperedges)
        self.use_hyper = bool(use_hyper)
        self.use_dense_surf = bool(use_dense_surf)
        self.use_self_check = bool(use_self_check)
        self.use_cam_bbox = bool(use_cam_bbox)
        self.proj_grad = bool(proj_grad)

        # 1) Ma hoa vi tri 2D Fourier dung chung & CLIFF camera
        self.pe2d = SharedFourierPE2D(dim)
        self.cam_embed = CLIFFCamEmbed(dim) if self.use_cam_bbox else None

        # 2) Token hoa Posterior 3D & Anh-Be mat day
        self.pose_tokenizer = PosteriorLatentTokenizer(dim, lifter_dim=lifter_dim, use_lifter_lat=use_lifter_lat)
        self.vis_encoder = DenseSurfaceEncoder(
            dim, n_enc=n_enc, num_heads=num_heads, mlp_ratio=mlp_ratio, drop=drop, max_pts=max_surf_pts
        )

        # 3) Khoi tao 26 SMPL Queries & M Hyperedge Prototypes
        self.pose_init_emb = nn.Linear(6, dim)
        self.shape_init_emb = nn.Linear(10, dim)
        self.smpl_query_bias = nn.Parameter(torch.zeros(1, N_SMPL_QUERY, dim))
        self.smpl_pos = nn.Embedding(N_SMPL_QUERY, dim)
        self.smpl_init_norm = nn.LayerNorm(dim)

        self.hyper_proto = nn.Parameter(torch.randn(1, self.num_hyperedges, dim) * 0.02)
        self.hyper_pos = nn.Embedding(self.num_hyperedges, dim)

        # 4) Chuoi tang Sieu do thi Da phuong thuc + Dau ra 6D vong kin
        self.blocks = nn.ModuleList([
            CrossModalHypergraphBlock(
                dim, num_hyperedges=self.num_hyperedges, num_heads=num_heads,
                mlp_ratio=mlp_ratio, drop=drop, use_hyper=self.use_hyper
            )
            for _ in range(self.n_dec)
        ])
        self.head_6d = IterativeNeural6DHead(dim, self.n_dec)
        self.feedback_layers = nn.ModuleList([
            SelfCheckFeedback(dim) for _ in range(max(0, self.n_dec - 1))
        ]) if self.use_self_check else None

        # SMPL layer & regressor H36M-17 chuan de tu kiem chung / log
        from utils.smpl import SMPL as SMPLModel
        self.human_model = SMPLModel()
        self.human_model_layer = self.human_model.layer['neutral']
        self.register_buffer('joint_regressor_t', torch.from_numpy(self.human_model.joint_regressor).float())
        reg_path = os.path.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')
        self.register_buffer('j_h36m', torch.from_numpy(np.load(reg_path)).float(), persistent=False)

    def _init_smpl_queries(self, B, cam_r, cam_c, dtype):
        q_p = self.pose_init_emb(self.head_6d.init_pose6d.to(dtype)).expand(B, -1, -1)  # (B, 24, D)
        if torch.is_tensor(cam_r):
            q_p = torch.cat([q_p[:, :1] + cam_r[:, None], q_p[:, 1:]], dim=1)
        q_s = self.shape_init_emb(self.head_6d.init_shape.to(dtype))[:, None].expand(B, -1, -1)   # (B, 1, D)
        q_c = cam_c[:, None] if torch.is_tensor(cam_c) else torch.zeros_like(q_s)       # (B, 1, D)
        q = torch.cat([q_p, q_s, q_c], dim=1) + self.smpl_query_bias.to(dtype)
        return self.smpl_init_norm(q)

    def smpl_from_rotmat(self, R_body22, shape, cam_raw, is_train, cam_bbox=None):
        B = R_body22.shape[0]
        eye2 = torch.eye(3, device=R_body22.device, dtype=torch.float32)[None, None].expand(B, 2, 3, 3)
        R_full = torch.cat([R_body22.float(), eye2], dim=1)                         # (B, 24, 3, 3)

        aa22 = rotmat_to_aa_safe(R_body22.float().reshape(-1, 3, 3)).reshape(B, N_SMPL_BODY, 3)
        aa = torch.cat([aa22, torch.zeros(B, 2, 3, device=aa22.device, dtype=aa22.dtype)], dim=1).reshape(B, 72)
        shape_f = shape.float()
        cam_trans = self.get_camera_trans(cam_raw.float())
        joint_proj, joint_cam, mesh_cam, mesh_render = self.get_coord(aa, shape_f, cam_trans)

        if cam_bbox is not None:
            root_abs = mesh_render[:, :1] - mesh_cam[:, :1]
            cb = cam_bbox.float()
            R_inv = view_rot_torch(-cb[:, 0], -cb[:, 1]).to(mesh_render.dtype)
            mesh_crop = torch.einsum('bij,bvj->bvi', R_inv, mesh_render - root_abs) + root_abs
        else:
            mesh_crop = mesh_render

        if is_train:
            if self.proj_grad:
                mesh_render_det = mesh_crop
            else:
                _, _, _, mesh_render_det = self.get_coord(aa.detach(), shape_f, cam_trans)
        else:
            mesh_render_det = mesh_render

        return {
            'joint_proj': joint_proj,
            'joint_cam': joint_cam,
            'smpl_mesh_cam': mesh_cam,
            'smpl_mesh_cam_render': mesh_render,
            'smpl_mesh_cam_render_det': mesh_render_det,
            'smpl_mesh_crop': mesh_crop,
            'smpl_pose': aa,
            'smpl_rotmat': R_full,
            'smpl_shape': shape_f,
            'cam_param': cam_trans,
        }

    def forward(self, fmap, f16, lift, hyp, h_diff, xy_pts, logb_pts, valid_pts,
                keep_s, is_train=True, cam_bbox=None):
        B = fmap.shape[0]
        dtype = fmap.dtype
        lift_clean = lift

        if self.cam_embed is not None:
            assert cam_bbox is not None, 'v10_cam_bbox can cam_bbox (B, 3)'
            cam_p, cam_r, cam_c = self.cam_embed(cam_bbox, dtype)
        else:
            cam_p = cam_r = cam_c = 0.0

        xy_17 = xy_pts[:, :N_JOINT]
        logb_17 = logb_pts[:, :N_JOINT]

        # Step 1: Token hoa 17 Posterior Pose Nodes & (64 + P) Visual-Surface Nodes
        pose_tok, pose_pos = self.pose_tokenizer(
            lift, hyp, h_diff, xy_17, logb_17, self.pe2d, cam_p, keep_s
        )
        vis_tok, vis_pos, vis_unc, n_f8 = self.vis_encoder(
            fmap, f16, xy_pts, logb_pts, self.pe2d, valid_pts=valid_pts
        )

        # Step 2: Khoi tao 26 SMPL Queries & M Hyperedges
        smpl_tok = self._init_smpl_queries(B, cam_r, cam_c, dtype)
        smpl_pos = self.smpl_pos.weight[None].expand(B, -1, -1)
        hyper_tok = self.hyper_proto.to(dtype).expand(B, -1, -1)
        hyper_pos = self.hyper_pos.weight[None].expand(B, -1, -1)

        # Step 3: 4 tang Sieu do thi Da phuong thuc + Cap nhat 6D vong kin
        state = self.head_6d.init_state(B, fmap.device)
        layer_outs = []

        for i in range(self.n_dec):
            smpl_tok, hyper_tok, pose_tok, vis_tok = self.blocks[i](
                smpl_tok, smpl_pos, hyper_tok, hyper_pos,
                pose_tok, pose_pos, vis_tok, vis_pos, vis_unc, n_f8, keep_s
            )
            state = self.head_6d.step(i, smpl_tok, cam_r, cam_c, state)
            out_i = self.smpl_from_rotmat(state[0], state[1], state[2], is_train=is_train, cam_bbox=cam_bbox)
            layer_outs.append(out_i)

            if self.feedback_layers is not None and i < self.n_dec - 1:
                smpl_tok, pose_tok = self.feedback_layers[i](
                    smpl_tok, pose_tok, out_i, self.j_h36m, lift_clean, xy_17, logb_17, keep_s
                )

        # Step 4: Dong goi output gon sach (KHONG nhanh xuong phu ctx_3d, chi 5 loss chuan qua AWL)
        result = layer_outs[-1]
        result.pop('smpl_mesh_crop', None)
        if is_train:
            for o in layer_outs[:-1]:
                o.pop('smpl_mesh_crop', None)
            result['refine_history'] = layer_outs[:-1]
        else:
            result['refine_history'] = [{'smpl_mesh_cam': o['smpl_mesh_cam']} for o in layer_outs[:-1]]

        with torch.no_grad():
            j17_last = torch.matmul(self.j_h36m[None], result['smpl_mesh_cam'].float())
            j17_last = j17_last - j17_last[:, 0:1]

        result['privileged_3d'] = j17_last.detach()
        result['lifted_joints_3d'] = lift_clean.detach()
        result['feat_joint'] = pose_tok
        result['feat_global'] = smpl_tok.mean(dim=1)
        return result


class V12Net(nn.Module):
    """Vo boc FuseKin v12: Backbone ResNet-50 SPIN + Refiner2D/ImgLifter dong bang + V12Head (CM-PSHT)."""

    def __init__(self):
        super().__init__()
        self.mode = 'v12'
        self.backbone = ResNetBackbone(cfg.MODEL.resnet_type)
        self.backbone.enable_heatmap_fusion(N_JOINT)
        bb_src = cfg.MODEL.get('backbone_pretrained', '')
        if bb_src:
            self.backbone.load_pretrained(
                bb_src, spin_checkpoint=cfg.MODEL.get('spin_checkpoint',
                                                      'data_final/base_data/spin_model_checkpoint.pth.tar'),
                pose2d_checkpoint=cfg.MODEL.get('pose2d_checkpoint', ''))   # SimpleBaseline (2026-11-30)
        else:
            print('[CANH BAO] V12: backbone KHONG nap pretrain -> dac trung anh ngau nhien.')

        from utils.img_lifter_tools import load_img_lifter, load_frozen_refiner
        assert cfg.MODEL.imglift_checkpoint, 'FuseKin v12 can MODEL.imglift_checkpoint'
        cpu = torch.device('cpu')
        self.img_lifter, ck = load_img_lifter(cfg.MODEL.imglift_checkpoint, cpu)
        self.refiner2d = load_frozen_refiner(
            cfg.MODEL.get('imglift_refiner_checkpoint', '') or ck['refiner_ckpt'], cpu)
        for p in self.img_lifter.parameters():
            p.requires_grad = False
        self.img_lifter.eval()

        lifter_dim = int(self.img_lifter.denoiser.head.in_features)
        nc = int(getattr(self.img_lifter, 'num_ctx', 0))
        self.use_dense_surf = bool(cfg.MODEL.get('v12_use_dense_surf', False)) and (nc > 0)
        max_pts = (N_JOINT + nc) if self.use_dense_surf else N_JOINT
        self.drop3d_prob = float(cfg.MODEL.get('v12_drop3d_prob', 0.1))

        self.smpl_model = V12Head(
            dim=int(cfg.MODEL.v12_dim),
            num_heads=int(cfg.MODEL.v12_heads),
            mlp_ratio=float(cfg.MODEL.v12_mlp_ratio),
            drop=float(cfg.MODEL.v12_dropout),
            n_enc=int(cfg.MODEL.v12_enc_layers),
            n_dec=int(cfg.MODEL.v12_dec_layers),
            num_hyperedges=int(cfg.MODEL.v12_num_hyperedges),
            lifter_dim=lifter_dim,
            max_surf_pts=max_pts,
            use_hyper=bool(cfg.MODEL.get('v12_hyper_fusion', False)),
            use_lifter_lat=bool(cfg.MODEL.get('v12_use_lifter_lat', False)),
            use_dense_surf=self.use_dense_surf,
            use_self_check=bool(cfg.MODEL.get('v12_self_check', False)),
            use_cam_bbox=bool(cfg.MODEL.get('v10_cam_bbox', False)),
            proj_grad=bool(cfg.MODEL.get('v10_proj_grad', False)),
        )
        print(f'===> FuseKin v12 CM-PSHT (hyper={cfg.MODEL.get("v12_hyper_fusion", False)} '
              f'[M={cfg.MODEL.v12_num_hyperedges}] | lift_lat={cfg.MODEL.get("v12_use_lifter_lat", False)} '
              f'[Dl={lifter_dim}] | dense_surf={self.use_dense_surf} [P={max_pts}] | '
              f'self_check={cfg.MODEL.get("v12_self_check", False)} | rotmat_loss={cfg.MODEL.get("v12_rotmat_loss", False)}): '
              f'dim {cfg.MODEL.v12_dim} | heads {cfg.MODEL.v12_heads} | mlp x{cfg.MODEL.v12_mlp_ratio} | '
              f'enc {cfg.MODEL.v12_enc_layers} | dec {cfg.MODEL.v12_dec_layers} | '
              f'drop3d {self.drop3d_prob} | lifter {cfg.MODEL.imglift_checkpoint} '
              f'(K={cfg.MODEL.imglift_K}, S={cfg.MODEL.imglift_S})')

    def train(self, mode=True):
        super().train(mode)
        self.img_lifter.eval()
        self.refiner2d.eval()
        return self

    def _sample_keep_s(self, B, device, is_train):
        if bool(cfg.MODEL.get('v12_test_drop3d', False)):
            return torch.zeros(B, 1, 1, device=device, dtype=torch.float32)
        if is_train and self.drop3d_prob > 0.0:
            return (torch.rand(B, 1, 1, device=device) >= self.drop3d_prob).float()
        return torch.ones(B, 1, 1, device=device, dtype=torch.float32)

    @torch.no_grad()
    def lift(self, image, p2, jm, cam_bbox):
        """Chay Refiner2D + ImgLifter dong bang -> pose (B,17,3), hyp (B,K,17,3), h_diff (B,K,17,Dl), xy_all, logb_all."""
        from models.img_lifter import ImgLifter, aggregate
        from utils.img_lifter_tools import refiner_inputs, lifter_det
        B = image.shape[0]
        jm_flat = jm.reshape(B, N_JOINT).float()
        nc = int(getattr(self.img_lifter, 'num_ctx', 0))
        xy_all, logb_all, f8, fj = refiner_inputs(self.refiner2d, image, p2[..., :2].float(), jm_flat, N_JOINT + nc)
        cond7 = ImgLifter.make_cond7(xy_all, logb_all, lifter_det(jm_flat, nc), cam_bbox.float())
        gen = None
        if not self.training:
            gen = torch.Generator(device=image.device)
            gen.manual_seed(0)
        hyp, h_diff = self.img_lifter.sample(
            cond7, fj, f8, K=int(cfg.MODEL.imglift_K), S=int(cfg.MODEL.imglift_S),
            eta=1.0, generator=gen, return_hidden=True
        )
        pose = aggregate(hyp, xy_all, logb_all, 'mean')
        return pose - pose[:, 0:1], hyp - hyp[:, :, 0:1], h_diff, xy_all, logb_all

    def forward(self, image, joints, is_train=True, joints_mask=None, pose_2d=None, cam_bbox=None):
        assert cam_bbox is not None, "FuseKin v12 can inputs['cam_bbox']"
        B = image.shape[0]
        p2 = joints[:, 0] if joints.dim() == 4 else joints
        det_xy = p2[..., :2].float()
        if joints_mask is None:
            m = (p2[..., 2:3] > 0).float() if p2.shape[-1] >= 3 else torch.ones_like(det_xy[..., :1])
        else:
            m = (joints_mask.reshape(B, N_JOINT, 1).float() > 0).float()

        lift, hyp, h_diff, xy_all, logb_all = self.lift(image, p2, m, cam_bbox)
        keep_s = self._sample_keep_s(B, image.device, is_train=is_train)            # (B, 1, 1)

        # Khi keep_s = 1: dung toa do sach Refiner2D (+ 48 diem day). Khi keep_s = 0 (--drop3d): ve 100% OpenPose.
        ref_xy17 = xy_all[:, :N_JOINT].float()
        ref_lb17 = logb_all[:, :N_JOINT].float()
        ref_conf17 = torch.exp(-ref_lb17.clamp_min(0.0))[..., None].clamp(0.2, 1.0)

        hm_xy = torch.where(keep_s > 0.5, ref_xy17, det_xy)
        hm_mask = torch.where(keep_s > 0.5, ref_conf17, m)
        heat = make_heatmaps(hm_xy, hm_mask, size=image.shape[-1] // 4, sigma=float(cfg.MODEL.v3_heatmap_sigma))
        fmap, _, f16 = self.backbone(image, heatmap=heat, return_f16=True)

        det_xy_clean = det_xy * m
        det_lb17 = torch.where(m.squeeze(-1) > 0.5, torch.zeros_like(ref_lb17), torch.full_like(ref_lb17, 6.0))
        use_xy17 = torch.where(keep_s > 0.5, ref_xy17, det_xy_clean)
        use_lb17 = torch.where(keep_s.squeeze(-1) > 0.5, ref_lb17, det_lb17)
        valid_17 = torch.where(keep_s > 0.5, torch.ones_like(m), m)

        if self.use_dense_surf and xy_all.shape[1] > N_JOINT:
            xy_dense = xy_all[:, N_JOINT:].float()
            lb_dense = logb_all[:, N_JOINT:].float()
            valid_dense = keep_s.expand(B, xy_dense.shape[1], 1)
            xy_pts = torch.cat([use_xy17, xy_dense], dim=1)
            logb_pts = torch.cat([use_lb17, lb_dense], dim=1)
            valid_pts = torch.cat([valid_17, valid_dense], dim=1)
        else:
            xy_pts, logb_pts, valid_pts = use_xy17, use_lb17, valid_17

        return self.smpl_model(
            fmap, f16, lift, hyp, h_diff, xy_pts, logb_pts, valid_pts,
            keep_s=keep_s, is_train=is_train, cam_bbox=cam_bbox.float()
        )
