"""
lib/models/direct_lifter.py -- Direct 3D Pose + Uncertainty Lifter (2026-12-31, nguoi dung duyet):
  Hoi quy truc tiep 1 buoc (J17, sigma_3d) thay vi diffusion T=1000 K x S:
    - 100% gradient don vao pose cuoi (+ bone / angle) -> khong loang qua 1000 muc nhieu t.
    - Tai su dung MarkovLayer, bone_angle_losses tu img_lifter va sine_pos_2d tu fusekin_v8.
    - Head log_sigma doc h_17.detach() + Laplace NLL co dinh trong so (khong qua AWL) de do bat dinh
      khong keo lech pose hay backbone.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diff_lifter import Mlp
from models.fusekin_v8 import sine_pos_2d
from models.fusekin_v10 import view_rot_torch
from models.img_lifter import (
    COND_DIM, MarkovLayer, bone_angle_losses, mask_monitor, masked_pose_err, pseudo_sample_w,
)

try:
    from timm.models.layers import DropPath, trunc_normal_
except ImportError:
    from timm.layers import DropPath, trunc_normal_


class DirectLifterBlock(nn.Module):
    """Pre-norm ViT Block: Self-Attn (65 token) -> MarkovLayer (17 khop, cong log_b) -> Cross-Attn f8 -> FFN."""

    def __init__(self, dim, num_heads, mlp_ratio=2.0, drop_path=0.0, markov=False, markov_gate_b=False,
                 num_joints=17, markov_iters=0, markov_gate_positive=False, markov_msg_norm=False):
        super().__init__()
        self.num_joints = num_joints
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        if markov:
            self.norm_m = nn.LayerNorm(dim, eps=1e-6)
            self.markov = MarkovLayer(dim, num_joints, gate_b=markov_gate_b, iters=markov_iters,
                                      gate_positive=markov_gate_positive, msg_norm=markov_msg_norm)
        else:
            self.markov = None
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, img_tok, log_b=None):
        h = self.norm1(x)
        x = x + self.drop_path(self.self_attn(h, h, h, need_weights=False)[0])
        if self.markov is not None:
            J = self.num_joints
            xj = x[:, :J] + self.drop_path(self.markov(self.norm_m(x[:, :J]), log_b))
            x = torch.cat([xj, x[:, J:]], dim=1)
        h = self.norm2(x)
        x = x + self.drop_path(self.cross_attn(h, img_tok, img_tok, need_weights=False)[0])
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        return x


class DirectImgLifter(nn.Module):
    def __init__(self, num_joints=17, dim=256, depth=6, num_heads=8, mlp_ratio=2.0, drop_path=0.1,
                 img_ch=2048, feat_j_ch=256, num_ctx=0, markov=False, markov_gate_b=False,
                 markov_iters=0, markov_gate_positive=False, bone_paper=False, markov_msg_norm=False,
                 glob_img=False, use_f16_feat=False, ray_zbin=False, zbins=64, zrange=1.0):
        super().__init__()
        if int(markov_iters) < 0 or (markov_iters and not markov):
            raise ValueError('markov_iters > 0 can markov_layer=True; khong dung so am')
        if markov_gate_positive and not (markov and markov_gate_b):
            raise ValueError('markov_gate_positive can markov_layer va markov_gate_b')
        self.direct_mode = True
        self.num_joints = int(num_joints)
        self.num_ctx = int(num_ctx)
        self.bone_paper = bool(bone_paper)
        self.glob_img = bool(glob_img)
        self.use_f16_feat = bool(use_f16_feat)
        self.ray_zbin = bool(ray_zbin)
        self.zbins = int(zbins)
        self.zrange = float(zrange)

        self.cond_embed = nn.Sequential(nn.Linear(COND_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        self.featj_embed = nn.Sequential(nn.LayerNorm(feat_j_ch), nn.Linear(feat_j_ch, dim))
        if self.glob_img:
            self.glob_embed = nn.Sequential(nn.LayerNorm(img_ch), nn.Linear(img_ch, dim))
        self.joint_pos = nn.Parameter(torch.zeros(1, self.num_joints + self.num_ctx, dim))
        self.img_embed = nn.Sequential(nn.LayerNorm(img_ch), nn.Linear(img_ch, dim))

        dpr = [v.item() for v in torch.linspace(0, drop_path, depth)]
        self.blocks = nn.ModuleList([
            DirectLifterBlock(dim, num_heads, mlp_ratio, dpr[i], markov, markov_gate_b,
                              self.num_joints, markov_iters, markov_gate_positive, markov_msg_norm)
            for i in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)
        if self.ray_zbin:
            # [v2] Du doan trong he tia nhin crop: neo (x, y) theo ref_xy * scale_crop + d_xy, Z = 64 bin
            self.scale_head = nn.Linear(dim, 1)
            nn.init.zeros_(self.scale_head.weight)
            nn.init.zeros_(self.scale_head.bias)
            self.head_xy = nn.Linear(dim, 2)
            nn.init.normal_(self.head_xy.weight, std=1e-2)
            nn.init.zeros_(self.head_xy.bias)
            self.z_head = nn.Linear(dim, self.zbins)
            nn.init.normal_(self.z_head.weight, std=1e-2)
            nn.init.zeros_(self.z_head.bias)
            self.register_buffer('centers', torch.linspace(-self.zrange, self.zrange, self.zbins), persistent=False)
            non_root = torch.ones(1, self.num_joints, 1, dtype=torch.float32)
            non_root[:, 0, :] = 0.0
            self.register_buffer('non_root', non_root, persistent=False)
        else:
            self.head = nn.Linear(dim, 3)
        # Head do bat dinh 3D (doc h.detach() -> NLL khong keo pose / backbone)
        self.sigma_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 3))
        trunc_normal_(self.joint_pos, std=0.02)

    def encode_cond(self, cond7, feat_j, f8):
        P = self.num_joints + self.num_ctx
        assert cond7.shape[1] == P and feat_j.shape[1] == P, f'can {P} diem dieu kien, nhan {cond7.shape[1]}'
        c_j = self.cond_embed(cond7) + self.featj_embed(feat_j)
        if self.glob_img:
            c_j = c_j + self.glob_embed(f8.mean(dim=(2, 3)))[:, None, :]
        _, _, h, w = f8.shape
        img = f8.flatten(2).transpose(1, 2)
        pos2d = sine_pos_2d(h, w, c_j.shape[-1], img.device, img.dtype)[None]
        img_tok = self.img_embed(img) + pos2d
        return c_j, img_tok

    def _decode_ray_zbin(self, h, cond7):
        J = self.num_joints
        hf = h.float()
        ref_xy = cond7[:, :J, 0:2].float()
        cam_bbox = cond7[:, 0, 4:7].float()
        # softplus(0.5413) ~ 1.0 m lam moc khoi tao ty le 2D -> met
        s_crop = F.softplus(self.scale_head(hf[:, 0]) + 0.5413).clamp(0.2, 2.5)[:, None, :]
        xy_crop = ((ref_xy - ref_xy[:, 0:1]) * s_crop + self.head_xy(hf)) * self.non_root

        z_logits = self.z_head(hf)                                                # (B, 17, zbins)
        p_z = F.softmax(z_logits, dim=-1)
        z_exp = (p_z * self.centers[None, None, :]).sum(dim=-1, keepdim=True)
        z_var = (p_z * (self.centers[None, None, :] - z_exp) ** 2).sum(dim=-1, keepdim=True)
        z_std = torch.sqrt(z_var.clamp_min(1e-6)) * self.non_root
        j_crop = torch.cat([xy_crop, z_exp * self.non_root], dim=-1)              # (B, 17, 3)

        r_fwd = view_rot_torch(cam_bbox[:, 0], cam_bbox[:, 1])
        pred = torch.einsum('bij,bkj->bki', r_fwd, j_crop)
        pred = pred - pred[:, 0:1, :]
        return pred, z_logits, z_std

    def forward(self, cond7, feat_j, f8, return_sigma=False, return_zbin=False):
        J = self.num_joints
        c_j, img_tok = self.encode_cond(cond7, feat_j, f8)
        x = c_j + self.joint_pos
        log_b = cond7[:, :J, 2]
        for blk in self.blocks:
            x = blk(x, img_tok, log_b)
        h = self.final_norm(x[:, :J])
        z_logits = z_std = None
        if self.ray_zbin:
            pred, z_logits, z_std = self._decode_ray_zbin(h, cond7)
        else:
            pred = self.head(h)
            pred = pred - pred[:, 0:1, :]
        if return_sigma:
            log_sigma = self.sigma_head(h.detach()).clamp(-6.0, 2.0)
            if return_zbin:
                return pred, log_sigma, z_logits, z_std
            return pred, log_sigma
        return pred

    @torch.no_grad()
    def sample(self, cond7, feat_j, f8, K=1, S=1, eta=1.0, generator=None, return_hidden=False):
        """Tuong thich giao dien voi ImgLifter: tra (B, 1, 17, 3) met root-relative."""
        pred = self.forward(cond7, feat_j, f8, return_sigma=False)
        return pred[:, None]

    def loss(self, pose_3d, cond7, feat_j, f8, valid=None, w_bone=0.0, w_angle=0.0, w_nll=0.05,
             w_zbin=0.0, is3d=None, pseudo_z_w=1.0):
        B = pose_3d.shape[0]
        pred, log_sigma, z_logits, z_std = self.forward(cond7, feat_j, f8, return_sigma=True, return_zbin=True)
        gt = pose_3d - pose_3d[:, 0:1, :]
        v = torch.ones(B, device=pose_3d.device) if valid is None else valid.float()
        vs = v.sum().clamp_min(1.0)
        err = masked_pose_err(pred, gt, is3d, pseudo_z_w)
        sw = pseudo_sample_w(is3d, pseudo_z_w)
        terms = {'mpjpe': (err * v).sum() / vs}
        total = terms['mpjpe']
        if w_bone > 0 or w_angle > 0:
            bone, angle = bone_angle_losses(pred, gt, paper=self.bone_paper)
            ang_w = v if sw is None else v * sw
            # Che luon bone & angle khoi mau 3D gia (is_3D == 0); khi pseudo_z_w == 1.0 thi ang_w == v (nhu cu)
            asum = ang_w.sum().clamp_min(1.0)
            terms['bone'], terms['angle'] = (bone * ang_w).sum() / asum, (angle * ang_w).sum() / asum
            total = total + float(w_bone) * terms['bone'] + float(w_angle) * terms['angle']
        if self.ray_zbin and w_zbin > 0:
            # CE mem Gauss 1D cho z_crop, chi mau mocap (sw = 0 -> khong phat Z gia), bo Pelvis
            cb = cond7[:, 0, 4:7].float()
            r_inv = view_rot_torch(-cb[:, 0], -cb[:, 1])
            gt_crop = torch.einsum('bij,bkj->bki', r_inv, gt.float())
            R = self.zrange
            z_gt = gt_crop[..., 2].clamp(-R, R)
            width = 2.0 * R / max(self.zbins - 1, 1)
            with torch.no_grad():
                target = torch.softmax(-((self.centers[None, None] - z_gt[..., None]) / width) ** 2 / 2.0, dim=-1)
                zw = v if sw is None else v * sw
            ce = -(target * F.log_softmax(z_logits, dim=-1)).sum(dim=-1)[:, 1:]   # bo Pelvis
            terms['zbin'] = (ce.mean(-1) * zw).sum() / zw.sum().clamp_min(1.0)
            total = total + float(w_zbin) * terms['zbin']
        if w_nll > 0:
            # Laplace NLL tren loi detach, bo Pelvis (khop 0 luon bang 0)
            abs_e = (pred.detach() - gt).abs()[:, 1:]
            ls = log_sigma[:, 1:]
            nll_j = abs_e * torch.exp(-ls) + ls
            if sw is not None:
                nll_ps = (nll_j * torch.stack([torch.ones_like(sw), torch.ones_like(sw), sw], -1)[:, None]).mean((1, 2))
            else:
                nll_ps = nll_j.mean((1, 2))
            terms['nll'] = (nll_ps * v).sum() / vs
            total = total + float(w_nll) * terms['nll']
        with torch.no_grad():
            d = (pred - gt)[:, 1:]
            err_xy = (torch.norm(d[..., :2], dim=-1).mean(-1) * v).sum() / vs * 1000.0
            err_z = (d[..., 2].abs().mean(-1) * v).sum() / vs * 1000.0
            sig_mm = (torch.exp(log_sigma[:, 1:]).mean((1, 2)) * v).sum() / vs * 1000.0
            zstd_mm = (z_std[:, 1:].mean((1, 2)) * v).sum() / vs * 1000.0 if z_std is not None else 0.0
        self.last_terms = {k: float(x.detach()) for k, x in terms.items()}
        self.last_terms.update({
            'total': float(total.detach()),
            'err_xy_mm': float(err_xy),
            'err_z_mm': float(err_z),
            'sig_mm': float(sig_mm),
            'zstd_mm': float(zstd_mm),
        })
        if is3d is not None:
            self.last_terms.update(mask_monitor(pred.detach(), gt, is3d, v))
        return total, pred, log_sigma
