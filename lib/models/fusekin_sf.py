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
  [SF-lean §123, nhanh kinsign-rvq] bo GCN sua j3d GD1; HyperGCN chi L0 + L cuoi (bo cong g, nhanh part);
  cross-attn doc 17 khop + 2 diem / xuong; cap nhat khung xuong theo xuong (lat dau dz mem + delta, BCE dau).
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

# [sflean_v2] Phan lop be mat lop ngoai cung tren N16: 0 = nen / vat che ngoai, 1..14 = 14 bo phan giai phau SMPL
N_SURF_PARTS = 15
# 24 khop SMPL (Pelvis, L_Hip, R_Hip, Torso, L_Knee, R_Knee, Spine, L_Ankle, R_Ankle, Chest, L_Toe, R_Toe, Neck,
#   L_Thorax, R_Thorax, Head, L_Shoulder, R_Shoulder, L_Elbow, R_Elbow, L_Wrist, R_Wrist, L_Hand, R_Hand) -> 1..14:
#   1:Than, 2:Co-Dau, 3:Dui-P, 4:Cang-chan-P, 5:Ban-chan-P, 6:Dui-T, 7:Cang-chan-T, 8:Ban-chan-T,
#   9:Bap-tay-T, 10:Cang-tay-T, 11:Ban-tay-T, 12:Bap-tay-P, 13:Cang-tay-P, 14:Ban-tay-P
SMPL24_TO_PART14 = (
    1, 6, 3, 1, 7, 4, 1, 8, 5, 1,
    8, 5, 2, 1, 1, 2, 9, 12, 10, 13,
    11, 14, 11, 14,
)
# Moi xuong trong 16 H36M_BONES khop voi cac lop bo phan giai phau cua no tren ban do P_part
H36M_BONE_PARTS = (
    (1, 3), (3,), (4, 5), (1, 6), (6,), (7, 8), (1,), (1,), (2,), (2,),
    (1, 9), (9,), (10, 11), (1, 12), (12,), (13, 14),
)


def build_smpl_vert_part_id(smpl_layer):
    """Cong trong so LBS (6890, 24) cua SMPL_Layer theo 14 bo phan -> id bo phan (6890,) trong 1..14."""
    w = getattr(smpl_layer, 'th_weights', None)
    if w is None:
        w = getattr(smpl_layer, 'lbs_weights')
    w = w.detach().float().cpu()
    part_w = torch.zeros(w.shape[0], 14, dtype=torch.float32)
    for j, pid in enumerate(SMPL24_TO_PART14):
        part_w[:, pid - 1] += w[:, j]
    return part_w.argmax(dim=-1).long() + 1


def build_bone_part_mask():
    """Ma tran nhi phan (16, 15): hang xuong k bat 1.0 o cac lop bo phan thuoc xuong k."""
    m = torch.zeros(len(H36M_BONES), N_SURF_PARTS, dtype=torch.float32)
    for k, pids in enumerate(H36M_BONE_PARTS):
        for pid in pids:
            m[k, pid] = 1.0
    return m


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


def kin_tree():
    """Cay H36M-17: loai canh (17, 17) [nhan j, gui i] = 0 tu than, 1 cha->con (i la cha cua j), 2 con->cha,
    3 doi xung, -1 khong noi; va cac muc do sau tu goc (list cac list chi so khop, muc 0 = {pelvis})."""
    parent = [-1] * N_JOINT
    for p, c in H36M_BONES:
        parent[c] = p
    E = torch.full((N_JOINT, N_JOINT), -1, dtype=torch.long)
    for j in range(N_JOINT):
        E[j, j] = 0
    for p, c in H36M_BONES:
        E[c, p] = 1                                     # con nhan tu cha
        E[p, c] = 2                                     # cha nhan tu con
    for a, b in SYM_PAIRS:
        E[a, b] = E[b, a] = 3
    depth = [0] * N_JOINT
    for j in range(N_JOINT):
        k = j
        while parent[k] >= 0:
            depth[j] += 1
            k = parent[k]
    levels = [[j for j in range(N_JOINT) if depth[j] == d] for d in range(max(depth) + 1)]
    return E, levels


class KinAttnGCN(nn.Module):
    """[sf_gcn_mode 'kin_attn'] (2026-12-07, nguoi dung duyet; §76b nang cap 1) GCN attention co huong tren cay xuong.
      Diem chu y (nhan j <- gui i) = q_j . k_i / sqrt(d) + log(w3d_i) + bias[loai canh] (rieng moi head):
        khop gui sai (w3d ~ 0) gan nhu tat tieng; bias hoc duoc cho phep cha->con khac con->cha.
      Luot 0 (dong thoi): moi khop nghe {ban than, cha, con, doi xung} -> than nhan tin tu chi.
      Luot 1 (quet goc -> ngon theo muc do sau): khop con nghe {ban than, cha DA cap nhat, doi xung}
        -> 1 luot lan het chieu dai chi (pelvis -> co tay 5 buoc)."""

    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.h = int(num_heads)
        self.dh = dim // self.h
        E, levels = kin_tree()
        self.register_buffer('etype', E.clamp_min(0), persistent=False)                # (17, 17) chi so bias
        self.register_buffer('mask_all', E >= 0, persistent=False)                     # luot 0
        self.register_buffer('mask_down', (E == 0) | (E == 1) | (E == 3), persistent=False)   # luot 1
        self.levels = [torch.tensor(l, dtype=torch.long) for l in levels[1:]]          # bo muc 0 (pelvis)
        self.edge_bias = nn.Parameter(torch.zeros(2, self.h, 4))                       # (luot, head, loai canh)
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.qkv = nn.ModuleList([nn.Linear(dim, 3 * dim) for _ in range(2)])
        self.out = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.ffn_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
                                  for _ in range(2)])
        for m in self.out:                                                              # luc dau = identity
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _attn(self, p, h, rows, mask, logw):
        """Cap nhat cac khop `rows` (None = tat ca) bang attention co mask; tra phan cong them (B, R, D)."""
        B, J, D = h.shape
        q, k, v = self.qkv[p](self.norm[p](h)).chunk(3, dim=-1)
        if rows is not None:
            q = q[:, rows]
            mask = mask[rows]
            et = self.etype[rows]
        else:
            et = self.etype
        R = q.shape[1]
        q = q.reshape(B, R, self.h, self.dh).transpose(1, 2)                           # (B, H, R, dh)
        k = k.reshape(B, J, self.h, self.dh).transpose(1, 2)
        v = v.reshape(B, J, self.h, self.dh).transpose(1, 2)
        sc = (q.float() @ k.float().transpose(-2, -1)) * (self.dh ** -0.5)              # (B, H, R, J)
        sc = sc + self.edge_bias[p][:, et][None] + logw[:, None, None, :]               # bias canh + log w3d gui
        sc = sc.masked_fill(~mask[None, None], float('-inf'))
        a = torch.softmax(sc, dim=-1).to(v.dtype)
        o = (a @ v).transpose(1, 2).reshape(B, R, D)
        return self.out[p](o)

    def forward(self, h, w3d):
        logw = torch.log(w3d[..., 0].float().clamp_min(1e-3))                          # (B, 17) khop gui
        # Luot 0: dong thoi tren {than, cha, con, doi xung}
        h = h + self._attn(0, h, None, self.mask_all, logw)
        h = h + self.ffn[0](self.ffn_norm[0](h))
        # Luot 1: quet goc -> ngon, khop con doc cha da cap nhat
        for rows in self.levels:
            rows = rows.to(h.device)
            hr = h[:, rows] + self._attn(1, h, rows, self.mask_down, logw)
            hr = hr + self.ffn[1](self.ffn_norm[1](hr))
            h = h.index_copy(1, rows, hr.to(h.dtype))
        return h


# ============================================================================================================
# GD 1: Skeleton-First (khong dung anh)
# ============================================================================================================
class SkeletonFirst(nn.Module):
    """Cham (r3D, r2D) tu tin hieu KHONG phai anh -> j3d_init = lift (SF-lean: bo GCN) -> token khop thuan xuong."""
    _sample_keep3d = ReliabilityRouter._sample_keep3d       # cung co che drop3d (keep_s, v11_test_drop3d) voi v11

    def __init__(self, dim, drop3d_sample=0.2, drop3d_joint=0.1, rr_corrupt_prob=0.3, n_gcn=2, gcn_mode='plain'):
        super().__init__()
        assert gcn_mode in ('plain', 'kin_attn'), gcn_mode
        self.gcn_mode = gcn_mode
        self.drop3d_sample = float(drop3d_sample)
        self.drop3d_joint = float(drop3d_joint)
        self.rr_corrupt_prob = float(rr_corrupt_prob)

        # Buoc 2: cham diem (r3D, r2D) -- 15 dac trung khong-anh nhu JRE v11 (bo F16) + nhan dien khop
        self.jre_jid = nn.Embedding(N_JOINT, 16)
        self.jre_head = nn.Sequential(
            nn.Linear(15 + 16, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, 2),
        )

        # [SF-lean §123] BO GCN sua j3d cua GD1 (§115b: bo di mesh doi <= 0.2 mm, ctx 3DPW / OC tot hon).
        # j3d_init = lift; khop / mau bi drop3d lay tu the mau hoc duoc (thay vai tro dien khop cua GCN cu).
        self.prior_pose = nn.Parameter(torch.zeros(1, N_JOINT, 3))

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

        # 3) [SF-lean §123] j3d_init = lift (khop drop3d -> tu the mau hoc duoc), khong GCN
        j3d_init = lift.float() * keep3d + (1.0 - keep3d) * self.prior_pose.float()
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

    def forward(self, tgt, qpos_sa, qpos_ca, mem, mpos, ca_mask=None):
        """ca_mask (B * nhead, Nq, Nk) so thuc | None: cong vao diem cross-attn truoc softmax (sf_dist_bias)."""
        q = k = tgt + qpos_sa
        tgt = self.n1(tgt + self.d1(self.sa(q, k, tgt, need_weights=False)[0]))
        tgt = self.n2(tgt + self.d2(self.ca(tgt + qpos_ca, mem + mpos, mem, attn_mask=ca_mask,
                                            need_weights=False)[0]))
        tgt = self.n3(tgt + self.d3(self.l2(self.d0(F.relu(self.l1(tgt))))))
        return tgt


class SFFusionBlock(nn.Module):
    """5a: [3 SMPL | 17 khop] self-attn (qpos_3d) -> cross-attn doc [64 o F8 | 17 diem F16] (qpos_2d) -> F8 doc nguoc khop."""

    def __init__(self, dim, num_heads=8, use_bi_attn=True, dist_bias=False, smpl_in_fusion=True):
        super().__init__()
        self.use_bi_attn = bool(use_bi_attn)
        self.num_heads = int(num_heads)
        self.dist_bias = bool(dist_bias)
        self.smpl_in_fusion = bool(smpl_in_fusion)
        self.joint_from_img = DecLayer2(dim, nhead=num_heads)
        self.joint_norm = nn.LayerNorm(dim)
        if self.use_bi_attn:
            self.img_from_joint = CrossAttnBlock(dim, num_heads=num_heads, mlp_ratio=2.0, layer_scale=1e-2)
        if self.dist_bias:
            # (sf_dist_bias, §86) sigma rieng moi head, khoi tao rai 0.2 .. 1.0 (don vi toa do crop [-1, 1]):
            # head sigma nho doc cuc bo quanh khop, head sigma lon van nhin toan than
            self.log_sigma = nn.Parameter(torch.log(torch.linspace(0.2, 1.0, self.num_heads)))

    def dist_mask(self, xy, h, w, n_skip, dtype):
        """Thien lech khoang cach cho cross-attn: hang khop j, cot = [h*w tam o F8 | 17 diem F16 (= xy)]:
        bias = -||xy_j - vi tri cot||^2 / (2 sigma_head^2); n_skip hang dau (smpl_tok) = 0 (doc toan cuc).
        Thu tu o F8 = flatten(2) cua (h, w) (hang truoc) nhu mem2d / mpos2d. Tra (B * nhead, n_skip + 17, h*w + 17)."""
        B = xy.shape[0]
        dev = xy.device
        cy = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) / h * 2.0 - 1.0
        cx = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) / w * 2.0 - 1.0
        gy, gx = torch.meshgrid(cy, cx, indexing='ij')
        cells = torch.stack([gx, gy], dim=-1).reshape(1, h * w, 2).expand(B, -1, -1)  # (B, h*w, 2) = (x, y)
        p = xy.detach().float()                                                       # (B, 17, 2) diem chieu khop
        keys = torch.cat([cells, p], dim=1)                                           # (B, h*w + 17, 2)
        d2 = ((p[:, :, None] - keys[:, None]) ** 2).sum(-1)                           # (B, 17, Nk)
        sig2 = torch.exp(2.0 * self.log_sigma.float()).clamp_min(0.05 ** 2)           # (H,)
        bias = -d2[:, None] / (2.0 * sig2[None, :, None, None])                       # (B, H, 17, Nk)
        if n_skip:
            bias = torch.cat([bias.new_zeros(B, self.num_heads, n_skip, bias.shape[-1]), bias], dim=2)
        return bias.reshape(B * self.num_heads, bias.shape[2], bias.shape[3]).to(dtype)

    def forward(self, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d, sample_feat, sample_pos,
                xy=None, hw=None):
        mem = torch.cat([mem2d, sample_feat], dim=1)
        mpos = torch.cat([mpos2d, sample_pos], dim=1)
        if self.smpl_in_fusion:
            tgt = torch.cat([smpl_tok, joint_tok], dim=1)
            q_sa = torch.cat([smpl_pos, qpos_3d], dim=1)
            q_ca = torch.cat([smpl_pos, qpos_2d], dim=1)
        else:
            # (sf_no_smpl_fusion, §86) fusion CHI khop <-> anh; smpl_tok giu nguyen (query hang so cho head)
            tgt, q_sa, q_ca = joint_tok, qpos_3d, qpos_2d
        n_skip = N_SMPL_TOK if self.smpl_in_fusion else 0
        ca_mask = None
        if self.dist_bias:
            assert xy is not None and hw is not None, 'sf_dist_bias can xy (B, 17, 2) va (h, w) cua F8'
            ca_mask = self.dist_mask(xy, hw[0], hw[1], n_skip, tgt.dtype)
        tgt = self.joint_norm(self.joint_from_img(tgt, q_sa, q_ca, mem, mpos, ca_mask=ca_mask))
        if self.smpl_in_fusion:
            smpl_tok, joint_tok = tgt[:, :N_SMPL_TOK], tgt[:, N_SMPL_TOK:]
        else:
            joint_tok = tgt
        if self.use_bi_attn:
            mem2d = self.img_from_joint(mem2d, mpos2d, joint_tok, qpos_2d)          # key pos = qpos_2d
        return smpl_tok, joint_tok, mem2d


class CleanHyperGCNLayer(AdaptiveHyperGCNLayer):
    """[SF-lean §123] HyperGCN gon: nhanh xuong (attention tren ke xuong) + 5 chuoi chi (body) + 6 cap doi xung.
    BO cong g (§113b: g ~ 0.63 deu, thay hang so khong xau) va nhanh 10 bo phan (§113b: tat thi mesh tot hon 0.8-1.0)."""

    def __init__(self, dim, num_heads=4):
        super().__init__(dim, num_heads=num_heads, use_rr_hgcn=False)
        del self.conf_gate, self.part_in, self.part_mlp                              # khong dung nua
        idx, msk = sym_partner()
        self.register_buffer('sym_idx', idx, persistent=False)
        self.register_buffer('sym_mask', msk, persistent=False)
        self.sym_v = nn.Linear(dim, dim)
        self.fuse_out = nn.Sequential(nn.LayerNorm(3 * dim), nn.Linear(3 * dim, dim))

    def forward(self, jt):
        B, J, D = jt.shape
        h = self.norm_in(jt)

        q = self.q_bone(h).reshape(B, J, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_bone(h).reshape(B, J, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_bone(h).reshape(B, J, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.masked_fill(~self.bone_mask[None, None], float('-inf'))
        w_dyn = torch.sigmoid(self.alpha_dyn)
        attn = (1.0 - w_dyn) * self.bone_adj[None, None].to(h.dtype) + w_dyn * torch.softmax(scores, dim=-1)
        out_bone = (attn @ v).transpose(1, 2).reshape(B, J, D)

        # 5 chuoi chi: trung binh deu cac khop thuoc chuoi (khong con cong g)
        hb = self.Hb_mask.to(h.dtype)                                                # (17, 5)
        wb_norm = hb / hb.sum(dim=0, keepdim=True).clamp_min(1.0)
        body_tok = torch.einsum('je,bjd->bed', wb_norm, self.body_in(h))
        body_tok = body_tok + self.body_mlp(body_tok)
        hb_back = hb / hb.sum(dim=-1, keepdim=True).clamp_min(1.0)
        out_body = torch.einsum('je,bed->bjd', hb_back, body_tok)

        # doi xung: khop nhan tin tu khop cung ten ben kia
        out_sym = self.sym_v(h)[:, self.sym_idx] * self.sym_mask.to(h.dtype)

        merged = self.fuse_out(torch.cat([out_bone, out_body, out_sym], dim=-1))
        jt = jt + self.gamma1 * merged
        jt = jt + self.gamma2 * self.ffn(self.norm_ffn(jt))
        return jt, body_tok


class FrontSurfHead(nn.Module):
    """[sf_front_aux] Du doan be mat lop ngoai cung tren luoi N16 (B, D, 16, 16):
    v_own_logit (B, 1, 16, 16) thuoc nguoi dich, d_front (B, 1, 16, 16) met theo tia crop, p_part (B, 15, 16, 16)."""

    def __init__(self, dim, n_parts=N_SURF_PARTS):
        super().__init__()
        mid = dim // 2
        self.net = nn.Sequential(
            nn.Conv2d(dim, mid, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False),
            nn.GroupNorm(8, mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, 2 + int(n_parts), 1),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-2)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f16_feat):
        o = self.net(f16_feat.float())
        return o[:, 0:1], o[:, 1:2], o[:, 2:]


class DeformBoneReader(nn.Module):
    """[sf_deform_bone] Doc anh tai 3 diem linh hoat (t = 0.25, 0.50, 0.75 + dxy) doc moi xuong tren N16 / N32,
    loc vat che bang cong V_own va trich bang chung do sau mat truoc bone_evid (B, 16, 6) cho bone_head."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer('bone_p', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('bone_c', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('t_anc', torch.tensor([0.25, 0.50, 0.75], dtype=torch.float32).reshape(1, 1, 3, 1),
                             persistent=False)
        self.register_buffer('bone_part_mask', build_bone_part_mask(), persistent=False)
        self.off_norm = nn.LayerNorm(2 * dim)
        self.off_head = nn.Linear(2 * dim, 9)                                        # 3 diem x 2 dxy + 3 logit trong so
        nn.init.zeros_(self.off_head.weight)
        nn.init.zeros_(self.off_head.bias)

    def forward(self, feat_map, pos_mlp, joint_tok, j3d, xy, s_wp, d_ray, front_cat=None):
        B, D, _, _ = feat_map.shape
        nb = len(H36M_BONES)
        xy_p, xy_c = xy[:, self.bone_p].float(), xy[:, self.bone_c].float()          # (B, 16, 2)
        base_xy = xy_p[:, :, None, :] + self.t_anc * (xy_c - xy_p)[:, :, None, :]    # (B, 16, 3, 2)
        hb = self.off_norm(torch.cat([joint_tok[:, self.bone_c], joint_tok[:, self.bone_p]], dim=-1))
        raw = self.off_head(hb.float())                                              # (B, 16, 9)
        dxy = 0.10 * torch.tanh(raw[..., :6].reshape(B, nb, 3, 2))
        w_log = raw[..., 6:]                                                         # (B, 16, 3)
        pts_xy = (base_xy + dxy).clamp(-1.0 + 1e-4, 1.0 - 1e-4)                      # (B, 16, 3, 2)
        grid = pts_xy.reshape(B, nb * 3, 1, 2)
        f_pts = F.grid_sample(feat_map.float(), grid, mode='bilinear', align_corners=False)
        f_pts = f_pts.squeeze(-1).transpose(1, 2).reshape(B, nb, 3, D)               # (B, 16, 3, D)

        j_det = j3d.detach().float()
        z_j = (j_det * d_ray[:, None, :]).sum(dim=-1)                                # (B, 17) do sau theo tia crop
        z_p, z_c = z_j[:, self.bone_p], z_j[:, self.bone_c]
        z_pts = z_p[:, :, None] + self.t_anc[..., 0] * (z_c - z_p)[:, :, None]       # (B, 16, 3)

        if front_cat is not None:
            fd = F.grid_sample(front_cat, grid, mode='bilinear', align_corners=False)
            fd = fd.squeeze(-1).transpose(1, 2).reshape(B, nb, 3, 2 + N_SURF_PARTS)
            v_pts = fd[..., 0].clamp(0.0, 1.0)
            d_pts = fd[..., 1]
            p_pts = fd[..., 2:]
            pm_pts = (p_pts * self.bone_part_mask[None, :, None, :]).sum(dim=-1).clamp(0.0, 1.0)
        else:
            v_pts = pts_xy.new_ones(B, nb, 3)
            d_pts = z_pts
            pm_pts = v_pts

        w_pts = torch.softmax(w_log + torch.log(v_pts.clamp_min(0.05)), dim=-1)      # (B, 16, 3)
        bone_raw = (w_pts[..., None] * f_pts).sum(dim=2)                             # (B, 16, D) chua nhan cong V_own
        bone_vis = (w_pts[..., None] * v_pts[..., None] * f_pts).sum(dim=2).to(feat_map.dtype)
        bone_xy = (w_pts[..., None] * pts_xy).sum(dim=2)                             # (B, 16, 2) in [-1, 1]
        bone_pos = pos_mlp(bone_xy.to(feat_map.dtype))                               # (B, 16, D)

        dz_front = ((z_pts - d_pts) * w_pts).sum(dim=-1).clamp(-1.0, 1.0)
        slope_front = (d_pts[:, :, 2] - d_pts[:, :, 0]).clamp(-1.0, 1.0)
        dz_cur = (z_pts[:, :, 2] - z_pts[:, :, 0]).clamp(-1.0, 1.0)
        v_bone = (v_pts * w_pts).sum(dim=-1)
        pm_bone = (pm_pts * w_pts).sum(dim=-1)
        b3_len = torch.sqrt(((j_det[:, self.bone_c] - j_det[:, self.bone_p]) ** 2).sum(dim=-1) + 1e-6)
        b2_len = torch.sqrt(((xy_c - xy_p) ** 2).sum(dim=-1) + 1e-6)
        foreshort = (b2_len / (b3_len * s_wp + 1e-4)).clamp(0.0, 2.0)
        bone_evid = torch.stack([dz_front, slope_front, dz_cur, v_bone, pm_bone, foreshort], dim=-1)
        return bone_vis, bone_pos, bone_evid, bone_raw, bone_xy


class SFRefineStep(nn.Module):
    """[SF-lean §123] (HyperGCN neu use_hgcn) -> cap nhat khung xuong THEO XUONG thay delta tung khop:
    moi xuong (cha -> con) doan p_lat = sigmoid(logit) va delta (3); dz_moi = dz * (1 - 2 p_lat) roi + delta;
    dung lai 17 khop theo cay tu Pelvis. Ly do: §118b-§119b loi chinh cua lifter la DAU do sau tung xuong,
    cong delta tung khop (khoi tao ~0) khong co 'nut' lat dau. logit duoc giam sat BCE (base.py _sf_sign_loss).
    [sf_deform_bone] bone_head nhan them dac trung anh doc xuong (bone_vis) + bang chung mat truoc (bone_evid)
    va lat dau theo la ban bao toan do dai xuong 3D (khong co ngan xuong khi p_lat ~ 0.5)."""

    def __init__(self, dim, use_hgcn=True, deform_bone=False):
        super().__init__()
        self.use_hgcn = bool(use_hgcn)
        self.deform_bone = bool(deform_bone)
        if self.use_hgcn:
            self.hyper_gcn = CleanHyperGCNLayer(dim)
        self.register_buffer('bone_p', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('bone_c', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)
        self.bone_norm = nn.LayerNorm(2 * dim)
        if self.deform_bone:
            self.vis_norm = nn.LayerNorm(dim)
            self.bone_head = nn.Sequential(
                nn.Linear(3 * dim + 3 + 6, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, 4),
            )
        else:
            self.bone_head = nn.Sequential(nn.Linear(2 * dim + 3, dim // 2), nn.GELU(), nn.Linear(dim // 2, 4))
        nn.init.normal_(self.bone_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.bone_head[-1].bias)
        with torch.no_grad():
            self.bone_head[-1].bias[0] = -4.0                                        # luc dau p_lat ~ 0.018
        self.geom_feedback = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.geom_feedback[-1].weight)
        nn.init.zeros_(self.geom_feedback[-1].bias)

    def forward(self, joint_tok, j3d, body_tok=None, bone_vis=None, bone_evid=None):
        if self.use_hgcn:
            joint_tok, body_tok = self.hyper_gcn(joint_tok)
        j3d = j3d.float()
        b = j3d[:, self.bone_c] - j3d[:, self.bone_p]                                # (B, 16, 3)
        tok = torch.cat([joint_tok[:, self.bone_c], joint_tok[:, self.bone_p]], dim=-1)
        if self.deform_bone:
            assert bone_vis is not None and bone_evid is not None
            hin = torch.cat([self.bone_norm(tok).float(), self.vis_norm(bone_vis).float(),
                             b.detach(), bone_evid.float()], dim=-1)
            o = self.bone_head(hin)                                                  # (B, 16, 4)
            logit = o[..., 0]
            s_z = 1.0 - 2.0 * torch.sigmoid(logit)
            lb = torch.sqrt((b ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            b_ref = torch.stack([b[..., 0], b[..., 1], b[..., 2] * s_z], dim=-1)
            b_compass = b_ref * (lb / torch.sqrt((b_ref ** 2).sum(dim=-1, keepdim=True) + 1e-6))
            b_new = b_compass + o[..., 1:]
        else:
            o = self.bone_head(torch.cat([self.bone_norm(tok).float(), b.detach()], dim=-1))   # (B, 16, 4)
            logit = o[..., 0]
            p_flip = torch.sigmoid(logit)
            b_new = torch.stack([b[..., 0], b[..., 1], b[..., 2] * (1.0 - 2.0 * p_flip)], dim=-1) + o[..., 1:]
        J = [j3d.new_zeros(j3d.shape[0], 3)] + [None] * (N_JOINT - 1)
        for k, (p, c) in enumerate(H36M_BONES):                                      # cha luon duoc dung truoc con
            J[c] = J[p] + b_new[:, k]
        j3d_new = torch.stack(J, dim=1)                                              # (B, 17, 3) root-relative
        joint_tok = joint_tok + self.geom_feedback(j3d_new.detach().to(joint_tok.dtype))
        return joint_tok, body_tok, j3d_new, logit, b[..., 2].detach()


# ============================================================================================================
# [§113 sf_ccff] Tron da muc kieu CCFF (RT-DETR): tren-xuong (ngu nghia) + duoi-len (chi tiet)
#   F5 = mem2d sau img_enc (8x8, vai tro AIFI) | F4 = f16_proj(layer3) (16x16) | C3 = layer2 (32x32, 512 kenh)
#   -> N8 (thay mem2d), N16 (thay F16 lay mau tai khop), N32 (tang sf_ccff_n32_layer lay mau tai khop).
#   N8 / N16 cong them dau vao (residual) -> luc dau gan duong cu.
# ============================================================================================================
class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=1, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))


class CSPBlock(nn.Module):
    """Khoi CSP gon: 2 nhanh 1x1, nhanh 1 qua n conv 3x3, cong lai."""

    def __init__(self, cin, cout, n=2):
        super().__init__()
        self.c1 = ConvBNAct(cin, cout, 1)
        self.c2 = ConvBNAct(cin, cout, 1)
        self.m = nn.Sequential(*[ConvBNAct(cout, cout, 3) for _ in range(int(n))])

    def forward(self, x):
        return self.m(self.c1(x)) + self.c2(x)


class CCFF(nn.Module):
    def __init__(self, dim, c32=512, n=2):
        super().__init__()
        self.lat32 = ConvBNAct(c32, dim, 1)
        self.lat5 = ConvBNAct(dim, dim, 1)
        self.td16 = CSPBlock(2 * dim, dim, n)
        self.lat4 = ConvBNAct(dim, dim, 1)
        self.td32 = CSPBlock(2 * dim, dim, n)
        self.down32 = ConvBNAct(dim, dim, 3, 2)
        self.bu16 = CSPBlock(2 * dim, dim, n)
        self.down16 = ConvBNAct(dim, dim, 3, 2)
        self.bu8 = CSPBlock(2 * dim, dim, n)

    def forward(self, f5, f4, c3):
        """f5 (B, D, 8, 8), f4 (B, D, 16, 16), c3 (B, 512, 32, 32) -> n8, n16, n32 (B, D, *)."""
        f5, f4, c3 = f5.float(), f4.float(), c3.float()
        t5 = self.lat5(f5)
        p4 = self.td16(torch.cat([F.interpolate(t5, size=f4.shape[-2:], mode='nearest'), f4], 1))     # tren -> xuong
        t4 = self.lat4(p4)
        n32 = self.td32(torch.cat([F.interpolate(t4, size=c3.shape[-2:], mode='nearest'), self.lat32(c3)], 1))
        n16 = self.bu16(torch.cat([self.down32(n32), t4], 1))                                         # duoi -> len
        n8 = self.bu8(torch.cat([self.down16(n16), t5], 1))
        return n8 + f5, n16 + f4, n32


# ============================================================================================================
# GD 3: Head SMPL phan tach theo thu tu vat ly (1 lan; luc train ap phu o tang giua)
# ============================================================================================================
# [§133 sf_head_v3] 5 chuoi chi giai phau khop 1-1 voi thu tu V7_BODY cua body_tok (than-dau, tay P, tay T, chan P, chan T)
BODY5_JOINTS = (
    (0, 1, 4, 7, 8, 9, 10, 11, 14),
    (8, 14, 15, 16),
    (8, 11, 12, 13),
    (0, 1, 2, 3),
    (0, 4, 5, 6),
)
BODY5_BONES = (
    (0, 3, 6, 7, 8, 9, 10, 13),
    (13, 14, 15),
    (10, 11, 12),
    (0, 1, 2),
    (3, 4, 5),
)


class PhysOrderHead(nn.Module):
    """Root -> Pose (R_root^T x j3d, + doc [joint_tok | mem2d]) -> Shape (do dai xuong + doc mem2d) -> Camera (neo chieu).
    [sf_head_align_iters]: o tang cuoi, van bu them align_iters nhip tren (root_6d, vposer_z) theo sai lech 3D trong
    he chuan than R_cur^T (J_h36m(mesh) - ctx.detach()), giu nguyen shape / cam.
    [sf_head_v3]: ma hoa hinh hoc he chuan than (j3d_c, bdir) theo 5 chuoi chi giai phau khop voi body_tok (B, 5, D),
    tuong tac lien chuoi qua EncLayer va dua bu tia nhin crop cam_r vao truy van pose_read + vz_h."""

    def __init__(self, dim, vposer_ckpt='', align_iters=0, head_v3=False):
        super().__init__()
        import os
        import numpy as np
        n_bones = len(H36M_BONES)
        self.align_iters = int(align_iters)
        self.head_v3 = bool(head_v3)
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
        if self.head_v3:
            wb5 = torch.zeros(N_JOINT, len(BODY5_JOINTS), dtype=torch.float32)
            for ci, js in enumerate(BODY5_JOINTS):
                wb5[list(js), ci] = 1.0 / float(len(js))
            self.register_buffer('wb5', wb5, persistent=False)
            self.chain_jtok = nn.Linear(dim, dim)
            self.chain_b_in = nn.Linear(dim, dim)
            self.chain_geom = nn.ModuleList([
                nn.Sequential(nn.Linear((len(js) + len(bs)) * 3, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
                for js, bs in zip(BODY5_JOINTS, BODY5_BONES)
            ])
            self.chain_pos = nn.Embedding(len(BODY5_JOINTS), dim)
            self.chain_enc = EncLayer(dim, nhead=8, ff=2 * dim)
            for prm in self.chain_enc.parameters():
                if prm.dim() > 1:
                    nn.init.xavier_uniform_(prm)
            # cam_r tu CLIFFCamEmbed.to_root von khoi tao 0 -> cam_to_pose dung normal_(0.02), bias=0 de tranh diem yen ngua
            self.cam_to_pose = nn.Linear(dim, dim)
            nn.init.normal_(self.cam_to_pose.weight, std=0.02)
            nn.init.zeros_(self.cam_to_pose.bias)
        else:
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

        geom_tails = [cg[-1] for cg in self.chain_geom] if self.head_v3 else [self.canon_to_vposer[-1]]
        for m in [self.torso_to_root[-1], *geom_tails, self.len_to_shape[-1], self.wp_to_cam[-1]]:
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        for m in (self.root_out, self.vposer_out, self.shape_out, self.cam_out):     # luc dau ~ SMPL trung binh, z = 0
            nn.init.normal_(m.weight, std=1e-3)
            nn.init.zeros_(m.bias)

        if self.align_iters > 0:
            reg_path = os.path.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')
            self.register_buffer('j_h36m', torch.from_numpy(np.load(reg_path).astype('float32')), persistent=False)
            self.register_buffer('ident_root6d', torch.eye(3, dtype=torch.float32)[:, :2].reshape(1, 6),
                                 persistent=False)
            in_al = (N_JOINT + n_bones) * 3 + VPOSER_DIM + dim
            self.align_mlp = nn.Sequential(
                nn.Linear(in_al, dim), nn.LayerNorm(dim), nn.GELU(),
                nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(),
            )
            self.align_root = nn.Linear(dim, 6)
            self.align_vposer = nn.Linear(dim, VPOSER_DIM)
            for m in (self.align_root, self.align_vposer):                           # luc dau = khong sua (bang nhip 0)
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def align(self, root_6d, vposer_z, shape, vz_h, j3d, human_layer):
        """Van bu (root_6d, vposer_z) trong he chuan than theo sai lech J_h36m(mesh) - ctx.detach(); giu shape."""
        B = j3d.shape[0]
        ctx_tgt = (j3d.float() - j3d[:, 0:1].float()).detach()
        sh_det = shape.detach().float()
        zero_t = ctx_tgt.new_zeros(B, 3)
        vz_ctx = vz_h.float()
        err0_mm = None
        for it in range(self.align_iters):
            R_cur = rot6d_to_rotmat(root_6d.float()).reshape(B, 3, 3)
            root_aa = rotmat_to_aa_safe(R_cur).reshape(B, 1, 3)
            body_aa = self.vposer(vposer_z.float())
            aa = torch.cat([root_aa, body_aa.float()], dim=1).reshape(B, 72)
            m_cur, _ = human_layer(aa, sh_det, zero_t)
            j17_cur = torch.einsum('jv,bvc->bjc', self.j_h36m, m_cur)
            j17_cur = j17_cur - j17_cur[:, 0:1]
            if it == 0:
                with torch.no_grad():
                    err0_mm = torch.norm(j17_cur - ctx_tgt, dim=-1).mean(dim=-1) * 1000.0
            jm_c = torch.einsum('bji,bkj->bki', R_cur, j17_cur)
            jc_c = torch.einsum('bji,bkj->bki', R_cur, ctx_tgt)
            e_pos = (jm_c - jc_c) * 10.0                                             # don vi dm trong he chuan than
            bm = jm_c[:, self.bone_c_idx] - jm_c[:, self.bone_p_idx]
            um = bm / torch.norm(bm, dim=-1, keepdim=True).clamp_min(1e-6)
            bc = jc_c[:, self.bone_c_idx] - jc_c[:, self.bone_p_idx]
            uc = bc / torch.norm(bc, dim=-1, keepdim=True).clamp_min(1e-6)
            e_dir = um - uc
            h_al = self.align_mlp(torch.cat([e_pos.flatten(1), e_dir.flatten(1), vposer_z.float(), vz_ctx], dim=1))
            dR = rot6d_to_rotmat(self.ident_root6d + self.align_root(h_al))
            R_new = torch.bmm(R_cur, dR)                                             # nhan phai dR_local bat bien goc camera
            root_6d = R_new[:, :, :2].reshape(B, 6)
            vposer_z = vposer_z.float() + self.align_vposer(h_al)
        return root_6d, vposer_z, err0_mm

    def forward(self, smpl_tok, smpl_pos, joint_tok, qpos_2d, body_tok, j3d, mem2d, mpos2d, wp_feat, cam_r, cam_c,
                return_vz_h=False):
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
        if self.head_v3:
            g_tok = torch.stack([
                cg(torch.cat([j3d_c[:, js], bdir[:, bs]], dim=1).flatten(1))
                for cg, js, bs in zip(self.chain_geom, BODY5_JOINTS, BODY5_BONES)
            ], dim=1).to(joint_tok.dtype)                                            # (B, 5, D)
            j_chain = torch.einsum('jc,bjd->bcd', self.wb5.to(joint_tok.dtype), self.chain_jtok(joint_tok))
            c_tok = g_tok + j_chain + self.chain_b_in(body_tok.to(joint_tok.dtype))
            c_pos = self.chain_pos.weight[None].expand(B, -1, -1).to(joint_tok.dtype)
            c_tok = self.chain_enc(c_tok, c_pos)                                     # (B, 5, D)
            if torch.is_tensor(cam_r):
                cam_p = self.cam_to_pose(cam_r.to(pose_tok.dtype))                   # (B, D) bu tia nhin crop
                pose_q = pose_tok + cam_p[:, None]
            else:
                cam_p = 0.0
                pose_q = pose_tok
            kv = torch.cat([c_tok, joint_tok, mem2d], dim=1)
            kv_pos = torch.cat([c_pos, qpos_2d, mpos2d], dim=1)
            pose_r = self.pose_read(pose_q, pp, kv, kv_pos)[:, 0]
            vz_h = pose_r + self.body_readout(c_tok.flatten(1)) + cam_p
        else:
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
        if return_vz_h:
            return (root_6d, vposer_z, shape, cam), vz_h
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
# [§127 sf_head_res24] 24 query goc xoay SMPL sua phan du tren nhip 0 cua PhysOrderHead
#   SMPL : 0 Pelvis 1 L_Hip 2 R_Hip 3 Spine1 4 L_Knee 5 R_Knee 6 Spine2 7 L_Ankle 8 R_Ankle 9 Spine3 10 L_Foot
#          11 R_Foot 12 Neck 13 L_Collar 14 R_Collar 15 Head 16 L_Shoulder 17 R_Shoulder 18 L_Elbow 19 R_Elbow
#          20 L_Wrist 21 R_Wrist 22 L_Hand 23 R_Hand
#   H36M : 0 Pelvis 1 RHip 2 RKnee 3 RAnkle 4 LHip 5 LKnee 6 LAnkle 7 Torso 8 Neck 9 Nose 10 Head 11 LShoulder
#          12 LElbow 13 LWrist 14 RShoulder 15 RElbow 16 RWrist
# ============================================================================================================
SMPL24_FROM_H36M17 = (0, 4, 1, 7, 5, 2, 7, 6, 3, 8, 6, 3, 8, 8, 8, 10, 11, 14, 12, 15, 13, 16, 13, 16)
SMPL24_HAS_PAIR = (1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0)   # 1 = gan 1-1
N_RES24 = 22                                                                     # bo 2 ban tay (22, 23) = 0


class SMPL24ResHead(nn.Module):
    """[§127] Khoi tao tu nhip 0 (root_6d, VPoser z) -> R_0 cuc bo (B, 24, 3, 3). Moi query khop k =
    LN(id_k + Linear([R_0 6D, e_pos, e_dir, has_pair]) + Linear(joint_tok H36M tuong ung)); e_pos / e_dir = lech vi tri /
    huong xuong giua J_h36m(mesh_0) va ctx.detach() tren 17 khop H36M trong he chuan than R_root^T, gan sang 24 khop.
    n_layers x DecLayer2: self-attn 24 query, cross-attn doc [64 o mem2d | N16 tai hinh chieu khop SMPL cua mesh_0].
    Ra delta 6D (B, 22, 6), lop ra khoi tao 0 -> R_new[k] = R_0[k] @ rot6d(I + gate * delta[k]) (luc dau = nhip 0)."""

    def __init__(self, dim, n_layers=2, vown_gate=False):
        super().__init__()
        import os
        import numpy as np
        self.vown_gate = bool(vown_gate)
        self.register_buffer('map17', torch.tensor(SMPL24_FROM_H36M17, dtype=torch.long), persistent=False)
        self.register_buffer('has_pair', torch.tensor(SMPL24_HAS_PAIR, dtype=torch.float32).reshape(1, 24, 1),
                             persistent=False)
        par = [0] * N_JOINT
        for pa, ch in H36M_BONES:
            par[ch] = pa
        self.register_buffer('par17', torch.tensor(par, dtype=torch.long), persistent=False)
        reg_path = os.path.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')
        self.register_buffer('j_h36m', torch.from_numpy(np.load(reg_path).astype('float32')), persistent=False)
        self.register_buffer('ident6d', torch.eye(3, dtype=torch.float32)[:, :2].reshape(1, 1, 6), persistent=False)
        self.joint_id = nn.Embedding(24, dim)
        self.geom_in = nn.Linear(13, dim)                                            # [R_0 6D | e_pos 3 | e_dir 3 | co 1]
        self.tok_in = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([DecLayer2(dim, nhead=8) for _ in range(int(n_layers))])
        for m in self.layers:
            for prm in m.parameters():
                if prm.dim() > 1:
                    nn.init.xavier_uniform_(prm)
        self.delta_out = nn.Linear(dim, 6)
        nn.init.zeros_(self.delta_out.weight)                                        # luc dau R_new = R_0
        nn.init.zeros_(self.delta_out.bias)

    def forward(self, owner, p_0, joint_tok, j3d, mem2d, mpos2d, f16_feat, wp_feat, hw, is_train, cam_bbox,
                front_vown=None):
        from models.fusekin_v11 import aa_to_rotmat_safe
        root_6d, vposer_z, shape, cam = p_0
        B, D = joint_tok.shape[0], joint_tok.shape[-1]
        h, w = hw
        R_root = rot6d_to_rotmat(root_6d.float()).reshape(B, 3, 3)
        body_aa = owner.vposer(vposer_z).float()                                     # (B, 23, 3)
        R_body = aa_to_rotmat_safe(body_aa.reshape(-1, 3)).reshape(B, 23, 3, 3)
        R_0 = torch.cat([R_root[:, None], R_body], dim=1)                             # (B, 24, 3, 3) cuc bo, giu grad

        with torch.no_grad():                                                        # hinh hoc nhip 0 = dac trung vao
            aa0 = torch.cat([rotmat_to_aa_safe(R_root).reshape(B, 1, 3), body_aa], dim=1)
            aa0 = torch.cat([aa0[:, :22], torch.zeros_like(aa0[:, 22:])], dim=1).reshape(B, 72)
            m0, jt0 = owner.human_model_layer(aa0, shape.detach().float(), aa0.new_zeros(B, 3))
            j17 = torch.einsum('jv,bvc->bjc', self.j_h36m, m0.float())
            root0 = j17[:, 0:1]
            j17 = j17 - root0
            j24 = jt0[:, :24].float() - root0                                          # khop SMPL, cung goc Pelvis H36M
            ctx = (j3d.float() - j3d[:, 0:1].float()).detach()
            err0_mm = torch.norm(j17 - ctx, dim=-1).mean(dim=-1) * 1000.0
            Rt = R_root.detach()
            jm_c = torch.einsum('bji,bkj->bki', Rt, j17)                             # he chuan than R_root^T
            jc_c = torch.einsum('bji,bkj->bki', Rt, ctx)
            e_pos = (jm_c - jc_c) * 10.0                                             # dm
            bm = jm_c - jm_c[:, self.par17]
            bc = jc_c - jc_c[:, self.par17]
            e_dir = (bm / torch.norm(bm, dim=-1, keepdim=True).clamp_min(1e-6)
                     - bc / torch.norm(bc, dim=-1, keepdim=True).clamp_min(1e-6))     # Pelvis: 0
            s_wp = torch.exp(wp_feat[:, 0:1].detach().float())[:, None]              # (B, 1, 1)
            t_wp = wp_feat[:, 1:3].detach().float()[:, None]                          # (B, 1, 2)
            xy24 = (s_wp * j24[..., :2] + t_wp).clamp(-1.0 + 1e-4, 1.0 - 1e-4)        # (B, 24, 2) cung phep chieu ctx

        geom = torch.cat([R_0[..., :2].reshape(B, 24, 6).detach(), e_pos[:, self.map17], e_dir[:, self.map17],
                          self.has_pair.expand(B, -1, -1)], dim=-1)                   # (B, 24, 13)
        tok = self.tok_in(joint_tok[:, self.map17])                                  # giu grad -> nuoi GD2
        q = self.q_norm(self.joint_id.weight[None] + self.geom_in(geom.to(tok.dtype)) + tok)
        qpos_sa = self.joint_id.weight[None].expand(B, -1, -1)
        qpos_ca = sine_pos_pts(xy24, D, h, w).to(q.dtype)
        samp, samp_pos = owner.f16_sampler(f16_feat, (xy24 + 1.0) * 0.5)            # N16 tai khop SMPL (B, 24, D)
        mem = torch.cat([mem2d, samp.to(mem2d.dtype)], dim=1)
        mpos = torch.cat([mpos2d, samp_pos.to(mpos2d.dtype)], dim=1)
        for layer in self.layers:
            q = layer(q, qpos_sa, qpos_ca, mem, mpos)
        delta = self.delta_out(q[:, :N_RES24]).float()                               # (B, 22, 6)

        gate = delta.new_ones(B, N_RES24, 1)
        if self.vown_gate and front_vown is not None:                                # [tuy chon, sflean_v2] khop bi che -> tin VPoser
            g = F.grid_sample(front_vown.detach().float(), xy24[:, :N_RES24, None, :], mode='bilinear',
                              align_corners=False)                                   # (B, 1, 22, 1)
            gate = torch.sigmoid(g.squeeze(-1).transpose(1, 2))                      # (B, 22, 1)
        dR = rot6d_to_rotmat((self.ident6d + gate * delta).reshape(-1, 6)).reshape(B, N_RES24, 3, 3)
        R_new = torch.cat([torch.matmul(R_0[:, :N_RES24], dR), R_0[:, N_RES24:]], dim=1)
        aa_new = rotmat_to_aa_safe(R_new.reshape(-1, 3, 3)).reshape(B, 24, 3)
        out = owner.smpl_from_aa_v10(aa_new, shape, cam, is_train, cam_bbox)
        out['v10_vposer_z'] = vposer_z

        with torch.no_grad():
            tr = dR.diagonal(dim1=-2, dim2=-1).sum(-1)
            deg = torch.rad2deg(torch.acos(((tr - 1.0) * 0.5).clamp(-1.0, 1.0)))     # (B, 22) goc bu tung khop
            j17e = torch.einsum('jv,bvc->bjc', self.j_h36m, out['smpl_mesh_cam'].float())
            j17e = j17e - j17e[:, 0:1]
            err_mm = torch.norm(j17e - ctx, dim=-1).mean(dim=-1) * 1000.0
        out['sf_res24_delta'] = delta
        out['sf_res24_deg'] = deg
        out['sf_align_mm0'] = err0_mm                                                # mesh - ctx truoc res24
        out['sf_align_mm'] = err_mm                                                  # mesh - ctx sau res24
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
                 drop3d_sample=0.2, drop3d_joint=0.1, rr_corrupt_prob=0.3, n_gcn=2,
                 gcn_mode='plain', layer_rr=False, dist_bias=False, smpl_in_fusion=True, head_g=False, n_fix=0,
                 ccff=False, ccff_n32_layer=2, ccff_csp_n=2, align_iters=0,
                 front_aux=False, deform_bone=False, nce_proj=False, res24_layers=0, res24_vown_gate=False,
                 head_last_only=False, jnce_proj=False, head_v3=False):
        super().__init__()
        self.dim = int(dim)
        self.head_g = bool(head_g)
        self.layer_rr = bool(layer_rr)
        self.n_dec = int(n_dec)
        self.use_cam_bbox = bool(use_cam_bbox)
        self.proj_grad = bool(proj_grad)
        self.front_aux = bool(front_aux)
        self.deform_bone = bool(deform_bone)
        self.nce_proj = bool(nce_proj)
        self.jnce_proj = bool(jnce_proj)
        self.head_last_only = bool(head_last_only)

        self.img_proj = nn.Conv2d(img_ch, dim, 1)
        self.img_enc = nn.ModuleList([EncLayer(dim) for _ in range(int(n_enc))])
        self.f16_proj = nn.Conv2d(f16_ch, dim, 1)
        self.f16_sampler = F16Sampler(dim)
        self.ccff = bool(ccff)
        self.ccff_n32_layer = int(ccff_n32_layer)
        if self.ccff:                                                               # [§113 sf_ccff]
            self.ccff_mod = CCFF(dim, c32=512, n=ccff_csp_n)
            self.f32_sampler = F16Sampler(dim)                                       # lay mau N32 tai khop
        if self.front_aux:
            self.front_head = FrontSurfHead(dim)
        if self.deform_bone:
            self.bone_readers = nn.ModuleList([DeformBoneReader(dim) for _ in range(self.n_dec)])
        if self.nce_proj:
            self.nce_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128))
        if self.jnce_proj:
            self.jnce_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128))
        self.cam_embed = CLIFFCamEmbed(dim) if self.use_cam_bbox else None

        self.stage1 = SkeletonFirst(dim, drop3d_sample=drop3d_sample, drop3d_joint=drop3d_joint,
                                    rr_corrupt_prob=rr_corrupt_prob, n_gcn=n_gcn, gcn_mode=gcn_mode)

        self.smpl_tgt = nn.Parameter(torch.zeros(1, N_SMPL_TOK, dim))
        self.smpl_qpos = nn.Embedding(N_SMPL_TOK, dim)
        self.joint_qpos = nn.Embedding(N_JOINT, dim)
        self.pos3d_mlp = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.fusion_blocks = nn.ModuleList([SFFusionBlock(dim, use_bi_attn=use_bi_attn, dist_bias=dist_bias,
                                                          smpl_in_fusion=smpl_in_fusion) for _ in range(self.n_dec)])
        # [SF-lean §123] HyperGCN chi o tang dau va tang cuoi (§102 / §113b: L1-L2 khong dong gop cho khung xuong)
        self.refine_steps = nn.ModuleList([SFRefineStep(dim, use_hgcn=(i == 0 or i == self.n_dec - 1),
                                                        deform_bone=self.deform_bone)
                                           for i in range(self.n_dec)])
        # [SF-lean §123] diem doc anh: 17 khop + 2 diem tren moi xuong (1/3, 2/3)
        self.register_buffer('rd_p', torch.tensor([p for p, _ in H36M_BONES], dtype=torch.long), persistent=False)
        self.register_buffer('rd_c', torch.tensor([c for _, c in H36M_BONES], dtype=torch.long), persistent=False)

        assert not (head_g or layer_rr or dist_bias), '[SF-lean] da bo head_g / layer_rr / dist_bias'
        self.head = PhysOrderHead(dim, vposer_ckpt=vposer_ckpt, align_iters=align_iters, head_v3=head_v3)
        self.vposer = self.head.vposer
        # [§127 sf_head_res24] thay align (khong chay chong)
        assert int(res24_layers) == 0 or int(align_iters) == 0, '[§127] sf_head_res24 thay sf_head_align_iters'
        self.res24 = (SMPL24ResHead(dim, n_layers=int(res24_layers), vown_gate=res24_vown_gate)
                      if int(res24_layers) > 0 else None)

        for m in list(self.img_enc) + [b.joint_from_img for b in self.fusion_blocks]:
            for p in m.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

        from utils.smpl import SMPL as SMPLModel
        self.human_model = SMPLModel()
        self.human_model_layer = self.human_model.layer['neutral']
        self.register_buffer('joint_regressor_t', torch.from_numpy(self.human_model.joint_regressor).float())
        if self.front_aux:
            self.register_buffer('vert_part_id', build_smpl_vert_part_id(self.human_model_layer), persistent=False)

    def project(self, j3d, ref_xy, w_ref):
        """Diem doc anh = hinh chieu weak-perspective cua j3d (DETACH) khop vao 2D Refiner (trong so 1 / b^2).
        Tra xy (B, 17, 2) [-1, 1] va dac trung neo camera (B, 3) = (log s, tx, ty)."""
        P = j3d.detach()[..., :2]
        s, t = wp_fit(P, ref_xy.detach(), w_ref)
        xy = (s * P.float() + t).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
        wp_feat = torch.cat([torch.log(s[:, 0]), t[:, 0]], dim=-1)                   # (B, 3)
        return xy, wp_feat

    def read_pts(self, xy):
        """[SF-lean §123] Diem doc anh (B, 49, 2) in [-1, 1]: 17 khop + diem 1/3, 2/3 tren 16 xuong chieu 2D.
        Tin hieu truoc / sau cua xuong (che nhau, thu ngan) nam DOC doan xuong, khong chi o dau khop (§119b)."""
        a, b = xy[:, self.rd_p], xy[:, self.rd_c]
        return torch.cat([xy, a + (b - a) / 3.0, a + (b - a) * (2.0 / 3.0)], dim=1)

    def qpos3d(self, j3d):
        return self.joint_qpos.weight[None] + self.pos3d_mlp(j3d.detach().float())

    def forward(self, fmap, f16, op_xy, op_mask, is_train=True, cam_bbox=None,
                lift=None, hyp=None, ref_xy=None, ref_logb=None, keep_s=None, f32=None):
        assert lift is not None and hyp is not None and ref_xy is not None and ref_logb is not None
        B, _, h, w = fmap.shape
        D = self.dim

        mem2d, mpos2d, f16_feat = self.encode_image(fmap, f16)
        f32_feat = None
        if self.ccff:
            # [§113 sf_ccff] mem2d (B, 64, D) -> (B, D, h, w) -> CCFF -> N8 thay mem2d, N16 thay F16, N32 moi
            assert f32 is not None, 'sf_ccff can layer2 (f32) tu backbone'
            n8, n16, f32_feat = self.ccff_mod(mem2d.transpose(1, 2).reshape(B, D, h, w), f16_feat, f32)
            mem2d = n8.flatten(2).transpose(1, 2).to(mem2d.dtype)
            f16_feat = n16.to(f16_feat.dtype)
        front_vown = front_depth = front_part = front_cat = None
        if self.front_aux:
            front_vown, front_depth, front_part = self.front_head(f16_feat)
            front_cat = torch.cat([torch.sigmoid(front_vown.detach()),
                                   front_depth.detach(),
                                   torch.softmax(front_part.detach(), dim=1)], dim=1)   # (B, 17, 16, 16)
        if cam_bbox is not None:
            d_raw = torch.stack([cam_bbox[:, 0], cam_bbox[:, 1], torch.ones_like(cam_bbox[:, 0])], dim=-1).float()
            d_ray = d_raw / torch.sqrt((d_raw ** 2).sum(dim=-1, keepdim=True) + 1e-8)
        else:
            d_ray = fmap.new_tensor([0.0, 0.0, 1.0], dtype=torch.float32)[None].expand(B, -1)
        if self.cam_embed is not None:
            assert cam_bbox is not None, 'v10_cam_bbox can cam_bbox (B, 3)'
            cam_j, cam_r, cam_c = self.cam_embed(cam_bbox, fmap.dtype)
        else:
            cam_j = cam_r = cam_c = 0.0

        # GD 1: Skeleton-First (khong dung anh)
        j3d_init, joint_tok, aux = self.stage1(op_xy, op_mask, lift, hyp, ref_xy, ref_logb, cam_j,
                                               is_train=is_train, keep_s=keep_s)
        w_ref = 1.0 / torch.exp(ref_logb.float()).clamp_min(0.25) ** 2              # (B, 17) nhu _wp_reproj_residual

        # GD 2: n_dec tang [fusion doc anh (khop + diem doc xuong) | (HyperGCN o L0, L cuoi) + cap nhat theo xuong]
        smpl_tok = self.smpl_tgt.expand(B, -1, -1)
        smpl_pos = self.smpl_qpos.weight[None].expand(B, -1, -1)
        j3d = j3d_init
        xy, wp_feat = self.project(j3d, ref_xy, w_ref)
        rp_xys = [xy]
        j17_layers, hist_params, sign_logits, sign_bz = [], [], [], []
        body_tok = None
        params = None
        align_mm0 = None
        res_out = None
        bone_raw_last = bone_xy_last = None
        for i in range(self.n_dec):
            use_n32 = self.ccff and (i == self.ccff_n32_layer)
            sampler_i = self.f32_sampler if use_n32 else self.f16_sampler
            fmap_i = f32_feat if use_n32 else f16_feat
            bone_vis = bone_evid = None
            if self.deform_bone:
                uv_j = (xy + 1.0) * 0.5                                             # (B, 17, 2) in (0, 1)
                jf_i, jp_i = sampler_i(fmap_i, uv_j)
                s_wp = torch.exp(wp_feat[:, 0:1].detach().float())
                bone_vis, bone_pos, bone_evid, bone_raw_last, bone_xy_last = self.bone_readers[i](
                    fmap_i, sampler_i.pos_mlp, joint_tok, j3d, xy, s_wp, d_ray, front_cat=front_cat)
                sample_feat = torch.cat([jf_i, bone_vis], dim=1)                    # (B, 33, D)
                sample_pos = torch.cat([jp_i, bone_pos], dim=1)
            else:
                uv = (self.read_pts(xy) + 1.0) * 0.5                                # (B, 49, 2) in (0, 1)
                sample_feat, sample_pos = sampler_i(fmap_i, uv)
            qpos_2d = sine_pos_pts(xy, D, h, w).to(joint_tok.dtype)
            smpl_tok, joint_tok, mem2d = self.fusion_blocks[i](
                smpl_tok, joint_tok, smpl_pos, self.qpos3d(j3d), qpos_2d, mem2d, mpos2d, sample_feat, sample_pos,
                xy=xy, hw=(h, w))
            joint_tok, body_tok, j3d, s_logit, s_bz = self.refine_steps[i](
                joint_tok, j3d, body_tok, bone_vis=bone_vis, bone_evid=bone_evid)
            sign_logits.append(s_logit)
            sign_bz.append(s_bz)
            j17_layers.append(j3d)
            xy, wp_feat = self.project(j3d, ref_xy, w_ref)
            rp_xys.append(xy)
            last = (i == self.n_dec - 1)
            if last or (is_train and not self.head_last_only):
                # GD 3: head 1 lan o tang cuoi; luc train (khi khong bat head_last_only) ap phu o tang giua de tinh loss
                qpos_2d_new = sine_pos_pts(xy, D, h, w).to(joint_tok.dtype)
                if last and self.res24 is not None:
                    # [§127] nhip 0 PhysOrderHead (vao refine_history nuoi joint_tok) -> 24 query sua phan du 6D
                    p_0 = self.head(smpl_tok, smpl_pos, joint_tok, qpos_2d_new, body_tok, j3d, mem2d, mpos2d,
                                    wp_feat, cam_r, cam_c)
                    if is_train and not self.head_last_only:
                        hist_params.append(p_0)
                    res_out = self.res24(self, p_0, joint_tok, j3d, mem2d, mpos2d, f16_feat, wp_feat, (h, w),
                                         is_train, cam_bbox, front_vown=front_vown)
                elif last and self.head.align_iters > 0:
                    p_0, vz_h = self.head(smpl_tok, smpl_pos, joint_tok, qpos_2d_new, body_tok, j3d, mem2d, mpos2d,
                                          wp_feat, cam_r, cam_c, return_vz_h=True)
                    if is_train and not self.head_last_only:
                        hist_params.append(p_0)                                      # giu giam sat nhip 0 nuoi joint_tok
                    r_al, z_al, align_mm0 = self.head.align(p_0[0], p_0[1], p_0[2], vz_h, j3d, self.human_model_layer)
                    params = (r_al, z_al, p_0[2], p_0[3])
                else:
                    p_i = self.head(smpl_tok, smpl_pos, joint_tok, qpos_2d_new, body_tok, j3d, mem2d, mpos2d,
                                    wp_feat, cam_r, cam_c)
                    if last:
                        params = p_i
                    else:
                        hist_params.append(p_i)

        # GD 4: VPoser + SMPL (res24 da tu giai ma)
        result = res_out if res_out is not None else self.head.decode(self, params, is_train=is_train,
                                                                       cam_bbox=cam_bbox)
        result['refine_history'] = [self.head.decode(self, p, is_train=is_train, cam_bbox=cam_bbox)
                                    for p in hist_params] if is_train else []
        if is_train and align_mm0 is not None:
            with torch.no_grad():
                ctx_end = j17_layers[-1].float() - j17_layers[-1][:, 0:1].float()
                j17_end = torch.einsum('jv,bvc->bjc', self.head.j_h36m, result['smpl_mesh_cam'].float())
                j17_end = j17_end - j17_end[:, 0:1]
                result['sf_align_mm0'] = align_mm0
                result['sf_align_mm'] = torch.norm(j17_end - ctx_end, dim=-1).mean(dim=-1) * 1000.0
        result['ctx_3d'] = j17_layers[-1]
        result['privileged_3d'] = j17_layers[-1]
        result['lifted_joints_3d'] = lift.detach()
        result['feat_joint'] = joint_tok
        result['feat_global'] = smpl_tok.mean(dim=1)
        result['sf_j3d_init'] = j3d_init
        result['sf_j3d_layers'] = j17_layers
        result['sf_sign_logits'] = torch.stack(sign_logits, dim=1)                   # (B, L, 16) [SF-lean]
        result['sf_sign_bz'] = torch.stack(sign_bz, dim=1)                           # (B, L, 16) dz xuong dau vao tang
        if is_train:
            result['sf_n16'] = f16_feat                                              # [sflean_dinov3] dau ra N16 sau CCFF
            if self.front_aux:
                result['sf_front_vown'] = front_vown
                result['sf_front_depth'] = front_depth
                result['sf_front_part'] = front_part
            if self.nce_proj:
                if bone_raw_last is None:
                    mid_xy = 0.5 * (xy[:, self.rd_p] + xy[:, self.rd_c])             # (B, 16, 2)
                    bf = F.grid_sample(f16_feat.float(), mid_xy[:, :, None, :], mode='bilinear', align_corners=False)
                    bone_raw_last = bf.squeeze(-1).transpose(1, 2)
                    bone_xy_last = mid_xy
                result['sf_bone_nce'] = self.nce_head(bone_raw_last.float())         # (B, 16, 128)
                result['sf_bone_xy'] = bone_xy_last.detach().float()                 # (B, 16, 2)
                result['sf_nce_grid16'] = self.nce_head(f16_feat.float().flatten(2).transpose(1, 2))   # (B, 256, 128)
            if self.jnce_proj:
                jmap = self.jnce_head(f16_feat.float().permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                result['sf_jnce_map16'] = jmap                                       # (B, 128, 16, 16)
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
        # [§92 heatmap_30] heatmap vao backbone 30 khop SMPL (nhu JOTR) thay 17 khop H36M
        self.heatmap_30 = bool(cfg.MODEL.get('heatmap_30', False))
        if self.heatmap_30:
            assert not bool(cfg.MODEL.get('v11_ref_heatmap', False)), 'heatmap_30 khong dung chung v11_ref_heatmap'
        self.backbone.enable_heatmap_fusion(30 if self.heatmap_30 else N_JOINT)
        bb_src = cfg.MODEL.get('backbone_pretrained', '')
        if bb_src:
            self.backbone.load_pretrained(
                bb_src, spin_checkpoint=cfg.MODEL.get('spin_checkpoint',
                                                      'data_final/base_data/spin_model_checkpoint.pth.tar'),
                pose2d_checkpoint=cfg.MODEL.get('pose2d_checkpoint', ''),
                crowdnet_checkpoint=cfg.MODEL.get('crowdnet_checkpoint', ''))   # [§99] chi dung khi '3dcrowdnet'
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
            gcn_mode=str(cfg.MODEL.get('sf_gcn_mode', 'plain')),
            layer_rr=bool(cfg.MODEL.get('sf_layer_rr', False)),
            dist_bias=bool(cfg.MODEL.get('sf_dist_bias', False)),
            smpl_in_fusion=not bool(cfg.MODEL.get('sf_no_smpl_fusion', False)),
            head_g=bool(cfg.MODEL.get('sf_head_g', False)),                       # [sf_head_g] §109
            n_fix=int(cfg.MODEL.get('sf2_fix_iters', 0)),
            ccff=bool(cfg.MODEL.get('sf_ccff', False)),                             # [§113]
            ccff_n32_layer=int(cfg.MODEL.get('sf_ccff_n32_layer', 2)),
            ccff_csp_n=int(cfg.MODEL.get('sf_ccff_csp_n', 2)),
            align_iters=int(cfg.MODEL.get('sf_head_align_iters', 0)),
            front_aux=bool(cfg.MODEL.get('sf_front_aux', False)),
            deform_bone=bool(cfg.MODEL.get('sf_deform_bone', False)),
            nce_proj=bool(cfg.MODEL.get('sf_nce_proj', False)),
            res24_layers=(int(cfg.MODEL.get('sf_head_res24_layers', 2))
                          if bool(cfg.MODEL.get('sf_head_res24', False)) else 0),        # [§127]
            res24_vown_gate=bool(cfg.MODEL.get('sf_head_res24_vown_gate', False)),
            head_last_only=bool(cfg.MODEL.get('sf_head_last_only', False)),              # [§132]
            jnce_proj=bool(cfg.MODEL.get('sf_jnce_proj', False)),                        # [§133]
            head_v3=bool(cfg.MODEL.get('sf_head_v3', False)),                            # [§133]
        )
        self.ccff = bool(cfg.MODEL.get('sf_ccff', False))                           # [§113] V11Net.forward doc co nay
        n_par = sum(p.numel() for p in self.smpl_model.parameters() if p.requires_grad) / 1e6
        print(f'===> FuseKin SF (Skeleton-First): dim {cfg.MODEL.v11_dim} | dec {cfg.MODEL.v11_dec_layers} | '
              f'gcn {cfg.MODEL.get("sf_gcn_mode", "plain")}/{cfg.MODEL.get("sf_gcn_rounds", 2)} | '
              f'layer_rr {cfg.MODEL.get("sf_layer_rr", False)} | dist_bias {cfg.MODEL.get("sf_dist_bias", False)} | '
              f'no_smpl_fusion {cfg.MODEL.get("sf_no_smpl_fusion", False)} | '
              f'head_g {cfg.MODEL.get("sf_head_g", False)}/{cfg.MODEL.get("sf2_fix_iters", 0)} | '
              f'align_iters {cfg.MODEL.get("sf_head_align_iters", 0)} | '
              f'last_only {cfg.MODEL.get("sf_head_last_only", False)} | '
              f'head_v3 {cfg.MODEL.get("sf_head_v3", False)} | '
              f'res24 {cfg.MODEL.get("sf_head_res24", False)}/{cfg.MODEL.get("sf_head_res24_layers", 2)}'
              f'/vown {cfg.MODEL.get("sf_head_res24_vown_gate", False)} | '
              f'front_aux {cfg.MODEL.get("sf_front_aux", False)} | deform_bone {cfg.MODEL.get("sf_deform_bone", False)} | '
              f'nce_proj {cfg.MODEL.get("sf_nce_proj", False)} | jnce_proj {cfg.MODEL.get("sf_jnce_proj", False)} | '
              f'ccff {cfg.MODEL.get("sf_ccff", False)}/L{cfg.MODEL.get("sf_ccff_n32_layer", 2)} | bi_attn {cfg.MODEL.get("v11_bi_attn", False)} | '
              f'corrupt_p {cfg.MODEL.get("v11_rr_corrupt_prob", 0.3)} | drop3d ({self.drop3d_sample}, '
              f'{cfg.MODEL.get("v11_drop3d_joint", 0.1)}) | head train {n_par:.2f}M | lifter {cfg.MODEL.imglift_checkpoint}')
