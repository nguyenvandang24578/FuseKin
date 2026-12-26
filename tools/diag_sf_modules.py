"""
tools/diag_sf_modules.py (2026-12-09, nguoi dung duyet) -- Soi checkpoint FuseKin SF (lib/models/fusekin_sf.py) xem tung khoi
co lam viec hay bi khoi khac che. KHONG sua code mo hinh: dung hook bat dau vao roi tinh lai ben trong tool.
  A. Tham so tinh: layer-scale (gamma1 / gamma2) HyperGCN, bi-attn, head; sigmoid(alpha_dyn); do lon lop cuoi cac head delta.
     (Gia tri khoi tao de so: HyperGCN gamma 1e-3, CrossAttnBlock 1e-2, delta head std 1e-3, geom_feedback 0.)
  B. Thong ke dong tren max_samples mau moi tap:
     GD1  : |j3d_init - lift| (mm), Spearman(r3D, loi lift), MPJPE17 lift / j3d_init / tung tang.
     Fusion (moi tang): ty le ||self-attn|| / ||token||, ||cross-attn|| / ||token||; khop nghe smpl_tok bao nhieu (self-attn);
           cross-attn: phan chu y vao 17 diem F16 (so voi 64 o F8), vao diem F16 cua CHINH khop, entropy chuan hoa;
           bi-attn: ||gamma1 * attn|| / ||mem2d||.
     HyperGCN (moi tang): do lon 4 nhanh (xuong, bo phan, chuoi chi, doi xung), cong g TB, w_dyn,
           ||gamma1 * merged|| / ||token||, ||gamma2 * ffn|| / ||token||.
     Head : do lon tung thanh phan cong vao root / vposer_z / beta / cam (truoc va SAU lop Linear ra),
           pose_read chu y vao 17 joint_tok so voi 64 o mem2d.
  C. Anh: ban do cross-attn tang cuoi cua 4 khop (co tay T / P, co chan T / P) chong len anh, nhom ngau nhien / ctx dung
     nhieu nhat / ctx sai nhieu nhat. O F8 8x8 = mau nen; cham = 17 diem F16 (kich thuoc ~ trong so, do = diem cua chinh
     khop); x trang = GT 2D cua khop.
Chay (tu goc repo, can matplotlib):
  python tools/diag_sf_modules.py --cfg config/train_sf_jotrsup_fix_clean5_128k.yml \
    --ckpt experiment/sf_jotrsup_fix_clean5_128k/checkpoint/last.pth.tar --sets 3dpw,3dpw-crowd --gpu 0
Ket qua: <out_dir>/static.txt, report.txt, stats.json, <set>_attn_{random,best,worst}.jpg
  D. (2026-12-13, §102, --knockout) TAT tung phan HyperGCN LUC TEST (monkeypatch forward tung lop, KHONG sua model),
     chay lai CUNG cac mau, do: ctx va mesh (MPJPE / PA 14 khop, nhu dataset.evaluate) + MPJPE17 mesh / ctx tach khop
     detector KHONG thay (mask = 0, "khop sot") va khop THAY. Dieu kien:
       base | hg_off_all (bo ca residual merged + FFN, giu body_tok / part_tok cho head) | hg_off_L<i> (tung tang) |
       br_off_<bone|part|body|sym> (zero 1 nhanh truoc fuse_out, moi tang) | gate_const (cong g = TB theo kenh tren
       batch va khop -> bo phan biet theo khop / mau).
     Luu y: zero 1 nhanh doi thong ke LayerNorm trong fuse_out -> so do "nhanh nay co can khong", khong phai dong gop
     cong tinh. Ket qua them vao report.txt / stats.json (khoa 'knockout'). --no_diag: bo qua A-C, chi chay D.
     --train_sets Human36M,MuCo,MSCOCO,CrowdPose (§102c): chay D tren tap TRAIN (augmentation + 2D GT/PoseFix nhu luc
     train, seed co dinh; moi dieu kien dung CUNG batch). GT = khop H36M hoi quy tu mesh nhan (MSCOCO / CrowdPose la
     NeuralAnnot gia); chi tinh mau is_valid_fit = 1. "sot" = khop mask 0 cua 2D dau vao train.
  D2. (2026-12-16, §112, --img_ko) Anh co ich khong: TRON anh giua cac mau trong batch (hoan vi lech B/2, anh that
     nhung KHONG khop nguoi dang xet -> khong lech phan phoi nhu dat = 0) hoac TAT cross-attn khop <- anh. Dieu kien:
       base | img_shuffle_all (mem2d + F16 sai anh cho ca GD2 va head) | img_shuffle_gd2 (chi cross-attn GD2 doc anh
       sai; luong mem2d that van duoc bi-attn cap nhat cho head) | img_shuffle_head (chi mem2d head doc bi tron;
       chi PhysOrderHead) | ca_off_all / ca_off_L<i> (bo cross-attn joint_from_img, giu self-attn / FFN / HyperGCN).
     Thu tu mau duoc xao (seed) de batch tron nhieu sequence. Cung bang do nhu D. Dung voi --sets / --train_sets.
  D3. (2026-12-16, §115, --gd1_ko) Phan sua j3d cua GD1 co ich khong (dung chung vong lap D2):
       base | gd1_delta0 (delta_init = 0 -> j3d_init = lift, token GD1 cung tinh tu lift) |
       gd1_j3d_lift (giu token GD1 nhu cu, CHI thay j3d_init = lift cho GD2).
  D4. (2026-12-16, §116, --fit_ctx) MUC TRAN 'mesh bam khung xuong': lay SMPL cua mo hinh lam diem dau, toi uu
     --fit_steps buoc (Adam) de 17 khop H36M hoi quy tu mesh khop ctx_3d (detach, goc tai Pelvis), beta GIU NGUYEN.
       base | fit0 (giai ma lai 0 buoc, kiem tra khop base) | fit_aa (toi uu tu do axis-angle 22 khop) |
       fit_aa_reg (+ phat lech khoi pose ban dau) | fit_vposer (toi uu z VPoser + root -> pose hop ly).
     (2026-12-26, §136) Gauss-Newton thay Adam: fit_gn (z + goc goc) | fit_gn_z (chi z, giu goc goc cua head);
       --gn_iters vong, --gn_lam giu nghiem gan du doan cua head. Them cot MPVPE. Chon dieu kien bang --fit_conds.
  D5. (2026-12-17, §118, --flip_test) Student sua loi LAT DO SAU bang ANH hay bang hieu biet dang nguoi: luc test them
     nhieu lat do sau (_lift_depth_noise cua §100, moi mau, xac suat lat moi xuong --flip_bone_p, xoay --flip_rot) vao
     pose lifter (monkeypatch model.lift, KHONG sua model), cung nhieu cho moi dieu kien (seed):
       flip | flip_ca_off_all (bo cross-attn doc anh) | flip_img_shuffle_all (anh cua mau khac) | base | ca_off_all.
     Bang rieng: loi lifter (dau vao) / ctx tren khop BI LAT va khop khong lat; % phuc hoi = phan loi lat bi xoa.
     Doc: flip_ca_off_all van phuc hoi gan bang flip -> Student sua lat KHONG can anh (nhieu khong ep doc anh);
     mat phuc hoi -> Student co dung anh. Dung voi --sets va --train_sets (vd Human36M).
  D6. (2026-12-17, §119, --sign_test) DAU DO SAU tung xuong (truoc / sau so voi khop cha, theo truc z camera) cua
     lifter / ctx / mesh so voi GT, chi tinh xuong co |dz GT| > --sign_min_dz (m). Bao: % sai dau theo nhom xuong va theo
     khop con detector thay / sot; ctx (mesh) SUA bao nhieu % xuong lifter sai dau, PHA bao nhieu % xuong lifter dung dau.
     Muc tran biet dau: lap dau dz tung xuong theo GT (giu dx, dy, |dz|, dung lai theo cay xuong) cho lift va ctx ->
     MPJPE / PA 14 khop. Dung voi --sets va --train_sets.
     (§119c) --sign_bins: them bang theo khoang |dz GT| (chung, cang tay, dui) + muc tran khi CHI sua xuong |dz| > moc.
     (§120) --sign_hyp: voi xuong lifter sai dau, trong K gia thuyet cua ImgLifter co gia thuyet nao DUNG dau khong;
     do bat dong dau giua gia thuyet co bao duoc xuong sai khong (AUC); tran "chon dung gia thuyet tung xuong" = chi sua
     dau o xuong co >= 1 gia thuyet dung dau. --sign_hyp_K > 0 doi imglift_K luc test (DOI CA dau ra mo hinh vi lift = TB).
     Neu mesh xuong gan ctx -> nut that la buoc khung xuong -> mesh.
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
from collections import defaultdict

parser = argparse.ArgumentParser(description='Chan doan khoi FuseKin SF')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='test', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=600)
parser.add_argument('--num', type=int, default=4, help='so mau moi nhom anh (ngau nhien / dung / sai)')
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='output/diag_sf')
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--knockout', action='store_true', help='(§102) D: tat tung phan HyperGCN luc test')
parser.add_argument('--no_diag', action='store_true', help='(§102) bo qua A-C (chi chay knock-out)')
parser.add_argument('--train_sets', type=str, default='', help='(§102c) knock-out tren tap TRAIN, vd Human36M,MuCo')
parser.add_argument('--img_ko', action='store_true', help='(§112) D2: tron anh giua cac mau / tat cross-attn luc test')
parser.add_argument('--gd1_ko', action='store_true', help='(§115) D3: bo phan sua j3d cua GD1 luc test')
parser.add_argument('--fit_ctx', action='store_true', help='(§116) D4: toi uu SMPL luc test cho khop mesh bam ctx')
parser.add_argument('--fit_steps', type=int, default=100)
parser.add_argument('--fit_conds', type=str, default='',
                    help='(§136) dieu kien D4, cach nhau dau phay (rong = 5 dieu kien cu); base luon duoc chay')
parser.add_argument('--gn_iters', type=int, default=3, help='(§136) so vong Gauss-Newton')
parser.add_argument('--gn_lam', type=float, default=3e-3, help='(§136) he so phat ||p - p0||^2 (p = z, goc goc)')
parser.add_argument('--flip_test', action='store_true', help='(§118) D5: lat do sau pose lifter luc test, co / khong anh')
parser.add_argument('--flip_bone_p', type=float, default=0.25, help='(§118) xac suat lat moi xuong (nhu sf_lift_noise_bone_p)')
parser.add_argument('--flip_rot', type=float, default=0.0, help='(§118) xoay quanh truc doc +- do (0 = chi lat)')
parser.add_argument('--sign_test', action='store_true', help='(§119) D6: ti le sai dau do sau tung xuong + muc tran biet dau')
parser.add_argument('--sign_min_dz', type=float, default=0.03, help='(§119) chi tinh xuong co |dz GT| > nguong (m)')
parser.add_argument('--sign_bins', type=str, default='0.03,0.08,0.15', help='(§119c) moc khoang |dz GT| (m)')
parser.add_argument('--sign_hyp', action='store_true', help='(§120) D6 them: gia thuyet ImgLifter co dung dau khong')
parser.add_argument('--sign_hyp_K', type=int, default=0, help='(§120) >0: doi MODEL.imglift_K luc test')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.pw3d_test_gt2d = True          # tra GT 2D mesh de ve (khong doi dau vao)
assert cfg.MODEL.get('sf_e2e', False), 'tool nay chi cho FuseKin SF (MODEL.sf_e2e True)'

import __init_path  # noqa: F401
from utils.jotr_dataset import get_test_dataset
from models.ARTS import get_model

JN = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
      'LShoul', 'LElbow', 'LWrist', 'RShoul', 'RElbow', 'RWrist')
VIS_J = (13, 16, 6, 3)                     # co tay T, co tay P, co chan T, co chan P
NS = 3                                     # so smpl_tok dung truoc 17 khop trong fusion
LOG = []


def log(s=''):
    print(s)
    LOG.append(s)


def nrm(x):
    """Chuan L2 theo chieu cuoi, TB tren moi phan tu con lai -> float."""
    return float(torch.norm(x.float(), dim=-1).mean())


def spearman(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    ra, rb = np.argsort(np.argsort(a)).astype(np.float64), np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------------------------------------------------
# A. Tham so tinh
# ---------------------------------------------------------------------------------------------------------
def static_report(sm):
    log('=== A. THAM SO TINH (khoi tao de so: HyperGCN gamma 1e-3 | CrossAttnBlock gamma 1e-2 | delta std 1e-3 | geom 0) ===')
    s1 = sm.stage1
    log(f'GD1 delta_init[-1].weight |W|F = {float(s1.delta_init[-1].weight.norm()):.4f} '
        f'(khoi tao ~ {1e-3 * (s1.delta_init[-1].weight.numel() ** 0.5):.4f})')
    for i, (blk, st) in enumerate(zip(sm.fusion_blocks, sm.refine_steps)):
        hg = st.hyper_gcn
        line = (f'tang {i}: HGCN gamma1 {float(hg.gamma1.abs().mean()):.4f} gamma2 {float(hg.gamma2.abs().mean()):.4f} | '
                f'w_dyn {float(torch.sigmoid(hg.alpha_dyn)):.3f} | delta_3d |W|F {float(st.delta_3d_head[-1].weight.norm()):.4f} | '
                f'geom_fb |W|F {float(st.geom_feedback[-1].weight.norm()):.4f}')
        if getattr(blk, 'use_bi_attn', False):
            b = blk.img_from_joint
            line += f' | bi-attn gamma1 {float(b.gamma1.abs().mean()):.4f} gamma2 {float(b.gamma2.abs().mean()):.4f}'
        log(line)
    hd = sm.head
    for nm in ('pose_read', 'shape_read', 'cam_read'):
        b = getattr(hd, nm)
        log(f'head {nm}: gamma1 {float(b.gamma1.abs().mean()):.4f} gamma2 {float(b.gamma2.abs().mean()):.4f}')
    log()


# ---------------------------------------------------------------------------------------------------------
# Tinh lai ben trong cac khoi tu dau vao bat duoc
# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def dec_inside(layer, tgt, q_sa, q_ca, mem, mpos, ca_mask=None, ns=NS):
    """DecLayer2 (post-norm, eval): tra trong so self-attn (B, N, N), cross-attn (B, N, M) va ty le do lon.
    ca_mask: mat na thien lech khoang cach (sf_dist_bias) neu co; ns = so smpl_tok dung truoc khop (0 neu bo)."""
    q = tgt + q_sa
    sa_out, sa_w = layer.sa(q, q, tgt, need_weights=True, average_attn_weights=True)
    t1 = layer.n1(tgt + sa_out)
    ca_out, ca_w = layer.ca(t1 + q_ca, mem + mpos, mem, attn_mask=ca_mask, need_weights=True, average_attn_weights=True)
    j = slice(ns, None)
    return sa_w, ca_w, nrm(sa_out[:, j]) / nrm(tgt[:, j]), nrm(ca_out[:, j]) / nrm(t1[:, j])


@torch.no_grad()
def cab_inside(blk, q_tok, q_pos, kv_tok, kv_pos):
    """CrossAttnBlock (pre-norm + layer-scale): tra trong so (B, Nq, Nk), ||gamma1 * attn|| / ||q||."""
    qn, kvn = blk.norm_q(q_tok), blk.norm_kv(kv_tok)
    out, w = blk.attn(qn + q_pos, kvn + kv_pos, kvn, need_weights=True, average_attn_weights=True)
    return w, nrm(blk.gamma1 * out) / nrm(q_tok)


@torch.no_grad()
def hg_inside(hg, jt, j3d, r=None):
    """Lap lai CleanHyperGCNLayer.forward, tra do lon 4 nhanh va ty le residual."""
    B, J, D = jt.shape
    h = hg.norm_in(jt)
    g = torch.sigmoid(hg.conf_gate(torch.cat([h, j3d.to(h.dtype)], dim=-1)))
    if r is not None:
        g = g * r.to(g.dtype)
    g_scalar = g.mean(dim=-1, keepdim=True)
    hgt = h * g
    q = hg.q_bone(hgt).reshape(B, J, hg.num_heads, hg.head_dim).transpose(1, 2)
    k = hg.k_bone(hgt).reshape(B, J, hg.num_heads, hg.head_dim).transpose(1, 2)
    v = hg.v_bone(hgt).reshape(B, J, hg.num_heads, hg.head_dim).transpose(1, 2)
    sc = (q @ k.transpose(-2, -1)) * (hg.head_dim ** -0.5)
    sc = sc.masked_fill(~hg.bone_mask[None, None], float('-inf'))
    w_dyn = torch.sigmoid(hg.alpha_dyn)
    attn = (1.0 - w_dyn) * hg.bone_adj[None, None].to(h.dtype) + w_dyn * torch.softmax(sc, dim=-1)
    out_bone = (attn @ v).transpose(1, 2).reshape(B, J, D)
    wp = hg.Hp_mask[None].to(h.dtype) * (g_scalar + 1e-3)
    part = torch.einsum('bje,bjd->bed', wp / wp.sum(1, keepdim=True).clamp_min(1e-6), hg.part_in(hgt))
    part = part + hg.part_mlp(part)
    out_part = torch.einsum('je,bed->bjd', hg.Hp_mask.to(h.dtype) / hg.Hp_mask.sum(-1, keepdim=True).clamp_min(1.0), part)
    wb = hg.Hb_mask[None].to(h.dtype) * (g_scalar + 1e-3)
    body = torch.einsum('bje,bjd->bed', wb / wb.sum(1, keepdim=True).clamp_min(1e-6), hg.body_in(hgt))
    body = body + hg.body_mlp(body)
    out_body = torch.einsum('je,bed->bjd', hg.Hb_mask.to(h.dtype) / hg.Hb_mask.sum(-1, keepdim=True).clamp_min(1.0), body)
    out_sym = hg.sym_v(hgt)[:, hg.sym_idx] * hg.sym_mask.to(h.dtype)
    boost = 1.0 + 0.5 * (1.0 - g)
    merged = hg.fuse_out(torch.cat([out_bone, out_part * boost, out_body * boost, out_sym * boost], dim=-1))
    jt1 = jt + hg.gamma1 * merged
    ffn = hg.gamma2 * hg.ffn(hg.norm_ffn(jt1))
    sym_rows = hg.sym_mask[:, 0] > 0
    return {'bone': nrm(out_bone), 'part': nrm(out_part * boost), 'body': nrm(out_body * boost),
            'sym': nrm((out_sym * boost)[:, sym_rows]), 'g': float(g_scalar.mean()),
            'g_joint': g_scalar[..., 0].mean(0).cpu().numpy(), 'w_dyn': float(w_dyn),
            'res_merged': nrm(hg.gamma1 * merged) / nrm(jt), 'res_ffn': nrm(ffn) / nrm(jt1)}


@torch.no_grad()
def head_inside(hd, smpl_tok, smpl_pos, joint_tok, qpos_2d, body_tok, j3d, mem2d, mpos2d, wp_feat, cam_r, cam_c):
    """Lap lai PhysOrderHead.forward: do lon tung thanh phan (truoc / sau Linear ra) + chu y pose_read."""
    from models.fusekin_v8 import rot6d_to_rotmat
    B = j3d.shape[0]
    pose_tok, shape_tok, cam_tok = smpl_tok[:, 0:1], smpl_tok[:, 1:2], smpl_tok[:, 2:3]
    pp, sp, cp = smpl_pos[:, 0:1], smpl_pos[:, 1:2], smpl_pos[:, 2:3]
    res = {}

    def part(name, terms, lin):
        for k, v in terms.items():
            if not torch.is_tensor(v):
                continue
            res[f'{name}.{k}'] = nrm(v)
            res[f'{name}.{k}->out'] = nrm(F.linear(v.float(), lin.weight.float()))   # dong gop vao dau ra (bo bias)

    root_terms = {'pose_tok': pose_tok[:, 0], 'joint_tok_than': hd.root_readout(joint_tok[:, hd.torso_idx].flatten(1)),
                  'j3d_than': hd.torso_to_root(j3d[:, hd.torso_idx].float().flatten(1)), 'cam_r': cam_r}
    part('root', root_terms, hd.root_out)
    root_6d = hd.init_root6d + hd.root_out(sum(v for v in root_terms.values() if torch.is_tensor(v)))
    R = rot6d_to_rotmat(root_6d.float()).reshape(B, 3, 3)
    j3d_c = torch.einsum('bji,bkj->bki', R, j3d.float())
    bvec = j3d_c[:, hd.bone_c_idx] - j3d_c[:, hd.bone_p_idx]
    blen = torch.norm(bvec, dim=-1, keepdim=True).clamp_min(1e-6)
    kv = torch.cat([joint_tok, mem2d], dim=1)
    kv_pos = torch.cat([qpos_2d, mpos2d], dim=1)
    w_pose, _ = cab_inside(hd.pose_read, pose_tok, pp, kv, kv_pos)
    res['pose_read.chu_y_joint_tok'] = float(w_pose[:, 0, :joint_tok.shape[1]].sum(-1).mean())
    pose_r = hd.pose_read(pose_tok, pp, kv, kv_pos)[:, 0]
    part('vposer_z', {'doc_anh_khop(pose_read)': pose_r, 'body_tok': hd.body_readout(body_tok.flatten(1)),
                      'khung_xuong_chuan': hd.canon_to_vposer(torch.cat([j3d_c, bvec / blen], 1).flatten(1))},
         hd.vposer_out)
    part('beta', {'doc_anh(shape_read)': hd.shape_read(shape_tok, sp, mem2d, mpos2d)[:, 0],
                  'do_dai_xuong': hd.len_to_shape(blen.squeeze(-1))}, hd.shape_out)
    part('cam', {'doc_anh(cam_read)': hd.cam_read(cam_tok, cp, mem2d, mpos2d)[:, 0],
                 'neo_chieu': hd.wp_to_cam(wp_feat), 'cam_c': cam_c}, hd.cam_out)
    return res


# ---------------------------------------------------------------------------------------------------------
# B. Chay mot tap
# ---------------------------------------------------------------------------------------------------------
def add_hooks(sm, cap):
    hs = [sm.f16_sampler.register_forward_pre_hook(lambda m, a: cap['uv'].append(a[1].detach())),
          sm.stage1.register_forward_hook(lambda m, a, o: cap['s1'].append(o[2])),
          sm.head.register_forward_pre_hook(lambda m, a: cap['head'].append(tuple(x for x in a)))]
    for blk, st in zip(sm.fusion_blocks, sm.refine_steps):
        hs.append(blk.joint_from_img.register_forward_pre_hook(
            lambda m, a, kw: cap['dec'].append((a, kw.get('ca_mask'))), with_kwargs=True))
        if getattr(blk, 'use_bi_attn', False):
            hs.append(blk.img_from_joint.register_forward_pre_hook(lambda m, a: cap['bi'].append(a)))
        hs.append(st.hyper_gcn.register_forward_pre_hook(
            lambda m, a, kw: cap['hg'].append((a[0], a[1], kw.get('r'))), with_kwargs=True))
    return hs


@torch.no_grad()
def run_set(name, model, dev):
    sm = model.smpl_model
    L = sm.n_dec
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers)
    hm = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], dtype=torch.float32, device=dev)
    S = defaultdict(list)                 # thong ke vo huong (moi batch 1 gia tri)
    A = defaultdict(list)                 # mang theo mau
    cap = defaultdict(list)
    hooks = add_hooks(sm, cap)
    try:
        for inputs, targets, meta in loader:
            cap.clear()
            img = inputs['img'].to(dev).float()
            B = img.shape[0]
            jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
            out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                        cam_bbox=inputs['cam_bbox'].to(dev).float())
            gt = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt = gt - gt[:, 0:1]

            def err(p):
                p = p.float()
                return torch.norm((p - p[:, 0:1]) - gt, dim=-1) * 1000                   # (B, 17) mm

            lift, jinit = out['lifted_joints_3d'], out['sf_j3d_init']
            A['err_lift'].append(err(lift).mean(1).cpu().numpy())
            A['err_init'].append(err(jinit).mean(1).cpu().numpy())
            A['err_layers'].append(torch.stack([err(j).mean(1) for j in out['sf_j3d_layers']], 1).cpu().numpy())
            prev = jinit
            dl = []
            for j in out['sf_j3d_layers']:
                dl.append((torch.norm(j.float() - prev.float(), dim=-1).mean(1) * 1000))
                prev = j
            A['delta_layers'].append(torch.stack(dl, 1).cpu().numpy())
            A['d_init'].append((torch.norm(jinit.float() - lift.float(), dim=-1).mean(1) * 1000).cpu().numpy())
            A['r3d'].append(cap['s1'][0]['jre_pred'][..., 0].float().cpu().numpy())
            A['err_lift_j'].append(err(lift).cpu().numpy())
            if 'orig_joint_img' in targets:
                A['g2'].append((targets['orig_joint_img'].to(dev).float()[..., :2] / hm * 2 - 1).cpu().numpy())
            else:                                                                        # khong co GT 2D: ve ngoai khung
                A['g2'].append(np.full((B, 17, 2), -9.0, dtype=np.float32))

            ca_all, xy_all = [], []
            for i in range(L):
                ns = NS if getattr(sm.fusion_blocks[i], 'smpl_in_fusion', True) else 0
                d_args, d_mask = cap['dec'][i]
                sa_w, ca_w, rsa, rca = dec_inside(sm.fusion_blocks[i].joint_from_img, *d_args, ca_mask=d_mask, ns=ns)
                cj = ca_w[:, ns:]                                                        # (B, 17, 64 + 17)
                M8 = cj.shape[-1] - 17
                S[f'L{i}.fus_sa_ratio'].append(rsa)
                S[f'L{i}.fus_ca_ratio'].append(rca)
                if ns:
                    S[f'L{i}.khop_nghe_smpl_tok'].append(float(sa_w[:, ns:, :ns].sum(-1).mean()))
                S[f'L{i}.ca_vao_F16'].append(float(cj[..., M8:].sum(-1).mean()))
                own = cj[:, torch.arange(17), M8 + torch.arange(17)]
                S[f'L{i}.ca_vao_F16_cua_minh'].append(float(own.mean()))
                ent = -(cj.clamp_min(1e-9) * cj.clamp_min(1e-9).log()).sum(-1) / np.log(cj.shape[-1])
                S[f'L{i}.ca_entropy'].append(float(ent.mean()))
                ca_all.append(cj.half().cpu())
                xy_all.append((cap['uv'][i].float() * 2 - 1).cpu())
                if cap['bi']:
                    _, rbi = cab_inside(sm.fusion_blocks[i].img_from_joint, *cap['bi'][i])
                    S[f'L{i}.bi_attn_ratio'].append(rbi)
                jt, j3d_in, r_in = cap['hg'][i]
                for k, v in hg_inside(sm.refine_steps[i].hyper_gcn, jt, j3d_in, r_in).items():
                    (A if k == 'g_joint' else S)[f'L{i}.hg_{k}'].append(v if k != 'g_joint' else v[None])
            A['ca'].append(torch.stack(ca_all, 1).numpy())                               # (B, L, 17, 81)
            A['xy'].append(torch.stack(xy_all, 1).numpy())                               # (B, L, 17, 2)
            for k, v in head_inside(sm.head, *cap['head'][-1]).items():
                S[f'head.{k}'].append(v)
    finally:
        for hk in hooks:
            hk.remove()
    A = {k: np.concatenate(v) for k, v in A.items()}
    S = {k: float(np.mean(v)) for k, v in S.items()}
    A['ds'], A['idx'] = ds, idx
    return A, S


def report(name, A, S, L):
    log(f'=== B. {name} ({len(A["idx"])} mau, MPJPE17 mm) ===')
    el = A['err_layers'].mean(0)
    log(f'chuoi: lift {A["err_lift"].mean():.2f} -> j3d_init {A["err_init"].mean():.2f} -> '
        + ' -> '.join(f'L{i} {el[i]:.2f}' for i in range(L)))
    log(f'GD1: |j3d_init - lift| TB {A["d_init"].mean():.2f} mm | Spearman(r3D, loi lift) '
        f'{spearman(A["r3d"], A["err_lift_j"]):.3f} (am = r3D dung huong) | r3D TB {A["r3d"].mean():.3f}')
    log('|delta j3d| moi tang (mm): ' + ' | '.join(f'L{i} {A["delta_layers"][:, i].mean():.2f}' for i in range(L)))
    keys = ('fus_sa_ratio', 'fus_ca_ratio', 'khop_nghe_smpl_tok', 'ca_vao_F16', 'ca_vao_F16_cua_minh', 'ca_entropy',
            'bi_attn_ratio', 'hg_bone', 'hg_part', 'hg_body', 'hg_sym', 'hg_g', 'hg_w_dyn', 'hg_res_merged', 'hg_res_ffn')
    log(f'{"chi so":24s}' + ''.join(f'{"L" + str(i):>9s}' for i in range(L)))
    for k in keys:
        if f'L0.{k}' in S:
            log(f'{k:24s}' + ''.join(f'{S[f"L{i}.{k}"]:9.3f}' for i in range(L)))
    gj = np.concatenate([A[f'L{i}.hg_g_joint'] for i in range(L)], 0).reshape(L, -1, 17).mean(1)
    log('cong g HyperGCN theo khop (tang cuoi): ' + ' '.join(f'{JN[j]} {gj[-1, j]:.2f}' for j in range(17)))
    log('Head (do lon || thanh phan || va || dong gop vao dau ra ->out ||):')
    for k in sorted(k for k in S if k.startswith('head.')):
        log(f'   {k[5:]:45s} {S[k]:.4f}')
    log()


# ---------------------------------------------------------------------------------------------------------
# C. Ban do attention
# ---------------------------------------------------------------------------------------------------------
def get_crop(ds, i):
    img = ds[int(i)][0]['img']
    img = img.numpy() if torch.is_tensor(img) else np.asarray(img)
    return np.clip(img.transpose(1, 2, 0), 0, 1)


def attn_figure(name, A, sel, tag, path, h8=8, w8=8):
    n = len(sel)
    fig, axes = plt.subplots(n, len(VIS_J), figsize=(3.2 * len(VIS_J), 3.4 * n), squeeze=False)
    for r, k in enumerate(sel):
        img = get_crop(A['ds'], A['idx'][k])
        ca = A['ca'][k, -1].astype(np.float32)                                         # (17, 81) tang cuoi
        xy = (A['xy'][k, -1] + 1) * 128.0                                             # diem doc F16 tang cuoi
        g2 = (A['g2'][k] + 1) * 128.0
        M8 = ca.shape[-1] - 17
        for c, j in enumerate(VIS_J):
            ax = axes[r, c]
            ax.imshow(img)
            amap = ca[j, :M8].reshape(h8, w8)
            ax.imshow(amap / max(amap.max(), 1e-6), cmap='jet', alpha=0.45, extent=(0, 256, 256, 0),
                      interpolation='bilinear')
            wf = ca[j, M8:]
            cols = ['red' if q == j else 'cyan' for q in range(17)]
            ax.scatter(xy[:, 0], xy[:, 1], s=20 + 600 * wf, c=cols, edgecolors='black', linewidths=0.5)
            ax.scatter(g2[j, 0], g2[j, 1], marker='x', c='white', s=40, linewidths=1.5)
            ax.set_xlim(0, 256); ax.set_ylim(256, 0); ax.axis('off')
            ax.set_title(f'{JN[j]} | F8 {ca[j, :M8].sum():.2f} F16 {wf.sum():.2f} (minh {wf[j]:.2f})', fontsize=7)
        axes[r, 0].text(2, 12, f'#{A["idx"][k]} ctx {A["err_layers"][k, -1]:.0f} lift {A["err_lift"][k]:.0f} mm',
                        color='yellow', fontsize=7)
    fig.suptitle(f'{name} - {tag} | cross-attn tang cuoi (nen = 64 o F8, cham = 17 diem F16, do = cua chinh khop)',
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=70)
    plt.close(fig)
    print('luu', path)


# ---------------------------------------------------------------------------------------------------------
# D. (§102) Knock-out HyperGCN luc test
# ---------------------------------------------------------------------------------------------------------
KO_BRANCHES = ('bone', 'part', 'body', 'sym')


def hg_forward_ko(hg, jt, j3d, r=None):
    """Thay CleanHyperGCNLayer.forward cho 1 lop theo hg._ko: None (nhu cu) | 'off' | 'br_<ten>' | 'gate_const'."""
    from models.fusekin_sf import CleanHyperGCNLayer
    mode = getattr(hg, '_ko', None)
    if mode is None:
        return CleanHyperGCNLayer.forward(hg, jt, j3d, r=r)
    if mode == 'off':
        # bo residual (merged + FFN): token khop giu nguyen; body_tok / part_tok van tinh nhu cu cho head
        _, body_tok, part_tok = CleanHyperGCNLayer.forward(hg, jt, j3d, r=r)
        return jt, body_tok, part_tok
    B, J, D = jt.shape
    h = hg.norm_in(jt)
    g = torch.sigmoid(hg.conf_gate(torch.cat([h, j3d.to(h.dtype)], dim=-1)))
    if r is not None:
        g = g * r.to(g.dtype)
    if mode == 'gate_const':
        g = g.mean(dim=(0, 1), keepdim=True).expand_as(g)                 # bo phan biet theo khop / mau
    g_scalar = g.mean(dim=-1, keepdim=True)
    hgt = h * g
    q = hg.q_bone(hgt).reshape(B, J, hg.num_heads, hg.head_dim).transpose(1, 2)
    k = hg.k_bone(hgt).reshape(B, J, hg.num_heads, hg.head_dim).transpose(1, 2)
    v = hg.v_bone(hgt).reshape(B, J, hg.num_heads, hg.head_dim).transpose(1, 2)
    sc = (q @ k.transpose(-2, -1)) * (hg.head_dim ** -0.5)
    if r is not None:
        sc = sc + torch.log(r[..., 0].float().clamp_min(1e-3)).to(sc.dtype)[:, None, None, :]
    sc = sc.masked_fill(~hg.bone_mask[None, None], float('-inf'))
    w_dyn = torch.sigmoid(hg.alpha_dyn)
    attn = (1.0 - w_dyn) * hg.bone_adj[None, None].to(h.dtype) + w_dyn * torch.softmax(sc, dim=-1)
    out_bone = (attn @ v).transpose(1, 2).reshape(B, J, D)
    wp = hg.Hp_mask[None].to(h.dtype) * (g_scalar + 1e-3)
    part_tok = torch.einsum('bje,bjd->bed', wp / wp.sum(1, keepdim=True).clamp_min(1e-6), hg.part_in(hgt))
    part_tok = part_tok + hg.part_mlp(part_tok)
    out_part = torch.einsum('je,bed->bjd', hg.Hp_mask.to(h.dtype) / hg.Hp_mask.sum(-1, keepdim=True).clamp_min(1.0),
                            part_tok)
    wb = hg.Hb_mask[None].to(h.dtype) * (g_scalar + 1e-3)
    body_tok = torch.einsum('bje,bjd->bed', wb / wb.sum(1, keepdim=True).clamp_min(1e-6), hg.body_in(hgt))
    body_tok = body_tok + hg.body_mlp(body_tok)
    out_body = torch.einsum('je,bed->bjd', hg.Hb_mask.to(h.dtype) / hg.Hb_mask.sum(-1, keepdim=True).clamp_min(1.0),
                            body_tok)
    out_sym = hg.sym_v(hgt)[:, hg.sym_idx] * hg.sym_mask.to(h.dtype)
    boost = 1.0 + 0.5 * (1.0 - g)
    br = {'bone': out_bone, 'part': out_part * boost, 'body': out_body * boost, 'sym': out_sym * boost}
    if mode.startswith('br_'):
        br[mode[3:]] = torch.zeros_like(br[mode[3:]])
    merged = hg.fuse_out(torch.cat([br[b] for b in KO_BRANCHES], dim=-1))
    jt = jt + hg.gamma1 * merged
    jt = jt + hg.gamma2 * hg.ffn(hg.norm_ffn(jt))
    return jt, body_tok, part_tok


def ko_conditions(L):
    c = [('base', {})]
    c.append(('hg_off_all', {i: 'off' for i in range(L)}))
    c += [(f'hg_off_L{i}', {i: 'off'}) for i in range(L)]
    c += [(f'br_off_{b}', {i: f'br_{b}' for i in range(L)}) for b in KO_BRANCHES]
    c.append(('gate_const', {i: 'gate_const' for i in range(L)}))
    return c


@torch.no_grad()
def run_knockout(name, model, dev, train=False):
    import types
    import random
    from utils.img_lifter_tools import pa_errors
    sm = model.smpl_model
    L = sm.n_dec
    hgs = [st.hyper_gcn for st in sm.refine_steps]
    if train:
        # [§102c] tap TRAIN: augmentation nhu luc train, seed co dinh (giong eval_img_lifter.py --train_sets)
        from utils.jotr_dataset import get_train_dataset
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        ds = get_train_dataset(name, None)
    else:
        cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
        ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))                       # H36M-17: Pelvis = 0
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    conds = ko_conditions(L)
    R = {c: defaultdict(list) for c, _ in conds}
    for hg in hgs:
        hg._ko = None
        hg.forward = types.MethodType(hg_forward_ko, hg)
    try:
        for inputs, targets, meta in loader:
            img = inputs['img'].to(dev).float()
            B = img.shape[0]
            jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
            # [§102c] train: chi mau co nhan SMPL (is_valid_fit = 1); test: moi mau
            vm = (meta['is_valid_fit'].to(dev).float().reshape(B) > 0.5) if (train and 'is_valid_fit' in meta) \
                else torch.ones(B, dtype=torch.bool, device=dev)
            if not bool(vm.any()):
                continue
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt17 = gt17 - gt17[:, root:root + 1]
            gt14 = gt17[:, ev]
            for cname, spec in conds:
                for i, hg in enumerate(hgs):
                    hg._ko = spec.get(i)
                torch.manual_seed(args.seed)                       # cung nhieu (neu co) giua cac dieu kien
                out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                            cam_bbox=inputs['cam_bbox'].to(dev).float())
                mesh17 = torch.einsum('jk,bkc->bjc', reg, out['smpl_mesh_cam'].float())
                for key, p17 in (('mesh', mesh17), ('ctx', out['ctx_3d'].float())):
                    p17 = p17 - p17[:, root:root + 1]
                    p14 = p17[:, ev]
                    R[cname][f'{key}_mpjpe'].append((torch.norm(p14 - gt14, dim=-1).mean(-1) * 1000)[vm].cpu())
                    R[cname][f'{key}_pa'].append(pa_errors(p14[vm], gt14[vm]).cpu())
                    ej = torch.norm(p17 - gt17, dim=-1) * 1000 * vm[:, None]                    # (B, 17)
                    R[cname][f'{key}_err_sot'].append((ej * (jm == 0)).sum().cpu()[None])
                    R[cname][f'{key}_err_thay'].append((ej * (jm > 0)).sum().cpu()[None])
                R[cname]['n_sot'].append(((jm == 0) & vm[:, None]).sum().cpu()[None])
                R[cname]['n_thay'].append(((jm > 0) & vm[:, None]).sum().cpu()[None])
    finally:
        for hg in hgs:
            hg._ko = None
            del hg.forward                                          # tra ve forward cua lop
    out = {}
    for c, _ in conds:
        d = {k: torch.cat(v) for k, v in R[c].items()}
        o = {k: float(d[k].mean()) for k in ('mesh_mpjpe', 'mesh_pa', 'ctx_mpjpe', 'ctx_pa')}
        for key in ('mesh', 'ctx'):
            o[f'{key}_sot'] = float(d[f'{key}_err_sot'].sum() / d['n_sot'].sum().clamp_min(1))
            o[f'{key}_thay'] = float(d[f'{key}_err_thay'].sum() / d['n_thay'].sum().clamp_min(1))
        o['ti_le_sot'] = float(d['n_sot'].sum() / (d['n_sot'].sum() + d['n_thay'].sum()))
        out[c] = o
    return out, int(sum(len(v) for v in R['base']['mesh_mpjpe']))


# ---------------------------------------------------------------------------------------------------------
# D2. (§112) Anh co ich khong: tron anh / tat cross-attn luc test
# ---------------------------------------------------------------------------------------------------------
IMG = {'mode': None, 'perm': None, 'ca_off': set(), 'gd1': None, 'flip': False, 'fmask': None, 'lift_used': None}


def dec_forward_ko(layer, tgt, qpos_sa, qpos_ca, mem, mpos, ca_mask=None):
    """Thay DecLayer2.forward cua 1 tang: neu tang nay trong IMG['ca_off'] -> bo cross-attn (giu n2 de cung duong chuan hoa)."""
    from models.fusekin_sf import DecLayer2
    if getattr(layer, '_li', -1) not in IMG['ca_off']:
        return DecLayer2.forward(layer, tgt, qpos_sa, qpos_ca, mem, mpos, ca_mask=ca_mask)
    q = k = tgt + qpos_sa
    tgt = layer.n1(tgt + layer.d1(layer.sa(q, k, tgt, need_weights=False)[0]))
    tgt = layer.n2(tgt)
    tgt = layer.n3(tgt + layer.d3(layer.l2(layer.d0(F.relu(layer.l1(tgt))))))
    return tgt


def fusion_forward_img(blk, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d, sample_feat, sample_pos,
                       xy=None, hw=None):
    """Thay SFFusionBlock.forward: img_shuffle_gd2 -> cross-attn doc mem2d / F16 cua mau KHAC; luong mem2d that van
    duoc bi-attn cap nhat bang token khop moi (de head doc anh dung)."""
    from models.fusekin_sf import SFFusionBlock
    if IMG['mode'] != 'gd2':
        return SFFusionBlock.forward(blk, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d,
                                     sample_feat, sample_pos, xy=xy, hw=hw)
    p = IMG['perm']
    s_o, j_o, _ = SFFusionBlock.forward(blk, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d[p], mpos2d,
                                        sample_feat[p], sample_pos, xy=xy, hw=hw)
    mem_true = blk.img_from_joint(mem2d, mpos2d, j_o, qpos_2d) if blk.use_bi_attn else mem2d
    return s_o, j_o, mem_true


IMG_CONDS = ('base', 'img_shuffle_all', 'img_shuffle_gd2', 'img_shuffle_head', 'ca_off_all')


@torch.no_grad()
def run_img_ko(name, model, dev, train=False, gd1=False, flip=False):
    import types
    import random
    from utils.img_lifter_tools import pa_errors
    from models.fusekin_sf import PhysOrderHead
    sm = model.smpl_model
    L = sm.n_dec
    conds = list(IMG_CONDS) + [f'ca_off_L{i}' for i in range(L)]
    head_ok = isinstance(sm.head, PhysOrderHead)
    if not head_ok:
        conds.remove('img_shuffle_head')
    if gd1:                                                                   # [§115] D3
        conds = ['base', 'gd1_delta0', 'gd1_j3d_lift']
    if flip:                                                                  # [§118] D5: dieu kien lat chay TRUOC de co fmask
        conds = ['flip', 'flip_ca_off_all', 'flip_img_shuffle_all', 'base', 'ca_off_all']
    if train:
        from utils.jotr_dataset import get_train_dataset
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        ds = get_train_dataset(name, None)
    else:
        cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
        ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    idx = np.random.RandomState(args.seed + 7).permutation(idx)          # xao: batch tron nhieu sequence / nguoi
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    R = {c: defaultdict(list) for c in conds}
    enc_cls = type(sm).encode_image
    head_cls = type(sm.head).forward

    def enc_img(fmap, f16):
        mem2d, mpos2d, f16_feat = enc_cls(sm, fmap, f16)
        if IMG['mode'] == 'all':
            p = IMG['perm']
            return mem2d[p], mpos2d, f16_feat[p]
        return mem2d, mpos2d, f16_feat

    def head_img(*a, **k):
        if IMG['mode'] == 'head':
            a = list(a)
            a[6] = a[6][IMG['perm']]                                      # mem2d (PhysOrderHead.forward doi so thu 7)
        return head_cls(sm.head, *a, **k)

    sm.encode_image = enc_img
    sm.head.forward = head_img
    # [§115] D3: delta_init = 0, hoac thay j3d_init = lift (giu token) bang forward hook
    hk_delta = sm.stage1.delta_init.register_forward_hook(
        lambda m, a, o: torch.zeros_like(o) if IMG['gd1'] == 'delta0' else None)

    def _swap_j3d(m, a, o):
        if IMG['gd1'] != 'j3d_lift':
            return None
        j3d_init, joint_tok, aux = o
        lf = (aux['lift_used'].float() * aux['keep3d'].float()).to(j3d_init.dtype)
        return lf - lf[:, 0:1], joint_tok, aux
    hk_swap = sm.stage1.register_forward_hook(_swap_j3d)
    if flip:                                                                  # [§118] them nhieu lat do sau vao pose lifter
        from models.fusekin_v11 import _lift_depth_noise
        lift_cls = type(model).lift

        def lift_flip(*a, **k):
            pose, hyp, xy, lb = lift_cls(model, *a, **k)
            if IMG['flip']:
                PP = torch.cat([pose[:, None], hyp], dim=1)
                PN = _lift_depth_noise(PP, torch.ones(pose.shape[0], device=pose.device), 1.0,
                                       args.flip_bone_p, args.flip_rot)
                IMG['fmask'] = (PN[:, 0] - PP[:, 0]).abs().sum(-1) > 1e-6        # (B, 17) khop bi doi
                pose, hyp = PN[:, 0], PN[:, 1:]
            IMG['lift_used'] = pose.detach()
            return pose, hyp, xy, lb
        model.lift = lift_flip
    for i, blk in enumerate(sm.fusion_blocks):
        blk.forward = types.MethodType(fusion_forward_img, blk)
        blk.joint_from_img._li = i
        blk.joint_from_img.forward = types.MethodType(dec_forward_ko, blk.joint_from_img)
    try:
        for inputs, targets, meta in loader:
            img = inputs['img'].to(dev).float()
            B = img.shape[0]
            if B < 2:
                continue
            IMG['perm'] = torch.roll(torch.arange(B, device=dev), shifts=B // 2)
            jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
            vm = (meta['is_valid_fit'].to(dev).float().reshape(B) > 0.5) if (train and 'is_valid_fit' in meta) \
                else torch.ones(B, dtype=torch.bool, device=dev)
            if not bool(vm.any()):
                continue
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt17 = gt17 - gt17[:, root:root + 1]
            gt14 = gt17[:, ev]
            IMG['fmask'] = None
            for cname in conds:
                IMG['flip'] = cname.startswith('flip')                         # [§118]
                c2 = cname[5:] if cname.startswith('flip_') else ('base' if cname == 'flip' else cname)
                IMG['mode'] = {'img_shuffle_all': 'all', 'img_shuffle_gd2': 'gd2', 'img_shuffle_head': 'head'}.get(c2)
                IMG['gd1'] = {'gd1_delta0': 'delta0', 'gd1_j3d_lift': 'j3d_lift'}.get(c2)
                IMG['ca_off'] = set(range(L)) if c2 == 'ca_off_all' else (
                    {int(c2[-1])} if c2.startswith('ca_off_L') else set())
                torch.manual_seed(args.seed)
                out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                            cam_bbox=inputs['cam_bbox'].to(dev).float())
                mesh17 = torch.einsum('jk,bkc->bjc', reg, out['smpl_mesh_cam'].float())
                for key, p17 in (('mesh', mesh17), ('ctx', out['ctx_3d'].float())):
                    p17 = p17 - p17[:, root:root + 1]
                    p14 = p17[:, ev]
                    R[cname][f'{key}_mpjpe'].append((torch.norm(p14 - gt14, dim=-1).mean(-1) * 1000)[vm].cpu())
                    R[cname][f'{key}_pa'].append(pa_errors(p14[vm], gt14[vm]).cpu())
                    ej = torch.norm(p17 - gt17, dim=-1) * 1000 * vm[:, None]
                    R[cname][f'{key}_err_sot'].append((ej * (jm == 0)).sum().cpu()[None])
                    R[cname][f'{key}_err_thay'].append((ej * (jm > 0)).sum().cpu()[None])
                R[cname]['n_sot'].append(((jm == 0) & vm[:, None]).sum().cpu()[None])
                R[cname]['n_thay'].append(((jm > 0) & vm[:, None]).sum().cpu()[None])
                if flip and IMG['fmask'] is not None:                         # [§118] loi tren khop bi lat / khong lat
                    lat = IMG['fmask'] & vm[:, None]
                    kl = (~IMG['fmask']) & vm[:, None]
                    kl[:, root] = False
                    c17 = out['ctx_3d'].float()
                    c17 = c17 - c17[:, root:root + 1]
                    l17 = IMG['lift_used'].float()
                    l17 = l17 - l17[:, root:root + 1]
                    ec = torch.norm(c17 - gt17, dim=-1) * 1000
                    el = torch.norm(l17 - gt17, dim=-1) * 1000
                    for nm, msk in (('lat', lat), ('klat', kl)):
                        R[cname][f'ctx_{nm}'].append((ec * msk).sum().cpu()[None])
                        R[cname][f'lift_{nm}'].append((el * msk).sum().cpu()[None])
                        R[cname][f'n_{nm}'].append(msk.sum().cpu()[None])
    finally:
        IMG.update({'mode': None, 'perm': None, 'ca_off': set(), 'gd1': None, 'flip': False, 'fmask': None,
                    'lift_used': None})
        if flip:
            del model.lift
        hk_delta.remove()
        hk_swap.remove()
        del sm.encode_image
        del sm.head.forward
        for blk in sm.fusion_blocks:
            del blk.forward
            del blk.joint_from_img.forward
    res = {}
    for c in conds:
        d = {k: torch.cat(v) for k, v in R[c].items()}
        o = {k: float(d[k].mean()) for k in ('mesh_mpjpe', 'mesh_pa', 'ctx_mpjpe', 'ctx_pa')}
        for key in ('mesh', 'ctx'):
            o[f'{key}_sot'] = float(d[f'{key}_err_sot'].sum() / d['n_sot'].sum().clamp_min(1))
            o[f'{key}_thay'] = float(d[f'{key}_err_thay'].sum() / d['n_thay'].sum().clamp_min(1))
        o['ti_le_sot'] = float(d['n_sot'].sum() / (d['n_sot'].sum() + d['n_thay'].sum()))
        if 'n_lat' in d:                                                      # [§118]
            for nm in ('lat', 'klat'):
                nn_ = d[f'n_{nm}'].sum().clamp_min(1)
                o[f'ctx_{nm}'] = float(d[f'ctx_{nm}'].sum() / nn_)
                o[f'lift_{nm}'] = float(d[f'lift_{nm}'].sum() / nn_)
            o['n_lat'] = int(d['n_lat'].sum())
        res[c] = o
    return res, int(sum(len(v) for v in R['base']['mesh_mpjpe']))


def report_flip(name, res, n):
    """[§118] Bang loi tren khop bi lat do sau (MPJPE17, mm) va % phuc hoi."""
    if 'ctx_lat' not in res.get('flip', {}):
        return
    clean = res['base']['ctx_lat']                                            # ctx khi KHONG lat, cung khop
    log(f'=== D5. LAT DO SAU LUC TEST: {name} ({n} mau; {res["flip"]["n_lat"]} khop bi lat; '
        f'bone_p {args.flip_bone_p}, xoay {args.flip_rot} do; MPJPE17 mm) ===')
    log(f'{"dieu kien":22s} | {"lift lat":>9s} {"ctx lat":>8s} {"ctx klat":>9s} | {"phuc hoi":>8s}')
    for c, o in res.items():
        rec = ''
        if c.startswith('flip'):
            den = o['lift_lat'] - clean
            rec = f'{(o["lift_lat"] - o["ctx_lat"]) / den * 100:7.1f}%' if abs(den) > 1e-6 else '    n/a'
        log(f'{c:22s} | {o["lift_lat"]:9.2f} {o["ctx_lat"]:8.2f} {o["ctx_klat"]:9.2f} | {rec:>8s}')
    log('(lat = khop thuoc nhanh bi lat; klat = khop con lai tru Pelvis; phuc hoi = (lift lat - ctx lat) / '
        '(lift lat - ctx lat cua base) -> 100% = ctx ve bang luc khong lat)')
    log()


# ---------------------------------------------------------------------------------------------------------
# D4. (§116) Muc tran "mesh bam ctx": toi uu SMPL luc test
# ---------------------------------------------------------------------------------------------------------
FIT_CONDS = ('base', 'fit0', 'fit_aa', 'fit_aa_reg', 'fit_vposer')
GN_CONDS = ('fit_gn', 'fit_gn_z')                                             # [§136] Gauss-Newton


def fit_smpl(sm, reg, root, aa0, shape, z0, ctx, mode, steps):
    """aa0 (B, 72), shape (B, 10), z0 (B, 32) | None, ctx (B, 17, 3) goc Pelvis -> mesh (B, V, 3) sau toi uu."""
    B = aa0.shape[0]
    zero_t = torch.zeros(B, 3, device=aa0.device)

    def mesh_of(aa):
        aa = torch.cat([aa[:, :66], torch.zeros_like(aa[:, 66:])], dim=1)              # ban tay = 0 nhu decode
        m, _ = sm.human_model_layer(aa, shape, zero_t)
        return m

    def j17_of(m):
        j = torch.einsum('jk,bkc->bjc', reg, m)
        return j - j[:, root:root + 1]

    if mode == 'fit0' or steps <= 0:
        return mesh_of(aa0)
    tgt = ctx.detach()
    with torch.enable_grad():
        if mode == 'fit_vposer':
            z = z0.detach().clone().requires_grad_(True)
            r = aa0[:, :3].detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([z, r], lr=0.05)

            def build():
                body = sm.vposer(z).reshape(B, -1)                                       # (B, 69)
                return torch.cat([r, body], dim=1)
        else:
            th = aa0.detach().clone().requires_grad_(True)
            opt = torch.optim.Adam([th], lr=0.02)

            def build():
                return th
        for _ in range(steps):
            opt.zero_grad()
            aa = build()
            loss = ((j17_of(mesh_of(aa)) - tgt) ** 2).sum(-1).mean()
            if mode == 'fit_aa_reg':
                loss = loss + 0.01 * ((aa[:, :66] - aa0[:, :66].detach()) ** 2).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return mesh_of(build())


@torch.no_grad()
def fit_gn(sm, reg, root, aa0, shape, z0, ctx, free_root, iters, lam, eps=1e-2, chunk=8):
    """[§136] Gauss-Newton: min_p ||J17(mesh(p)) - ctx||^2 + lam ||p - p0||^2, p = z (32) [+ goc goc aa (3)], beta giu nguyen.
    Jacobian bang sai phan tien (eps); moi vong thu buoc 1, 1/2, 1/4 tung mau, khong buoc nao giam ham muc tieu thi dung yen.
    Tra mesh (B, V, 3)."""
    B, nz = z0.shape
    r0 = aa0[:, :3]
    p0 = torch.cat([z0, r0], dim=1) if free_root else z0.clone()                   # (B, P)
    P = p0.shape[1]
    tgt = ctx.reshape(B, -1)                                                        # (B, 51)

    def mesh_of(p, n):
        # p (B * n, P): n bien the lien tiep cua moi mau
        body = sm.vposer(p[:, :nz]).reshape(B * n, -1)                              # (B * n, 69)
        rr = p[:, nz:] if free_root else r0.repeat_interleave(n, dim=0)
        aa = torch.cat([rr, body[:, :63], torch.zeros_like(body[:, 63:])], dim=1)   # ban tay = 0 nhu decode
        m, _ = sm.human_model_layer(aa, shape.repeat_interleave(n, dim=0), aa.new_zeros(B * n, 3))
        return m

    def j17_of(p, n):
        j = torch.einsum('jk,bkc->bjc', reg, mesh_of(p, n))
        return (j - j[:, root:root + 1]).reshape(B, n, -1)                          # (B, n, 51)

    def cost_of(res, p):
        # res (B, n, 51), p (B, n, P) -> (B, n)
        return (res ** 2).sum(-1) + lam * ((p - p0[:, None]) ** 2).sum(-1)

    p = p0.clone()
    r = j17_of(p, 1)[:, 0] - tgt                                                    # (B, 51)
    c = cost_of(r[:, None], p[:, None])[:, 0]                                       # (B,)
    eye = torch.eye(P, device=p.device, dtype=p.dtype)
    alphas = p.new_tensor([1.0, 0.5, 0.25]).reshape(1, 3, 1)
    ar = torch.arange(B, device=p.device)
    for _ in range(int(iters)):
        cols = []
        for k in range(0, P, chunk):
            d = eye[k:k + chunk] * eps                                              # (n, P)
            n = d.shape[0]
            jp = j17_of((p[:, None] + d[None]).reshape(B * n, P), n)                # (B, n, 51)
            cols.append((jp - (r + tgt)[:, None]) / eps)
        Jt = torch.cat(cols, dim=1)                                                 # (B, P, 51) = J^T
        A = Jt @ Jt.transpose(1, 2) + lam * eye[None]                               # (B, P, P)
        g = (Jt @ r[..., None])[..., 0] + lam * (p - p0)                            # (B, P)
        step = -torch.linalg.solve(A, g[..., None])[..., 0]
        cand = p[:, None] + alphas * step[:, None]                                  # (B, 3, P)
        rc = j17_of(cand.reshape(B * 3, P), 3) - tgt[:, None]
        cc = cost_of(rc, cand)
        best, bi = cc.min(dim=1)
        ok = best < c
        p = torch.where(ok[:, None], cand[ar, bi], p)
        r = torch.where(ok[:, None], rc[ar, bi], r)
        c = torch.where(ok, best, c)
    return mesh_of(p, 1)


@torch.no_grad()
def run_fit_ctx(name, model, dev):
    from utils.img_lifter_tools import pa_errors
    sm = model.smpl_model
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    conds = [c.strip() for c in args.fit_conds.split(',') if c.strip()] or list(FIT_CONDS)
    conds = ['base'] + [c for c in conds if c != 'base']                          # base luon co, dung dau
    bad = [c for c in conds if c not in FIT_CONDS + GN_CONDS]
    if bad:
        raise ValueError(f'--fit_conds khong hop le: {bad} (chon trong {FIT_CONDS + GN_CONDS})')
    R = {c: defaultdict(list) for c in conds}
    reg_pel = sm.joint_regressor_t[:1].to(dev).float()                            # Pelvis SMPL: goc cua MPVPE (nhu PW3D.evaluate)
    bar = tqdm(loader, desc=f'D4 {name}', unit='batch', dynamic_ncols=True)        # thanh tien do theo batch
    for inputs, targets, meta in bar:
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
        gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
        gt17 = gt17 - gt17[:, root:root + 1]
        gt14 = gt17[:, ev]
        gt_mesh = targets['smpl_mesh_cam'].to(dev).float()
        gt_mesh = gt_mesh - torch.einsum('jk,bkc->bjc', reg_pel, gt_mesh)
        torch.manual_seed(args.seed)
        out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                    cam_bbox=inputs['cam_bbox'].to(dev).float())
        ctx = out['ctx_3d'].float()
        ctx = ctx - ctx[:, root:root + 1]
        aa0 = out['smpl_pose'].float().reshape(B, -1)
        shape = out['smpl_shape'].float()
        z0 = out.get('v10_vposer_z')
        for cname in conds:
            if cname in ('fit_vposer',) + GN_CONDS and z0 is None:
                continue
            bar.set_postfix_str(cname)                                             # dang chay dieu kien nao
            if cname == 'base':
                mesh = out['smpl_mesh_cam'].float()
            elif cname in GN_CONDS:                                                    # [§136]
                mesh = fit_gn(sm, reg, root, aa0, shape, z0.float(), ctx, cname == 'fit_gn', args.gn_iters, args.gn_lam)
            else:
                mesh = fit_smpl(sm, reg, root, aa0, shape, None if z0 is None else z0.float(), ctx, cname, args.fit_steps)
            mesh17 = torch.einsum('jk,bkc->bjc', reg, mesh)
            mesh_c = mesh - torch.einsum('jk,bkc->bjc', reg_pel, mesh)
            R[cname]['mesh_mpvpe'].append((torch.norm(mesh_c - gt_mesh, dim=-1).mean(-1) * 1000).cpu())
            for key, p17 in (('mesh', mesh17), ('ctx', ctx)):
                p17 = p17 - p17[:, root:root + 1]
                p14 = p17[:, ev]
                R[cname][f'{key}_mpjpe'].append((torch.norm(p14 - gt14, dim=-1).mean(-1) * 1000).cpu())
                R[cname][f'{key}_pa'].append(pa_errors(p14, gt14).cpu())
                ej = torch.norm(p17 - gt17, dim=-1) * 1000
                R[cname][f'{key}_err_sot'].append((ej * (jm == 0)).sum().cpu()[None])
                R[cname][f'{key}_err_thay'].append((ej * (jm > 0)).sum().cpu()[None])
            R[cname]['n_sot'].append((jm == 0).sum().cpu()[None])
            R[cname]['n_thay'].append((jm > 0).sum().cpu()[None])
    res = {}
    for c in conds:
        if not R[c]:
            continue
        d = {k: torch.cat(v) for k, v in R[c].items()}
        o = {k: float(d[k].mean()) for k in ('mesh_mpjpe', 'mesh_pa', 'ctx_mpjpe', 'ctx_pa')}
        for key in ('mesh', 'ctx'):
            o[f'{key}_sot'] = float(d[f'{key}_err_sot'].sum() / d['n_sot'].sum().clamp_min(1))
            o[f'{key}_thay'] = float(d[f'{key}_err_thay'].sum() / d['n_thay'].sum().clamp_min(1))
        o['ti_le_sot'] = float(d['n_sot'].sum() / (d['n_sot'].sum() + d['n_thay'].sum()))
        res[c] = o
    for c in res:                                                                  # [§136] MPVPE (goc Pelvis SMPL)
        res[c]['mesh_mpvpe'] = float(torch.cat(R[c]['mesh_mpvpe']).mean())
    return res, int(sum(len(v) for v in R['base']['mesh_mpjpe']))


# ---------------------------------------------------------------------------------------------------------
# D6. (§119) Dau do sau tung xuong: lifter / ctx / mesh so voi GT + muc tran biet dau
# ---------------------------------------------------------------------------------------------------------
SIGN_C = list(range(1, 17))                                                   # khop con
SIGN_P = [0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]                 # khop cha (cha luon < con)
SIGN_GROUPS = (('hong', (1, 4)), ('dui', (2, 5)), ('cang chan', (3, 6)), ('than-dau', (7, 8, 9, 10)),
               ('vai', (11, 14)), ('canh tay', (12, 15)), ('cang tay', (13, 16)))


def sign_fix(src, gt, thr, allow=None):
    """Lap dau dz tung xuong cua src theo GT (giu dx, dy, |dz|), dung lai theo cay xuong. (B, 17, 3) goc Pelvis.
    allow (B, 16) bool | None: chi duoc lat o xuong allow = True (§120)."""
    out = torch.zeros_like(src)
    for c, p in zip(SIGN_C, SIGN_P):
        d = src[:, c] - src[:, p]
        dg = gt[:, c, 2] - gt[:, p, 2]
        flip = (torch.sign(d[:, 2]) != torch.sign(dg)) & (dg.abs() > thr)
        if allow is not None:
            flip = flip & allow[:, c - 1]
        dz = torch.where(flip, -d[:, 2], d[:, 2])
        out[:, c] = out[:, p] + torch.stack([d[:, 0], d[:, 1], dz], dim=-1)
    return out


@torch.no_grad()
def run_sign(name, model, dev, train=False):
    import random
    from utils.img_lifter_tools import pa_errors
    if train:
        from utils.jotr_dataset import get_train_dataset
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        ds = get_train_dataset(name, None)
    else:
        cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
        ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    ci = torch.tensor(SIGN_C, device=dev)
    pi = torch.tensor(SIGN_P, device=dev)
    thr = float(args.sign_min_dz)
    bins = sorted(float(x) for x in args.sign_bins.split(',') if x.strip())            # [§119c]
    A = defaultdict(list)
    CAP = {}
    K_old = cfg.MODEL.get('imglift_K', None)
    if args.sign_hyp:                                                         # [§120] bat gia thuyet cua lifter
        if args.sign_hyp_K > 0:
            cfg.MODEL.imglift_K = int(args.sign_hyp_K)
        lift_cls = type(model).lift

        def lift_cap(*a, **k):
            r = lift_cls(model, *a, **k)
            CAP['hyp'] = r[1].detach()
            return r
        model.lift = lift_cap
    for inputs, targets, meta in loader:
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
        vm = (meta['is_valid_fit'].to(dev).float().reshape(B) > 0.5) if (train and 'is_valid_fit' in meta) \
            else torch.ones(B, dtype=torch.bool, device=dev)
        if not bool(vm.any()):
            continue
        torch.manual_seed(args.seed)
        out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                    cam_bbox=inputs['cam_bbox'].to(dev).float())

        def rr(x):
            x = x.float()
            return x - x[:, root:root + 1]
        gt17 = rr(torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float()))
        srcs = {'lift': rr(out['lifted_joints_3d']), 'ctx': rr(out['ctx_3d']),
                'mesh': rr(torch.einsum('jk,bkc->bjc', reg, out['smpl_mesh_cam'].float()))}
        A['dzg'].append((gt17[:, ci, 2] - gt17[:, pi, 2])[vm].cpu())
        A['vis'].append((jm[:, ci] > 0)[vm].cpu())
        allow = None
        if args.sign_hyp:                                                     # [§120]
            H = CAP['hyp'].float()
            H = H - H[:, :, root:root + 1]                                    # (B, K, 17, 3)
            sgt = torch.sign(gt17[:, ci, 2] - gt17[:, pi, 2])                 # (B, 16)
            sh = torch.sign(H[:, :, ci, 2] - H[:, :, pi, 2])                  # (B, K, 16)
            sl = torch.sign(srcs['lift'][:, ci, 2] - srcs['lift'][:, pi, 2])
            ok = (sh == sgt[:, None]).sum(1)                                  # so gia thuyet dung dau
            dis = (sh != sl[:, None]).sum(1)                                  # so gia thuyet khac dau lift
            allow = ok > 0
            A['h_ok'].append(ok[vm].cpu())
            A['h_dis'].append(dis[vm].cpu())
            CAP['K'] = int(H.shape[1])
        gt14 = gt17[vm][:, ev]
        for k, s17 in srcs.items():
            A[f'dz_{k}'].append((s17[:, ci, 2] - s17[:, pi, 2])[vm].cpu())
            if k == 'mesh':
                continue
            fixes = [('', s17), ('_fix', sign_fix(s17, gt17, thr))]
            fixes += [(f'_fix{int(round(t * 100))}', sign_fix(s17, gt17, t)) for t in bins[1:]]   # [§119c]
            if allow is not None:                                             # [§120] chi sua noi co gia thuyet dung
                fixes.append(('_fixhyp', sign_fix(s17, gt17, thr, allow)))
            for tag, q in fixes:
                q14 = q[vm][:, ev]
                A[f'e_{k}{tag}'].append((torch.norm(q14 - gt14, dim=-1).mean(-1) * 1000).cpu())
                A[f'p_{k}{tag}'].append(pa_errors(q14, gt14).float().cpu())
    if args.sign_hyp:                                                         # [§120] tra lai nhu cu
        del model.lift
        if K_old is not None:
            cfg.MODEL.imglift_K = K_old
    d = {k: torch.cat(v) for k, v in A.items()}
    valid = d['dzg'].abs() > thr
    sg = torch.sign(d['dzg'])
    wrong = {k: (torch.sign(d[f'dz_{k}']) != sg) & valid for k in ('lift', 'ctx', 'mesh')}
    res = {'n_mau': int(d['dzg'].shape[0]), 'nhom': {}, 'tran': {}}

    def stat(sel):
        v = valid & sel
        n = int(v.sum())
        o = {'n': n}
        for k in ('lift', 'ctx', 'mesh'):
            o[f'sai_{k}'] = float((wrong[k] & sel).sum()) / max(n, 1) * 100
        lw = wrong['lift'] & sel
        lr = (~wrong['lift']) & v
        for k in ('ctx', 'mesh'):
            o[f'sua_{k}'] = float((lw & ~wrong[k]).sum()) / max(int(lw.sum()), 1) * 100
            o[f'pha_{k}'] = float((lr & wrong[k]).sum()) / max(int(lr.sum()), 1) * 100
        return o
    col = {c: i for i, c in enumerate(SIGN_C)}
    for gname, js in SIGN_GROUPS:
        sel = torch.zeros_like(valid)
        for j in js:
            sel[:, col[j]] = True
        res['nhom'][gname] = stat(sel)
    res['nhom']['TAT CA'] = stat(torch.ones_like(valid))
    res['nhom']['khop con THAY'] = stat(d['vis'])
    res['nhom']['khop con SOT'] = stat(~d['vis'])
    for key in d:
        if key.startswith('e_'):
            res['tran'][key[2:]] = [float(d[key].mean()), float(d['p_' + key[2:]].mean())]
    # [§119c] theo khoang |dz GT|: chung, cang tay, dui
    adz = d['dzg'].abs()
    edges = bins + [float('inf')]
    res['bins'] = {}
    for gname, js in (('chung', None), ('cang tay', (13, 16)), ('dui', (2, 5))):
        gsel = torch.ones_like(valid)
        if js is not None:
            gsel = torch.zeros_like(valid)
            for j in js:
                gsel[:, col[j]] = True
        for lo, hi in zip(edges[:-1], edges[1:]):
            lab = f'{gname} {lo * 100:.0f}-{hi * 100:.0f}cm' if hi < float('inf') else f'{gname} >{lo * 100:.0f}cm'
            res['bins'][lab] = stat(gsel & (adz >= lo) & (adz < hi))
    if args.sign_hyp and 'h_ok' in d:                                         # [§120]
        K = CAP.get('K', 1)
        ok, dis = d['h_ok'], d['h_dis']

        def auc(cnt, lab):
            """AUC cua diem roi rac (so gia thuyet bat dong 0..K) du doan lab, tinh ca hoa."""
            n1, n0 = int(lab.sum()), int((~lab).sum())
            if n1 == 0 or n0 == 0:
                return float('nan')
            c1 = torch.bincount(cnt[lab].long(), minlength=K + 1).double()
            c0 = torch.bincount(cnt[~lab].long(), minlength=K + 1).double()
            below0 = torch.cumsum(c0, 0) - c0
            return float(((c1 * (below0 + 0.5 * c0)).sum()) / (n1 * n0))

        def hstat(sel):
            v = valid & sel
            lw = wrong['lift'] & sel
            lr = (~wrong['lift']) & v
            nw = max(int(lw.sum()), 1)
            nr = max(int(lr.sum()), 1)
            return {'n_sai': int(lw.sum()),
                    'co_dung': float((ok[lw] > 0).sum()) / nw * 100,
                    'da_so': float((ok[lw] * 2 > K).sum()) / nw * 100,
                    'tb_dung': float(ok[lw].float().mean()) / K * 100 if lw.any() else float('nan'),
                    'dung_co_sai': float((ok[lr] < K).sum()) / nr * 100,
                    'dis_sai': float(dis[lw].float().mean()) / K * 100 if lw.any() else float('nan'),
                    'dis_dung': float(dis[lr].float().mean()) / K * 100 if lr.any() else float('nan'),
                    'auc': auc(dis[v], wrong['lift'][v])}
        res['hyp'] = {'K': K}
        res['hyp']['TAT CA'] = hstat(torch.ones_like(valid))
        for g in ('cang tay', 'dui'):
            sel = torch.zeros_like(valid)
            for j in dict(SIGN_GROUPS)[g]:
                sel[:, col[j]] = True
            res['hyp'][g] = hstat(sel)
        for lo, hi in zip(edges[:-1], edges[1:]):
            lab = f'chung {lo * 100:.0f}-{hi * 100:.0f}cm' if hi < float('inf') else f'chung >{lo * 100:.0f}cm'
            res['hyp'][lab] = hstat((adz >= lo) & (adz < hi))
    return res


def report_sign(name, res):
    log(f'=== D6. DAU DO SAU TUNG XUONG: {name} ({res["n_mau"]} mau; chi xuong |dz GT| > {args.sign_min_dz * 100:.0f} cm) ===')
    log(f'{"nhom":14s} | {"n xuong":>7s} | {"sai dau %: lift":>15s} {"ctx":>6s} {"mesh":>6s} | '
        f'{"ctx sua":>7s} {"pha":>5s} | {"mesh sua":>8s} {"pha":>5s}')
    for g, o in res['nhom'].items():
        log(f'{g:14s} | {o["n"]:7d} | {o["sai_lift"]:15.1f} {o["sai_ctx"]:6.1f} {o["sai_mesh"]:6.1f} | '
            f'{o["sua_ctx"]:7.1f} {o["pha_ctx"]:5.1f} | {o["sua_mesh"]:8.1f} {o["pha_mesh"]:5.1f}')
    log('(sua = % xuong lifter SAI dau ma ctx / mesh dung dau; pha = % xuong lifter DUNG dau ma ctx / mesh sai dau)')
    t = res['tran']
    log(f'Muc tran biet dau (14 khop MPJPE / PA): lift {t["lift"][0]:.2f} / {t["lift"][1]:.2f} -> {t["lift_fix"][0]:.2f} / '
        f'{t["lift_fix"][1]:.2f} | ctx {t["ctx"][0]:.2f} / {t["ctx"][1]:.2f} -> {t["ctx_fix"][0]:.2f} / {t["ctx_fix"][1]:.2f}')
    if res.get('bins'):                                                       # [§119c]
        log(f'-- theo khoang |dz GT| --')
        log(f'{"khoang":20s} | {"n xuong":>7s} | {"sai dau %: lift":>15s} {"ctx":>6s} {"mesh":>6s} | '
            f'{"ctx sua":>7s} {"pha":>5s} | {"mesh sua":>8s} {"pha":>5s}')
        for g, o in res['bins'].items():
            log(f'{g:20s} | {o["n"]:7d} | {o["sai_lift"]:15.1f} {o["sai_ctx"]:6.1f} {o["sai_mesh"]:6.1f} | '
                f'{o["sua_ctx"]:7.1f} {o["pha_ctx"]:5.1f} | {o["sua_mesh"]:8.1f} {o["pha_mesh"]:5.1f}')
        for k in ('lift', 'ctx'):
            parts = [f'tat ca > {args.sign_min_dz * 100:.0f}cm {t[k + "_fix"][0]:.2f} / {t[k + "_fix"][1]:.2f}']
            for key in sorted((x for x in t if x.startswith(k + '_fix') and x[len(k) + 4:].isdigit()), key=lambda x: int(x[len(k) + 4:])):
                parts.append(f'chi > {key[len(k) + 4:]}cm {t[key][0]:.2f} / {t[key][1]:.2f}')
            log(f'Tran {k} (goc {t[k][0]:.2f} / {t[k][1]:.2f}): ' + ' | '.join(parts))
    if res.get('hyp'):                                                        # [§120]
        h = res['hyp']
        log(f'-- gia thuyet ImgLifter (K = {h["K"]}) --')
        log(f'{"nhom":16s} | {"lift sai":>8s} | {">=1 GT dung":>11s} {"da so dung":>10s} {"TB % dung":>9s} | '
            f'{"lift dung ma co GT sai":>22s} | {"bat dong: sai":>13s} {"dung":>6s} {"AUC":>6s}')
        for g, o in h.items():
            if g == 'K':
                continue
            log(f'{g:16s} | {o["n_sai"]:8d} | {o["co_dung"]:10.1f}% {o["da_so"]:9.1f}% {o["tb_dung"]:8.1f}% | '
                f'{o["dung_co_sai"]:21.1f}% | {o["dis_sai"]:12.1f}% {o["dis_dung"]:5.1f}% {o["auc"]:6.3f}')
        log('(GT = gia thuyet; ">=1 GT dung" = trong cac xuong lifter SAI dau, % co it nhat 1 gia thuyet dung dau; '
            'bat dong = % gia thuyet khac dau voi lift; AUC = bat dong du doan lift sai dau)')
        for k in ('lift', 'ctx'):
            if k + '_fixhyp' in t:
                log(f'Tran "chon dung gia thuyet tung xuong" {k}: {t[k][0]:.2f} / {t[k][1]:.2f} -> '
                    f'{t[k + "_fixhyp"][0]:.2f} / {t[k + "_fixhyp"][1]:.2f} (so voi biet dau hoan toan '
                    f'{t[k + "_fix"][0]:.2f} / {t[k + "_fix"][1]:.2f})')
    log()


def report_knockout(name, res, n, title='KNOCK-OUT HyperGCN',
                    legend='(dong base = gia tri tuyet doi; cac dong khac = chenh lech so voi base, + la XAU hon khi tat)'):
    b = res['base']
    log(f'=== D. {title}: {name} ({n} mau; 14 khop MPJPE / PA; sot / thay = MPJPE17 theo mask detector, '
        f'ti le sot {b["ti_le_sot"] * 100:.1f}%) ===')
    log(f'{"dieu kien":14s} | {"mesh MPJPE":>10s} {"PA":>7s} | {"ctx MPJPE":>10s} {"PA":>7s} | '
        f'{"mesh sot":>8s} {"thay":>7s} | {"ctx sot":>8s} {"thay":>7s}'
        + (f' | {"MPVPE":>8s}' if 'mesh_mpvpe' in b else ''))                       # [§136] chi D4 co cot nay
    keys = ('mesh_mpjpe', 'mesh_pa', 'ctx_mpjpe', 'ctx_pa', 'mesh_sot', 'mesh_thay', 'ctx_sot', 'ctx_thay')
    for c, o in res.items():
        if c == 'base':
            vals = [f'{o[k]:.2f}' for k in keys]
        else:
            vals = [f'{o[k] - b[k]:+.2f}' for k in keys]
        log(f'{c:14s} | {vals[0]:>10s} {vals[1]:>7s} | {vals[2]:>10s} {vals[3]:>7s} | '
            f'{vals[4]:>8s} {vals[5]:>7s} | {vals[6]:>8s} {vals[7]:>7s}'
            + ((f' | {o["mesh_mpvpe"]:8.2f}' if c == 'base' else f' | {o["mesh_mpvpe"] - b["mesh_mpvpe"]:+8.2f}')
               if 'mesh_mpvpe' in b else ''))
    log(legend)
    log()


def main():
    dev = torch.device('cuda')
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> nap {args.ckpt} (epoch {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)} key')
    model.eval()
    os.makedirs(args.out_dir, exist_ok=True)
    sm = model.smpl_model
    if not args.no_diag:
        static_report(sm)
        with open(os.path.join(args.out_dir, 'static.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(LOG))
    all_stats = {}
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        if args.fit_ctx:                                                            # [§116]
            fc, n_fc = run_fit_ctx(name, model, dev)
            report_knockout(name, fc, n_fc, title=f'D4 MESH BAM CTX (Adam {args.fit_steps} buoc | GN {args.gn_iters} vong, lam {args.gn_lam:g})',
                            legend='(base = tuyet doi; dong khac = chenh lech so base, - la TOT hon; cot ctx khong doi)')
            all_stats.setdefault(name, {})['fit_ctx'] = fc
        if args.sign_test:                                                          # [§119]
            sg = run_sign(name, model, dev)
            report_sign(name, sg)
            all_stats.setdefault(name, {})['sign_test'] = sg
        if args.flip_test:                                                          # [§118]
            fl, n_fl = run_img_ko(name, model, dev, flip=True)
            report_knockout(name, fl, n_fl, title='D5 LAT DO SAU (co / khong anh)')
            report_flip(name, fl, n_fl)
            all_stats.setdefault(name, {})['flip_test'] = fl
        if args.gd1_ko:                                                             # [§115]
            g1, n_g1 = run_img_ko(name, model, dev, gd1=True)
            report_knockout(name, g1, n_g1, title='D3 PHAN SUA j3d CUA GD1')
            all_stats.setdefault(name, {})['gd1_ko'] = g1
        if args.img_ko:                                                             # [§112]
            ik, n_ik = run_img_ko(name, model, dev)
            report_knockout(name, ik, n_ik, title='D2 ANH CO ICH KHONG (tron anh / tat cross-attn)')
            all_stats.setdefault(name, {})['img_ko'] = ik
        if args.knockout:
            ko, n_ko = run_knockout(name, model, dev)
            report_knockout(name, ko, n_ko)
            all_stats.setdefault(name, {})['knockout'] = ko
        if args.no_diag:
            continue
        A, S = run_set(name, model, dev)
        report(name, A, S, sm.n_dec)
        S.update({'mpjpe17_lift': float(A['err_lift'].mean()), 'mpjpe17_init': float(A['err_init'].mean()),
                  'mpjpe17_layers': A['err_layers'].mean(0).tolist()})
        all_stats.setdefault(name, {}).update(S)
        n = min(args.num, len(A['idx']))
        e = A['err_layers'][:, -1]
        rng = np.random.RandomState(args.seed + 1)
        attn_figure(name, A, rng.choice(len(e), n, replace=False), 'ngau nhien', os.path.join(args.out_dir, f'{name}_attn_random.jpg'))
        attn_figure(name, A, np.argsort(e)[:n], 'ctx dung nhieu nhat', os.path.join(args.out_dir, f'{name}_attn_best.jpg'))
        attn_figure(name, A, np.argsort(-e)[:n], 'ctx sai nhieu nhat', os.path.join(args.out_dir, f'{name}_attn_worst.jpg'))
    if args.sign_test:                                                              # [§119] tap TRAIN
        for name in [s.strip() for s in args.train_sets.split(',') if s.strip()]:
            sg = run_sign(name, model, dev, train=True)
            report_sign(f'TRAIN {name}', sg)
            all_stats.setdefault(f'TRAIN {name}', {})['sign_test'] = sg
    if args.flip_test:                                                              # [§118] tap TRAIN
        for name in [s.strip() for s in args.train_sets.split(',') if s.strip()]:
            fl, n_fl = run_img_ko(name, model, dev, train=True, flip=True)
            report_knockout(f'TRAIN {name}', fl, n_fl, title='D5 LAT DO SAU (co / khong anh)')
            report_flip(f'TRAIN {name}', fl, n_fl)
            all_stats.setdefault(f'TRAIN {name}', {})['flip_test'] = fl
    if args.gd1_ko:                                                                 # [§115] tap TRAIN
        for name in [s.strip() for s in args.train_sets.split(',') if s.strip()]:
            g1, n_g1 = run_img_ko(name, model, dev, train=True, gd1=True)
            report_knockout(f'TRAIN {name}', g1, n_g1, title='D3 PHAN SUA j3d CUA GD1')
            all_stats.setdefault(f'TRAIN {name}', {})['gd1_ko'] = g1
    if args.img_ko:                                                                 # [§112] tap TRAIN
        for name in [s.strip() for s in args.train_sets.split(',') if s.strip()]:
            ik, n_ik = run_img_ko(name, model, dev, train=True)
            report_knockout(f'TRAIN {name}', ik, n_ik, title='D2 ANH CO ICH KHONG (tron anh / tat cross-attn)')
            all_stats.setdefault(f'TRAIN {name}', {})['img_ko'] = ik
    if args.knockout:
        for name in [s.strip() for s in args.train_sets.split(',') if s.strip()]:
            ko, n_ko = run_knockout(name, model, dev, train=True)                 # [§102c]
            report_knockout(f'TRAIN {name}', ko, n_ko)
            all_stats.setdefault(f'TRAIN {name}', {})['knockout'] = ko
    with open(os.path.join(args.out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG))
    with open(os.path.join(args.out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'args': vars(args), 'stats': all_stats}, f, indent=2, ensure_ascii=False)
    print('===> luu', args.out_dir)


if __name__ == '__main__':
    main()
