"""
tools/check_mask_gate.py -- (2026-12-15, nguoi dung duyet; experiment.md §110) Kiem dinh "mask -> do nhin thay v" TRUOC KHI
train, tren checkpoint FuseKin SF da co (mac dinh §103). KHONG train, KHONG sua code mo hinh (chi monkeypatch luc test).

  Mask nguoi dich: YOLO-seg tren ANH GOC (cung luat tools/vis_inputs_mask.py v5: chon instance chua nhieu khop 2D detector
  nhat -> gan tam crop -> IoU bbox; < min_kp_in khop trong mask -> KHONG CO MASK), cat ve crop bang img2bb_trans cua dataset.
  Cache: <out_dir>/masks_<tap>_n<N>_s<seed>.npz (chay lai khong can YOLO).
  v_j (moi tang) = TB mask (luoi 64x64, cua so 3x3) tai xy = hinh chieu j3d ma tang do dung de doc anh. Khong co mask -> v = 1.

  Do 1 (thong tin, dieu kien base): theo tung khop (bo Pelvis), mau CO mask:
     - loi ctx (MPJPE17, mm) theo khoang v (tai hinh chieu ctx cuoi) va theo khoang r3D (GD1);
     - bang 2 chieu r3D (3 muc) x v (< 0.5 / >= 0.5);
     - AUC phat hien khop sai lon (> 100 mm, > 150 mm): 1 - v, 1 - r3D, khop detector sot, hoi quy logistic (v, r3D) 2-fold.
  Do 2 (can thiep luc test, CUNG mau): base | attn_l1 / attn_l3 (cong lam * log(v_j + eps) vao logit chu y cua khop j vao
     DIEM F16 CUA CHINH NO) | gate (goi CleanHyperGCNLayer voi r = v -> g = g * v VA bone-attn + log v cua khop gui; day la
     duong sf_layer_rr co san) | gate_attn_l3. Do mesh / ctx MPJPE + PA (14 khop) va MPJPE17 tach khop "che" (v_base < 0.5)
     / "thay" (>= 0.5) tren mau co mask.
  Doc: Do 1 la ket qua chinh. Do 2 tot len = bang chung manh; xau di = CHUA ket luan (mo hinh chua tung train voi can thiep).

Chay (env co ultralytics; tu goc repo):
  python tools/check_mask_gate.py --cfg ./config/train_sf_jotrsup_fix_no3dpw256k_128k_pseudoskel.yml \
    --ckpt ./experiment/sf_jotrsup_fix_no3dpw256k_128k_pseudoskel/checkpoint/last.pth.tar \
    --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --gpu 0
Ket qua: <out_dir>/report.txt, stats.json
"""
import os
import sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import types
from collections import defaultdict

parser = argparse.ArgumentParser(description='Kiem dinh mask -> v tren FuseKin SF')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='test', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=600)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--yolo_model', default='yolov8m-seg.pt')
parser.add_argument('--yolo_imgsz', type=int, default=1024)
parser.add_argument('--yolo_conf', type=float, default=0.10)
parser.add_argument('--yolo_iou', type=float, default=0.90)
parser.add_argument('--min_kp_in', type=float, default=0.5)
parser.add_argument('--eps', type=float, default=0.05, help='log(v + eps) trong bias attention')
parser.add_argument('--out_dir', type=str, default='output/check_mask_gate')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from core.config import cfg, update_config
update_config(args.cfg)
assert cfg.MODEL.get('sf_e2e', False), 'tool nay chi cho FuseKin SF (MODEL.sf_e2e True)'
assert not cfg.MODEL.get('sf_head_g', False) or True   # head khong anh huong, chi can SF

import __init_path  # noqa: F401
from utils.jotr_dataset import get_test_dataset
from utils.img_lifter_tools import pa_errors
from models.ARTS import get_model
from models.fusekin_sf import SFFusionBlock, CleanHyperGCNLayer, SFHead, N_SMPL_TOK

LIMB = (2, 3, 5, 6, 12, 13, 15, 16)          # goi, co chan, khuyu, co tay (H36M-17)
LOG = []
ST = {}                                       # trang thai dung chung giua cac ham monkeypatch


def log(s=''):
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------------------------------------------------
# Mask YOLO (cung luat vis_inputs_mask.py v5)
# ---------------------------------------------------------------------------------------------------------
def yolo_target(model, img_bgr, tight_bbox, kp_img, center):
    """Tra (mask nguoi dich anh goc bool, ti le khop 2D trong mask chon). Mask rong = khong co mask."""
    H, W = img_bgr.shape[:2]
    r = model(img_bgr, classes=[0], conf=args.yolo_conf, iou=args.yolo_iou, imgsz=args.yolo_imgsz,
              retina_masks=True, verbose=False)[0]
    if r.masks is None or len(r.masks) == 0 or len(kp_img) == 0:
        return np.zeros((H, W), bool), 0.0
    m = r.masks.data.cpu().numpy() > 0.5
    if m.shape[1:] != (H, W):
        m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
    x, y, w, h = [float(v) for v in tight_bbox]
    xs = np.clip(np.round(kp_img[:, 0]).astype(int), 0, W - 1)
    ys = np.clip(np.round(kp_img[:, 1]).astype(int), 0, H - 1)
    best, bi, bfr = None, 0, 0.0
    for i, (a, b, c, d) in enumerate(r.boxes.xyxy.cpu().numpy()):
        ix = max(0.0, min(x + w, c) - max(x, a)); iy = max(0.0, min(y + h, d) - max(y, b))
        iou = ix * iy / max(w * h + (c - a) * (d - b) - ix * iy, 1e-6)
        fr = float(m[i][ys, xs].mean())
        yy, xx = np.nonzero(m[i])
        dc = float(np.hypot(xx.mean() - center[0], yy.mean() - center[1])) if len(xx) else 1e9
        key = (round(fr, 3), -dc, iou)                     # 1) khop trong mask, 2) gan tam crop, 3) IoU bbox
        if best is None or key > best:
            best, bi, bfr = key, i, fr
    if bfr < args.min_kp_in:
        return np.zeros((H, W), bool), bfr
    return m[bi], bfr


def build_masks(name, ds, idx):
    """Mask nguoi dich trong khong gian crop (N, Hc, Wc) bool + co mask (N,). Co cache."""
    Hc, Wc = int(cfg.input_img_shape[0]), int(cfg.input_img_shape[1])
    path = os.path.join(args.out_dir, f'masks_{name}_n{len(idx)}_s{args.seed}.npz')
    if os.path.isfile(path):
        z = np.load(path)
        if np.array_equal(z['idx'], idx):
            print('===> dung cache mask', path)
            return np.unpackbits(z['bits'], axis=-1)[..., :Wc].astype(bool).reshape(len(idx), Hc, Wc), z['has'], z['kfr']
    from ultralytics import YOLO
    ymodel = YOLO(args.yolo_model)
    pw = ds.dataset
    ds.keep_vis_info = True                                   # giu meta img2bb_trans (phep crop that)
    masks = np.zeros((len(idx), Hc, Wc), bool)
    has = np.zeros(len(idx), bool)
    kfr = np.zeros(len(idx), np.float32)
    for n, i in enumerate(idx):
        inputs, _, meta = ds[int(i)]
        d = pw.datalist[int(i)]
        T = np.asarray(meta['img2bb_trans'], dtype=np.float32).reshape(2, 3)
        Ti = cv2.invertAffineTransform(T)
        j = np.asarray(inputs['joints'], dtype=np.float32).reshape(17, -1)[:, :2]
        jm = np.asarray(inputs['joints_mask'], dtype=np.float32).reshape(17)
        j2 = np.stack([(j[:, 0] + 1.0) / 2.0 * Wc, (j[:, 1] + 1.0) / 2.0 * Hc], 1)   # [-1, 1] -> pixel crop
        kv = j2[jm > 0]
        kp_img = (np.concatenate([kv, np.ones((len(kv), 1), np.float32)], 1) @ Ti.T) if len(kv) else np.zeros((0, 2))
        ctr = Ti @ np.array([Wc / 2.0, Hc / 2.0, 1.0], np.float32)
        tm, kfr[n] = yolo_target(ymodel, cv2.imread(d['img_path']), d['tight_bbox'], kp_img, ctr)
        if tm.any():
            masks[n] = cv2.warpAffine(tm.astype(np.uint8), T, (Wc, Hc), flags=cv2.INTER_NEAREST) > 0
            has[n] = masks[n].any()
        if (n + 1) % 100 == 0:
            print(f'  {name}: mask {n + 1}/{len(idx)} (co mask {has[:n + 1].mean() * 100:.0f}%)')
    ds.keep_vis_info = False
    del ymodel
    torch.cuda.empty_cache()
    np.savez_compressed(path, idx=idx, bits=np.packbits(masks, axis=-1), has=has, kfr=kfr)
    return masks, has, kfr


# ---------------------------------------------------------------------------------------------------------
# v tai xy + monkeypatch
# ---------------------------------------------------------------------------------------------------------
def calc_v(xy):
    """xy (B, 17, 2) [-1, 1] (x, y) -> v (B, 17) trong [0, 1]. Khong co mask -> 1."""
    if ST.get('M') is None:
        return torch.ones(xy.shape[:2], device=xy.device)
    v = F.grid_sample(ST['M'], xy.detach().float()[:, :, None, :], mode='bilinear', align_corners=False)[:, 0, :, 0]
    return torch.where(ST['has'][:, None], v.clamp(0.0, 1.0), torch.ones_like(v))


def fusion_forward_v(blk, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d, sample_feat, sample_pos,
                     xy=None, hw=None):
    """Thay SFFusionBlock.forward: tinh v tai xy cua tang nay; neu lam > 0 cong lam * log(v + eps) vao logit chu y cua
    khop j vao diem F16 cua chinh no (cot h*w + j)."""
    v = calc_v(xy)
    ST['v_layers'].append(v)
    lam = float(ST.get('lam', 0.0))
    if lam <= 0.0:
        return SFFusionBlock.forward(blk, smpl_tok, joint_tok, smpl_pos, qpos_3d, qpos_2d, mem2d, mpos2d,
                                     sample_feat, sample_pos, xy=xy, hw=hw)
    mem = torch.cat([mem2d, sample_feat], dim=1)
    mpos = torch.cat([mpos2d, sample_pos], dim=1)
    if blk.smpl_in_fusion:
        tgt = torch.cat([smpl_tok, joint_tok], dim=1)
        q_sa = torch.cat([smpl_pos, qpos_3d], dim=1)
        q_ca = torch.cat([smpl_pos, qpos_2d], dim=1)
    else:
        tgt, q_sa, q_ca = joint_tok, qpos_3d, qpos_2d
    n_skip = N_SMPL_TOK if blk.smpl_in_fusion else 0
    B, nq, nk, nh = tgt.shape[0], tgt.shape[1], mem.shape[1], blk.num_heads
    hw_n = mem2d.shape[1]
    bias = torch.zeros(B, nq, nk, device=tgt.device, dtype=torch.float32)
    jj = torch.arange(17, device=tgt.device)
    bias[:, n_skip + jj, hw_n + jj] = lam * torch.log(v + args.eps)              # (B, 17)
    ca_mask = bias[:, None].expand(B, nh, nq, nk).reshape(B * nh, nq, nk).to(tgt.dtype)
    if blk.dist_bias:
        ca_mask = ca_mask + blk.dist_mask(xy, hw[0], hw[1], n_skip, tgt.dtype)
    tgt = blk.joint_norm(blk.joint_from_img(tgt, q_sa, q_ca, mem, mpos, ca_mask=ca_mask))
    if blk.smpl_in_fusion:
        smpl_tok, joint_tok = tgt[:, :N_SMPL_TOK], tgt[:, N_SMPL_TOK:]
    else:
        joint_tok = tgt
    if blk.use_bi_attn:
        mem2d = blk.img_from_joint(mem2d, mpos2d, joint_tok, qpos_2d)
    return smpl_tok, joint_tok, mem2d


def hg_forward_v(hg, jt, j3d, r=None):
    """Thay CleanHyperGCNLayer.forward: neu bat gate, r = v cua tang nay (nhan voi r cu neu co)."""
    if not ST.get('gate', False):
        return CleanHyperGCNLayer.forward(hg, jt, j3d, r=r)
    v = ST['v_layers'][-1][..., None].clamp_min(1e-3).to(jt.dtype)               # (B, 17, 1)
    rr = v if r is None else r * v
    return CleanHyperGCNLayer.forward(hg, jt, j3d, r=rr)


def make_project_rec(sm):
    def proj(j3d, ref_xy, w_ref):
        out = SFHead.project(sm, j3d, ref_xy, w_ref)
        ST['xy_list'].append(out[0])
        return out
    return proj


# ---------------------------------------------------------------------------------------------------------
# Thong ke
# ---------------------------------------------------------------------------------------------------------
def auc(score, label):
    """AUC (diem cao = du doan sai lon). Xu ly hoa bang hang trung binh."""
    score, label = np.asarray(score, np.float64), np.asarray(label, bool)
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[label].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def logit_cv_auc(X, y, seed=0):
    """Hoi quy logistic (numpy, GD) 2-fold -> AUC ngoai mau."""
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    rng = np.random.RandomState(seed)
    fold = rng.rand(len(y)) < 0.5
    pred = np.zeros(len(y))
    for f in (True, False):
        tr, te = fold == f, fold != f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = np.concatenate([(X - mu) / sd, np.ones((len(y), 1))], 1)
        w = np.zeros(A.shape[1])
        for _ in range(2000):
            p = 1.0 / (1.0 + np.exp(-A[tr] @ w))
            w -= 0.5 * A[tr].T @ (p - y[tr]) / tr.sum()
        pred[te] = A[te] @ w
    return auc(pred, y > 0.5)


def info_report(name, I):
    e, v, r, jm, jid = I['e_ctx'], I['v'], I['r3d'], I['jm'], I['jid']
    log(f'--- Do 1: thong tin ({name}; {len(e)} khop co mask, bo Pelvis; loi = ctx MPJPE17 mm) ---')
    log(f'ti le v < 0.5: {np.mean(v < 0.5) * 100:.1f}% | khop detector sot: {np.mean(jm == 0) * 100:.1f}% | '
        f'TB loi {e.mean():.1f} | loi lift {I["e_lift"].mean():.1f}')
    for lab, x, edges in (('v', v, (0.0, 0.25, 0.5, 0.75, 1.0001)),
                          ('r3D', r, tuple(np.quantile(r, [0, 0.25, 0.5, 0.75, 1.0]) + np.array([0, 0, 0, 0, 1e-4])))):
        parts = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (x >= a) & (x < b)
            parts.append(f'[{a:.2f},{b:.2f}) n {int(s.sum())} loi {e[s].mean() if s.any() else float("nan"):.1f}')
        log(f'theo {lab:4s}: ' + ' | '.join(parts))
    t1, t2 = np.quantile(r, [1 / 3, 2 / 3])
    log('bang r3D (3 muc) x v: loi TB (n)')
    for rl, rs in (('r3D thap', r < t1), ('r3D vua', (r >= t1) & (r < t2)), ('r3D cao', r >= t2)):
        row = []
        for vl, vs in (('v<0.5', v < 0.5), ('v>=0.5', v >= 0.5)):
            s = rs & vs
            row.append(f'{vl} {e[s].mean() if s.any() else float("nan"):6.1f} ({int(s.sum())})')
        log(f'  {rl:9s}: ' + ' | '.join(row))
    out = {}
    for thr in (100.0, 150.0):
        y = e > thr
        a_v, a_r, a_jm = auc(1 - v, y), auc(1 - r, y), auc((jm == 0).astype(float), y)
        a_r_cv = logit_cv_auc(np.stack([r], 1), y)
        a_vr = logit_cv_auc(np.stack([v, r, v * r], 1), y)
        log(f'AUC loi > {thr:.0f} mm (ti le {y.mean() * 100:.1f}%): 1-v {a_v:.3f} | 1-r3D {a_r:.3f} | sot detector {a_jm:.3f} '
            f'| logistic r3D {a_r_cv:.3f} | logistic (v, r3D) {a_vr:.3f}')
        out[f'auc_{int(thr)}'] = {'v': a_v, 'r3d': a_r, 'sot': a_jm, 'logit_r3d': a_r_cv, 'logit_v_r3d': a_vr}
    lim = np.isin(jid, LIMB)
    if lim.any():
        y = e[lim] > 100.0
        log(f'chi khop chi (goi/co chan/khuyu/co tay, n {int(lim.sum())}): AUC loi > 100: 1-v {auc(1 - v[lim], y):.3f} | '
            f'1-r3D {auc(1 - r[lim], y):.3f} | logistic (v, r3D) {logit_cv_auc(np.stack([v[lim], r[lim], v[lim] * r[lim]], 1), y):.3f}')
    log()
    return out


CONDS = (('base', 0.0, False), ('attn_l1', 1.0, False), ('attn_l3', 3.0, False), ('gate', 0.0, True),
         ('gate_attn_l3', 3.0, True))


@torch.no_grad()
def run_set(name, model, dev):
    sm = model.smpl_model
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    masks, has, kfr = build_masks(name, ds, idx)
    log(f'=== {name}: {len(idx)} mau | co mask nguoi dich {has.mean() * 100:.1f}% | TB ti le khop 2D trong mask {kfr.mean() * 100:.0f}% ===')
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    R = {c: defaultdict(list) for c, _, _ in CONDS}
    I = defaultdict(list)
    cap = {}
    h1 = sm.stage1.register_forward_hook(lambda m, a, o: cap.__setitem__('aux', o[2]))
    for blk in sm.fusion_blocks:
        blk.forward = types.MethodType(fusion_forward_v, blk)
    for st in sm.refine_steps:
        st.hyper_gcn.forward = types.MethodType(hg_forward_v, st.hyper_gcn)
    sm.project = make_project_rec(sm)
    ptr = 0
    try:
        for inputs, targets, meta in loader:
            img = inputs['img'].to(dev).float()
            B = img.shape[0]
            mk = torch.as_tensor(masks[ptr:ptr + B], device=dev).float()[:, None]           # (B, 1, Hc, Wc)
            hs = torch.as_tensor(has[ptr:ptr + B], device=dev)
            ptr += B
            ST['M'] = F.avg_pool2d(F.adaptive_avg_pool2d(mk, (64, 64)), 3, stride=1, padding=1, count_include_pad=False)
            ST['has'] = hs
            jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt17 = gt17 - gt17[:, root:root + 1]
            gt14 = gt17[:, ev]
            v_base = None
            for cname, lam, gate in CONDS:
                ST.update({'lam': lam, 'gate': gate, 'v_layers': [], 'xy_list': []})
                torch.manual_seed(args.seed)
                out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                            cam_bbox=inputs['cam_bbox'].to(dev).float())
                ctx = out['ctx_3d'].float()
                ctx = ctx - ctx[:, root:root + 1]
                if cname == 'base':
                    v_base = calc_v(ST['xy_list'][-1])                                        # v tai chieu ctx cuoi
                    r3d = cap['aux']['w3d'].float().reshape(B, 17)
                    lift = out['lifted_joints_3d'].float()
                    lift = lift - lift[:, root:root + 1]
                    e_ctx = torch.norm(ctx - gt17, dim=-1) * 1000
                    e_lift = torch.norm(lift - gt17, dim=-1) * 1000
                    sel = hs[:, None].expand(B, 17).clone()
                    sel[:, root] = False
                    jid = torch.arange(17, device=dev)[None].expand(B, 17)
                    for k, t in (('e_ctx', e_ctx), ('e_lift', e_lift), ('v', v_base), ('r3d', r3d), ('jm', jm),
                                 ('jid', jid)):
                        I[k].append(t[sel].cpu().numpy())
                    I['v0'].append(ST['v_layers'][0][sel].cpu().numpy())
                occ = hs[:, None] & (v_base < 0.5)
                vis = hs[:, None] & (v_base >= 0.5)
                mesh17 = torch.einsum('jk,bkc->bjc', reg, out['smpl_mesh_cam'].float())
                for key, p17 in (('mesh', mesh17), ('ctx', ctx)):
                    p17 = p17 - p17[:, root:root + 1]
                    p14 = p17[:, ev]
                    R[cname][f'{key}_mpjpe'].append((torch.norm(p14 - gt14, dim=-1).mean(-1) * 1000).cpu())
                    R[cname][f'{key}_pa'].append(pa_errors(p14, gt14).cpu())
                    ej = torch.norm(p17 - gt17, dim=-1) * 1000
                    R[cname][f'{key}_che'].append((ej * occ).sum().cpu()[None])
                    R[cname][f'{key}_thay'].append((ej * vis).sum().cpu()[None])
                R[cname]['n_che'].append(occ.sum().cpu()[None])
                R[cname]['n_thay'].append(vis.sum().cpu()[None])
    finally:
        h1.remove()
        for blk in sm.fusion_blocks:
            del blk.forward
        for st in sm.refine_steps:
            del st.hyper_gcn.forward
        del sm.project
        ST.clear()
    I = {k: np.concatenate(v) for k, v in I.items()}
    info = info_report(name, I)
    res = {}
    for c, _, _ in CONDS:
        d = {k: torch.cat(v) for k, v in R[c].items()}
        o = {k: float(d[k].mean()) for k in ('mesh_mpjpe', 'mesh_pa', 'ctx_mpjpe', 'ctx_pa')}
        for key in ('mesh', 'ctx'):
            o[f'{key}_che'] = float(d[f'{key}_che'].sum() / d['n_che'].sum().clamp_min(1))
            o[f'{key}_thay'] = float(d[f'{key}_thay'].sum() / d['n_thay'].sum().clamp_min(1))
        o['ti_le_che'] = float(d['n_che'].sum() / (d['n_che'].sum() + d['n_thay'].sum()).clamp_min(1))
        res[c] = o
    b = res['base']
    log(f'--- Do 2: can thiep luc test ({name}; 14 khop MPJPE / PA tren MOI mau; che / thay = MPJPE17 khop co mask, '
        f'v_base < 0.5 ({b["ti_le_che"] * 100:.1f}%) / >= 0.5) ---')
    log(f'{"dieu kien":13s} | {"mesh MPJPE":>10s} {"PA":>7s} | {"ctx MPJPE":>10s} {"PA":>7s} | '
        f'{"mesh che":>8s} {"thay":>7s} | {"ctx che":>8s} {"thay":>7s}')
    keys = ('mesh_mpjpe', 'mesh_pa', 'ctx_mpjpe', 'ctx_pa', 'mesh_che', 'mesh_thay', 'ctx_che', 'ctx_thay')
    for c, o in res.items():
        vals = [f'{o[k]:.2f}' if c == 'base' else f'{o[k] - b[k]:+.2f}' for k in keys]
        log(f'{c:13s} | {vals[0]:>10s} {vals[1]:>7s} | {vals[2]:>10s} {vals[3]:>7s} | '
            f'{vals[4]:>8s} {vals[5]:>7s} | {vals[6]:>8s} {vals[7]:>7s}')
    log('(dong base = gia tri tuyet doi; cac dong khac = chenh lech so voi base, - la TOT hon)')
    log()
    return {'info': info, 'intervene': res, 'co_mask': float(has.mean())}


def main():
    dev = torch.device('cuda')
    os.makedirs(args.out_dir, exist_ok=True)
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> nap {args.ckpt} (epoch {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)} key')
    model.eval()
    log(f'ckpt {args.ckpt} | YOLO {args.yolo_model} conf {args.yolo_conf} iou {args.yolo_iou} | min_kp_in {args.min_kp_in} '
        f'| eps {args.eps}')
    log()
    stats = {}
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        stats[name] = run_set(name, model, dev)
        with open(os.path.join(args.out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(LOG))
    with open(os.path.join(args.out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'args': vars(args), 'stats': stats}, f, indent=2, ensure_ascii=False)
    print('===> luu', args.out_dir)


if __name__ == '__main__':
    main()
