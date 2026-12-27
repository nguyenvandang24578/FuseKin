"""
tools/diag_vown_pc.py -- IF-Gate (lib/models/fusekin_if.py) co nhan ra NGUOI KHAC che that tren 3DPW-PC khong?

KHONG train, KHONG sua mo hinh. Nhan che lay tu mesh GT cua MOI nguoi co nhan trong anh (to mat tam giac tu xa den gan).

Do 4 nhom so:
  A. O luoi 16x16 : V_own o nguoi dich con thay / nguoi dich bi nguoi khac che / chi co nguoi khac / nen + AUROC.
  B. Khop         : V_own va cong g o khop THAY RO vs khop BI NGUOI KHAC CHE. V_own doc o 2 cho: vi tri GT (kha nang cua
                    FrontSurfHead) va xy0 (cho mo hinh that su doc). AUROC tinh TRONG TUNG LOAI KHOP roi gop, vi co tay
                    vua hay bi che vua von co V_own thap -> gop thang se ra tuong quan gia.
  C. Sai so       : lifter vs mesh theo tung loai khop (mm, goc Pelvis).
  D. Thay the luc test (cung nhieu lifter, so cap doi):
       v_gt : V_own = dap an GT | v_one : V_own = 1 moi o | g0 : bo prior 3D | g1 : tin het prior 3D
       g_gt : g = 1 o khop bi nguoi khac che, 0 o khop thay ro (khop con lai giu nguyen)
     v_gt KHONG tot hon base -> sua V_own cho dung cung kho giup mo hinh NAY (mo hinh chua train voi V_own dung
     nen day la uoc luong, khong phai tran tuyet doi).

LUU Y: 3DPW chi co nhan vai nguoi / anh -> nguoi khong nhan van co the che ma khong duoc tinh. Thu tu truoc / sau khi hai
nguoi om sat phu thuoc do chinh xac cua mesh GT -> phai nhin hinh. v_gt / g_gt dung GT: CHI chan doan, khong bao cao.

Ra: <out>/report.txt, stats.json, tong_hop.jpg, mau_*.jpg. Moi hinh 4 cot:
  1 crop + khop GT (xanh la = thay ro, hong = nguoi khac che, vang = tu che, xam = bien / khong ro)
  2 mesh GT (xanh duong = nguoi dich con thay, cam = nguoi khac, hong = nguoi dich bi che)
  3 V_own du doan (xanh lam = 0, do = 1) | 4 cong g tai xy0 (so = g, mau vien = loai khop)

Chay tu thu muc goc FuseKin:
  python tools/diag_vown_pc.py --cfg ./config/train_ifgate_v1.yml \
      --ckpt experiment/ifgate_v1/checkpoint/last.pth.tar --set 3dpw-pc --gpu 0
"""
import os
import os.path as osp
import sys

sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')
os.environ['OMP_NUM_THREADS'] = '1'

import argparse


def parse_args():
    p = argparse.ArgumentParser(description='V_own va cong g cua IF-Gate tren che khuat that')
    p.add_argument('--cfg', type=str, required=True)
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--set', type=str, default='3dpw-pc', choices=['3dpw-pc', '3dpw-crowd'])
    p.add_argument('--gpu', type=str, default='0')
    p.add_argument('--num', type=int, default=0, help='0 = toan bo tap; > 0 = lay ngau nhien N mau (thu nhanh)')
    p.add_argument('--num_vis', type=int, default=16)
    p.add_argument('--batch_size', type=int, default=0, help='0 = TEST.batch_size')
    p.add_argument('--no_swap', action='store_true', help='bo nhom D (chi do, khong thay the)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=str, default='')
    return p.parse_args()


args = parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import json
from collections import defaultdict

import cv2
import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.pw3d_ocpc_test_only = False          # toan bo PC nhu --ocpc_mode all
import __init_path  # noqa: F401,E402
from funcs_utils import check_data_pararell
from models.ARTS import get_model
from utils.img_lifter_tools import pa_errors
from utils.jotr_dataset import get_test_dataset
from utils.transforms import cam2pixel

SZ, G, CELL = 256, 16, 16
NPX = CELL * CELL
JNAME = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
         'LShoulder', 'LElbow', 'LWrist', 'RShoulder', 'RElbow', 'RWrist')
UNK, VIS, OCC, SELF = 0, 1, 2, 3                 # loai khop
JCOL = {UNK: (150, 150, 150), VIS: (60, 200, 60), OCC: (220, 40, 230), SELF: (0, 215, 255)}     # BGR
SELF_DZ = 0.20                                   # m: khop sau be mat truoc cua chinh minh hon muc nay = tu che


# ------------------------------------------------ nhan che tu mesh GT ------------------------------------------------
def collect_people(pw):
    """(sequence, ten anh) -> list smpl_param cua moi nguoi co nhan, gop tu file cua tap va 3 split 3DPW goc."""
    need = {tuple(d['img_path'].replace('\\', '/').split('/')[-2:]) for d in pw.datalist}
    people = defaultdict(list)
    used = []
    names = ['3DPW_pc.json', '3DPW_latest_test.json', '3DPW_latest_validation.json', '3DPW_latest_train.json']
    for fn in names:
        path = osp.join(pw.data_path, fn)
        if not osp.isfile(path):
            continue
        with open(path) as f:
            db = json.load(f)
        ims = {im['id']: (im['sequence'], im['file_name']) for im in db['images']
               if (im['sequence'], im['file_name']) in need}
        n = 0
        for a in db['annotations']:
            key = ims.get(a['image_id'])
            if key is None or not a.get('smpl_param'):
                continue
            t = np.asarray(a['smpl_param']['trans'], dtype=np.float64).reshape(-1)[:3]
            old = [np.asarray(s['trans'], dtype=np.float64).reshape(-1)[:3] for s in people[key]]
            if all(np.linalg.norm(t - o) > 0.02 for o in old):       # cung nguoi o file khac -> bo
                people[key].append(a['smpl_param'])
                n += 1
        used.append(f'{fn} (+{n})')
        del db
    print('nguon nguoi trong anh: ' + ', '.join(used))
    return people


def to_crop(p3, cam, trans):
    """(N, 3) met he camera -> pixel crop 256 (N, 2)."""
    q = cam2pixel(p3, cam['focal'], cam['princpt'])
    return np.dot(np.concatenate([q[:, :2], np.ones_like(q[:, :1])], 1), trans.T)[:, :2]


def paint(people, faces, with_depth=False):
    """people: list (id, xy (V, 2), z (V,) met). To tam giac tu xa den gan -> ban do id (0 = nen), do sau (inf = nen)."""
    tri, zf, idf = [], [], []
    for pid, xy, z in people:
        t, zt = xy[faces], z[faces]
        lo, hi = t.min(1), t.max(1)
        k = ((zt.min(1) > 0.1) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < SZ) & (lo[:, 1] < SZ)
             & (np.abs(t).reshape(len(t), -1).max(1) < 1e4))
        tri.append(t[k])
        zf.append(zt[k].mean(1))
        idf.append(np.full(int(k.sum()), pid, dtype=np.int32))
    ids = np.zeros((SZ, SZ), dtype=np.uint8)
    dep = np.full((SZ, SZ), np.inf, dtype=np.float32) if with_depth else None
    if tri:
        tri, zf, idf = np.concatenate(tri), np.concatenate(zf), np.concatenate(idf)
        pts = np.round(tri * 16.0).astype(np.int32)
        for k in np.argsort(-zf):
            cv2.fillConvexPoly(ids, pts[k], int(idf[k]), lineType=cv2.LINE_8, shift=4)
            if with_depth:
                cv2.fillConvexPoly(dep, pts[k], float(zf[k]), lineType=cv2.LINE_8, shift=4)
    return ids, dep


def cell_sum(m):
    return m.reshape(G, CELL, G, CELL).sum(axis=(1, 3)).astype(np.float32)          # (16, 16)


class Probe(Dataset):
    """Mau test cua tap + nhan che (tinh trong worker)."""

    def __init__(self, ds, people, index):
        self.ds, self.pw, self.people, self.index = ds, ds.dataset, people, index
        self.faces = np.asarray(self.pw.face).astype(np.int64)

    def __len__(self):
        return len(self.index)

    def maps(self, i, mesh, trans):
        d = self.pw.datalist[i]
        key = tuple(d['img_path'].replace('\\', '/').split('/')[-2:])
        me = np.asarray(d['smpl_param']['trans'], dtype=np.float64).reshape(-1)[:3]
        ppl, k = [(1, to_crop(mesh, d['cam_param'], trans), mesh[:, 2])], 2
        for sp in self.people[key]:
            if np.linalg.norm(np.asarray(sp['trans'], dtype=np.float64).reshape(-1)[:3] - me) <= 0.02:
                continue                                                            # chinh nguoi dich
            m = self.pw.get_smpl_coord(sp)[0]
            ppl.append((k, to_crop(m, d['cam_param'], trans), m[:, 2]))
            k += 1
        solo, dep = paint(ppl[:1], self.faces, with_depth=True)
        ids = paint(ppl, self.faces)[0] if len(ppl) > 1 else solo.copy()
        return solo == 1, dep, ids, len(ppl) - 1

    def __getitem__(self, n):
        i = int(self.index[n])
        inputs, targets, meta = self.ds[i]
        mesh = np.asarray(targets['smpl_mesh_cam'], dtype=np.float32)
        trans = np.asarray(meta['img2bb_trans'], dtype=np.float64)
        d = self.pw.datalist[i]
        solo, dep, ids, n_other = self.maps(i, mesh, trans)
        j3 = np.dot(self.pw.h36m_joint_regressor, mesh).astype(np.float32)
        uv = to_crop(j3, d['cam_param'], trans).astype(np.float32)
        cls = np.zeros(17, dtype=np.int64)
        for j in range(17):
            x, y = int(round(float(uv[j, 0]))), int(round(float(uv[j, 1])))
            if not (3 <= x < SZ - 3 and 3 <= y < SZ - 3):
                continue                                                            # ngoai crop / sat mep
            w = (slice(y - 3, y + 4), slice(x - 3, x + 4))
            f_solo, f_oth, f_me = solo[w].mean(), (ids[w] > 1).mean(), (ids[w] == 1).mean()
            if f_oth >= 0.6 and f_solo >= 0.6:
                cls[j] = OCC
            elif f_me >= 0.9:
                front = float(np.median(dep[w][solo[w]]))
                cls[j] = SELF if j3[j, 2] - front > SELF_DZ else VIS
        keep = {k: inputs[k] for k in ('img', 'joints', 'joints_mask', 'cam_bbox')}
        return keep, dict(n=n, mesh=mesh, uv=uv, cls=cls, n_other=n_other, T=cell_sum(solo), V=cell_sum(ids == 1),
                          O=cell_sum(ids > 1))


# ------------------------------------------------------ thong ke ------------------------------------------------------
def auroc(pos, neg):
    """P(pos > neg), hoa tinh 0.5."""
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def auroc_strat(score, pos, neg, grp, mn=10):
    """AUROC trong tung loai khop (grp) roi gop, trong so = so cap; loai khop thieu mau (< mn moi ben) bi bo."""
    num = den = 0.0
    for g in np.unique(grp):
        a, b = score[pos & (grp == g)], score[neg & (grp == g)]
        if len(a) >= mn and len(b) >= mn:
            w = float(len(a) * len(b))
            num, den = num + w * auroc(a, b), den + w
    return num / den if den > 0 else float('nan')


def boot_seq(score, pos, neg, grp, seq, rng, n=200):
    """Khoang 95% bang boc lai theo SEQUENCE (khung hinh lien tiep gan nhu trung nhau)."""
    by = [np.flatnonzero(seq == s) for s in np.unique(seq)]
    if len(by) < 3:
        return float('nan'), float('nan')
    v = []
    for _ in range(n):
        k = np.concatenate([by[q] for q in rng.integers(0, len(by), len(by))])
        v.append(auroc_strat(score[k], pos[k], neg[k], grp[k]))
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (float('nan'), float('nan'))


def mean(x):
    return float(np.mean(x)) if len(x) else float('nan')


# ------------------------------------------------------- mo hinh -------------------------------------------------------
class Swap:
    """Hook doc (va thay, neu mode khac base) dau ra FrontSurfHead va gate_mlp."""

    def __init__(self, head):
        self.mode, self.cap, self.gt = 'base', {}, {}
        head.front_head.register_forward_hook(self.front)
        head.prior_stage.gate_mlp.register_forward_hook(self.gate)
        head.prior_stage.register_forward_hook(self.prior)

    def front(self, _m, _inp, out):
        v, d, p = out
        self.cap['v'] = torch.sigmoid(v.detach()).float()
        if self.mode == 'v_gt':
            return self.gt['v'].to(v), d, p
        if self.mode == 'v_one':
            return torch.full_like(v, 4.0), d, p
        return None

    def gate(self, _m, inp, out):
        self.cap['gate_in'], self.cap['g'] = inp[0].detach().float(), torch.sigmoid(out.detach()).float()
        if self.mode == 'g0':
            return torch.full_like(out, -20.0)
        if self.mode == 'g1':
            return torch.full_like(out, 20.0)
        if self.mode == 'g_gt':
            c = self.gt['cls'][..., None]
            o = torch.where(c == OCC, torch.full_like(out, 20.0), out)
            return torch.where(c == VIS, torch.full_like(out, -20.0), o)
        return None

    def prior(self, _m, _inp, out):
        self.cap['xy0'] = out[1].detach().float()


def load_model(device):
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(device)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    miss, extra = model.load_state_dict(check_data_pararell(ck['model_state_dict']), strict=False)
    print(f'nap {args.ckpt} (epoch {ck.get("epoch")}) | thieu {len(miss)} | thua {len(extra)} key')
    if miss:
        raise SystemExit(f'Checkpoint thieu key, khong do tiep: {miss[:5]}')
    if not hasattr(model.smpl_model, 'prior_stage') or not getattr(model.smpl_model, 'front_aux', False):
        raise SystemExit('Can mo hinh IF-Gate (MODEL.if_e2e = True, sf_front_aux = True)')
    return model.eval(), ck.get('epoch')


def draw(probe, n, R):
    """1 mau -> anh 4 cot (BGR)."""
    keep, gt = probe[n]
    i = int(probe.index[n])
    trans = np.asarray(probe.ds[i][2]['img2bb_trans'], dtype=np.float64)
    solo, _, ids, _ = probe.maps(i, gt['mesh'], trans)
    base = (keep['img'].numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()
    p3 = (base * 0.5).astype(np.float32)
    for m, c in ((ids == 1, (230, 130, 40)), (ids > 1, (30, 150, 255)), (solo & (ids > 1), (220, 40, 230))):
        p3[m] = p3[m] * 0.3 + np.array(c, dtype=np.float32) * 0.7
    v = cv2.resize(R['vmap'][n].astype(np.float32), (SZ, SZ), interpolation=cv2.INTER_NEAREST)
    heat = cv2.applyColorMap((v * 255).clip(0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    p4 = cv2.addWeighted(base, 0.5, heat, 0.5, 0)
    P = [cv2.resize(q.astype(np.uint8), (512, 512), interpolation=cv2.INTER_LINEAR) for q in (base, p3, p4, base)]
    for j in range(17):
        c = JCOL[int(gt['cls'][j])]
        a = tuple(int(q) for q in np.clip(gt['uv'][j] * 2, -50, 600))
        for q in (P[0], P[2]):
            cv2.circle(q, a, 6, c, -1, cv2.LINE_AA)
            cv2.circle(q, a, 6, (0, 0, 0), 1, cv2.LINE_AA)
        b = tuple(int(q) for q in (R['xy0'][n, j] + 1.0) * 256.0)
        cv2.circle(P[3], b, 7, c, 2, cv2.LINE_AA)
        for col, th in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(P[3], f'{R["g"][n, j]:.2f}', (b[0] + 8, b[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, th,
                        cv2.LINE_AA)
    head = np.full((34, 2048, 3), 255, dtype=np.uint8)
    o, s = gt['cls'] == OCC, gt['cls'] == VIS
    txt = (f'{R["seq"][n]} idx{i} | bi che {int(o.sum())} khop: V(GT) {mean(R["v_at_gt"][n][o]):.2f}, g '
           f'{mean(R["g"][n][o]):.2f} | thay ro {int(s.sum())} khop: V(GT) {mean(R["v_at_gt"][n][s]):.2f}, g '
           f'{mean(R["g"][n][s]):.2f} | MPJPE {R["mpjpe_base"][n]:.0f} mm')
    cv2.putText(head, txt, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([head, np.concatenate(P, axis=1)], axis=0)


def main():
    out_dir = args.out or f'output/diag_vown_{args.set}'
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = get_test_dataset(args.set, None)
    pw = ds.dataset
    index = np.arange(len(ds))
    if args.num > 0:
        index = np.sort(rng.permutation(len(ds))[:args.num])
    probe = Probe(ds, collect_people(pw), index)
    loader = DataLoader(probe, batch_size=args.batch_size or cfg.TEST.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers)
    model, epoch = load_model(device)
    swap = Swap(model.smpl_model)
    reg = torch.as_tensor(np.asarray(pw.h36m_joint_regressor), device=device, dtype=torch.float32)
    ev = torch.as_tensor(pw.h36m_eval_joint, device=device)
    conds = ['base'] + ([] if args.no_swap else ['v_gt', 'v_one', 'g0', 'g1', 'g_gt'])

    R = defaultdict(list)
    with torch.no_grad():
        for x, gt in tqdm(loader, desc=args.set):
            x = {k: v.to(device) for k, v in x.items()}
            T, V = gt['T'], gt['V']
            pos = (V >= 0.1 * NPX) & (V >= 0.5 * T)                                  # o nguoi dich con thay
            swap.gt = {'v': (pos.float() * 8.0 - 4.0)[:, None].to(device), 'cls': gt['cls'].to(device)}
            g17 = torch.einsum('jk,bkc->bjc', reg, gt['mesh'].to(device).float())
            g17 = g17 - g17[:, :1]
            for c in conds:
                swap.mode = c
                out = model(x['img'], x['joints'], is_train=False, joints_mask=x['joints_mask'], cam_bbox=x['cam_bbox'])
                p17 = torch.einsum('jk,bkc->bjc', reg, out['smpl_mesh_cam'].float())
                p17 = p17 - p17[:, :1]
                e = (p17 - g17).norm(dim=-1) * 1000.0
                R['mpjpe_' + c].append(e[:, ev].mean(-1).cpu().numpy())
                R['pa_' + c].append(pa_errors(p17[:, ev], g17[:, ev]).cpu().numpy())
                if c != 'base':
                    continue
                lift = out['lifted_joints_3d'].float()
                R['e_mesh'].append(e.cpu().numpy())
                R['e_lift'].append(((lift - lift[:, :1] - g17).norm(dim=-1) * 1000.0).cpu().numpy())
                vm = swap.cap['v']
                xy = (gt['uv'].to(device).float() / SZ * 2.0 - 1.0).clamp(-1.0, 1.0)
                vj = torch.nn.functional.grid_sample(vm, xy[:, :, None], mode='bilinear', align_corners=False)
                R['v_at_gt'].append(vj[:, 0, :, 0].cpu().numpy())
                R['vmap'].append(vm[:, 0].cpu().numpy())
                gi = swap.cap['gate_in']                                             # cot 0 = V_own tai xy0, cot 9 = vis
                R['v_at_xy0'].append(gi[..., 0].cpu().numpy())
                R['det'].append(gi[..., 9].cpu().numpy())
                R['g'].append(swap.cap['g'][..., 0].cpu().numpy())
                R['xy0'].append(swap.cap['xy0'].cpu().numpy())
            for k in ('cls', 'uv', 'T', 'V', 'O', 'n_other'):
                R[k].append(gt[k].numpy())
    R = {k: np.concatenate(v) for k, v in R.items()}
    N = len(index)
    R['seq'] = np.array([pw.datalist[int(i)]['img_path'].replace('\\', '/').split('/')[-2] for i in index])

    L, S = [], {'epoch': epoch, 'n': N}

    def log(s=''):
        print(s)
        L.append(s)

    log(f'{args.ckpt} (epoch {epoch}) | {args.set} | {N} mau, {len(np.unique(R["seq"]))} sequence')
    log(f'base: MPJPE {R["mpjpe_base"].mean():.2f} / PA {R["pa_base"].mean():.2f} (14 khop; phai trung so test da bao neu chay het tap)')
    log(f'mau co >= 1 nguoi khac co nhan: {100 * (R["n_other"] > 0).mean():.1f}%')

    # ---- A. o luoi ----
    vm, T, V, O = R['vmap'], R['T'], R['V'], R['O']
    cells = {'nguoi dich con thay': V >= 0.5 * NPX, 'nguoi dich BI NGUOI KHAC CHE': (T >= 0.5 * NPX) & (O >= 0.5 * NPX),
             'chi co nguoi khac': (O >= 0.5 * NPX) & (T < 0.1 * NPX), 'nen (khong nguoi co nhan)': (V + O) < 0.05 * NPX}
    log('\nA. V_own theo o 16x16')
    log(f'  {"loai o":32s} {"so o":>8s} {"V_own TB":>9s} {"% V_own > 0.5":>14s}')
    for k, m in cells.items():
        log(f'  {k:32s} {int(m.sum()):8d} {mean(vm[m]):9.3f} {100 * mean(vm[m] > 0.5):13.1f}%')
        S['cell_' + k] = [int(m.sum()), mean(vm[m]), mean(vm[m] > 0.5)]
    cv = vm[cells['nguoi dich con thay']]
    for k in list(cells)[1:]:
        S['auc_cell_' + k] = auroc(cv, vm[cells[k]])
        log(f'  AUROC (con thay > {k}): {S["auc_cell_" + k]:.3f}')

    # ---- B. khop ----
    cls = R['cls'].reshape(-1)
    grp = np.tile(np.arange(17), N)
    seq = np.repeat(R['seq'], 17)
    det = R['det'].reshape(-1) > 0.5
    log('\nB. Khop')
    log(f'  {"loai khop":14s} {"so khop":>8s} {"detector thay":>14s} {"V tai GT":>9s} {"V tai xy0":>10s} {"g":>7s}'
        f' {"loi lifter":>11s} {"loi mesh":>9s}')
    for nm, c in (('thay ro', VIS), ('nguoi khac che', OCC), ('tu che', SELF)):
        m = cls == c
        row = [int(m.sum()), mean(det[m])] + [mean(R[k].reshape(-1)[m])
                                              for k in ('v_at_gt', 'v_at_xy0', 'g', 'e_lift', 'e_mesh')]
        S['joint_' + nm] = row
        log(f'  {nm:14s} {row[0]:8d} {100 * row[1]:13.1f}% {row[2]:9.3f} {row[3]:10.3f} {row[4]:7.3f} {row[5]:10.1f} {row[6]:9.1f}')
    log('  AUROC trong tung loai khop (0.5 = khong phan biet duoc; ngoac = 95% theo sequence)')
    pos, neg = cls == VIS, cls == OCC
    tests = (('V tai GT : thay ro > bi che', 'v_at_gt', 1.0), ('V tai xy0: thay ro > bi che', 'v_at_xy0', 1.0),
             ('g        : bi che > thay ro', 'g', -1.0))
    for nm, k, sg in tests:
        s = sg * R[k].reshape(-1)
        a, (lo, hi) = auroc_strat(s, pos, neg, grp), boot_seq(s, pos, neg, grp, seq, rng)
        b = auroc_strat(s, pos & det, neg & det, grp)
        S['auc_' + k] = [a, lo, hi, b]
        log(f'  {nm}: {a:.3f} ({lo:.3f}-{hi:.3f}) | chi khop detector con thay: {b:.3f}')
    log('  Theo loai khop (n thay / n che | V tai GT thay -> che | g thay -> che):')
    for j in range(17):
        a, b = pos & (grp == j), neg & (grp == j)
        if a.sum() < 10 or b.sum() < 10:
            continue
        fv, fg = R['v_at_gt'].reshape(-1), R['g'].reshape(-1)
        log(f'    {JNAME[j]:10s} {int(a.sum()):5d} / {int(b.sum()):4d} | {mean(fv[a]):.2f} -> {mean(fv[b]):.2f} | '
            f'{mean(fg[a]):.2f} -> {mean(fg[b]):.2f}')

    # ---- D. thay the ----
    if len(conds) > 1:
        n_occ = (R['cls'] == OCC).sum(1)
        hv = n_occ >= 3
        log(f'\nD. Thay the luc test (MPJPE / PA; am = tot hon base) | nhom "nang" = >= 3 khop bi nguoi khac che, n = {int(hv.sum())}')
        for c in conds:
            row = []
            for m in (np.ones(N, dtype=bool), hv):
                row += [mean(R[q + c][m]) for q in ('mpjpe_', 'pa_')]
            d = [row[i] - S['swap_base'][i] for i in range(4)] if c != 'base' else [0.0] * 4
            S['swap_' + c] = row
            log(f'  {c:6s} tat ca {row[0]:7.2f} / {row[1]:6.2f} ({d[0]:+.2f} / {d[1]:+.2f}) | '
                f'nang {row[2]:7.2f} / {row[3]:6.2f} ({d[2]:+.2f} / {d[3]:+.2f})')

    with open(osp.join(out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    with open(osp.join(out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump(S, f, indent=2, default=float)

    # Hinh: ngau nhien trong cac mau co >= 2 khop bi che, toi da 2 hinh / sequence (KHONG chon theo V_own hay loi)
    cand = rng.permutation(np.flatnonzero((R['cls'] == OCC).sum(1) >= 2))
    cnt, pick = defaultdict(int), []
    for n in cand:
        if cnt[R['seq'][n]] < 2 and len(pick) < args.num_vis:
            cnt[R['seq'][n]] += 1
            pick.append(int(n))
    thumbs = []
    for r, n in enumerate(pick):
        im = draw(probe, n, R)
        cv2.imwrite(osp.join(out_dir, f'mau_{r:02d}_{R["seq"][n]}_idx{int(index[n])}.jpg'), im,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        thumbs.append(cv2.resize(im, (1024, im.shape[0] // 2), interpolation=cv2.INTER_AREA))
    if thumbs:
        cv2.imwrite(osp.join(out_dir, 'tong_hop.jpg'), np.concatenate(thumbs, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f'\nluu {out_dir}: report.txt, stats.json, tong_hop.jpg, {len(pick)} hinh')


if __name__ == '__main__':
    main()
