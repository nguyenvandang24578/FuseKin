"""
tools/check_jotr_online.py (2026-12-11, §95b) -- Kiem tra JOTR chay truc tiep trong FuseKin (MODEL.jotr_pose_online) TRUOC khi train.
  0. Tao Student_Trainer nhu main/train.py (nap 4 bo train + model).
  1. Tap test (mac dinh 3dpw, 3dpw-crowd; n mau dau): MPJPE17 / PA17 pose JOTR vs GT -> phai gan cot "17 khop" cua
     JOTR/test_fusekin.py cung ckpt (neu lech nhieu: nap JOTR sai / anh / 2D 30 khop sai).
  2. Bo train (co augmentation): MPJPE17 pose JOTR vs nhan orig_joint_cam, 2 cach cho MSCOCO / CrowdPose: KHONG xoay va CO xoay
     view_rot -> cach nho hon la he toa do dung -> dat MODEL.jotr_online_view_rot. PA17 (bat bien xoay) = chat luong JOTR.
     In them thoi gian JOTR forward / batch.
  3. --iters buoc trainer.train: loss, VRAM dinh, thoi gian / buoc.
Chay:  python tools/check_jotr_online.py --cfg ./config/train_sf_jotronline_no3dpw256k_64k.yml --gpu 0
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"  # cho Apple Accelerate/vecLib
os.environ["NUMEXPR_NUM_THREADS"] = "1"
sys.path.append('./lib'); sys.path.append('./'); sys.path.append('./main')
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--cfg', required=True)
parser.add_argument('--gpu', default='0')
parser.add_argument('--n_test', type=int, default=200)
parser.add_argument('--n_train', type=int, default=256, help='so mau moi bo train')
parser.add_argument('--test_sets', default='3dpw,3dpw-crowd')
parser.add_argument('--iters', type=int, default=3)
parser.add_argument('--bs', type=int, default=0, help='0 = TRAIN.batch_size')
parser.add_argument('--skip_train', action='store_true')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
import time
import traceback
import numpy as np
import torch
import cv2
cv2.setNumThreads(0)
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
from torch.utils.data.dataloader import default_collate
from core.config import cfg, update_config
update_config(args.cfg)
cfg.TRAIN.wandb = False
import __init_path  # noqa: F401
from utils.jotr_dataset import get_train_dataset, get_test_dataset
from utils import jotr_online

assert cfg.MODEL.get('jotr_pose_online', False), 'cfg.MODEL.jotr_pose_online dang tat'
np.random.seed(args.seed); torch.manual_seed(args.seed)
rng = np.random.RandomState(args.seed)
N_BAD = [0]


def bad(msg):
    N_BAD[0] += 1
    print('  [LOI] ' + msg)


def pa_align(p, g):
    """Procrustes (scale + xoay + tinh tien) p -> g, (17, 3)."""
    mp, mg = p.mean(0), g.mean(0)
    p0, g0 = p - mp, g - mg
    U, S, Vt = np.linalg.svd(p0.T @ g0)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1; S[-1] *= -1
    R = U @ Vt
    s = S.sum() / (p0 ** 2).sum()
    return s * p0 @ R + mg


def errs(P, G, V=None):
    """P, G (N, 17, 3) met root-relative; V (N, 17) valid -> MPJPE, PA (mm) / mau."""
    if V is None:
        V = np.ones(P.shape[:2], dtype=np.float32)
    P = P - P[:, :1]; G = G - G[:, :1]
    d = np.linalg.norm(P - G, axis=-1)
    e = (d * V).sum(1) / np.maximum(V.sum(1), 1) * 1000
    pa = []
    for p, g, v in zip(P, G, V):
        k = v > 0
        pa.append(np.linalg.norm(pa_align(p[k], g[k]) - g[k], axis=-1).mean() * 1000 if k.sum() >= 4 else np.nan)
    return e, np.asarray(pa)


def to_cuda(d):
    return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in d.items()}


# 0. Trainer
trainer = None
datasets = None
if not args.skip_train:
    print('=' * 100); print('0. TAO Student_Trainer')
    from core.base import Student_Trainer
    targs = argparse.Namespace(resume_training=False, debug=False, gpu=args.gpu, cfg=args.cfg, seed=args.seed)
    t0 = time.time()
    try:
        trainer = Student_Trainer(targs, load_dir='')
        datasets = list(trainer.dataset_list)
        print(f'  -> OK ({time.time() - t0:.0f} s)')
    except Exception:
        traceback.print_exc(); bad('khong tao duoc Student_Trainer')
if datasets is None:
    a_ns = argparse.Namespace(resume_training=False, debug=False, gpu=args.gpu, cfg=args.cfg, seed=args.seed)
    datasets = [get_train_dataset(n, a_ns) for n in cfg.DATASET.train_list]

# 1. Test
print('=' * 100); print('1. TAP TEST: pose JOTR (chay trong FuseKin) vs GT, 17 khop')
a_ns = argparse.Namespace(resume_training=False, debug=False, gpu=args.gpu, cfg=args.cfg, seed=args.seed)
for t in [s.strip() for s in args.test_sets.split(',') if s.strip()]:
    try:
        tds = get_test_dataset(t, a_ns)
        n = min(args.n_test, len(tds))
        dl = DataLoader(torch.utils.data.Subset(tds, list(range(n))), batch_size=32, shuffle=False, num_workers=0)
        reg = np.asarray(tds.h36m_joint_regressor, dtype=np.float32)
        P, G = [], []
        for inp, tgt, meta in dl:
            if 'joints30' not in inp:
                bad(f'{t}: thieu joints30'); break
            inp = to_cuda(inp)
            p = jotr_online.predict(inp['img'], inp['joints30'], inp['joints30_mask'])
            P.append(p.cpu().numpy())
            G.append(np.einsum('jk,bkc->bjc', reg, tgt['smpl_mesh_cam'].numpy()))
        if P:
            e, pa = errs(np.concatenate(P), np.concatenate(G))
            print(f'  {t:11s} n={len(e)} | MPJPE17 {e.mean():.2f} | PA17 {np.nanmean(pa):.2f} mm '
                  f'(so voi cot 17 khop cua test_fusekin.py tren {n} mau dau)')
            if e.mean() > 150:
                bad(f'{t}: MPJPE17 qua lon -> nap JOTR / anh / joints30 sai')
    except Exception:
        traceback.print_exc(); bad(f'{t}: loi')

# 2. Train
print('=' * 100); print('2. BO TRAIN (co aug): pose JOTR vs nhan orig_joint_cam; MSCOCO / CrowdPose: khong / co xoay view_rot')
from models.fusekin_v10 import view_rot_torch
old_vr = cfg.MODEL.get('jotr_online_view_rot', False)
cfg.MODEL.jotr_online_view_rot = False
times = []
for name, ds in zip(cfg.DATASET.train_list, datasets):
    try:
        idx = rng.choice(len(ds), size=min(args.n_train, len(ds)), replace=False)
        dl = DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=32, shuffle=False, num_workers=0)
        P, PV, G, V, M30 = [], [], [], [], []
        for inp, tgt, meta in dl:
            if 'joints30' not in inp or 'vrot_flag' not in inp:
                bad(f'{name}: thieu joints30 / vrot_flag'); break
            inp = to_cuda(inp)
            torch.cuda.synchronize(); t0 = time.time()
            p = jotr_online.predict(inp['img'], inp['joints30'], inp['joints30_mask'])
            torch.cuda.synchronize(); times.append((time.time() - t0) / p.shape[0])
            cb = inp['cam_bbox'].float()
            pv = torch.einsum('bij,bkj->bki', view_rot_torch(cb[:, 0], cb[:, 1]), p)
            P.append(p.cpu().numpy()); PV.append(pv.cpu().numpy())
            G.append(tgt['orig_joint_cam'].numpy())
            v = meta['orig_joint_valid'].numpy().reshape(-1, 17) * (meta['is_valid_fit'].numpy().reshape(-1, 1) > 0)
            V.append(v); M30.append(inp['joints30_mask'].cpu().numpy().reshape(-1, 30))
            flag = float(inp['vrot_flag'].float().mean())
        if not P:
            continue
        P, PV, G, V = map(np.concatenate, (P, PV, G, V))
        ok = V.sum(1) > 0
        e, pa = errs(P[ok], G[ok], V[ok])
        ev, _ = errs(PV[ok], G[ok], V[ok])
        print(f'  {name:10s} n={ok.sum()} vrot_flag TB {flag:.2f} | khop 30 hop le / mau {np.concatenate(M30).sum(1).mean():.1f} | '
              f'MPJPE17 khong xoay {e.mean():.2f} | co view_rot {ev.mean():.2f} | PA17 {np.nanmean(pa):.2f} mm')
        if flag > 0.5:
            pick = 'True' if ev.mean() < e.mean() else 'False'
            print(f'    -> {name}: he khop hon khi jotr_online_view_rot = {pick} (chenh {abs(ev.mean() - e.mean()):.2f} mm)')
    except Exception:
        traceback.print_exc(); bad(f'{name}: loi')
cfg.MODEL.jotr_online_view_rot = old_vr
if times:
    print(f'  JOTR forward: {1000 * np.mean(times):.2f} ms / mau (batch 32, AMP) -> ~{64 * np.mean(times):.2f} s / batch 64')
print(f'  dang dung MODEL.jotr_online_view_rot = {old_vr}')

# 3. Train steps
if trainer is not None:
    print('=' * 100); print(f'3. {args.iters} BUOC trainer.train')
    try:
        bs = args.bs or int(cfg.TRAIN.batch_size)
        ratio = list(cfg.TRAIN.get('dataset_ratio', []) or [1.0] * len(datasets))
        w = np.concatenate([np.full(len(d), r / len(d)) for d, r in zip(datasets, ratio)])
        sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=bs * args.iters, replacement=True)
        batches = list(DataLoader(ConcatDataset(datasets), batch_size=bs, sampler=sampler, num_workers=0))
        trainer.batch_generator = batches
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
        trainer.train(1)
        torch.cuda.synchronize()
        print(f'  OK | {(time.time() - t0) / len(batches):.2f} s / buoc (gom ca log) | VRAM dinh '
              f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')
        net = trainer.model.module if hasattr(trainer.model, 'module') else trainer.model
        n_j = sum(1 for n, _ in net.named_parameters() if 'jotr' in n.lower())
        print(f'  tham so co ten "jotr" trong Student: {n_j} (phai = 0: JOTR khong vao checkpoint / optimizer)')
        nb = sum(1 for n, p in net.named_parameters() if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all())
        print(f'  grad NaN / Inf: {nb}')
        if nb:
            bad('grad NaN / Inf')
    except Exception:
        traceback.print_exc(); bad('trainer.train loi')
print('=' * 100)
print('PASS' if N_BAD[0] == 0 else f'CO {N_BAD[0]} LOI')
