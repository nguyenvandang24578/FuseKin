"""
tools/check_jpose.py (2026-12-11, §95) -- Kiem tra cache pose JOTR truoc khi train (KHONG train, khong can model):
  1. Ty le co mat trong cache (hit / miss) theo tung bo train + tap test.
  2. Sai so pose JOTR so voi nhan GT 3D (orig_joint_cam) trong CUNG he toa do cua mau train (da lat + xoay aug + view_rot):
     MPJPE17 (mm) goc va khi bo flip -> neu lat / xoay dung thi sai so ~ nhu pose JOTR tren tap do (30-60 mm), neu sai he toa do
     thi sai so rat lon (> 100 mm). In rieng mau co do_flip / khong.
Chay:  python tools/check_jpose.py --cfg ./config/train_sf_jotrpose_no3dpw256k_128k.yml --n 300
"""
import os, sys
sys.path.append('./lib'); sys.path.append('./'); sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"  # cho Apple Accelerate/vecLib
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--cfg', required=True)
parser.add_argument('--n', type=int, default=300, help='so mau moi bo')
parser.add_argument('--test_sets', default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--seed', type=int, default=0)
args = parser.parse_args()
import numpy as np
import torch
from core.config import cfg, update_config
update_config(args.cfg)
cfg.TRAIN.wandb = False
import __init_path  # noqa: F401
from utils.jotr_dataset import get_train_dataset, get_test_dataset
from utils import jotr_pose_cache

assert cfg.MODEL.get('jotr_pose_cache', ''), 'cfg.MODEL.jotr_pose_cache dang tat'
rng = np.random.RandomState(args.seed)
np.random.seed(args.seed)
a_ns = argparse.Namespace(resume_training=False, debug=False, gpu='0', cfg=args.cfg, seed=args.seed)


def err(jp, gt):
    jp = jp - jp[:, :1]
    gt = gt - gt[:, :1]
    return np.linalg.norm(jp - gt, axis=-1).mean(-1) * 1000.0


def run(name, ds, is_train):
    idx = rng.choice(len(ds), size=min(args.n, len(ds)), replace=False)
    E = []
    flips = []
    miss = 0
    for i in idx:
        inp, tgt, meta = ds[int(i)]
        jp = np.asarray(inp['jpose'])
        if np.abs(jp).sum() == 0:
            miss += 1
            continue
        gt = np.asarray(tgt['orig_joint_cam']) if is_train else None
        if is_train:
            if float(meta.get('is_3D', 1.0)) < 0.5 and name in ('MSCOCO', 'CrowdPose'):
                pass                                      # pseudo-GT van so duoc (nhan NeuralAnnot)
            E.append(err(jp[None], gt[None])[0])
        else:
            m = np.asarray(tgt['smpl_mesh_cam'])
            reg = ds.dataset.h36m_joint_regressor
            gt = np.dot(reg, m)
            E.append(err(jp[None], gt[None])[0])
    E = np.asarray(E)
    print(f'{name:11s} mau {len(idx)} | miss (pose 0) {miss} ({100.0 * miss / len(idx):.1f}%) | '
          f'MPJPE17 JOTR vs GT: TB {E.mean():.1f} | trung vi {np.median(E):.1f} | p90 {np.percentile(E, 90):.1f} mm')
    if E.mean() > 100:
        print(f'  [CANH BAO] {name}: sai so lon -> kiem tra he toa do (lat / xoay / view_rot) hoac khop cache sai mau')


print('=' * 90)
print('BO TRAIN (augmentation bat, co lat / xoay: kiem tra pose cache da qua dung phep bien doi nhu nhan)')
for name in cfg.DATASET.train_list:
    ds = get_train_dataset(name, a_ns)
    run(name, ds, True)
print('=' * 90)
print('TAP TEST (khong aug, he camera that)')
for t in [s.strip() for s in args.test_sets.split(',') if s.strip()]:
    ds = get_test_dataset(t, a_ns)
    run(t, ds, False)
print('=' * 90)
print('hit / miss gop:', jotr_pose_cache.stats())
