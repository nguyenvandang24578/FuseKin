"""
tools/vis_h36m17_to_smpl29.py -- (2026-12-02) Xem anh xa M (29 x 17): 17 khop H36M GT -> 29 diem HybrIK (dau vao IK).

Voi moi mau (mesh GT tu pose_param / shape_param, giong tools/fit_h36m_to_smpl29.py):
  GT17  = h36m_regressor x mesh                       (17 khop, cung dinh nghia ctx_3d / lifter)
  PRED29 = M x GT17                                   (29 diem suy ra tu 17 khop -- cai IK se nhan)
  GT29  = 24 khop SMPL (smplpytorch jtr) + 5 dinh la  (29 diem that cua mesh)
  Ca ba tru goc Pelvis H36M (met).
In loi PRED29 vs GT29 tung diem (mm) va ve:
  - sample_XX.png : 2 goc nhin (truoc, ngang): GT17 (xam), GT29 (xanh la, net dut), PRED29 (do) + doan noi loi
  - err_per_joint.png : loi TB tung diem trong 29 diem (cot do = 7 diem dau chi co delta trong IK v7/v9)
Luu y: M duoc fit tren Human36M + MuCo -> loi tren 2 bo nay la loi tren tap fit (lac quan).
       Dung --set MSCOCO / CrowdPose de xem tren bo khac (mesh pseudo-GT NeuralAnnot).

Chay (cfg chi de lay duong dan du lieu + v6_m_path):
  python tools/vis_h36m17_to_smpl29.py --cfg config/train_v11_sb_jotrsup_fix_clean5_128k.yml \
      --set Human36M --n_vis 6 --max_samples 2000 --gpu 0
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')          # __init_path nam trong main/
os.environ["OMP_NUM_THREADS"] = "1"
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--set', type=str, default='Human36M', help='Human36M | MuCo | MSCOCO | CrowdPose')
parser.add_argument('--m_path', type=str, default='', help="rong = cfg.MODEL.v6_m_path")
parser.add_argument('--max_samples', type=int, default=2000, help='so mau de tinh loi TB')
parser.add_argument('--n_vis', type=int, default=6, help='so mau ve hinh')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='experiment/_vis_h36m17_to_smpl29')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import copy
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.config import cfg, update_config
update_config(args.cfg)

import __init_path  # noqa: F401
from utils.jotr_dataset import get_train_dataset
from models.hybrik_smpl import LEAF_VERTS, SMPL_PARENTS_24, LEAF_PARENTS, H36M_PARENTS

NAMES29 = ['pelvis', 'l_hip', 'r_hip', 'spine1', 'l_knee', 'r_knee', 'spine2', 'l_ankle', 'r_ankle', 'spine3',
           'l_foot', 'r_foot', 'neck', 'l_collar', 'r_collar', 'head', 'l_shoulder', 'r_shoulder', 'l_elbow',
           'r_elbow', 'l_wrist', 'r_wrist', 'l_hand', 'r_hand', 'head_top', 'l_middle', 'r_middle',
           'l_bigtoe', 'r_bigtoe']
PARENTS29 = list(SMPL_PARENTS_24) + list(LEAF_PARENTS)          # cay 29 diem HybrIK
LIMB7 = [10, 11, 22, 23, 24, 27, 28]                             # 7 diem dau chi co delta trong IK (V7_LIMB_IDX)


@torch.no_grad()
def collect(dev):
    ds = get_train_dataset(args.set, None)
    n = len(ds)
    if args.max_samples and args.max_samples < n:
        ds = Subset(ds, sorted(random.Random(args.seed).sample(range(n), args.max_samples)))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=cfg.DATASET.workers)
    base = ds.dataset if isinstance(ds, Subset) else ds
    # ban sao rieng tren GPU (khong .to() lop SMPL cua dataset dang dung trong worker)
    layer = copy.deepcopy(base.mesh_model.layer['neutral']).to(dev)
    reg = torch.as_tensor(base.joint_regressor_human36, dtype=torch.float32, device=dev)   # (17, V)
    X, Y = [], []
    for inputs, targets, meta in loader:
        keep = meta['is_valid_fit'].float().reshape(-1) > 0
        if not bool(keep.any()):
            continue
        pose = targets['pose_param'].float().to(dev)[keep].reshape(-1, 72)
        shape = targets['shape_param'].float().to(dev)[keep].reshape(-1, 10)
        verts, jtr = layer(pose, shape)                                  # met
        j17 = torch.einsum('jv,bvc->bjc', reg, verts)
        j29 = torch.cat([jtr[:, :24], verts[:, LEAF_VERTS]], dim=1)
        root = j17[:, 0:1]
        X.append((j17 - root).cpu().numpy())
        Y.append((j29 - root).cpu().numpy())
    X, Y = np.concatenate(X), np.concatenate(Y)
    print(f'[{args.set}] {len(X)} mau hop le / {len(ds)}')
    return X, Y


def to_plot(P, view):
    """He camera (x phai, y xuong, z vao trong) -> toa do ve 2D: 'front' = (x, -y), 'side' = (z, -y)."""
    return np.stack([P[:, 0], -P[:, 1]], -1) if view == 'front' else np.stack([P[:, 2], -P[:, 1]], -1)


def draw_skel(ax, P2, parents, color, lw, ls='-', ms=3, label=None):
    for j, p in enumerate(parents):
        if p >= 0:
            ax.plot([P2[j, 0], P2[p, 0]], [P2[j, 1], P2[p, 1]], color=color, lw=lw, ls=ls)
    ax.scatter(P2[:, 0], P2[:, 1], s=ms ** 2, c=color, zorder=3, label=label)


def vis_sample(i, x17, y29, p29, err_j):
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    for ax, view in zip(axes, ('front', 'side')):
        g17, g29, q29 = to_plot(x17, view), to_plot(y29, view), to_plot(p29, view)
        draw_skel(ax, g17, H36M_PARENTS, '#888780', 3.0, ms=5, label='GT 17 (H36M)')
        draw_skel(ax, g29, PARENTS29, '#3B6D11', 1.2, ls='--', ms=3, label='GT 29 (mesh)')
        draw_skel(ax, q29, PARENTS29, '#A32D2D', 1.2, ms=3, label='M x GT17 (29)')
        for j in range(29):                                           # doan noi loi pred -> GT
            ax.plot([q29[j, 0], g29[j, 0]], [q29[j, 1], g29[j, 1]], color='#BA7517', lw=0.8)
        for j in LIMB7:                                               # ghi loi 7 diem dau chi
            ax.annotate(f'{NAMES29[j]} {err_j[j]:.0f}', q29[j], fontsize=7, color='#A32D2D',
                        xytext=(3, 3), textcoords='offset points')
        ax.set_aspect('equal')
        ax.set_title(f'{view} | loi TB {err_j.mean():.1f} mm')
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle(f'{args.set} mau {i}: 17 khop GT -> 29 diem (M) vs 29 diem that')
    fig.tight_layout()
    path = os.path.join(args.out_dir, f'{args.set}_sample_{i:02d}.png')
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main():
    random.seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m_path = args.m_path or cfg.MODEL.v6_m_path
    M = np.load(m_path).astype(np.float64)
    assert M.shape == (29, 17), f'M phai (29, 17), nhan {M.shape}'
    print(f'===> M: {m_path}')

    X, Y = collect(dev)                                               # (N, 17, 3), (N, 29, 3) met
    P = np.einsum('jk,nkc->njc', M, X)                               # (N, 29, 3)
    err = np.linalg.norm(P - Y, axis=-1) * 1000                      # (N, 29) mm
    print(f'===> loi TB 29 diem {err.mean():.2f} mm | 7 diem dau chi {err[:, LIMB7].mean():.2f} mm | '
          f'22 diem con lai {np.delete(err, LIMB7, axis=1).mean():.2f} mm')
    for j in range(29):
        tag = '  <- dau chi (delta trong IK)' if j in LIMB7 else ''
        print(f'   {j:2d} {NAMES29[j]:11s} {err[:, j].mean():7.2f} mm  (p90 {np.percentile(err[:, j], 90):6.2f}){tag}')

    os.makedirs(args.out_dir, exist_ok=True)
    # bieu do loi tung diem
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = ['#A32D2D' if j in LIMB7 else '#888780' for j in range(29)]
    ax.bar(range(29), err.mean(0), color=colors)
    ax.set_xticks(range(29))
    ax.set_xticklabels(NAMES29, rotation=60, ha='right', fontsize=8)
    ax.set_ylabel('loi TB (mm)')
    ax.set_title(f'{args.set}: loi |M x GT17 - GT29| tung diem (do = 7 diem dau chi)')
    fig.tight_layout()
    p_bar = os.path.join(args.out_dir, f'{args.set}_err_per_joint.png')
    fig.savefig(p_bar, dpi=120)
    plt.close(fig)
    # ve vai mau: chon deu theo loi (tot -> xau) de thay ca truong hop kho
    order = np.argsort(err.mean(1))
    pick = order[np.linspace(0, len(order) - 1, max(args.n_vis, 1)).astype(int)]
    paths = [vis_sample(k, X[n], Y[n], P[n], err[n]) for k, n in enumerate(pick)]
    print(f'===> Luu {p_bar} va {len(paths)} hinh mau vao {args.out_dir}')


if __name__ == '__main__':
    main()
