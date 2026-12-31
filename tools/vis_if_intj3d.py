"""
tools/vis_if_intj3d.py (2026-12-31, nguoi dung duyet) -- Visual 3D cho FuseKin IF-Gate (+ Internal 3D Joint):
Moi mau ve 1 hang 4 o:
  [1] Anh crop 256x256 + 2D detector (OpenPose / HHRNet) + GT 2D mesh (x trang)
  [2] J17 noi bo (khop to mau theo do bat dinh do sau z_std mm: xanh -> do) vs GT 3D (xanh la), goc camera
  [3] Cung J17 noi bo vs GT 3D, goc nhin canh ben (thay ro do sau z va z_std)
  [4] Mesh SMPL du doan (dam may dinh cam + khung xuong H36M-17 do) vs Mesh GT (xanh la), goc canh ben

Chay:
  python tools/vis_if_intj3d.py --cfg ./config/train_ifgate_v1_dinov3_intj3d.yml \
    --ckpt experiment/ifgate_v1_dinov3_intj3d/checkpoint/last.pth.tar \
    --sets 3dpw,3dpw-pc,3dpw-crowd --n 8 --gpu 0
Ket qua: <out_dir>/<set>_random.jpg, <set>_worst.jpg
"""
import os
import sys

sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ['OMP_NUM_THREADS'] = '1'
import argparse

parser = argparse.ArgumentParser(description='Visual 3D IF-Gate + Internal J3D')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-pc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='all', choices=['all', 'test'])
parser.add_argument('--n', '--num', dest='num', type=int, default=8, help='so mau moi nhom (random / worst)')
parser.add_argument('--max_samples', type=int, default=1500, help='so mau chay de chon (0 = toan bo)')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--out_dir', type=str, default='output/vis_intj3d')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.pw3d_test_gt2d = True

import __init_path  # noqa: F401
from funcs_utils import check_data_pararell
from models.ARTS import get_model
from models.img_lifter import H36M_BONES
from utils.img_lifter_tools import pa_errors
from utils.jotr_dataset import get_test_dataset

VERT_STEP = 12   # lay mau ~574 dinh tren 6890 dinh SMPL de ve nhanh va ro


@torch.no_grad()
def run_set(name, model, dev):
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    eval_idx = torch.as_tensor(ds.h36m_eval_joint, dtype=torch.long, device=dev)
    root_idx = int(ds.h36m_root_joint_idx)

    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(rng.choice(len(ds), args.max_samples, replace=False))
    sub = Subset(ds, idx.tolist())
    loader = DataLoader(sub, batch_size=args.batch_size, shuffle=False, num_workers=cfg.DATASET.workers)
    hm = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], dtype=torch.float32, device=dev)

    keys = ('j_int', 'z_std', 'j_mesh', 'gt17', 'v_pred', 'v_gt',
            'xy_in', 'jm', 'g2', 'gin', 'mpjpe14', 'pa14', 'mpvpe', 'int_mpjpe17', 'int_pa17')
    out = {k: [] for k in keys}

    for inputs, targets, meta in loader:
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        joints = inputs['joints'].to(dev).float()
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17, 1)
        cam = inputs['cam_bbox'].to(dev).float()
        gt_mesh = targets['smpl_mesh_cam'].to(dev).float()

        res = model(img, joints, is_train=False, joints_mask=jm, cam_bbox=cam)
        pred_mesh = res['smpl_mesh_cam'].float()

        gt17 = torch.einsum('jk,bkc->bjc', reg, gt_mesh)
        gt_root = gt17[:, root_idx:root_idx + 1]
        gt17_rel = gt17 - gt_root

        j_mesh = torch.einsum('jk,bkc->bjc', reg, pred_mesh)
        pm_root = j_mesh[:, root_idx:root_idx + 1]
        j_mesh_rel = j_mesh - pm_root

        j_int = res.get('if_j3d_int', res['lifted_joints_3d']).float()
        j_int = j_int - j_int[:, 0:1]
        if 'if_z_std' in res:
            z_std = res['if_z_std'].float().reshape(B, 17) * 1000.0
        else:
            z_std = torch.zeros(B, 17, device=dev)

        gt14 = gt17_rel[:, eval_idx]
        pm14 = j_mesh_rel[:, eval_idx]
        mpjpe14 = torch.norm(pm14 - gt14, dim=-1).mean(-1) * 1000.0
        pa14 = pa_errors(pm14, gt14)

        v_pred_rel = pred_mesh - pm_root
        v_gt_rel = gt_mesh - gt_root
        mpvpe = torch.norm(v_pred_rel - v_gt_rel, dim=-1).mean(-1) * 1000.0

        int_mpjpe17 = torch.norm(j_int - gt17_rel, dim=-1).mean(-1) * 1000.0
        int_pa17 = pa_errors(j_int, gt17_rel)

        p2 = joints[:, 0] if joints.dim() == 4 else joints
        g2 = targets['orig_joint_img'].to(dev).float()[..., :2] / hm * 2.0 - 1.0
        gin = meta['orig_joint_trunc'].to(dev).float().reshape(B, 17)

        out['j_int'].append(j_int.cpu().numpy())
        out['z_std'].append(z_std.cpu().numpy())
        out['j_mesh'].append(j_mesh_rel.cpu().numpy())
        out['gt17'].append(gt17_rel.cpu().numpy())
        out['v_pred'].append(v_pred_rel[:, ::VERT_STEP].cpu().numpy())
        out['v_gt'].append(v_gt_rel[:, ::VERT_STEP].cpu().numpy())
        out['xy_in'].append(p2[..., :2].cpu().numpy())
        out['jm'].append(jm.reshape(B, 17).cpu().numpy())
        out['g2'].append(g2.cpu().numpy())
        out['gin'].append(gin.cpu().numpy())
        out['mpjpe14'].append(mpjpe14.cpu().numpy())
        out['pa14'].append(pa14.cpu().numpy())
        out['mpvpe'].append(mpvpe.cpu().numpy())
        out['int_mpjpe17'].append(int_mpjpe17.cpu().numpy())
        out['int_pa17'].append(int_pa17.cpu().numpy())

    out = {k: np.concatenate(v, axis=0) for k, v in out.items()}
    out['ds'], out['idx'] = ds, idx
    print(f'[{name}] n={len(idx)} | Mesh14 MPJPE {out["mpjpe14"].mean():.2f} / PA {out["pa14"].mean():.2f} / '
          f'MPVPE {out["mpvpe"].mean():.2f} | IntJ17 {out["int_mpjpe17"].mean():.2f} / PA {out["int_pa17"].mean():.2f} | '
          f'z_std TB {out["z_std"][:, 1:].mean():.1f} mm')
    return out


def get_crop(ds, i):
    inputs, _, _ = ds[int(i)]
    img = inputs['img']
    img = img.numpy() if torch.is_tensor(img) else np.asarray(img)
    return np.clip(img.transpose(1, 2, 0), 0.0, 1.0)


def to_plot(p):
    return p[:, 0], p[:, 2], -p[:, 1]


def set_3d_box(ax, pts_list, elev, azim, title):
    allp = np.concatenate(pts_list, axis=0)
    X, Y, Z = to_plot(allp)
    c = np.array([X.mean(), Y.mean(), Z.mean()])
    r = max(np.ptp(X), np.ptp(Y), np.ptp(Z)) / 2.0 + 0.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('x', fontsize=7)
    ax.set_ylabel('z (sau)', fontsize=7)
    ax.set_zlabel('-y', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8)


def draw_2d(ax, img, xy, jm, g2, gin, title):
    ax.imshow(img)
    px = (xy + 1.0) * 128.0
    gp = (g2 + 1.0) * 128.0
    for (a, b) in H36M_BONES:
        if jm[a] > 0 and jm[b] > 0:
            ax.plot(px[[a, b], 0], px[[a, b], 1], color='yellow', lw=1.2)
    for j in range(17):
        if gin[j] > 0:
            ax.scatter(gp[j, 0], gp[j, 1], marker='x', color='white', s=18, lw=1.0)
        if jm[j] > 0:
            ax.scatter(px[j, 0], px[j, 1], color='lime', s=14)
    ax.set_xlim(0, 256)
    ax.set_ylim(256, 0)
    ax.axis('off')
    ax.set_title(title, fontsize=8)


def draw_int_j3d(ax, gt17, j_int, z_std, jm, elev, azim, title):
    for (a, b) in H36M_BONES:
        Xg, Yg, Zg = to_plot(gt17[[a, b]])
        ax.plot(Xg, Yg, Zg, color='tab:green', lw=2.0, alpha=0.85)
        Xp, Yp, Zp = to_plot(j_int[[a, b]])
        ax.plot(Xp, Yp, Zp, color='royalblue', lw=1.8, alpha=0.9)
    Xg, Yg, Zg = to_plot(gt17)
    ax.scatter(Xg, Yg, Zg, color='tab:green', s=12)

    Xp, Yp, Zp = to_plot(j_int)
    vmax = max(float(np.percentile(z_std[1:], 90)), 80.0) if np.any(z_std > 0) else 100.0
    sc = ax.scatter(Xp, Yp, Zp, c=z_std, cmap='coolwarm', vmin=20.0, vmax=vmax, s=28, zorder=5)
    miss = jm <= 0
    if np.any(miss):
        ax.scatter(Xp[miss], Yp[miss], Zp[miss], facecolors='none', edgecolors='black', s=65, lw=1.3)
    set_3d_box(ax, [gt17, j_int], elev, azim, title)
    return sc


def draw_mesh_3d(ax, v_gt, v_pred, gt17, j_mesh, elev, azim, title):
    Xg, Yg, Zg = to_plot(v_gt)
    Xp, Yp, Zp = to_plot(v_pred)
    ax.scatter(Xg, Yg, Zg, color='tab:green', s=1.5, alpha=0.22)
    ax.scatter(Xp, Yp, Zp, color='darkorange', s=1.5, alpha=0.28)
    for (a, b) in H36M_BONES:
        X1, Y1, Z1 = to_plot(gt17[[a, b]])
        ax.plot(X1, Y1, Z1, color='darkgreen', lw=1.5, alpha=0.8)
        X2, Y2, Z2 = to_plot(j_mesh[[a, b]])
        ax.plot(X2, Y2, Z2, color='crimson', lw=1.6, alpha=0.9)
    set_3d_box(ax, [v_gt, v_pred], elev, azim, title)


def make_figure(name, r, sel, tag, path):
    n = len(sel)
    fig = plt.figure(figsize=(17.0, 4.2 * n))
    for row, k in enumerate(sel):
        i = r['idx'][k]
        img = get_crop(r['ds'], i)
        jm = r['jm'][k]
        z_std = r['z_std'][k]
        t1 = (f'{name} #{i} | thieu {int((jm <= 0).sum())}/17 khop\n'
              f'2D in (xanh) | GT 2D (x trang)')
        ax1 = fig.add_subplot(n, 4, row * 4 + 1)
        draw_2d(ax1, img, r['xy_in'][k], jm, r['g2'][k], r['gin'][k], t1)

        t2 = (f'IntJ17: {r["int_mpjpe17"][k]:.1f} / PA {r["int_pa17"][k]:.1f} mm\n'
              f'goc camera | mau khop = z_std (TB {z_std[1:].mean():.0f}mm)')
        ax2 = fig.add_subplot(n, 4, row * 4 + 2, projection='3d')
        draw_int_j3d(ax2, r['gt17'][k], r['j_int'][k], z_std, jm, 10, -90, t2)

        t3 = (f'IntJ17 goc canh ben (do sau z)\n'
              f'max z_std = {z_std[1:].max():.0f} mm (vong den = sot 2D)')
        ax3 = fig.add_subplot(n, 4, row * 4 + 3, projection='3d')
        draw_int_j3d(ax3, r['gt17'][k], r['j_int'][k], z_std, jm, 15, -20, t3)

        t4 = (f'SMPL14: {r["mpjpe14"][k]:.1f} / PA {r["pa14"][k]:.1f} | V {r["mpvpe"][k]:.1f} mm\n'
              f'Mesh SMPL (cam/do) vs GT (xanh la)')
        ax4 = fig.add_subplot(n, 4, row * 4 + 4, projection='3d')
        draw_mesh_3d(ax4, r['v_gt'][k], r['v_pred'][k], r['gt17'][k], r['j_mesh'][k], 15, -20, t4)

    fig.suptitle(f'{name} - {tag} ({n} mau)', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.995))
    fig.savefig(path, dpi=80)
    plt.close(fig)
    print('===> Luu', path)


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    st = check_data_pararell(ck['model_state_dict'])
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> Nap {args.ckpt} (ep {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)}')
    model.eval()

    os.makedirs(args.out_dir, exist_ok=True)
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        r = run_set(name, model, dev)
        n = min(args.num, len(r['idx']))
        rng = np.random.RandomState(args.seed + 1)
        make_figure(name, r, rng.choice(len(r['idx']), n, replace=False), 'ngau nhien',
                    os.path.join(args.out_dir, f'{name}_random.jpg'))
        worst = np.argsort(-r['mpjpe14'])[:n]
        make_figure(name, r, worst, 'MPJPE14 cao nhat',
                    os.path.join(args.out_dir, f'{name}_worst.jpg'))


if __name__ == '__main__':
    main()
