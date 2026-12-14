"""
tools/vis_r3d.py -- (2026-12-15, nguoi dung duyet; experiment.md §111) Xem r3D cua GD1 (SkeletonFirst.jre_head) co dung
"ban chat" khong: r3D duoc hoc theo nhan r3D* = exp(-||lift_used - GT|| / v10_rr_tau3d) (base.py _v10_jre_loss, chi mocap).
KHONG train, KHONG sua mo hinh (chi forward hook GD1 lay aux['jre_pred'], aux['lift_used']).

  Hinh 1  r3d_calib.png      : hieu chuan - bin r3D du doan -> TB nhan that r3D*; duong cheo = dung ban chat. Moi tap 1 duong.
  Hinh 2  r3d_joint_<tap>.png: box r3D du doan vs nhan r3D* theo 17 khop.
  Hinh 3  r3d_hist.png       : histogram r3D du doan vs nhan r3D*.
  Hinh 4  r3d_samples_<tap>_<nhom>.jpg: anh crop, khop to mau theo r3D du doan (trai) va nhan r3D* (phai);
          nhom = ngau nhien / lifter sai nhieu nhat / dung nhieu nhat (theo TB loi lifter cua mau).
  report.txt: ECE, Spearman toan bo / trong tung khop, ti le phuong sai do LOAI KHOP (eta^2),
              do trai r3D trong 1 nguoi (std theo khop) so voi nhan.
  GT = khop H36M hoi quy tu mesh nhan (nhu diag_sf_modules.py); tap train: chi mau is_valid_fit = 1, augmentation
  nhu luc train (seed co dinh); MSCOCO / CrowdPose la NeuralAnnot gia.

Chay (tu goc repo):
  python tools/vis_r3d.py --cfg ./config/train_sf_jotrsup_fix_no3dpw256k_128k_pseudoskel.yml \
    --ckpt ./experiment/sf_jotrsup_fix_no3dpw256k_128k_pseudoskel/checkpoint/last.pth.tar \
    --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --train_sets Human36M,MuCo --gpu 0
"""
import os
import sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import random
from collections import defaultdict

parser = argparse.ArgumentParser(description='Xem r3D GD1 co dung ban chat khong')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--train_sets', type=str, default='', help='vd Human36M,MuCo (noi r3D duoc hoc)')
parser.add_argument('--ocpc_mode', type=str, default='test', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=600)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--num', type=int, default=4, help='so mau moi nhom anh')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='output/vis_r3d')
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
assert cfg.MODEL.get('sf_e2e', False), 'tool nay chi cho FuseKin SF (MODEL.sf_e2e True)'

import __init_path  # noqa: F401
from utils.jotr_dataset import get_test_dataset
from models.ARTS import get_model

JN = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
      'LShoul', 'LElbow', 'LWrist', 'RShoul', 'RElbow', 'RWrist')
BONES = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
         (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16))
TAU = float(cfg.MODEL.get('v10_rr_tau3d', 0.08))
LOG = []


def log(s=''):
    print(s)
    LOG.append(s)


def spearman(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if len(a) < 3:
        return float('nan')
    ra, rb = np.argsort(np.argsort(a)).astype(np.float64), np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def eta2(x, g):
    """Ti le phuong sai cua x giai thich boi nhom g (loai khop)."""
    m = x.mean()
    tot = ((x - m) ** 2).sum()
    btw = sum(((g == k).sum() * (x[g == k].mean() - m) ** 2) for k in np.unique(g))
    return float(btw / max(tot, 1e-12))


@torch.no_grad()
def collect(name, model, dev, train=False):
    sm = model.smpl_model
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
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers, worker_init_fn=lambda w: np.random.seed(args.seed + w))
    cap = {}
    h = sm.stage1.register_forward_hook(lambda m, a, o: cap.__setitem__('aux', o[2]))
    D = defaultdict(list)
    try:
        for inputs, targets, meta in loader:
            img = inputs['img'].to(dev).float()
            B = img.shape[0]
            vm = (meta['is_valid_fit'].to(dev).float().reshape(B) > 0.5) if (train and 'is_valid_fit' in meta) \
                else torch.ones(B, dtype=torch.bool, device=dev)
            if not bool(vm.any()):
                continue
            jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
            torch.manual_seed(args.seed)
            model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                  cam_bbox=inputs['cam_bbox'].to(dev).float())
            aux = cap['aux']
            r3d = aux['jre_pred'][..., 0].float()                                     # (B, 17) r3D du doan (truoc keep3d)
            lift = aux['lift_used'].float()
            lift = lift - lift[:, root:root + 1]
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt17 = gt17 - gt17[:, root:root + 1]
            e = torch.norm(lift - gt17, dim=-1)                                       # (B, 17) met
            D['r3d'].append(r3d[vm].cpu().numpy())
            D['tgt'].append(torch.exp(-e / TAU)[vm].cpu().numpy())
            D['e'].append((e * 1000)[vm].cpu().numpy())
            D['jm'].append(jm[vm].cpu().numpy())
            D['xy'].append(inputs['joints'][..., :2].float()[vm.cpu()].numpy())
            im = (inputs['img'][vm.cpu()].float().clamp(0, 1) * 255).to(torch.uint8)
            D['img'].append(torch.nn.functional.interpolate(im.float(), size=(128, 128), mode='bilinear',
                                                            align_corners=False).to(torch.uint8).permute(0, 2, 3, 1).numpy())
    finally:
        h.remove()
    return {k: np.concatenate(v) for k, v in D.items()}


def report(name, A):
    r, t, e = A['r3d'], A['tgt'], A['e']
    sel = np.ones_like(r, bool)
    sel[:, 0] = False                                                                  # bo Pelvis (loi = 0 sau tru goc)
    rf, tf, ef = r[sel], t[sel], e[sel]
    jid = np.broadcast_to(np.arange(17), r.shape)[sel]
    bins = np.linspace(0, 1, 11)
    b = np.clip(np.digitize(rf, bins) - 1, 0, 9)
    ece = sum(((b == k).sum() / len(rf)) * abs(rf[b == k].mean() - tf[b == k].mean()) for k in range(10) if (b == k).any())
    log(f'=== {name}: {r.shape[0]} mau, {len(rf)} khop (bo Pelvis); tau {TAU} m ===')
    log(f'TB r3D du doan {rf.mean():.3f} (std {rf.std():.3f}) | TB nhan r3D* {tf.mean():.3f} (std {tf.std():.3f}) | '
        f'ECE {ece:.3f} | TB loi lifter {ef.mean():.1f} mm')
    log(f'Spearman(r3D, loi lifter) toan bo {spearman(rf, ef):+.3f} | Spearman(r3D, nhan) {spearman(rf, tf):+.3f}')
    log(f'Ti le phuong sai do LOAI KHOP (eta^2): r3D du doan {eta2(rf, jid):.2f} | nhan r3D* {eta2(tf, jid):.2f} | '
        f'loi lifter {eta2(ef, jid):.2f}')
    sr = r[:, 1:].std(1).mean()
    st = t[:, 1:].std(1).mean()
    log(f'Do trai trong 1 nguoi (TB std theo 16 khop): r3D du doan {sr:.3f} | nhan r3D* {st:.3f}')
    log('Theo khop: TB r3D / TB nhan / TB loi (mm) / Spearman trong khop (r3D, loi):')
    rows = []
    for j in range(1, 17):
        rows.append(f'{JN[j]:7s} {r[:, j].mean():.2f}/{t[:, j].mean():.2f}/{e[:, j].mean():5.0f}/{spearman(r[:, j], e[:, j]):+.2f}')
    for k in range(0, len(rows), 4):
        log('  ' + ' | '.join(rows[k:k + 4]))
    log()
    calib = []
    for k in range(10):
        s = b == k
        calib.append((float((bins[k] + bins[k + 1]) / 2), float(rf[s].mean()) if s.any() else None,
                      float(tf[s].mean()) if s.any() else None, int(s.sum())))
    return {'ece': float(ece), 'mean_r3d': float(rf.mean()), 'mean_tgt': float(tf.mean()),
            'spearman_err': spearman(rf, ef), 'eta2_r3d': eta2(rf, jid), 'eta2_tgt': eta2(tf, jid),
            'spread_r3d': float(sr), 'spread_tgt': float(st), 'calib': calib}


def fig_calib(S):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='dung ban chat')
    for name, s in S.items():
        pts = [(c[1], c[2], c[3]) for c in s['calib'] if c[1] is not None and c[3] >= 20]
        if not pts:
            continue
        x, y, n = map(np.array, zip(*pts))
        ax.plot(x, y, '-o', ms=3, label=f'{name} (ECE {s["ece"]:.2f})')
    ax.set_xlabel('r3D du doan (TB trong bin)')
    ax.set_ylabel(f'nhan that r3D* = exp(-loi lifter / {TAU} m)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title('Hieu chuan r3D (bin >= 20 khop)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'r3d_calib.png'), dpi=110)
    plt.close(fig)


def fig_hist(DATA):
    n = len(DATA)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.2), squeeze=False)
    for ax, (name, A) in zip(axes[0], DATA.items()):
        ax.hist(A['r3d'][:, 1:].ravel(), bins=40, range=(0, 1), alpha=0.6, label='r3D du doan')
        ax.hist(A['tgt'][:, 1:].ravel(), bins=40, range=(0, 1), alpha=0.6, label='nhan r3D*')
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'r3d_hist.png'), dpi=100)
    plt.close(fig)


def fig_joint(name, A):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, key, lab in ((axes[0], 'r3d', 'r3D du doan'), (axes[1], 'tgt', 'nhan r3D*')):
        ax.boxplot([A[key][:, j] for j in range(1, 17)], showfliers=False)
        ax.set_ylim(0, 1)
        ax.set_ylabel(lab)
        ax.grid(axis='y', alpha=0.3)
    axes[1].set_xticks(range(1, 17))
    axes[1].set_xticklabels(JN[1:], rotation=45, fontsize=8)
    fig.suptitle(f'{name}: r3D theo khop (tren) vs nhan that (duoi)')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f'r3d_joint_{name}.png'), dpi=100)
    plt.close(fig)


def fig_samples(name, A):
    cmap = plt.get_cmap('RdYlGn')
    me = A['e'][:, 1:].mean(1)
    rng = np.random.RandomState(args.seed + 1)
    n = min(args.num, len(me))
    groups = (('ngau_nhien', rng.choice(len(me), n, replace=False)), ('lifter_sai_nhat', np.argsort(-me)[:n]),
              ('lifter_dung_nhat', np.argsort(me)[:n]))
    for tag, ids in groups:
        fig, axes = plt.subplots(n, 2, figsize=(5.2, 2.6 * n), squeeze=False)
        for r_, i in enumerate(ids):
            pts = (A['xy'][i] + 1.0) / 2.0 * 128.0
            for c_, key, lab in ((0, 'r3d', 'r3D du doan'), (1, 'tgt', 'nhan r3D*')):
                ax = axes[r_, c_]
                ax.imshow(A['img'][i])
                for a, b in BONES:
                    ax.plot(pts[[a, b], 0], pts[[a, b], 1], color='white', lw=0.8, alpha=0.7)
                vals = A[key][i]
                ax.scatter(pts[:, 0], pts[:, 1], c=cmap(vals), s=28, edgecolors='black', linewidths=0.6, zorder=3)
                for j in (3, 6, 13, 16):                                              # ghi so o co chan / co tay
                    ax.text(pts[j, 0] + 2, pts[j, 1], f'{vals[j]:.2f}', color='yellow', fontsize=6)
                ax.set_xlim(0, 128); ax.set_ylim(128, 0); ax.axis('off')
                ax.set_title(f'{lab} | loi TB {me[i]:.0f} mm' if c_ == 0 else lab, fontsize=7)
        fig.suptitle(f'{name} - {tag} (xanh = tin cay, do = khong; cham = 2D detector dau vao)', fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f'r3d_samples_{name}_{tag}.jpg'), dpi=110)
        plt.close(fig)


def main():
    dev = torch.device('cuda')
    os.makedirs(args.out_dir, exist_ok=True)
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> nap {args.ckpt} (epoch {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)} key')
    model.eval()
    log(f'ckpt {args.ckpt} | tau3d {TAU}')
    log()
    DATA, S = {}, {}
    todo = [(s.strip(), False) for s in args.sets.split(',') if s.strip()]
    todo += [(s.strip(), True) for s in args.train_sets.split(',') if s.strip()]
    for name, tr in todo:
        key = f'TRAIN_{name}' if tr else name
        A = collect(name, model, dev, train=tr)
        DATA[key] = A
        S[key] = report(key, A)
        fig_joint(key, A)
        fig_samples(key, A)
        with open(os.path.join(args.out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(LOG))
    fig_calib(S)
    fig_hist(DATA)
    with open(os.path.join(args.out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'args': vars(args), 'stats': S}, f, indent=2, ensure_ascii=False)
    print('===> luu', args.out_dir)


if __name__ == '__main__':
    main()
