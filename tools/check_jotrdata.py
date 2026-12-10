"""
tools/check_jotrdata.py (2026-12-10, nguoi dung yeu cau) -- Kiem tra du lieu + model §92 (mocap_joint_gt, keep_2d_only,
heatmap_30, no_mesh_loss) TRUOC khi train that. KHONG sua code du an; chi doc du lieu, chay vai buoc train tren ban sao
model (khong luu checkpoint), in terminal va ve hinh.

  1. Cau hinh: in cac key §92 / §86 dang bat.
  2. Tung bo train (Human36M, MuCo, MSCOCO, CrowdPose): so mau, bang key / shape / dtype / min / max cua 1 mau,
     thong ke tren --n_stat mau: is_3D, is_valid_fit, smpl_valid, khop hop le 17 / 30 theo tung khop, khoang gia tri,
     NaN / Inf, do lech joints30 <-> joints17 (cung nguon 2D -> phai ~0 px), loi mocap <-> khop tu mesh fit
     (mm, can trung binh nhu get_fitting_error cua JOTR) va do khop voi nhan smpl_valid (nguong 25 mm), toc do doc.
  3. Collate: ghep mau cua ca 4 bo vao 1 batch (loi neu key / shape khac nhau giua cac bo).
  4. Tap test (mac dinh 3dpw, 3dpw-crowd): joints30 co mat khong, khop hop le theo tung khop (so voi train).
  5. Model: tao Student_Trainer giong main/train.py (wandb tat), chay --iters buoc train tren batch tron (forward +
     toan bo loss + backward + step), in tung loss, AWL, grad heat_fuse (64 kenh anh / 30 kenh heatmap), grad NaN;
     forward eval tren batch test. Bat heatmap THAT vao heat_fuse bang hook.
  6. Hinh (out_dir): <bo>_<i>.jpg = anh + 17 khop | anh + 30 khop | heatmap 30 chong anh | heatmap 17 chong anh |
     mocap vs khop mesh (nhin truoc); <bo>_hm30_grid.jpg = 30 heatmap tung khop; model_heat_in.jpg = heatmap model nhan.
Chay (tu goc repo, 1 GPU, can matplotlib):
  python tools/check_jotrdata.py --cfg ./config/train_sf_jotrdata_no3dpw256k_128k.yml --gpu 0
  (them --skip_model de chi kiem tra du lieu; --n_stat 300 --n_vis 4 --iters 3 --out_dir output/check_jotrdata)
Luu y: config.py co the tao 1 thu muc experiment/<...> (nhu moi script khac); xoa sau neu khong can.
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
# giong main/train.py: 1 luong / tien trinh -> tranh treo / cham khi DataLoader fork worker sau khi torch da chay
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
import argparse
import time
import traceback

parser = argparse.ArgumentParser()
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--n_stat', type=int, default=300, help='so mau thong ke moi bo train')
parser.add_argument('--n_vis', type=int, default=4, help='so mau ve moi bo')
parser.add_argument('--n_test', type=int, default=200, help='so mau thong ke moi tap test')
parser.add_argument('--test_sets', type=str, default='3dpw,3dpw-crowd')
parser.add_argument('--iters', type=int, default=3, help='so buoc train thu')
parser.add_argument('--bs', type=int, default=0, help='batch train thu; 0 = TRAIN.batch_size')
parser.add_argument('--skip_model', action='store_true')
parser.add_argument('--workers', type=int, default=0, help='worker DataLoader cho batch train thu (0 = doc tuan tu, an toan)')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='output/check_jotrdata')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
from torch.utils.data.dataloader import default_collate
import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.config import cfg, update_config
update_config(args.cfg)
cfg.TRAIN.wandb = False
import __init_path  # noqa: F401
from utils.jotr_dataset import get_train_dataset, get_test_dataset

os.makedirs(args.out_dir, exist_ok=True)
rng = np.random.RandomState(args.seed)
torch.manual_seed(args.seed)

H36M = ['Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
        'LShoulder', 'LElbow', 'LWrist', 'RShoulder', 'RElbow', 'RWrist']
H36M_SK = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12),
           (12, 13), (8, 14), (14, 15), (15, 16)]
SMPL30 = ['Pelvis', 'L_Hip', 'R_Hip', 'Torso', 'L_Knee', 'R_Knee', 'Spine', 'L_Ankle', 'R_Ankle', 'Chest', 'L_Toe',
          'R_Toe', 'Neck', 'L_Thorax', 'R_Thorax', 'Head', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow',
          'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand', 'Nose', 'L_Eye', 'R_Eye', 'L_Ear', 'R_Ear', 'Head_top']
SMPL30_SK = [(0, 1), (1, 4), (4, 7), (7, 10), (0, 2), (2, 5), (5, 8), (8, 11), (0, 3), (3, 6), (6, 9), (9, 14),
             (14, 17), (17, 19), (19, 21), (21, 23), (9, 13), (13, 16), (16, 18), (18, 20), (20, 22), (9, 12),
             (12, 24), (24, 15), (24, 25), (24, 26), (25, 27), (26, 28), (24, 29)]
# cap khop cung ten (H36M-17 idx -> SMPL-30 idx) de so joints17 <-> joints30
PAIR_17_30 = [(0, 0), (1, 2), (2, 5), (3, 8), (4, 1), (5, 4), (6, 7), (7, 3), (8, 12), (9, 24), (10, 29),
              (11, 16), (12, 18), (13, 20), (14, 17), (15, 19), (16, 21)]   # H36M 'Head' cua dataset = SMPL 'Head_top' (29)
IMG = 256.0
N_ERR = [0]   # dem loi nghiem trong


def bad(msg):
    N_ERR[0] += 1
    print(f'  [LOI] {msg}')


def warn(msg):
    print(f'  [CANH BAO] {msg}')


def to_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def describe(d, title):
    """Bang key / shape / dtype / min / max / NaN cua 1 dict."""
    print(f'    {title}:')
    for k in sorted(d.keys()):
        v = d[k]
        if isinstance(v, str):
            print(f'      {k:<22} str  {v[-60:]}')
            continue
        a = to_np(v)
        if a.dtype.kind in 'fiub' and a.size > 0:
            af = a.astype(np.float64)
            nf = int((~np.isfinite(af)).sum())
            print(f'      {k:<22} {str(a.shape):<16} {str(a.dtype):<8} min {af.min():9.3f} max {af.max():9.3f} '
                  f'TB {af.mean():9.4f}' + (f'  NaN/Inf {nf}' if nf else ''))
        else:
            print(f'      {k:<22} {str(a.shape):<16} {str(a.dtype)}')


def img_np(img):
    a = to_np(img).astype(np.float32)
    if a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0, 1)


def gauss_hm(xy, m, size=64, sigma=None):
    """Giong make_heatmaps (models/ARTS.py): xy [-1, 1] (J, 2), m (J, 1) -> (J, size, size)."""
    sigma = float(cfg.MODEL.v3_heatmap_sigma) if sigma is None else sigma
    c = (xy + 1.0) * 0.5 * size - 0.5
    g = np.arange(size, dtype=np.float32)
    gx = np.exp(-(g[None, :] - c[:, 0:1]) ** 2 / (2 * sigma ** 2))
    gy = np.exp(-(g[None, :] - c[:, 1:2]) ** 2 / (2 * sigma ** 2))
    return gy[:, :, None] * gx[:, None, :] * np.clip(m.reshape(-1), 0, 1)[:, None, None]


def draw_joints(ax, xy, m, sk, names=None, label=False):
    p = (xy + 1.0) * 0.5 * IMG
    m = m.reshape(-1)
    for a, b in sk:
        if m[a] > 0 and m[b] > 0:
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], '-', c='yellow', lw=1)
    for j in range(len(p)):
        if m[j] > 0:
            ax.plot(p[j, 0], p[j, 1], 'o', c='lime', ms=3)
            if label:
                ax.text(p[j, 0] + 2, p[j, 1], str(j), color='white', fontsize=5)
    ax.set_xlim(0, IMG); ax.set_ylim(IMG, 0); ax.axis('off')


def mesh_j17(ds, t):
    """Khop H36M-17 tu mesh fit (targets smpl_mesh_cam, da xoay aug nhu nhan) -> root-relative (met)."""
    reg = getattr(ds, 'joint_regressor_human36', None)
    if reg is None or 'smpl_mesh_cam' not in t:
        return None
    j = np.dot(np.asarray(reg), to_np(t['smpl_mesh_cam']))
    return j - j[0:1]


# =====================================================================================================
print('=' * 100)
print('1. CAU HINH')
keys = [('DATASET', 'mocap_joint_gt'), ('DATASET', 'keep_2d_only'), ('MODEL', 'heatmap_30'), ('TRAIN', 'no_mesh_loss'),
        ('DATASET', 'fix_crowdpose_flip'), ('DATASET', 'jotr_strict'), ('DATASET', 'fusekin_unified'),
        ('MODEL', 'sf_e2e'), ('MODEL', 'sf_dist_bias'), ('MODEL', 'sf_no_smpl_fusion'), ('MODEL', 'sf_layer_rr'),
        ('MODEL', 'v3_heatmap_sigma'), ('MODEL', 'v11_joint_drop'), ('MODEL', 'imglift_checkpoint'),
        ('TRAIN', 'batch_size'), ('TRAIN', 'dataset_ratio'), ('TRAIN', 'sup3d_mocap_only'), ('TRAIN', 'sup2d_hand_label')]
for g, k in keys:
    print(f'  {g}.{k:<22} = {cfg[g].get(k, "(khong co)")}')
print(f'  train_list = {cfg.DATASET.train_list} | output_hm_shape = {cfg.output_hm_shape} | input_img_shape = {cfg.input_img_shape}')
if not cfg.MODEL.get('heatmap_30', False):
    warn('heatmap_30 dang TAT -> phan kiem tra 30 khop se bo qua')

# =====================================================================================================
# Tao trainer truoc (nap du lieu 1 lan, dung lai cho phan kiem tra du lieu)
trainer = None
if not args.skip_model:
    print('=' * 100)
    print('0. TAO Student_Trainer (giong main/train.py, nap 4 bo train + model + optimizer)')
    from core.base import Student_Trainer
    targs = argparse.Namespace(resume_training=False, debug=False, gpu=args.gpu, cfg=args.cfg, seed=args.seed)
    t0 = time.time()
    try:
        trainer = Student_Trainer(targs, load_dir='')
        print(f'  -> OK ({time.time() - t0:.0f} s)')
        datasets = list(trainer.dataset_list)
    except Exception:
        traceback.print_exc()
        bad('khong tao duoc Student_Trainer -> chi kiem tra du lieu')
        trainer = None
if trainer is None:
    datasets = []
    for name in cfg.DATASET.train_list:
        t0 = time.time()
        datasets.append(get_train_dataset(name, args))
        print(f'  nap {name}: {time.time() - t0:.0f} s')
names = list(cfg.DATASET.train_list)

# =====================================================================================================
print('=' * 100)
print('2. TUNG BO TRAIN')
first = {}       # mau dau moi bo (de collate)
for name, ds in zip(names, datasets):
    print('-' * 100)
    print(f'[{name}] so mau = {len(ds)} | lop goc {type(getattr(ds, "dataset", ds)).__name__}')
    idx = rng.choice(len(ds), size=min(args.n_stat, len(ds)), replace=False)
    S = {k: [] for k in ('is3d', 'fit', 'sv', 'v17', 'm17', 'm30', 'd1730', 'mocap_err', 'mocap_err_sv1',
                         'mocap_err_sv0', 'j3d_span', 'j30_rng', 'j17_rng', 'img_rng')}
    nonfinite, t_read, err_items = 0, 0.0, 0
    for n, i in enumerate(idx):
        t0 = time.time()
        try:
            inp, tgt, meta = ds[int(i)]
        except Exception:
            err_items += 1
            if err_items <= 2:
                traceback.print_exc()
            continue
        t_read += time.time() - t0
        if n == 0:
            first[name] = (inp, tgt, meta)
            describe(inp, 'inputs (mau dau)')
            describe(tgt, 'targets (mau dau)')
            describe(meta, 'meta (mau dau)')
        for d in (inp, tgt, meta):
            for k, v in d.items():
                if isinstance(v, str):
                    continue
                a = to_np(v)
                if a.dtype.kind == 'f' and not np.isfinite(a).all():
                    nonfinite += 1
                    if nonfinite <= 3:
                        bad(f'{name} mau {i}: {k} co NaN / Inf')
        is3d = float(to_np(meta.get('is_3D', 0)))
        fit = float(to_np(meta.get('is_valid_fit', 0)))
        sv = float(to_np(meta['smpl_valid'])) if 'smpl_valid' in meta else np.nan
        S['is3d'].append(is3d); S['fit'].append(fit); S['sv'].append(sv)
        S['v17'].append(to_np(meta['orig_joint_valid']).reshape(-1))
        m17 = to_np(inp['joints_mask']).reshape(-1)
        S['m17'].append(m17)
        j17 = to_np(inp['joints'])[:, :2]
        S['img_rng'].append([to_np(inp['img']).min(), to_np(inp['img']).max()])
        if m17.sum() > 0:
            S['j17_rng'].append([j17[m17 > 0].min(), j17[m17 > 0].max()])
        if 'joints30' in inp:
            m30 = to_np(inp['joints30_mask']).reshape(-1)
            j30 = to_np(inp['joints30'])
            S['m30'].append(m30)
            if m30.sum() > 0:
                S['j30_rng'].append([j30[m30 > 0].min(), j30[m30 > 0].max()])
            d = [np.linalg.norm(j17[a] - j30[b]) * IMG / 2 for a, b in PAIR_17_30 if m17[a] > 0 and m30[b] > 0]
            if d:
                S['d1730'].append(np.mean(d))
        # mocap (nhan khop) vs khop tu mesh fit: can trung binh (nhu get_fitting_error) -> mm
        jc = to_np(tgt['orig_joint_cam'])
        vv = to_np(meta['orig_joint_valid']).reshape(-1) > 0
        if vv.sum() > 1:
            S['j3d_span'].append(float(np.linalg.norm(jc[vv], axis=-1).max()))
        jm = mesh_j17(ds, tgt)
        if jm is not None and fit > 0 and vv.sum() >= 3 and is3d > 0:
            a, b = jc[vv], jm[vv]
            b = b - b.mean(0, keepdims=True) + a.mean(0, keepdims=True)
            e = float(np.linalg.norm(a - b, axis=-1).mean() * 1000)
            S['mocap_err'].append(e)
            (S['mocap_err_sv1'] if sv == 1 else S['mocap_err_sv0']).append(e)
    nn_ = len(S['is3d'])
    print(f'  thong ke tren {nn_} mau ({err_items} mau loi khi doc) | doc TB {1000 * t_read / max(nn_, 1):.0f} ms / mau')
    if err_items:
        bad(f'{name}: {err_items} mau loi khi __getitem__')
    if nn_ == 0:
        continue
    sv = np.array(S['sv'])
    print(f'  is_3D TB {np.mean(S["is3d"]):.3f} | is_valid_fit TB {np.mean(S["fit"]):.3f} | smpl_valid TB '
          f'{np.nanmean(sv) if np.isfinite(sv).any() else float("nan"):.3f}'
          + ('' if np.isfinite(sv).all() else f' ({int((~np.isfinite(sv)).sum())} mau THIEU smpl_valid)'))
    if not np.isfinite(sv).all() and (cfg.DATASET.get('mocap_joint_gt') or cfg.DATASET.get('keep_2d_only')):
        bad(f'{name}: meta thieu smpl_valid -> base.py se bo qua mask (if smpl_valid in meta)')
    v17 = np.mean(S['v17'], 0)
    m17 = np.mean(S['m17'], 0)
    print('  khop (H36M-17)   ' + ' '.join(f'{n_[:6]:>6}' for n_ in H36M))
    print('  valid 3D nhan    ' + ' '.join(f'{x:6.2f}' for x in v17))
    print('  mask 2D dau vao  ' + ' '.join(f'{x:6.2f}' for x in m17))
    if S['m30']:
        m30 = np.mean(S['m30'], 0)
        print('  mask 30 khop (joints30_mask) theo khop:')
        for r in range(0, 30, 10):
            print('    ' + ' '.join(f'{SMPL30[j][:7]:>7}' for j in range(r, r + 10)))
            print('    ' + ' '.join(f'{m30[j]:7.2f}' for j in range(r, r + 10)))
        print(f'  TB so khop 30 hop le / mau: {np.sum(S["m30"], 1).mean():.1f} (17 khop: {np.sum(S["m17"], 1).mean():.1f})')
        if S['j30_rng']:
            r_ = np.array(S['j30_rng'])
            print(f'  joints30 (khop hop le) min {r_[:, 0].min():.3f} max {r_[:, 1].max():.3f} (ky vong ~[-1, 1])')
            if r_[:, 0].min() < -1.6 or r_[:, 1].max() > 1.6:
                warn(f'{name}: joints30 vuot xa [-1, 1] -> kiem tra chuan hoa')
        if S['d1730']:
            d = np.array(S['d1730'])
            print(f'  |joints17 - joints30| cung ten (px, khung 256): TB {d.mean():.2f} | max {d.max():.2f} (cung nguon -> ~0)')
            if d.mean() > 2.0:
                warn(f'{name}: joints30 lech joints17 TB {d.mean():.1f} px -> 2 nhanh 2D khong cung nguon / lat / affine?')
    elif cfg.MODEL.get('heatmap_30', False):
        bad(f'{name}: heatmap_30 bat nhung inputs khong co joints30')
    if S['j17_rng']:
        r_ = np.array(S['j17_rng'])
        print(f'  joints17 (khop hop le) min {r_[:, 0].min():.3f} max {r_[:, 1].max():.3f}')
    r_ = np.array(S['img_rng'])
    print(f'  img min {r_[:, 0].min():.3f} max {r_[:, 1].max():.3f}')
    if S['j3d_span']:
        print(f'  |khop 3D nhan| lon nhat / mau (m): TB {np.mean(S["j3d_span"]):.3f} max {np.max(S["j3d_span"]):.3f} '
              f'(nguoi ~0.6-1.0 m)')
    if S['mocap_err']:
        e = np.array(S['mocap_err'])
        print(f'  loi nhan khop vs khop mesh fit (mm, can TB): TB {e.mean():.1f} | trung vi {np.median(e):.1f} | '
              f'p90 {np.percentile(e, 90):.1f} | >25mm {100 * (e > 25).mean():.1f}%')
        e1, e0 = np.array(S['mocap_err_sv1']), np.array(S['mocap_err_sv0'])
        print(f'    smpl_valid=1: {len(e1)} mau, loi TB {e1.mean() if len(e1) else float("nan"):.1f} '
              f'max {e1.max() if len(e1) else float("nan"):.1f} | smpl_valid=0: {len(e0)} mau, '
              f'loi TB {e0.mean() if len(e0) else float("nan"):.1f} min {e0.min() if len(e0) else float("nan"):.1f}')
        if cfg.DATASET.get('mocap_joint_gt') and len(e1) and e1.max() > 40:
            warn(f'{name}: co mau smpl_valid=1 ma loi > 40 mm (ky vong <= ~25; khac nho do xoay aug / Torso-Neck)')
        if cfg.DATASET.get('mocap_joint_gt') and e.mean() < 0.5:
            warn(f'{name}: nhan khop TRUNG khop mesh (loi ~0) -> co the chua dung nhan mocap')
    if nonfinite:
        bad(f'{name}: {nonfinite} truong co NaN / Inf')

    # ---------- hinh ----------
    vis_idx = rng.choice(len(ds), size=min(args.n_vis, len(ds)), replace=False)
    for vi, i in enumerate(vis_idx):
        try:
            inp, tgt, meta = ds[int(i)]
        except Exception:
            continue
        im = img_np(inp['img'])
        j17 = to_np(inp['joints'])[:, :2]; m17 = to_np(inp['joints_mask']).reshape(-1, 1)
        has30 = 'joints30' in inp
        fig, axs = plt.subplots(1, 5, figsize=(22, 4.8))
        axs[0].imshow(im); draw_joints(axs[0], j17, m17, H36M_SK); axs[0].set_title(f'2D dau vao 17 ({int(m17.sum())} hop le)')
        if has30:
            j30 = to_np(inp['joints30']); m30 = to_np(inp['joints30_mask']).reshape(-1, 1)
            axs[1].imshow(im); draw_joints(axs[1], j30, m30, SMPL30_SK, label=True)
            axs[1].set_title(f'joints30 ({int((m30 > 0).sum())} hop le)')
            h30 = gauss_hm(j30, m30).max(0)
            axs[2].imshow(im); axs[2].imshow(np.kron(h30, np.ones((4, 4))), cmap='jet', alpha=0.5, extent=(0, IMG, IMG, 0))
            axs[2].set_title('heatmap 30 (max kenh)'); axs[2].axis('off')
        else:
            axs[1].axis('off'); axs[2].axis('off')
        h17 = gauss_hm(j17, m17).max(0)
        axs[3].imshow(im); axs[3].imshow(np.kron(h17, np.ones((4, 4))), cmap='jet', alpha=0.5, extent=(0, IMG, IMG, 0))
        axs[3].set_title('heatmap 17 (so sanh)'); axs[3].axis('off')
        jc = to_np(tgt['orig_joint_cam']); vv = to_np(meta['orig_joint_valid']).reshape(-1) > 0
        jm = mesh_j17(ds, tgt)
        ax = axs[4]
        if vv.any():
            for a, b in H36M_SK:
                if vv[a] and vv[b]:
                    ax.plot([jc[a, 0], jc[b, 0]], [-jc[a, 1], -jc[b, 1]], 'b-', lw=2)
            ax.plot([], [], 'b-', label='nhan khop (mocap / fit)')
        if jm is not None and float(to_np(meta.get('is_valid_fit', 0))) > 0:
            for a, b in H36M_SK:
                ax.plot([jm[a, 0], jm[b, 0]], [-jm[a, 1], -jm[b, 1]], 'r--', lw=1)
            ax.plot([], [], 'r--', label='khop tu mesh fit')
        ax.set_aspect('equal'); ax.legend(fontsize=7); ax.set_title('3D nhin truoc (m)')
        sv = float(to_np(meta['smpl_valid'])) if 'smpl_valid' in meta else -1
        fig.suptitle(f'{name} #{i} | is_3D {float(to_np(meta.get("is_3D", -1))):.0f} | is_valid_fit '
                     f'{float(to_np(meta.get("is_valid_fit", -1))):.0f} | smpl_valid {sv:.0f} | {str(meta.get("img_path", ""))[-50:]}',
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f'{name}_{vi}.jpg'), dpi=90)
        plt.close(fig)
        if vi == 0 and has30:
            hm = gauss_hm(j30, m30)
            fig, axs = plt.subplots(5, 6, figsize=(15, 13))
            for j in range(30):
                a = axs[j // 6, j % 6]
                a.imshow(im); a.imshow(np.kron(hm[j], np.ones((4, 4))), cmap='jet', alpha=0.55, extent=(0, IMG, IMG, 0))
                a.set_title(f'{j} {SMPL30[j]} m={float(m30[j]):.0f}', fontsize=8, color='k' if m30[j] > 0 else 'r')
                a.axis('off')
            fig.suptitle(f'{name} #{i}: 30 heatmap tung khop (do = khop mask 0)')
            fig.tight_layout()
            fig.savefig(os.path.join(args.out_dir, f'{name}_hm30_grid.jpg'), dpi=80)
            plt.close(fig)
    print(f'  hinh: {args.out_dir}/{name}_*.jpg')

# =====================================================================================================
print('=' * 100)
print('3. COLLATE MAU TU CA 4 BO')
if len(first) == len(names):
    sets = {n: (set(first[n][0]), set(first[n][1]), set(first[n][2])) for n in names}
    for part, pi in (('inputs', 0), ('targets', 1), ('meta', 2)):
        allk = set().union(*[sets[n][pi] for n in names])
        for n in names:
            miss = allk - sets[n][pi]
            if miss:
                bad(f'{part}: {n} thieu key {sorted(miss)} -> collate loi khi tron')
    try:
        batch = default_collate([first[n] for n in names])
        print('  default_collate OK; shape trong batch:')
        for part, d in zip(('inputs', 'targets', 'meta'), batch):
            print(f'    {part}: ' + ', '.join(f'{k}{tuple(v.shape)}' for k, v in d.items() if torch.is_tensor(v)))
    except Exception:
        traceback.print_exc()
        bad('default_collate that bai khi ghep mau cua 4 bo')
else:
    bad('khong co du mau dau cua 4 bo de thu collate')

# =====================================================================================================
print('=' * 100)
print('4. TAP TEST')
test_first = {}
for tname in [s for s in args.test_sets.split(',') if s]:
    try:
        tds = get_test_dataset(tname, args)
    except Exception:
        traceback.print_exc()
        bad(f'khong nap duoc {tname}')
        continue
    print(f'[{tname}] so mau = {len(tds)}')
    idx = rng.choice(len(tds), size=min(args.n_test, len(tds)), replace=False)
    M30, M17, D = [], [], []
    for n, i in enumerate(idx):
        inp, tgt, meta = tds[int(i)]
        if n == 0:
            test_first[tname] = tds
            describe(inp, 'inputs (mau dau)')
        M17.append(to_np(inp['joints_mask']).reshape(-1))
        if 'joints30' in inp:
            m30 = to_np(inp['joints30_mask']).reshape(-1); M30.append(m30)
            j30, j17 = to_np(inp['joints30']), to_np(inp['joints'])[:, :2]
            d = [np.linalg.norm(j17[a] - j30[b]) * IMG / 2 for a, b in PAIR_17_30 if M17[-1][a] > 0 and m30[b] > 0]
            if d:
                D.append(np.mean(d))
    if M30:
        m30 = np.mean(M30, 0)
        print('  mask 30 khop theo khop (TEST):')
        for r in range(0, 30, 10):
            print('    ' + ' '.join(f'{SMPL30[j][:7]:>7}' for j in range(r, r + 10)))
            print('    ' + ' '.join(f'{m30[j]:7.2f}' for j in range(r, r + 10)))
        print(f'  TB khop 30 hop le / mau {np.sum(M30, 1).mean():.1f} | 17: {np.sum(M17, 1).mean():.1f}'
              + (f' | |j17 - j30| cung ten TB {np.mean(D):.2f} px (17 duoc doi tu 30, co the khac o Pelvis / Torso / Neck / Head)' if D else ''))
    elif cfg.MODEL.get('heatmap_30', False):
        bad(f'{tname}: heatmap_30 bat nhung test khong co joints30')
    # hinh 2 mau
    for vi, i in enumerate(idx[:2]):
        inp, tgt, meta = tds[int(i)]
        if 'joints30' not in inp:
            break
        im = img_np(inp['img']); j30 = to_np(inp['joints30']); m30 = to_np(inp['joints30_mask']).reshape(-1, 1)
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.8))
        axs[0].imshow(im); draw_joints(axs[0], j30, m30, SMPL30_SK, label=True); axs[0].set_title(f'{tname} joints30')
        axs[1].imshow(im); axs[1].imshow(np.kron(gauss_hm(j30, m30).max(0), np.ones((4, 4))), cmap='jet', alpha=0.5,
                                         extent=(0, IMG, IMG, 0)); axs[1].axis('off'); axs[1].set_title('heatmap 30')
        fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, f'test_{tname}_{vi}.jpg'), dpi=90); plt.close(fig)

# =====================================================================================================
if trainer is not None:
    print('=' * 100)
    print('5. MODEL: TRAIN THU + EVAL')
    import core.base as cb
    net = trainer.model.module if hasattr(trainer.model, 'module') else trainer.model
    hf = [(n, m) for n, m in net.named_modules() if n.endswith('heat_fuse')]
    print(f'  heat_fuse: {[(n, tuple(m.weight.shape)) for n, m in hf]}')
    exp_in = 64 + (30 if cfg.MODEL.get('heatmap_30', False) else 17)
    for n, m in hf:
        if n.startswith('backbone') and m.weight.shape[1] != exp_in:
            bad(f'{n} nhan {m.weight.shape[1]} kenh, ky vong {exp_in}')
    cap = {}

    def _hook(mod, inp, out):
        if 'heat' not in cap:
            x = inp[0].detach()
            cap['heat'] = x[:, 64:].float().cpu()
            cap['shape'] = tuple(x.shape)
    hooks = [m.register_forward_hook(_hook) for n, m in hf if n.startswith('backbone')]

    # in tung loss cua _hard_losses (boc ham, khong sua base.py)
    orig_hard = cb._hard_losses

    def _hard_print(tr, out, targets, meta, *a, **k):
        d = orig_hard(tr, out, targets, meta, *a, **k)
        sv = meta.get('smpl_valid')
        print('    loss: ' + ' | '.join(f'{kk} {float(vv):.4f}' for kk, vv in d.items())
              + (f' | smpl_valid TB {float(sv.float().mean()):.2f}' if sv is not None else ' | (meta KHONG co smpl_valid)'))
        for kk, vv in d.items():
            if not torch.isfinite(torch.as_tensor(vv)).all():
                bad(f'loss {kk} khong huu han')
        return d
    cb._hard_losses = _hard_print

    bs = args.bs or int(cfg.TRAIN.batch_size)
    ratio = list(cfg.TRAIN.get('dataset_ratio', []) or [1.0] * len(datasets))
    w = np.concatenate([np.full(len(d), r / len(d)) for d, r in zip(datasets, ratio)])
    sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=bs * args.iters, replacement=True)
    dl = DataLoader(ConcatDataset(datasets), batch_size=bs, sampler=sampler, num_workers=args.workers)
    batches = []
    t0 = time.time()
    print(f'  doc {args.iters} batch x {bs} mau ({args.workers} worker)...', flush=True)
    try:
        for b in dl:
            batches.append(b)
        print(f'  {len(batches)} batch x {bs} mau (DataLoader {args.workers} worker): {time.time() - t0:.1f} s')
    except Exception:
        traceback.print_exc()
        bad('DataLoader tron 4 bo loi (collate / worker)')
    if batches:
        meta0 = batches[0][2]
        for k in ('is_3D', 'is_valid_fit', 'smpl_valid'):
            if k in meta0:
                print(f'  batch 0: {k} TB {float(meta0[k].float().mean()):.3f}')
        trainer.batch_generator = batches
        torch.cuda.reset_peak_memory_stats()
        try:
            trainer.train(1)
            print(f'  train {len(batches)} buoc OK | VRAM dinh {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB')
        except Exception:
            traceback.print_exc()
            bad('trainer.train loi')
        if 'shape' in cap:
            print(f'  heat_fuse nhan dau vao {cap["shape"]} (64 kenh anh + {cap["shape"][1] - 64} kenh heatmap)')
            h = cap['heat']
            print(f'  heatmap model nhan: min {h.min():.3f} max {h.max():.3f} | kenh co tin hieu / mau '
                  f'{(h.flatten(2).amax(-1) > 0.1).float().sum(1).mean():.1f}')
            im = img_np(batches[0][0]['img'][0]); hm = h[0].numpy()
            nc = hm.shape[0]
            fig, axs = plt.subplots(int(np.ceil(nc / 6)), 6, figsize=(15, 2.6 * np.ceil(nc / 6)))
            for j in range(nc):
                a = axs.flat[j]
                a.imshow(im); a.imshow(np.kron(hm[j], np.ones((4, 4))), cmap='jet', alpha=0.55, extent=(0, IMG, IMG, 0))
                a.set_title(f'{j} {SMPL30[j] if nc == 30 else H36M[j]}', fontsize=8); a.axis('off')
            for j in range(nc, len(axs.flat)):
                axs.flat[j].axis('off')
            fig.suptitle('heatmap THAT vao heat_fuse (batch 0, mau 0, sau joint_drop)')
            fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'model_heat_in.jpg'), dpi=80); plt.close(fig)
        # grad sau buoc cuoi (chi heat_fuse cua backbone Student; Refiner / lifter dong bang)
        for n, m in [(n, m) for n, m in hf if n.startswith('backbone')]:
            g = m.weight.grad
            if g is None:
                bad(f'{n}.weight khong co grad')
                continue
            print(f'  grad {n}: kenh anh |g| {g[:, :64].norm():.3e} | kenh heatmap |g| {g[:, 64:].norm():.3e} | '
                  f'|W| heatmap {m.weight[:, 64:].norm():.3e}')
            if g[:, 64:].norm() == 0:
                bad(f'{n}: grad kenh heatmap = 0 -> heatmap khong anh huong loss')
        n_none, n_bad = 0, 0
        for n, p in net.named_parameters():
            if p.requires_grad:
                if p.grad is None:
                    n_none += 1
                elif not torch.isfinite(p.grad).all():
                    n_bad += 1
                    if n_bad <= 5:
                        bad(f'grad NaN / Inf: {n}')
        print(f'  tham so train: grad None {n_none} (nhanh khong dung trong buoc nay) | grad NaN / Inf {n_bad}')
    cb._hard_losses = orig_hard
    for hk in hooks:
        hk.remove()

    # eval forward tren tap test
    net.eval()
    for tname, tds in test_first.items():
        try:
            b = default_collate([tds[i] for i in range(min(8, len(tds)))])
            inp = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b[0].items()}
            extra = {}
            if 'joints30' in inp:
                extra = {'joints30': inp['joints30'].float(), 'joints30_mask': inp['joints30_mask'].float()}
            with torch.no_grad():
                out = trainer.model(inp['img'].float(), inp['joints'].float(), is_train=False,
                                    joints_mask=inp.get('joints_mask'), cam_bbox=inp.get('cam_bbox'), **extra)
            ks = [k for k, v in out.items() if torch.is_tensor(v)]
            nf = [k for k in ks if out[k].is_floating_point() and not torch.isfinite(out[k]).all()]
            print(f'  eval {tname}: OK | {len(ks)} tensor ra, vd ' +
                  ', '.join(f'{k}{tuple(out[k].shape)}' for k in ks[:6]) + (f' | NaN o {nf}' if nf else ''))
            if nf:
                bad(f'eval {tname}: dau ra NaN {nf}')
        except Exception:
            traceback.print_exc()
            bad(f'eval forward {tname} loi')

print('=' * 100)
print(f'KET QUA: {"PASS" if N_ERR[0] == 0 else f"CO {N_ERR[0]} LOI (xem [LOI] o tren)"} | hinh trong {args.out_dir}/')
