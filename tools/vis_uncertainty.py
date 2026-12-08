"""
tools/vis_uncertainty.py (2026-12-08, nguoi dung duyet) -- Visual do bat dinh cua lifter (std 5 gia thuyet) va r3D cua Student.
  Che do A (chi lifter, --cfg yaml lifter + --ckpt lifter): std3 theo tung khop, loi that, nhan r* = exp(-loi / tau)
    (r* chi la moc tinh tu GT, KHONG phai r3D du doan).
  Che do B (--cfg yaml Student SF + --student_ckpt): them r3D / r2D du doan (jre_head), j3d_init (sau GD1) va ctx (cuoi GD2),
    so voi nhan r*. Lifter lay tu cfg.MODEL.imglift_checkpoint (clean5 neu dung YAML SF clean5). Che do B bao ca thong tin che do A.
Moi tap: chay max_samples mau ngau nhien (seed), ve --num mau ngau nhien, --num mau MPJPE17 cao nhat, --num mau
"lifter sai nhieu nhung std nho" (std TB mau <= trung vi cua tap) -> loai loi "nhat quan nhung sai". Moi mau 1 hang 4 o:
  [1] anh crop 256 + 2D Refiner, mau khop theo std (xanh = chac, do = phan van), vong den = detector thieu, x trang = GT 2D
  [2] 3D goc camera: K gia thuyet (xanh nhat), mean (do), GT (xanh la); kich thuoc cham = std
  [3] 3D goc ben canh (thay do sau)
  [4] cot theo 17 khop: std (mm), loi lift (mm) [, loi j3d_init, loi ctx]; duong: r* (nhan) [, r3D du doan] (truc phai 0..1)
Thong ke (stats.json): Spearman(std, loi), ty le khop sai > 50 mm ma std nho hon trung vi; che do B: Spearman(r3D, r*), r3D TB.
Toa do: he camera, root-relative, met; ve X = x, Y = z (do sau), Z = -y. Dung MPJPE17 (khong phai 14 khop).

Chay (tu goc repo, can matplotlib):
  # A
  python tools/vis_uncertainty.py --cfg config/train_img_lifter_v2_3dpw_clean5_128k.yaml \
    --ckpt experiment/img_lifter_v2_3dpw_clean5_128k/checkpoint/last.pth.tar --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --gpu 0
  # B (them r3D)
  python tools/vis_uncertainty.py --cfg config/train_sf_jotrsup_fix_clean5_128k.yml \
    --student_ckpt experiment/sf_jotrsup_fix_clean5_128k/checkpoint/last.pth.tar --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --gpu 0
Ket qua: <out_dir>/<set>_random.jpg, _worst.jpg, _overconf.jpg, stats.json
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json

parser = argparse.ArgumentParser(description='Visual do bat dinh lifter / r3D')
parser.add_argument('--cfg', type=str, required=True, help='A: yaml lifter | B: yaml Student SF')
parser.add_argument('--ckpt', type=str, default='', help='che do A: checkpoint lifter')
parser.add_argument('--student_ckpt', type=str, default='', help='che do B: checkpoint Student (SF)')
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='test', choices=['all', 'test'])
parser.add_argument('--num', type=int, default=6, help='so mau moi nhom')
parser.add_argument('--max_samples', type=int, default=2000, help='so mau chay moi tap')
parser.add_argument('--K', type=int, default=5, help='che do A: so gia thuyet (B dung cfg.MODEL.imglift_K)')
parser.add_argument('--S', type=int, default=2, help='che do A: so buoc (B dung cfg.MODEL.imglift_S)')
parser.add_argument('--eta', type=float, default=1.0)
parser.add_argument('--tau', type=float, default=0.08, help='tau cho nhan r* = exp(-loi_m / tau), giong v10_rr_tau3d')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--no_overconf', action='store_true', help='khong ve nhom mau lifter sai nhung std nho')
parser.add_argument('--out_dir', type=str, default='output/vis_uncertainty')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
MODE = 'B' if args.student_ckpt else 'A'
if MODE == 'A':
    assert args.ckpt, 'che do A can --ckpt (checkpoint lifter); che do B can --student_ckpt'

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.pw3d_test_gt2d = True          # tra GT 2D mesh de ve (khong doi dau vao)
assert cfg.DATASET.pw3d_2d_source == 'openpose', 'Benchmark: 2D 3DPW = OpenPose / HHRNet (pw3d_2d_source openpose)'

import __init_path  # noqa: F401
from utils.jotr_dataset import get_test_dataset
from utils.img_lifter_tools import pa_errors

SKEL = ((0, 7), (7, 8), (8, 9), (9, 10), (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16),
        (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6))
JNAME = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
         'LShoul', 'LElbow', 'LWrist', 'RShoul', 'RElbow', 'RWrist')
STD_VMAX = 80.0                           # mm, thang mau std o o [1]


# ---------------------------------------------------------------------------------------------------------
# Nap mo hinh
# ---------------------------------------------------------------------------------------------------------
def build_A(dev):
    from utils.img_lifter_tools import load_img_lifter, load_frozen_refiner
    lifter, ck = load_img_lifter(args.ckpt, dev)
    refiner = load_frozen_refiner(ck['refiner_ckpt'], dev)
    lifter.eval()
    return {'mode': 'A', 'lifter': lifter, 'refiner': refiner}


def build_B(dev):
    from models.ARTS import get_model
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    assert hasattr(model.smpl_model, 'stage1'), 'che do B chi ho tro SF (sf_e2e True): can smpl_model.stage1'
    ck = torch.load(args.student_ckpt, map_location='cpu', weights_only=False)
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> nap {args.student_ckpt} (epoch {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)} key')
    if missing:
        print(f'     thieu (vai key dau): {missing[:5]}')
    model.eval()
    cap = {}

    def hook(mod, hargs, out):                       # stage1(op_xy, op_mask, lift, hyp, ref_xy, ref_logb, cam_j, ...)
        cap['lift'], cap['hyp'], cap['ref_xy'], cap['aux'] = hargs[2].detach(), hargs[3].detach(), hargs[4].detach(), out[2]

    model.smpl_model.stage1.register_forward_hook(hook)
    return {'mode': 'B', 'model': model, 'cap': cap}


# ---------------------------------------------------------------------------------------------------------
# Chay mot batch -> lift (B,17,3), hyp (B,K,17,3), xy (B,17,2), extra {}
# ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_batch_A(M, img, joints, jm, cam, bi, dev):
    from models.img_lifter import ImgLifter, aggregate
    from utils.img_lifter_tools import refiner_inputs, lifter_det
    lifter = M['lifter']
    nc = int(getattr(lifter, 'num_ctx', 0))
    xy, log_b, f8, fj = refiner_inputs(M['refiner'], img, joints[..., :2], jm, 17 + nc)
    cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(jm, nc), cam)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(args.seed) + bi)
    hyp = lifter.sample(cond7, fj, f8, K=args.K, S=args.S, eta=args.eta, generator=gen)
    pose = aggregate(hyp, xy, log_b, 'mean')
    lift = pose - pose[:, 0:1]
    hyp = hyp - hyp[:, :, 0:1]
    return lift, hyp, xy[:, :17], {}


@torch.no_grad()
def run_batch_B(M, img, joints, jm, cam, bi, dev):
    cap = M['cap']
    cap.clear()
    out = M['model'](img, joints, is_train=False, joints_mask=jm, cam_bbox=cam)
    jre = cap['aux']['jre_pred'].float()
    extra = {'r3d': jre[..., 0], 'r2d': jre[..., 1], 'j3d_init': out['sf_j3d_init'].float(),
             'ctx': out['ctx_3d'].float()}
    return cap['lift'].float(), cap['hyp'].float(), cap['ref_xy'].float()[:, :17], extra


# ---------------------------------------------------------------------------------------------------------
# Chay mot tap
# ---------------------------------------------------------------------------------------------------------
def rel(p):
    return p - p[:, 0:1]


@torch.no_grad()
def run_set(name, M, dev):
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(rng.choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers)
    hm = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], dtype=torch.float32, device=dev)
    acc = {}

    def put(k, v):
        acc.setdefault(k, []).append(v.detach().float().cpu().numpy())

    run_batch = run_batch_A if M['mode'] == 'A' else run_batch_B
    for bi, (inputs, targets, meta) in enumerate(loader):
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        joints = inputs['joints'].to(dev).float()
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
        cam = inputs['cam_bbox'].to(dev).float()
        gt = rel(torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float()))
        lift, hyp, xy, extra = run_batch(M, img, joints, jm, cam, bi, dev)
        if 'orig_joint_img' in targets:                                              # can pw3d_test_gt2d True
            g2 = targets['orig_joint_img'].to(dev).float()[..., :2] / hm * 2 - 1
            gin = meta['orig_joint_trunc'].to(dev).float().reshape(B, 17)
        else:                                                                        # khong co GT 2D: khong ve x trang
            g2, gin = torch.zeros(B, 17, 2, device=dev), torch.zeros(B, 17, device=dev)
        put('lift', lift); put('hyp', hyp); put('gt', gt); put('xy', xy); put('jm', jm); put('g2', g2); put('gin', gin)
        put('conf', joints[..., 2] if joints.shape[-1] >= 3 else jm)
        put('pa', pa_errors(lift, gt))
        for k, v in extra.items():
            put(k, rel(v) if v.dim() == 3 and v.shape[-1] == 3 else v)
    r = {k: np.concatenate(v) for k, v in acc.items()}
    r['ds'], r['idx'], r['name'] = ds, idx, name
    # --- dai luong dan xuat (mm) ---
    r['err'] = np.linalg.norm(r['lift'] - r['gt'], axis=-1) * 1000                  # (N, 17) loi lift
    r['mpjpe'] = r['err'].mean(1)
    r['std_xyz'] = r['hyp'].std(axis=1) * 1000                                       # (N, 17, 3) mm
    r['std_n'] = np.linalg.norm(r['std_xyz'], axis=-1)                               # (N, 17)
    r['rstar'] = np.exp(-(r['err'] / 1000.0) / args.tau)                             # nhan r* tu GT
    if 'j3d_init' in r:
        r['err_init'] = np.linalg.norm(r['j3d_init'] - r['gt'], axis=-1) * 1000
        r['err_ctx'] = np.linalg.norm(r['ctx'] - r['gt'], axis=-1) * 1000
    print(f'[{name}] {len(idx)} mau | MPJPE17 lift {r["mpjpe"].mean():.2f} | PA {r["pa"].mean():.2f}'
          + (f' | j3d_init {r["err_init"].mean():.2f} | ctx {r["err_ctx"].mean():.2f}' if 'j3d_init' in r else ''))
    return r


def spearman(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    ra, rb = np.argsort(np.argsort(a)).astype(np.float64), np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def set_stats(r):
    med = float(np.median(r['std_n']))
    big = r['err'] > 50.0
    s = {'n': int(len(r['idx'])), 'mpjpe17_lift': float(r['mpjpe'].mean()), 'pa17_lift': float(r['pa'].mean()),
         'std_mm_mean': float(r['std_n'].mean()), 'std_mm_median': med,
         'spearman_std_err': spearman(r['std_n'], r['err']),
         'frac_joint_err_gt50mm': float(big.mean()),
         'frac_big_err_with_std_below_median': float((big & (r['std_n'] < med)).sum() / max(big.sum(), 1))}
    if 'r3d' in r:
        s.update({'r3d_mean': float(r['r3d'].mean()), 'rstar_mean': float(r['rstar'].mean()),
                  'spearman_r3d_rstar': spearman(r['r3d'], r['rstar']),
                  'spearman_r3d_err': spearman(r['r3d'], r['err']),
                  'mpjpe17_j3d_init': float(r['err_init'].mean()), 'mpjpe17_ctx': float(r['err_ctx'].mean())})
    return s


# ---------------------------------------------------------------------------------------------------------
# Ve
# ---------------------------------------------------------------------------------------------------------
def get_crop(ds, i):
    inputs, _, _ = ds[int(i)]
    img = inputs['img']
    img = img.numpy() if torch.is_tensor(img) else np.asarray(img)
    return np.clip(img.transpose(1, 2, 0), 0, 1)


def to_plot(p):
    return p[..., 0], p[..., 2], -p[..., 1]


def draw_2d(ax, img, xy, std_n, jm, g2, gin):
    ax.imshow(img)
    px, gp = (xy + 1) * 128.0, (g2 + 1) * 128.0
    cmap = plt.get_cmap('RdYlGn_r')
    for (a, b) in SKEL:
        ax.plot(px[[a, b], 0], px[[a, b], 1], color='yellow', lw=0.8)
    for j in range(17):
        if gin[j] > 0:
            ax.scatter(gp[j, 0], gp[j, 1], marker='x', color='white', s=18, lw=1)
        ax.scatter(px[j, 0], px[j, 1], color=cmap(min(std_n[j] / STD_VMAX, 1.0)), s=26, zorder=3)
        if jm[j] <= 0:
            ax.scatter(px[j, 0], px[j, 1], facecolors='none', edgecolors='black', s=80, lw=1.5, zorder=4)
    ax.set_xlim(0, 256); ax.set_ylim(256, 0)
    ax.axis('off')


def draw_3d(ax, gt, mean, hyp, std_n, elev, azim, title):
    for h in hyp:
        for (a, b) in SKEL:
            X, Y, Z = to_plot(h[[a, b]])
            ax.plot(X, Y, Z, color='tab:blue', lw=0.6, alpha=0.35)
    for (a, b) in SKEL:
        for p, c in ((gt, 'tab:green'), (mean, 'tab:red')):
            X, Y, Z = to_plot(p[[a, b]])
            ax.plot(X, Y, Z, color=c, lw=2)
    X, Y, Z = to_plot(mean)
    ax.scatter(X, Y, Z, color='tab:red', s=6 + 1.5 * std_n)                          # to = phan van
    X, Y, Z = to_plot(gt)
    ax.scatter(X, Y, Z, color='tab:green', s=8)
    allp = np.concatenate([gt, mean, hyp.reshape(-1, 3)], 0)
    X, Y, Z = to_plot(allp)
    c = np.array([X.mean(), Y.mean(), Z.mean()])
    rr = max(np.ptp(X), np.ptp(Y), np.ptp(Z)) / 2 + 0.05
    ax.set_xlim(c[0] - rr, c[0] + rr); ax.set_ylim(c[1] - rr, c[1] + rr); ax.set_zlim(c[2] - rr, c[2] + rr)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel('x'); ax.set_ylabel('z (sau)'); ax.set_zlabel('-y')
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=8)


def draw_bars(ax, r, k):
    x = np.arange(17)
    series = [('std', r['std_n'][k], 'tab:orange'), ('loi lift', r['err'][k], 'tab:red')]
    if 'err_init' in r:
        series += [('loi j3d_init', r['err_init'][k], 'tab:purple'), ('loi ctx', r['err_ctx'][k], 'tab:blue')]
    w = 0.8 / len(series)
    for i, (lb, v, c) in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * w, v, width=w, label=lb, color=c)
    ax.set_xticks(x); ax.set_xticklabels(JNAME, rotation=70, fontsize=6)
    ax.set_ylabel('mm', fontsize=7); ax.tick_params(labelsize=6)
    ax2 = ax.twinx()
    ax2.plot(x, r['rstar'][k], 'k--', marker='o', ms=3, lw=1, label='r* (nhan tu GT)')
    if 'r3d' in r:
        ax2.plot(x, r['r3d'][k], color='tab:green', marker='s', ms=3, lw=1.2, label='r3D du doan')
    ax2.set_ylim(0, 1.02); ax2.tick_params(labelsize=6)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, loc='upper right')


def make_figure(r, sel, tag, path):
    n = len(sel)
    fig = plt.figure(figsize=(19, 4.2 * n))
    for row, k in enumerate(sel):
        i = r['idx'][k]
        img = get_crop(r['ds'], i)
        jm = r['jm'][k]
        rho = spearman(r['std_n'][k], r['err'][k])
        title = (f'{r["name"]} #{i} | MPJPE17 {r["mpjpe"][k]:.1f} PA {r["pa"][k]:.1f} mm | std TB {r["std_n"][k].mean():.0f} mm | '
                 f'rho(std, loi) {rho:.2f} | thieu {int((jm <= 0).sum())}/17')
        ax = fig.add_subplot(n, 4, row * 4 + 1)
        draw_2d(ax, img, r['xy'][k], r['std_n'][k], jm, r['g2'][k], r['gin'][k])
        ax.set_title(title + '\nmau = std (xanh chac, do phan van) | vong den = detector thieu | x = GT 2D', fontsize=7)
        ax = fig.add_subplot(n, 4, row * 4 + 2, projection='3d')
        draw_3d(ax, r['gt'][k], r['lift'][k], r['hyp'][k], r['std_n'][k], 10, -90, 'goc camera | GT xanh la, mean do, gia thuyet xanh nhat')
        ax = fig.add_subplot(n, 4, row * 4 + 3, projection='3d')
        draw_3d(ax, r['gt'][k], r['lift'][k], r['hyp'][k], r['std_n'][k], 15, -20, 'goc ben canh (thay do sau)')
        ax = fig.add_subplot(n, 4, row * 4 + 4)
        draw_bars(ax, r, k)
    fig.suptitle(f'{r["name"]} - {tag} ({n} mau) | che do {MODE}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.995))
    fig.savefig(path, dpi=65)
    plt.close(fig)
    print('luu', path)


def main():
    dev = torch.device('cuda')
    M = build_A(dev) if MODE == 'A' else build_B(dev)
    os.makedirs(args.out_dir, exist_ok=True)
    all_stats = {}
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        r = run_set(name, M, dev)
        st = set_stats(r)
        all_stats[name] = st
        print('   ' + ' | '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in st.items()))
        n = min(args.num, len(r['idx']))
        rng = np.random.RandomState(args.seed + 1)
        make_figure(r, rng.choice(len(r['idx']), n, replace=False), 'ngau nhien', os.path.join(args.out_dir, f'{name}_random.jpg'))
        make_figure(r, np.argsort(-r['mpjpe'])[:n], 'MPJPE17 cao nhat', os.path.join(args.out_dir, f'{name}_worst.jpg'))
        if not args.no_overconf:
            ms = r['std_n'].mean(1)
            cand = np.where(ms <= np.median(ms))[0]
            sel = cand[np.argsort(-r['mpjpe'][cand])[:n]]
            make_figure(r, sel, 'lifter sai nhieu nhung std nho (nua duoi theo std TB)', os.path.join(args.out_dir, f'{name}_overconf.jpg'))
    with open(os.path.join(args.out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'mode': MODE, 'args': vars(args), 'stats': all_stats}, f, indent=2, ensure_ascii=False)
    print('===> luu', os.path.join(args.out_dir, 'stats.json'))


if __name__ == '__main__':
    main()
