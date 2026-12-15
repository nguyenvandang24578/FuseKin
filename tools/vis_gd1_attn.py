"""
tools/vis_gd1_attn.py -- (2026-12-16, nguoi dung duyet; experiment.md §114) GD1 (SkeletonFirst, sf_gcn_mode 'plain') co CHAN
duoc khop xau truyen tin khong? KHONG train, KHONG sua mo hinh (hook GD1 lay aux['w3d'], aux['lift_used']).

  Trong che do 'plain', trong so truyen tin la CONG THUC CO DINH (khong hoc):
      W[j, i] = A[j, i] * w_i / (sum_k A[j, k] * w_k + 1e-3)       (i gui -> j nhan; A = 16 xuong + 6 cap doi xung)
      tin nhan duoc con nhan (1 + (1 - w_j))                        (khop yeu duoc do nhieu hon)
  voi w = r3D du doan (GD1). So voi:
      khong chan : W_u[j, i] = A[j, i] / sum_k A[j, k]
      ly tuong   : thay w bang nhan that r3D* = exp(-loi lifter / v10_rr_tau3d)
  "Khop xau" = loi lifter > --bad_mm (mac dinh 100 mm).

  report.txt:
    1. Ti le tin den tu khop XAU (tren cac khop nhan co it nhat 1 hang xom xau): khong chan / mo hinh / ly tuong.
    2. He so khuech dai W / W_u cho khop gui xau va tot, tach theo loai canh (cha -> con, con -> cha, doi xung).
    3. He so do (1 + (1 - w_j)) TB cho khop nhan xau / tot (mo hinh / ly tuong).
    4. Hieu qua that: TB (loi j3d_init - loi lifter) theo (khop nhan xau / tot) x (> 50% tin tu hang xom xau hay khong).
  Hinh: gd1_W_<tap>.png (17x17 TB: khong chan / mo hinh / ly tuong), gd1_block.png (cot ti le tin xau theo tap),
        gd1_samples_<tap>_<nhom>.jpg (anh crop | mui ten truyen tin theo mo hinh | theo ly tuong; khop to mau theo loi that).

Chay (tu goc repo):
  python tools/vis_gd1_attn.py --cfg ./config/train_sf_jotrsup_fix_no3dpw256k_128k_pseudoskel.yml \
    --ckpt ./experiment/sf_jotrsup_fix_no3dpw256k_128k_pseudoskel/checkpoint/last.pth.tar \
    --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --train_sets Human36M --gpu 0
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

parser = argparse.ArgumentParser(description='GD1 co chan khop xau truyen tin khong')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--train_sets', type=str, default='')
parser.add_argument('--ocpc_mode', type=str, default='test', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=600)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--bad_mm', type=float, default=100.0)
parser.add_argument('--num', type=int, default=4, help='so mau moi nhom anh')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out_dir', type=str, default='output/vis_gd1_attn')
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
from models.img_lifter import H36M_BONES

JN = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
      'LShoul', 'LElbow', 'LWrist', 'RShoul', 'RElbow', 'RWrist')
TAU = float(cfg.MODEL.get('v10_rr_tau3d', 0.08))
LOG = []


def log(s=''):
    print(s)
    LOG.append(s)


def weights(A, w):
    """A (17, 17), w (N, 17) -> W (N, 17 nhan, 17 gui) nhu GCN 'plain' cua SkeletonFirst."""
    num = A[None] * w[:, None, :]
    return num / (num.sum(-1, keepdims=True) + 1e-3)


def edge_types(A):
    """E[j, i]: 1 = i la CHA cua j (cha -> con), 2 = i la CON cua j (con -> cha), 3 = doi xung, 0 = khong noi."""
    E = np.zeros((17, 17), int)
    for p, c in H36M_BONES:
        E[c, p] = 1
        E[p, c] = 2
    E[(A > 0) & (E == 0)] = 3
    return E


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
    h = sm.stage1.register_forward_hook(lambda m, a, o: cap.__setitem__('o', o))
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
            j3d_init, _, aux = cap['o']
            w = aux['w3d'].float()[..., 0]                                            # (B, 17) = keep3d * r3D
            lift = aux['lift_used'].float()
            lift = lift - lift[:, root:root + 1]
            ji = j3d_init.float() - j3d_init.float()[:, root:root + 1]
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt17 = gt17 - gt17[:, root:root + 1]
            e = torch.norm(lift - gt17, dim=-1)                                       # met
            ei = torch.norm(ji - gt17, dim=-1)
            for k, t in (('w', w), ('e', e * 1000), ('ei', ei * 1000), ('lift', lift)):
                D[k].append(t[vm].cpu().numpy())
            D['xy'].append(inputs['joints'][..., :2].float()[vm.cpu()].numpy())
            im = (inputs['img'][vm.cpu()].float().clamp(0, 1) * 255)
            D['img'].append(torch.nn.functional.interpolate(im, size=(128, 128), mode='bilinear',
                                                            align_corners=False).to(torch.uint8).permute(0, 2, 3, 1).numpy())
    finally:
        h.remove()
    A = sm.stage1.adj.float().cpu().numpy()
    return {k: np.concatenate(v) for k, v in D.items()}, A


def analyse(name, R, A):
    w, e, ei = R['w'], R['e'], R['ei']
    tgt = np.exp(-e / 1000.0 / TAU)
    bad = e > args.bad_mm
    bad[:, 0] = False                                                                 # Pelvis loi 0 sau tru goc
    good = ~bad
    good[:, 0] = False                                                                # Pelvis khong tinh vao nhom nao
    Wm, Wo = weights(A, w), weights(A, tgt)
    Wu = np.broadcast_to(A / A.sum(1, keepdims=True), Wm.shape)
    E = edge_types(A)
    log(f'=== {name}: {len(w)} mau | khop xau (loi lifter > {args.bad_mm:.0f} mm, bo Pelvis): {bad[:, 1:].mean() * 100:.1f}% '
        f'| TB r3D khop xau {w[bad].mean():.3f} / tot {w[good].mean():.3f} '
        f'| nhan that {tgt[bad].mean():.3f} / {tgt[good].mean():.3f} ===')
    # 1) ti le tin den tu khop xau
    hasbad = (Wu * bad[:, None, :]).sum(-1) > 0                                       # (N, 17) khop nhan co hang xom xau
    sh = {k: float(((W * bad[:, None, :]).sum(-1))[hasbad].mean()) for k, W in (('khong_chan', Wu), ('mo_hinh', Wm), ('ly_tuong', Wo))}
    log(f'1) Ti le tin tu khop XAU (khop nhan co >= 1 hang xom xau, n {int(hasbad.sum())}): khong chan {sh["khong_chan"]:.3f} | '
        f'mo hinh {sh["mo_hinh"]:.3f} | ly tuong {sh["ly_tuong"]:.3f}  -> mo hinh chan duoc '
        f'{(1 - sh["mo_hinh"] / max(sh["khong_chan"], 1e-9)) * 100:.0f}% (ly tuong {(1 - sh["ly_tuong"] / max(sh["khong_chan"], 1e-9)) * 100:.0f}%)')
    # 2) he so khuech dai theo loai canh
    log('2) He so khuech dai W / W_khong_chan (TB tren canh), khop gui XAU vs TOT (< 1 = bi giam tieng):')
    amp = {}
    for t, tn in ((1, 'cha -> con'), (2, 'con -> cha'), (3, 'doi xung'), (-1, 'tat ca')):
        msk = (E > 0) if t < 0 else (E == t)
        mk = np.broadcast_to(msk[None], Wm.shape)
        sb = mk & np.broadcast_to(bad[:, None, :], Wm.shape)
        sg = mk & np.broadcast_to(good[:, None, :], Wm.shape)
        rm = Wm / np.maximum(Wu, 1e-9)
        ro = Wo / np.maximum(Wu, 1e-9)
        amp[tn] = {'mo_hinh_xau': float(rm[sb].mean()), 'mo_hinh_tot': float(rm[sg].mean()),
                   'ly_tuong_xau': float(ro[sb].mean()), 'ly_tuong_tot': float(ro[sg].mean())}
        a = amp[tn]
        log(f'   {tn:11s}: mo hinh xau {a["mo_hinh_xau"]:.2f} / tot {a["mo_hinh_tot"]:.2f} | '
            f'ly tuong xau {a["ly_tuong_xau"]:.2f} / tot {a["ly_tuong_tot"]:.2f}')
    # 3) he so do khop nhan
    bm, bo = 1 + (1 - w), 1 + (1 - tgt)
    log(f'3) He so do (1 + (1 - w)) khop nhan XAU / TOT: mo hinh {bm[bad].mean():.2f} / {bm[good].mean():.2f} | '
        f'ly tuong {bo[bad].mean():.2f} / {bo[good].mean():.2f}')
    # 4) hieu qua that
    d = ei - e
    nb = (Wu * bad[:, None, :]).sum(-1) > 0.5
    log('4) TB (loi j3d_init - loi lifter) mm (- = GD1 sua tot hon), theo khop nhan x hang xom:')
    eff = {}
    for rl, rs in (('nhan xau', bad), ('nhan tot', good)):
        row = []
        for nl, ns in (('hang xom > 50% xau', nb), ('hang xom phan lon tot', ~nb)):
            s = rs & ns
            s[:, 0] = False
            v = float(d[s].mean()) if s.any() else float('nan')
            eff[f'{rl} | {nl}'] = (v, int(s.sum()))
            row.append(f'{nl}: {v:+6.1f} (n {int(s.sum())})')
        log(f'   {rl:8s}: ' + ' | '.join(row))
    log(f'   TB moi khop (bo Pelvis): {d[:, 1:].mean():+.2f} mm')
    log()
    return {'share_bad': sh, 'amp': amp, 'eff': eff, 'Wm': Wm.mean(0), 'Wo': Wo.mean(0), 'Wu': Wu.mean(0),
            'Wm_s': Wm, 'Wo_s': Wo, 'bad': bad}


def fig_W(name, S):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, k, t in zip(axes, ('Wu', 'Wm', 'Wo'), ('khong chan (chi theo A)', 'mo hinh (r3D du doan)', 'ly tuong (nhan that)')):
        im = ax.imshow(S[k], vmin=0, vmax=1, cmap='Greys')
        ax.set_xticks(range(17)); ax.set_xticklabels(JN, rotation=90, fontsize=7)
        ax.set_yticks(range(17)); ax.set_yticklabels(JN, fontsize=7)
        ax.set_xlabel('khop GUI'); ax.set_ylabel('khop NHAN')
        ax.set_title(t, fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.7)
    fig.suptitle(f'{name}: trong so truyen tin GD1 (TB tren mau)')
    fig.savefig(os.path.join(args.out_dir, f'gd1_W_{name}.png'), dpi=100, bbox_inches='tight')
    plt.close(fig)


def fig_block(ST):
    names = list(ST)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(names)), 4))
    for k, (key, lab, c) in enumerate((('khong_chan', 'khong chan', '#bbbbbb'), ('mo_hinh', 'mo hinh', '#111111'),
                                       ('ly_tuong', 'ly tuong', '#e4002b'))):
        ax.bar(x + (k - 1) * 0.27, [ST[n]['share_bad'][key] for n in names], 0.27, label=lab, color=c)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel(f'ti le tin den tu khop xau (> {args.bad_mm:.0f} mm)')
    ax.legend(fontsize=8)
    ax.set_title('Thap hon = chan tot hon')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'gd1_block.png'), dpi=110)
    plt.close(fig)


def fig_samples(name, R, S, A):
    cmap = plt.get_cmap('RdYlGn_r')
    e = R['e']
    me = e[:, 1:].mean(1)
    rng = np.random.RandomState(args.seed + 1)
    n = min(args.num, len(me))
    mix = np.argsort(-(e[:, 1:].std(1)))[:n]                                          # vua khop tot vua khop xau
    groups = (('ngau_nhien', rng.choice(len(me), n, replace=False)), ('lifter_sai_nhat', np.argsort(-me)[:n]),
              ('tron_tot_xau', mix))
    pairs = [(j, i) for j in range(17) for i in range(17) if A[j, i] > 0]
    for tag, ids in groups:
        fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.4 * n), squeeze=False)
        for r_, s in enumerate(ids):
            P = R['lift'][s][:, :2]                                                   # nhin chinh dien (x, y xuong)
            ax = axes[r_, 0]
            ax.imshow(R['img'][s])
            pts = (R['xy'][s] + 1.0) / 2.0 * 128.0
            ax.scatter(pts[:, 0], pts[:, 1], c=cmap(np.clip(e[s] / 200.0, 0, 1)), s=22, edgecolors='black', linewidths=0.5)
            ax.set_title(f'crop | loi lifter TB {me[s]:.0f} mm', fontsize=7)
            ax.axis('off')
            for c_, key, lab in ((1, 'Wm_s', 'mo hinh (r3D)'), (2, 'Wo_s', 'ly tuong (nhan that)')):
                ax = axes[r_, c_]
                W = S[key][s]
                for j, i in pairs:
                    a, b = P[i], P[j]
                    off = np.array([-(b - a)[1], (b - a)[0]])
                    off = off / (np.linalg.norm(off) + 1e-9) * 0.012                  # 2 chieu le nhau
                    col = '#e4002b' if S['bad'][s, i] else '#555555'
                    ax.annotate('', xy=b + off, xytext=a + off,
                                arrowprops=dict(arrowstyle='-|>', color=col, lw=0.3 + 4.0 * W[j, i], alpha=0.85,
                                                shrinkA=4, shrinkB=4, mutation_scale=7))
                ax.scatter(P[:, 0], P[:, 1], c=cmap(np.clip(e[s] / 200.0, 0, 1)), s=40, edgecolors='black', zorder=3)
                for j in (3, 6, 13, 16):
                    ax.text(P[j, 0] + .02, P[j, 1], f'{e[s, j]:.0f}', fontsize=6)
                ax.set_aspect('equal'); ax.invert_yaxis(); ax.axis('off')
                ax.set_title(f'{lab}: mui ten do = khop gui xau, day = trong so lon', fontsize=7)
        fig.suptitle(f'{name} - {tag} | khop: xanh = lifter dung, do = sai (thang 0-200 mm); so = loi mm', fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f'gd1_samples_{name}_{tag}.jpg'), dpi=110)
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
    if getattr(model.smpl_model.stage1, 'gcn_mode', 'plain') != 'plain':
        raise SystemExit('[vis_gd1_attn] chi ho tro sf_gcn_mode plain (trong so theo cong thuc); kin_attn chua ho tro')
    log(f'ckpt {args.ckpt} | tau3d {TAU} | khop xau = loi lifter > {args.bad_mm:.0f} mm')
    log()
    ST = {}
    todo = [(s.strip(), False) for s in args.sets.split(',') if s.strip()]
    todo += [(s.strip(), True) for s in args.train_sets.split(',') if s.strip()]
    for name, tr in todo:
        key = f'TRAIN_{name}' if tr else name
        R, A = collect(name, model, dev, train=tr)
        S = analyse(key, R, A)
        fig_W(key, S)
        fig_samples(key, R, S, A)
        ST[key] = {k: S[k] for k in ('share_bad', 'amp', 'eff')}
        with open(os.path.join(args.out_dir, 'report.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(LOG))
    fig_block(ST)
    with open(os.path.join(args.out_dir, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'args': vars(args), 'stats': ST}, f, indent=2, ensure_ascii=False)
    print('===> luu', args.out_dir)


if __name__ == '__main__':
    main()
