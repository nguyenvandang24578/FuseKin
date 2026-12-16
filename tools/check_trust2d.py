"""
tools/check_trust2d.py -- (2026-12-17, nguoi dung duyet; experiment.md §117) Kiem tra re cho y tuong "lifter co dieu kien
muc nhieu 2D (sigma)": o nhung khop ma 2D OpenPose DA CHINH XAC, mot lifter "tin 2D" co tot hon lifter "nghi ngo 2D" khong?
KHONG train, KHONG sua mo hinh.

  A = teacher (train voi GT 2D, khong nhieu): img_lifter_dense48_markov_no3dpw_ftref_teacher_gt2d -> che do "tin 2D".
  B = doi chung CUNG phien ban (train voi GT + PoseFix 1.0 + train_xy_noise 0.5 + bo khop 0.1):
      img_lifter_dense48_markov_no3dpw_ftref -> che do "nghi ngo 2D".
  Ca hai nhan DUNG 2D OpenPose / HHRNet (ep cfg.DATASET.input_2d_gt = False), moi lifter dung Refiner cua chinh no
  (ck['refiner_ckpt']), cung K / S / seed, gop 'mean' nhu eval_img_lifter.py.
  Chia khop theo loi 2D dau vao so voi GT 2D mesh (px crop 256): detector sot | < 5 | 5-10 | 10-20 | > 20 px.
  Bao MPJPE17 tung nhom khop (mm) cho A, B; MPJPE17 / PA ca nguoi; va TRON oracle: khop co loi 2D < nguong lay A, con
  lai lay B (chon bang GT 2D -> MUC TRAN cua mot lifter sigma biet chinh xac khop nao tot).
  Han che: A chua tung thay 2D sai -> khop sai trong cung nguoi co the keo lech ca khop tot -> co the DANH GIA THAP loi ich.

Chay (tu goc repo, server FuseKin) — 2 lan RIENG (moi lan 1 lifter, luu du doan) roi GHEP (khong can GPU):
  python tools/check_trust2d.py --cfg ./config/train_img_lifter_dense48_markov_no3dpw_ftref.yaml --tag A \
    --ckpt ./experiment/img_lifter_dense48_markov_no3dpw_ftref_teacher_gt2d/checkpoint/last.pth.tar --sets 3dpw,3dpw-oc,3dpw-crowd --gpu 0
  python tools/check_trust2d.py --cfg ./config/train_img_lifter_dense48_markov_no3dpw_ftref.yaml --tag B \
    --ckpt ./experiment/img_lifter_dense48_markov_no3dpw_ftref/checkpoint/last.pth.tar --sets 3dpw,3dpw-oc,3dpw-crowd --gpu 0
  python tools/check_trust2d.py --cfg ./config/train_img_lifter_dense48_markov_no3dpw_ftref.yaml --combine --sets 3dpw,3dpw-oc,3dpw-crowd
  (cung --sets / --max_samples / --seed / --out o ca 3 lenh -> cung mau, cung thu tu)
"""
import os
import sys
sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')
# gioi han so luong CPU (may aarch64 / OpenBLAS) -- phai dat TRUOC khi import numpy / torch
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'  # cho Apple Accelerate / vecLib
os.environ['NUMEXPR_NUM_THREADS'] = '1'
import argparse
import json

p = argparse.ArgumentParser()
p.add_argument('--cfg', required=True, help='YAML lifter doi chung (OpenPose); input_2d_gt bi ep False')
p.add_argument('--ckpt', default='', help='checkpoint lifter cua lan chay nay (A = teacher GT 2D, B = ftref)')
p.add_argument('--tag', default='', choices=['', 'A', 'B'], help='A = tin 2D, B = nghi ngo 2D')
p.add_argument('--combine', action='store_true', help='ghep <out>/<tap>_A.npz va _B.npz (khong chay mo hinh)')
p.add_argument('--sets', default='3dpw,3dpw-oc,3dpw-crowd')
p.add_argument('--ocpc_mode', default='all', choices=['all', 'test'])
p.add_argument('--K', type=int, default=10)
p.add_argument('--S', type=int, default=4)
p.add_argument('--max_samples', type=int, default=3000, help='0 = toan bo tap')
p.add_argument('--batch_size', type=int, default=32)
p.add_argument('--thr', type=str, default='5,10', help='nguong px cho tron oracle')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', default='output/check_trust2d')
p.add_argument('--gpu', default='0')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.input_2d_gt = False             # BAT BUOC: dau vao la OpenPose / HHRNet, khong phai GT 2D
cfg.DATASET.pw3d_test_gt2d = True           # tra GT 2D mesh de chia khop theo loi 2D (khong doi dau vao)
assert cfg.DATASET.pw3d_2d_source == 'openpose', 'can pw3d_2d_source openpose'
import __init_path  # noqa: F401,E402
from utils.jotr_dataset import get_test_dataset  # noqa: E402
from utils.img_lifter_tools import (load_img_lifter, load_frozen_refiner, refiner_inputs, lifter_det,  # noqa: E402
                                    pa_errors)
from models.img_lifter import ImgLifter, aggregate  # noqa: E402

BINS = (('sot', None, None), ('<5px', 0.0, 5.0), ('5-10px', 5.0, 10.0), ('10-20px', 10.0, 20.0), ('>20px', 20.0, 1e9))


def load_pair(path, dev):
    lifter, ck = load_img_lifter(path, dev)
    refiner = load_frozen_refiner(ck['refiner_ckpt'], dev)
    print(f'  -> {path}: epoch {ck.get("epoch")}, refiner {ck.get("refiner_ckpt")}, arch {ck.get("imglift_arch")}')
    lifter.eval()
    return lifter, refiner, ck


@torch.no_grad()
def predict(lifter, refiner, img, j2, jm, cam, gen_seed):
    nc = int(getattr(lifter, 'num_ctx', 0))
    xy, log_b, f8, fj = refiner_inputs(refiner, img, j2, jm, 17 + nc)
    cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(jm, nc), cam)
    gen = torch.Generator(device=img.device)
    gen.manual_seed(gen_seed)
    hyp = lifter.sample(cond7, fj, f8, K=args.K, S=args.S, eta=1.0, generator=gen)
    pose = aggregate(hyp, xy, log_b, 'mean')
    return pose - pose[:, 0:1]


def subset_loader(name):
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = np.asarray(ds.h36m_joint_regressor, dtype=np.float32)
    n_all = len(ds)
    idx = np.arange(n_all)
    if args.max_samples and args.max_samples < n_all:
        idx = np.sort(np.random.RandomState(args.seed).choice(n_all, args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers)
    return loader, reg, idx


def run_one(dev):
    """Chay 1 lifter, luu <out>/<tap>_<tag>.npz: idx, pred (N,17,3) m, gt (N,17,3) m, e2d (N,17) px, jm (N,17)."""
    assert args.ckpt and args.tag, 'can --ckpt va --tag A|B (hoac --combine)'
    print(f'===> lifter {args.tag}')
    lf, rf, ck = load_pair(args.ckpt, dev)
    hm = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], dtype=torch.float32, device=dev)
    for name in [x.strip() for x in args.sets.split(',') if x.strip()]:
        loader, reg_np, idx = subset_loader(name)
        reg = torch.as_tensor(reg_np, device=dev)
        P, G, E2, JM = [], [], [], []
        for bi, (inputs, targets, meta) in enumerate(loader):
            if 'orig_joint_img' not in targets:
                raise SystemExit(f'[check_trust2d] {name}: dataset khong tra GT 2D (orig_joint_img) -> bo tap nay khoi --sets')
            img = inputs['img'].to(dev).float()
            B = img.shape[0]
            j2 = inputs['joints'].to(dev).float()[..., :2]
            jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
            cam = inputs['cam_bbox'].to(dev).float()
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
            gt17 = gt17 - gt17[:, 0:1]
            g2 = targets['orig_joint_img'].to(dev).float()[..., :2] / hm * 2 - 1           # GT 2D, [-1, 1]
            P.append(predict(lf, rf, img, j2, jm, cam, args.seed + bi).cpu().numpy())
            G.append(gt17.cpu().numpy())
            E2.append((torch.norm(j2 - g2, dim=-1) * 128.0).cpu().numpy())                # px crop 256
            JM.append(jm.cpu().numpy())
        path = os.path.join(args.out, f'{name}_{args.tag}.npz')
        np.savez_compressed(path, idx=idx, pred=np.concatenate(P), gt=np.concatenate(G), e2d=np.concatenate(E2),
                            jm=np.concatenate(JM), ckpt=args.ckpt, epoch=str(ck.get('epoch')))
        print(f'  luu {path} ({len(idx)} mau)')


def pa_np(pred, gt):
    return pa_errors(torch.as_tensor(pred), torch.as_tensor(gt)).numpy()


def combine():
    thr = [float(t) for t in args.thr.split(',') if t.strip()]
    lines, summary = [], {}
    for name in [x.strip() for x in args.sets.split(',') if x.strip()]:
        za = np.load(os.path.join(args.out, f'{name}_A.npz'))
        zb = np.load(os.path.join(args.out, f'{name}_B.npz'))
        assert np.array_equal(za['idx'], zb['idx']), f'{name}: A va B khac mau (doi --max_samples / --seed?)'
        # A va B co the chay o 2 server khac nhau -> kiem tra du lieu trung (GT 3D, loi 2D OpenPose, mask detector)
        dg = float(np.abs(za['gt'] - zb['gt']).max()) * 1000
        de = float(np.abs(za['e2d'] - zb['e2d']).max())
        dm = float(np.abs(za['jm'] - zb['jm']).max())
        print(f'  [{name}] lech du lieu A vs B: GT 3D max {dg:.3f} mm | loi 2D max {de:.3f} px | mask max {dm:.0f}')
        assert dg < 1.0 and de < 0.5 and dm == 0, f'{name}: du lieu 2 server KHAC nhau -> ket qua khong so duoc'
        gt, e2d_all, jm_all = za['gt'], za['e2d'], za['jm']
        pa_, pb_ = za['pred'], zb['pred']
        ea, eb = np.linalg.norm(pa_ - gt, axis=-1) * 1000, np.linalg.norm(pb_ - gt, axis=-1) * 1000
        ev = np.ones(17, bool); ev[0] = False                                              # bo Pelvis (loi 0)
        a, b, e2d, jm = ea[:, ev], eb[:, ev], e2d_all[:, ev], jm_all[:, ev]
        PA_A, PA_B = pa_np(pa_, gt).mean(), pa_np(pb_, gt).mean()
        lines.append(f'=== {name}: {len(gt)} mau (A = tin 2D, ep {za["epoch"]}; B = nghi ngo 2D, ep {zb["epoch"]}; '
                     f'MPJPE17 mm, bo Pelvis) ===')
        lines.append(f'ca nguoi: A {a.mean():.2f} / PA {PA_A:.2f} | B {b.mean():.2f} / PA {PA_B:.2f}')
        res = {'A': float(a.mean()), 'B': float(b.mean()), 'PA_A': float(PA_A), 'PA_B': float(PA_B), 'bins': {}, 'mix': {}}
        lines.append(f'{"nhom khop (loi 2D OpenPose)":28s} | {"ti le":>6s} | {"A":>7s} | {"B":>7s} | {"A - B":>7s}')
        for bn, lo, hi in BINS:
            sel = (jm <= 0) if lo is None else ((jm > 0) & (e2d >= lo) & (e2d < hi))
            if not sel.any():
                continue
            ra_, rb_ = float(a[sel].mean()), float(b[sel].mean())
            res['bins'][bn] = {'ti_le': float(sel.mean()), 'A': ra_, 'B': rb_}
            lines.append(f'{bn:28s} | {sel.mean() * 100:5.1f}% | {ra_:7.2f} | {rb_:7.2f} | {ra_ - rb_:+7.2f}')
        for t in thr:
            good = ((jm_all > 0) & (e2d_all < t))[..., None]
            mix = np.where(good, pa_, pb_)
            mix = mix - mix[:, 0:1]
            me = (np.linalg.norm(mix - gt, axis=-1) * 1000)[:, ev].mean()
            mp = pa_np(mix, gt).mean()
            res['mix'][f'{t:g}px'] = {'mpjpe': float(me), 'pa': float(mp)}
            lines.append(f'tron oracle (2D < {t:g} px lay A, con lai B): {me:.2f} / PA {mp:.2f}  '
                         f'(so B: {me - res["B"]:+.2f} / PA {mp - res["PA_B"]:+.2f})')
        lines.append('')
        summary[name] = res
    print('\n'.join(lines))
    with open(os.path.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    with open(os.path.join(args.out, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'stats': summary}, f, indent=2, ensure_ascii=False)
    print('===> luu', args.out)


def main():
    os.makedirs(args.out, exist_ok=True)
    if args.combine:
        combine()
    else:
        run_one(torch.device('cuda'))


if __name__ == '__main__':
    main()
