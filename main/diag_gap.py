"""
main/diag_gap.py -- Khoang cach train - test cua Refiner2D va ImgLifter (CHI DOC, khong train).

Voi moi tap, mot luot chay Refiner roi ImgLifter (cung duong dan nhu eval_img_lifter, K / S nhu luc deploy) va bao:
  * loi dau vao detector (px)      : PoseFix (tap train) hay OpenPose / HHRNet (tap test) lech GT bao nhieu
  * loi 2D Refiner (px), b TB, ratio = loi / b, Spearman(log_b, loi)   <- ratio > 1 tren tap test ma ~ 1 tren tap train
                                                                         = Refiner qua tu tin tren du lieu moi
  * MPJPE17 / PA-MPJPE17 (mm) cua lifter (gop 'mean'), tach khop detector co / sot, ty le khop sot
Tap chia 3 nhom (mac dinh): DA THAY (train_list cua lifter), CHUA THAY CUNG MIEN (3dpw-train, OpenPose nhu test),
TEST. Luu y: tap train dung 2D GT + PoseFix + augmentation, tap test dung OpenPose -> khoang cach MPJPE gom CA lech
dau vao lan khac biet du lieu, khong chi overfit; ratio cua log_b va loi dau vao detector la hai so it bi nhieu hon.
Nhom train dung GT 3D tu mesh (MSCOCO / CrowdPose la 3D gia) nen MPJPE tren do khong phai loi that.
Muon do overfit sach: so sanh tap train va tap held-out CUNG bo du lieu (neu repo co get_test_dataset cho bo do).

Chay (tu goc repo):
  python main/diag_gap.py --cfg config/train_img_lifter_v2_no3dpw_256k_fixflip.yaml \
    --ckpt experiment/img_lifter_v2_no3dpw_256k_fixflip/checkpoint/best.pth.tar --max_samples 3000 --gpu 0
Ket qua: in bang + luu <cfg.output_dir>/diag_gap.json
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json

parser = argparse.ArgumentParser(description='Khoang cach train - test cua Refiner2D / ImgLifter')
parser.add_argument('--cfg', type=str, required=True, help='yml da dung de train ImgLifter')
parser.add_argument('--ckpt', type=str, required=True, help='checkpoint ImgLifter (best | last)')
parser.add_argument('--refiner_ckpt', type=str, default='', help='rong = refiner luu trong ckpt ImgLifter')
parser.add_argument('--seen_sets', type=str, default='Human36M,MuCo,MSCOCO,CrowdPose', help='tap TRAIN lifter da thay')
parser.add_argument('--unseen_train_sets', type=str, default='3dpw-train', help='tap TRAIN lifter CHUA thay, cung mien test')
parser.add_argument('--test_sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='all', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=3000, help='moi tap; 0 = toan bo')
parser.add_argument('--batch_size', type=int, default=0, help='0 = cfg.TEST.batch_size')
parser.add_argument('--K', type=int, default=5)
parser.add_argument('--S', type=int, default=2)
parser.add_argument('--eta', type=float, default=1.0)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.pw3d_test_gt2d = True

import __init_path  # noqa: F401
from models.img_lifter import ImgLifter, aggregate
from utils.img_lifter_tools import load_img_lifter, load_frozen_refiner, lifter_det, pa_errors
from utils import diag_tools as dt


@torch.no_grad()
def run_set(name, kind, lifter, refiner, dev):
    loader, reg, n_full, n_used = dt.make_loader(name, kind, args.max_samples, args.seed,
                                                 args.batch_size or cfg.TEST.batch_size, args.ocpc_mode)
    nc = int(getattr(lifter, 'num_ctx', 0))
    parts, ppc = [], 4.0
    mp, pa, e_miss, e_vis, n_miss, n_vis = [], [], 0.0, 0.0, 0, 0
    for bi, (inputs, targets, meta) in enumerate(loader):
        d = dt.unpack_batch(inputs, targets, meta, kind, reg, dev)
        if d is None:
            continue
        out, xy, log_b, f8, fj = dt.run_refiner(refiner, d, 17 + nc)
        if d['g2'] is not None:
            rec, ppc = dt.joint_records(out, d, decode=False)
            parts.append(rec)
        cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(d['jm'], nc), d['cam'])
        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed + bi)
        hyp = lifter.sample(cond7, fj, f8, K=args.K, S=args.S, eta=args.eta, generator=gen)
        pred = aggregate(hyp, xy, log_b, 'mean')
        ej = torch.norm(pred - d['gt17'], dim=-1) * 1000.0                 # (B,17) mm
        mp.append(ej.mean(-1).cpu().numpy())
        pa.append(pa_errors(pred, d['gt17']).cpu().numpy())
        miss = d['jm'] <= 0
        e_miss += float(ej[miss].sum()); n_miss += int(miss.sum())
        e_vis += float(ej[~miss].sum()); n_vis += int(miss.numel() - miss.sum())
    label = f'{name} [{kind}]'
    res = {'name': name, 'kind': kind, 'n_used': n_used, 'n_full': n_full}
    if mp:
        res['mpjpe17'] = float(np.concatenate(mp).mean())
        res['pa_mpjpe17'] = float(np.concatenate(pa).mean())
        res['mpjpe_miss'] = e_miss / max(n_miss, 1)
        res['mpjpe_vis'] = e_vis / max(n_vis, 1)
        res['miss_ratio'] = n_miss / max(n_miss + n_vis, 1)
    R = dt.cat_records(parts)
    if R:
        det = R['det'].astype(bool)
        c = dt.calib_report(R['err'], R['log_b'], ppc, 20.0, 10)
        res['refiner'] = {'err_px': c['err_px'], 'b_px': c['b_px'], 'ratio': c['ratio'], 'ece_px': c['ece_px'],
                          'spearman': c['spearman'], 'auroc_far': c['auroc_far'], 'far_rate': c['far_rate'],
                          'n_joints': c['n'],
                          'det_input_err_px': float(R['det_err'][det].mean() * ppc) if det.any() else float('nan')}
    print(f'  done {label}: {n_used}/{n_full} mau')
    return res


def row(r):
    rf = r.get('refiner', {})
    return (f'{r["name"] + " [" + r["kind"] + "]":<22} | {r["n_used"]:>5} | '
            f'{rf.get("det_input_err_px", float("nan")):7.2f} | {rf.get("err_px", float("nan")):7.2f} | '
            f'{rf.get("b_px", float("nan")):6.2f} | {rf.get("ratio", float("nan")):5.2f} | '
            f'{rf.get("spearman", float("nan")):6.3f} | {100 * r.get("miss_ratio", float("nan")):5.1f}% | '
            f'{r.get("mpjpe17", float("nan")):7.2f} | {r.get("pa_mpjpe17", float("nan")):6.2f} | '
            f'{r.get("mpjpe_miss", float("nan")):7.2f} | {r.get("mpjpe_vis", float("nan")):7.2f}')


def wmean(rs, key, sub=None):
    vals = [(r['n_used'], (r[sub][key] if sub else r[key])) for r in rs if (sub in r if sub else key in r)]
    vals = [(w, v) for w, v in vals if v == v]
    return sum(w * v for w, v in vals) / max(sum(w for w, _ in vals), 1) if vals else float('nan')


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lifter, ck = load_img_lifter(args.ckpt, dev)
    refiner = load_frozen_refiner(args.refiner_ckpt or ck['refiner_ckpt'], dev)
    if cfg.DATASET.pw3d_2d_source != 'openpose':
        print(f'[canh bao] cfg.DATASET.pw3d_2d_source = {cfg.DATASET.pw3d_2d_source} (benchmark dung openpose)')
    groups = [('DA THAY (train lifter)', 'train', args.seen_sets),
              ('CHUA THAY, cung mien test', 'train', args.unseen_train_sets),
              ('TEST', 'test', args.test_sets)]
    results = {}
    for title, kind, names in groups:
        results[title] = [run_set(n.strip(), kind, lifter, refiner, dev) for n in names.split(',') if n.strip()]
    head = (f'{"tap":<22} | {"n":>5} | det_in | Refiner |  b TB | ratio | spearm | sot   | MPJPE17 |  PA17  | khop sot | khop co\n'
            f'{"":<22} | {"":>5} |   (px) |    (px) |  (px) |       |        |       |   (mm)  |  (mm)  |    (mm)  |   (mm)')
    print(f'\nK={args.K} S={args.S} eta={args.eta} | ckpt {args.ckpt} (epoch {ck.get("epoch")})')
    print(head)
    for title, rs in results.items():
        print(f'--- {title}')
        for r in rs:
            print(row(r))
        if len(rs) > 1:
            print(f'{"TB theo so mau":<22} | {sum(r["n_used"] for r in rs):>5} | '
                  f'{wmean(rs, "det_input_err_px", "refiner"):7.2f} | {wmean(rs, "err_px", "refiner"):7.2f} | '
                  f'{wmean(rs, "b_px", "refiner"):6.2f} | {wmean(rs, "ratio", "refiner"):5.2f} | '
                  f'{wmean(rs, "spearman", "refiner"):6.3f} | {100 * wmean(rs, "miss_ratio"):5.1f}% | '
                  f'{wmean(rs, "mpjpe17"):7.2f} | {wmean(rs, "pa_mpjpe17"):6.2f} | '
                  f'{wmean(rs, "mpjpe_miss"):7.2f} | {wmean(rs, "mpjpe_vis"):7.2f}')
    print('\n----- Cach doc -----')
    print(' * ratio (= loi / b): ~1 tren tap train nhung > 1 tren tap test = Refiner qua tu tin tren du lieu moi; day la rui ro')
    print('   chinh khi tat train_xy_noise / input_drop_prob (lifter chi thay xy, b "sach" luc train).')
    print(' * det_in: loi 2D dau vao. Train (PoseFix) nho hon / it ngoai lai hon OpenPose that => lifter hoc tren dau vao de hon.')
    print(' * Tap DA THAY vs CHUA THAY cung mien (3dpw-train) cho thay cai gi lan voi du lieu moi; KHONG gan het cho overfit.')
    print(' * MPJPE tren MSCOCO / CrowdPose do voi 3D gia (NeuralAnnot) nen khong so truc tiep voi MPJPE 3DPW.')
    out_path = os.path.join(cfg.output_dir, 'diag_gap.json')
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'epoch': ck.get('epoch'), 'args': vars(args), 'results': dt.to_jsonable(results)},
                  f, indent=2, ensure_ascii=False)
    print(f'===> Luu {out_path}')


if __name__ == '__main__':
    main()
