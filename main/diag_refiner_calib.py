"""
main/diag_refiner_calib.py -- Chan doan Refiner2D (CHI DOC, khong train, khong sua checkpoint).

Tra loi hai cau hoi:
  (1) log_b co hieu chinh khong? Loss Laplace cua Refiner (err / b + log b, err detach) co nghiem toi uu b = E[err | dau vao]
      -> trong moi phan vi cua log_b, TB loi that phai ~ TB b. ratio = err / b > 1: qua tu tin (loi that lon hon b bao).
      Con do: Spearman(log_b, err), AUROC phat hien khop sai xa, ECE (px), va tach theo khop / khop detector co-sot.
  (2) Soft-argmax (trung binh heatmap) co that bai khi heatmap nhieu dinh khong? So loi cua soft-argmax voi
      'peak' (argmax) va 'eoks_<s>' (heatmap lam tron Gauss + argmax, xap xi expected-OKS cua ProbPose) theo muc 'dom'
      mass_R = khoi xac suat trong ban kinh R quanh dinh (thap = lan / nhieu dinh).

Chi dung 17 khop dau cua Refiner (diem day khong co GT 2D trong batch). Chi tinh tren khop GT nam trong crop
(cung mask voi loss Refiner: meta['orig_joint_trunc'] > 0).

Chay (tu goc repo):
  python main/diag_refiner_calib.py --cfg config/train_img_lifter_v2_no3dpw_256k_fixflip.yaml \
    --ckpt experiment/img_lifter_v2_no3dpw_256k_fixflip/checkpoint/best.pth.tar \
    --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --train_sets 3dpw-train,Human36M --max_samples 3000 --gpu 0
  (--ckpt chi dung de tim ck['refiner_ckpt']; hoac truyen thang --refiner_ckpt)
Ket qua: in bang + luu <cfg.output_dir>/diag_refiner_calib.json
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json

parser = argparse.ArgumentParser(description='Chan doan Refiner2D: hieu chinh log_b + giai ma da dinh')
parser.add_argument('--cfg', type=str, required=True, help='yml da dung de train ImgLifter')
parser.add_argument('--ckpt', type=str, default='', help='checkpoint ImgLifter (chi de lay duong dan Refiner)')
parser.add_argument('--refiner_ckpt', type=str, default='', help='checkpoint Refiner (uu tien hon --ckpt)')
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd', help='tap TEST')
parser.add_argument('--train_sets', type=str, default='', help='tap TRAIN (co augmentation), vd 3dpw-train,Human36M')
parser.add_argument('--ocpc_mode', type=str, default='all', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=3000, help='0 = toan bo tap')
parser.add_argument('--batch_size', type=int, default=0, help='0 = cfg.TEST.batch_size')
parser.add_argument('--far_px', type=float, default=20.0, help='khop sai > far_px (px crop 256) tinh la "sai xa"')
parser.add_argument('--bins', type=int, default=10, help='so phan vi cua log_b')
parser.add_argument('--radius', type=float, default=4.0, help='ban kinh (o luoi; 1 o = 4 px) cho mass_R')
parser.add_argument('--sigmas', type=str, default='1.5,2.5', help='sigma (o luoi) lam tron cho giai ma expected-OKS')
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
assert args.ckpt or args.refiner_ckpt, 'Can --ckpt (ImgLifter) hoac --refiner_ckpt'

import numpy as np
import torch

from core.config import cfg, update_config
update_config(args.cfg)
cfg.DATASET.pw3d_test_gt2d = True          # tap TEST tra GT 2D (orig_joint_img) de do loi 2D

import __init_path  # noqa: F401
from utils.img_lifter_tools import load_frozen_refiner
from utils import diag_tools as dt


def fmt_bins(rep):
    lines = ['    phan vi log_b |    n | log_b [lo, hi]  |  b (px) | loi (px) | trung vi | ratio | ty le sai xa']
    for i, r in enumerate(rep['bins']):
        lines.append(f'    {i + 1:>2}/{len(rep["bins"]):<10} | {r["n"]:>5} | [{r["log_b_lo"]:5.2f},{r["log_b_hi"]:5.2f}] | '
                     f'{r["b_px"]:7.2f} | {r["err_px"]:8.2f} | {r["err_med_px"]:8.2f} | {r["ratio"]:5.2f} | '
                     f'{100 * r["far_rate"]:5.1f}%')
    return '\n'.join(lines)


def fmt_groups(rows, title):
    lines = [f'    {title:<12} |     n | loi (px) |  b (px) | ratio | spearman']
    for r in rows:
        lines.append(f'    {r["name"]:<12} | {r["n"]:>5} | {r["err_px"]:8.2f} | {r["b_px"]:7.2f} | {r["ratio"]:5.2f} | '
                     f'{r["spearman"]:7.3f}')
    return '\n'.join(lines)


def diagnose(name, kind, refiner, dev, sigmas):
    loader, reg, n_full, n_used = dt.make_loader(name, kind, args.max_samples, args.seed,
                                                 args.batch_size or cfg.TEST.batch_size, args.ocpc_mode)
    parts, ppc = [], 4.0
    for inputs, targets, meta in loader:
        d = dt.unpack_batch(inputs, targets, meta, kind, reg, dev)
        if d is None or d['g2'] is None:
            continue
        with torch.no_grad():
            out = refiner(d['img'], d['j2'] * (d['jm'] > 0).unsqueeze(-1).float(), d['jm'].unsqueeze(-1))
        rec, ppc = dt.joint_records(out, d, decode=True, radius=args.radius, sigmas=sigmas)
        parts.append(rec)
    R = dt.cat_records(parts)
    label = f'{name} [{kind}] ({n_used}/{n_full} mau)'
    if not R:
        print(f'[{label}] khong co khop hop le')
        return {'label': label, 'empty': True}
    err, lb = R['err'], R['log_b']
    res = {'label': label, 'px_per_cell': ppc, 'n_samples': n_used}
    res['calib'] = dt.calib_report(err, lb, ppc, args.far_px, args.bins)
    det = R['det'].astype(bool)
    res['by_det'] = dt.group_report(err, lb, (~det).astype(int), ['detector co', 'detector sot'], ppc)
    res['by_joint'] = dt.group_report(err, lb, R['joint'].astype(int), list(dt.H36M_NAMES), ppc)
    res['det_input_err_px'] = float(R['det_err'][det].mean() * ppc) if det.any() else float('nan')
    c = res['calib']
    print(f'\n===== {label} =====')
    print(f'  {c["n"]} khop | loi Refiner {c["err_px"]:.2f} px | b TB {c["b_px"]:.2f} px | ratio {c["ratio"]:.3f} | '
          f'ECE {c["ece_px"]:.2f} px | Spearman(log_b, loi) {c["spearman"]:.3f} | '
          f'AUROC(sai > {args.far_px:g}px) {c["auroc_far"]:.3f} | ty le sai xa {100 * c["far_rate"]:.1f}%')
    print(f'  loi dau vao detector (khop co): {res["det_input_err_px"]:.2f} px')
    print(fmt_bins(c))
    print(fmt_groups(res['by_det'], 'nhom'))
    print(fmt_groups(res['by_joint'], 'khop'))

    errs = {'soft': err, 'peak': R['err_peak']}
    for s in sigmas:
        errs[f'eoks_{s:g}'] = R[f'err_eoks_{s:g}']
    res['mode'] = dt.mode_report(errs, R['mass_R'])
    res['mode_overall'] = {k: float(v.mean() * ppc) for k, v in errs.items()}
    res['mode_overall_far'] = {k: float((v * ppc > args.far_px).mean()) for k, v in errs.items()}
    print(f'  Giai ma theo muc dom (mass_R = xac suat trong ban kinh {args.radius:g} o = {args.radius * ppc:g} px quanh dinh)')
    print('  Tong the, loi TB (px) / ty le sai xa: ' + ' | '.join(
        f'{k} {res["mode_overall"][k]:.2f} / {100 * res["mode_overall_far"][k]:.1f}%' for k in errs))
    cols = list(errs)
    print('    mass_R      |     n | chiem | ' + ' | '.join(f'{k:>16}' for k in cols) + '   (TB px / trung vi px)')
    for r in res['mode']:
        print(f'    {r["bin"]:<11} | {r["n"]:>5} | {100 * r["share"]:4.1f}% | ' + ' | '.join(
            f'{r[k + "_mean"] * ppc:7.2f} / {r[k + "_med"] * ppc:6.2f}' for k in cols))
    return res


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rpath = args.refiner_ckpt or dt.refiner_path_from_ckpt(args.ckpt)
    print(f'===> Refiner: {rpath}')
    refiner = load_frozen_refiner(rpath, dev)
    if cfg.DATASET.pw3d_2d_source != 'openpose':
        print(f'[canh bao] cfg.DATASET.pw3d_2d_source = {cfg.DATASET.pw3d_2d_source} (benchmark dung openpose)')
    sigmas = [float(s) for s in args.sigmas.split(',') if s.strip()]
    results = []
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        results.append(diagnose(name, 'test', refiner, dev, sigmas))
    for name in [s.strip() for s in args.train_sets.split(',') if s.strip()]:
        results.append(diagnose(name, 'train', refiner, dev, sigmas))
    print('\n----- Cach doc -----')
    print(' * ratio ~ 1.0 o MOI phan vi = log_b hieu chinh. ratio > 1 o phan vi b nho = qua tu tin o dung cho khop ma lifter')
    print('   tin nhat (cong Markov / jpma_max_b dua vao b). So sanh ratio giua tap train va tap test: lech nhieu = Refiner')
    print('   qua tu tin tren du lieu moi.')
    print(' * AUROC ~ 0.5: b khong xep hang duoc khop sai. Spearman thap: b gan nhu khong mang thong tin ngoai loi TB.')
    print(' * Muc dom thap (mass_R < 0.5) chiem ty le dang ke VA peak / eoks thap hon soft ro ret => nen thu giai ma theo mode')
    print('   (nho: lifter da train tren xy kieu soft-argmax, doi cach giai ma can train lai / fine-tune lifter).')
    out_path = os.path.join(cfg.output_dir, 'diag_refiner_calib.json')
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'refiner_ckpt': rpath, 'args': vars(args), 'results': dt.to_jsonable(results)}, f,
                  indent=2, ensure_ascii=False)
    print(f'===> Luu {out_path}')


if __name__ == '__main__':
    main()
