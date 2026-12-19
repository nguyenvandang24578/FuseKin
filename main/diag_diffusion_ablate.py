"""
main/diag_diffusion_ablate.py -- Diffusion cua ImgLifter co dong gop so voi hoi quy mot buoc khong? (CHI DOC, khong train)

Voi cung checkpoint va cung dau vao Refiner (chay Refiner MOT LAN moi batch), thu nhieu cau hinh lay mau K:S:eta:
  1:1:1.0  ~ 'hoi quy': 1 gia thuyet, 1 buoc tu nhieu thuan (t = T-1). Mang x0-prediction o nhieu rat lon chi con
             nhin dieu kien nen xap xi E[x0 | dieu kien]. Day la cap truy xap xi (mang duoc train cho moi t, khong rieng
             cho t lon), khong thay the mot baseline hoi quy duoc train rieng.
  1:2:0.0  : DDIM tat dinh (eta = 0), 2 buoc
  1:2:1.0  : 1 gia thuyet, 2 buoc, co nhieu
  5:2:1.0  : cau hinh deploy cua FuseKin (K = 5, S = 2)
  10:4:1.0 : cau hinh benchmark mac dinh cua eval_img_lifter
Voi moi cau hinh va cach gop (mean / jpma / 1 gia thuyet le / oracle min-K) bao MPJPE17 va PA-MPJPE17, hieu so GHEP CAP
voi cau hinh tham chieu (--ref) kem khoang tin cay 95% (bootstrap theo khoi), do da dang cua K gia thuyet
(spread = do lech chuan giua cac gia thuyet, mm) va Spearman(spread, loi): spread co du doan duoc loi khong.
Doc: neu oracle min-K ~ mean thi K gia thuyet gan nhu trung nhau (diffusion khong tao da dang huu ich); neu 1:1:1.0
~ 5:2:1.0 thi diffusion chua mang lai gi so voi hoi quy tren benchmark nay.

Chay (tu goc repo):
  python main/diag_diffusion_ablate.py --cfg config/train_img_lifter_v2_no3dpw_256k_fixflip.yaml \
    --ckpt experiment/img_lifter_v2_no3dpw_256k_fixflip/checkpoint/best.pth.tar \
    --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --max_samples 3000 --gpu 0
  (tuy chinh: --configs "1:1:1.0,5:2:1.0,20:2:1.0" --ref 5:2:1.0)
Ket qua: in bang + luu <cfg.output_dir>/diag_diffusion_ablate.json
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json

parser = argparse.ArgumentParser(description='Ablation K / S / eta cua ImgLifter')
parser.add_argument('--cfg', type=str, required=True, help='yml da dung de train ImgLifter')
parser.add_argument('--ckpt', type=str, required=True, help='checkpoint ImgLifter (best | last)')
parser.add_argument('--refiner_ckpt', type=str, default='', help='rong = refiner luu trong ckpt ImgLifter')
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='all', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=3000, help='0 = toan bo tap')
parser.add_argument('--batch_size', type=int, default=0, help='0 = cfg.TEST.batch_size')
parser.add_argument('--configs', type=str, default='1:1:1.0,1:2:0.0,1:2:1.0,5:2:1.0,10:4:1.0',
                    help='danh sach K:S:eta, phan tach bang dau phay')
parser.add_argument('--ref', type=str, default='5:2:1.0', help='cau hinh tham chieu (tu them vao neu chua co)')
parser.add_argument('--jpma_max_b', type=float, default=3.0)
parser.add_argument('--block', type=int, default=20, help='kich thuoc khoi cua bootstrap (cac mau ke nhau tuong quan)')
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


def parse_cfgs(s):
    out = []
    for tok in s.split(','):
        tok = tok.strip()
        if not tok:
            continue
        k, st, eta = tok.split(':')
        out.append((int(k), int(st), float(eta)))
    return out


def tag(c):
    return f'{c[0]}:{c[1]}:{c[2]:g}'


@torch.no_grad()
def run_set(name, lifter, refiner, cfgs, dev):
    loader, reg, n_full, n_used = dt.make_loader(name, 'test', args.max_samples, args.seed,
                                                 args.batch_size or cfg.TEST.batch_size, args.ocpc_mode)
    nc = int(getattr(lifter, 'num_ctx', 0))
    mpj, pae, spread, jerr = {}, {}, {}, {}
    for bi, (inputs, targets, meta) in enumerate(loader):
        d = dt.unpack_batch(inputs, targets, meta, 'test', reg, dev)
        if d is None:
            continue
        gt = d['gt17']
        _, xy, log_b, f8, fj = dt.run_refiner(refiner, d, 17 + nc)
        cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(d['jm'], nc), d['cam'])

        def add(key, pred):
            mpj.setdefault(key, []).append((torch.norm(pred - gt, dim=-1).mean(-1) * 1000).cpu().numpy())
            pae.setdefault(key, []).append(pa_errors(pred, gt).cpu().numpy())

        for ci, (K, S, eta) in enumerate(cfgs):
            gen = torch.Generator(device=dev)
            gen.manual_seed(args.seed + 1000 * ci + bi)
            hyp = lifter.sample(cond7, fj, f8, K=K, S=S, eta=eta, generator=gen)       # (B,K,17,3)
            t = tag((K, S, eta))
            add((t, 'mean'), aggregate(hyp, xy, log_b, 'mean'))
            add((t, 'jpma'), aggregate(hyp, xy, log_b, 'jpma', args.jpma_max_b))
            add((t, 'don_le'), hyp[:, 0] - hyp[:, 0, 0:1])
            if K > 1:
                e_k = torch.norm(hyp - gt[:, None], dim=-1).mean(-1)                    # (B,K)
                best = hyp[torch.arange(hyp.shape[0], device=dev), e_k.argmin(1)]
                add((t, 'oracle'), best - best[:, 0:1])
                sp = hyp.std(dim=1, unbiased=False).norm(dim=-1)                        # (B,17) met
                spread.setdefault(t, []).append((sp.mean(-1) * 1000).cpu().numpy())
                mean_pred = aggregate(hyp, xy, log_b, 'mean')
                jerr.setdefault(t, []).append(((sp * 1000).cpu().numpy(),
                                               (torch.norm(mean_pred - gt, dim=-1) * 1000).cpu().numpy()))
    cat = lambda v: np.concatenate(v)
    res = {'name': name, 'n_used': n_used, 'n_full': n_full, 'rows': []}
    ref_tag = tag(parse_cfgs(args.ref)[0])
    ref_e = cat(mpj[(ref_tag, 'mean')])
    for c in cfgs:
        t = tag(c)
        for agg in ('mean', 'jpma', 'don_le', 'oracle'):
            if (t, agg) not in mpj:
                continue
            e, p = cat(mpj[(t, agg)]), cat(pae[(t, agg)])
            m, lo, hi = dt.block_bootstrap_ci(e - ref_e, args.block, seed=args.seed)
            row = {'cfg': t, 'agg': agg, 'mpjpe17': float(e.mean()), 'pa_mpjpe17': float(p.mean()),
                   'd_vs_ref': m, 'd_lo': lo, 'd_hi': hi}
            if agg == 'mean' and t in spread:
                sp = cat(spread[t])
                row['spread_mm'] = float(sp.mean())
                row['spearman_spread_err'] = dt.spearman(sp, e)
                js = np.concatenate([a.reshape(-1) for a, _ in jerr[t]])
                je = np.concatenate([b.reshape(-1) for _, b in jerr[t]])
                row['spearman_joint_spread_err'] = dt.spearman(js, je)
            res['rows'].append(row)
    return res, ref_tag


def print_set(res, ref_tag):
    print(f'\n===== {res["name"]} ({res["n_used"]}/{res["n_full"]} mau) | tham chieu {ref_tag} mean =====')
    print(f'  {"K:S:eta":<9} | {"gop":<7} | MPJPE17 | PA17   | hieu vs ref (mm) [95% CI]      | spread | rho(spread,loi mau) | rho(khop)')
    for r in res['rows']:
        sp = f'{r["spread_mm"]:6.1f}' if 'spread_mm' in r else '     -'
        rho = f'{r["spearman_spread_err"]:19.3f}' if 'spearman_spread_err' in r else f'{"-":>19}'
        rhoj = f'{r["spearman_joint_spread_err"]:9.3f}' if 'spearman_joint_spread_err' in r else f'{"-":>9}'
        sig = ''
        if r['cfg'] != ref_tag or r['agg'] != 'mean':
            sig = ' *' if (r['d_lo'] > 0 or r['d_hi'] < 0) else ''
        print(f'  {r["cfg"]:<9} | {r["agg"]:<7} | {r["mpjpe17"]:7.2f} | {r["pa_mpjpe17"]:6.2f} | '
              f'{r["d_vs_ref"]:+6.2f} [{r["d_lo"]:+6.2f}, {r["d_hi"]:+6.2f}]{sig:<2}       | {sp} | {rho} | {rhoj}')


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lifter, ck = load_img_lifter(args.ckpt, dev)
    refiner = load_frozen_refiner(args.refiner_ckpt or ck['refiner_ckpt'], dev)
    cfgs = parse_cfgs(args.configs)
    ref = parse_cfgs(args.ref)[0]
    if tag(ref) not in [tag(c) for c in cfgs]:
        cfgs.append(ref)
    if cfg.DATASET.pw3d_2d_source != 'openpose':
        print(f'[canh bao] cfg.DATASET.pw3d_2d_source = {cfg.DATASET.pw3d_2d_source} (benchmark dung openpose)')
    print(f'===> ckpt {args.ckpt} (epoch {ck.get("epoch")}) | cau hinh: {[tag(c) for c in cfgs]} | ref {tag(ref)}')
    results = []
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        res, ref_tag = run_set(name, lifter, refiner, cfgs, dev)
        print_set(res, ref_tag)
        results.append(res)
    print('\n----- Cach doc -----')
    print(' * "hieu vs ref" < 0 = tot hon cau hinh tham chieu (mm); dau * = khoang tin cay 95% khong chua 0. Bootstrap theo khoi')
    print('   (--block) nhung van co the hep neu cac mau cung chuoi; 3000 mau 3DPW thuong chi ~ vai chuoi.')
    print(' * 1:1:1.0 ~ hoi quy: neu gan 5:2:1.0 (chenh < ~0.5 mm, CI chua 0) thi diffusion chua dong gop tren benchmark nay.')
    print(' * oracle << mean nhung don_le ~ mean: cac gia thuyet da dang nhung viec gop chua khai thac duoc.')
    print(' * oracle ~ mean: K gia thuyet gan nhu trung nhau (spread nho) => diffusion khong tao da dang huu ich.')
    print(' * rho(spread, loi) cao: do bat dinh cua diffusion du doan duoc loi => dung lam cong tin cay cho tang sau.')
    print(' * jpma chi chon theo loi chieu 2D (weak-perspective) nen khong phan biet duoc cac gia thuyet chi khac do sau (z).')
    out_path = os.path.join(cfg.output_dir, 'diag_diffusion_ablate.json')
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'epoch': ck.get('epoch'), 'args': vars(args), 'results': dt.to_jsonable(results)},
                  f, indent=2, ensure_ascii=False)
    print(f'===> Luu {out_path}')


if __name__ == '__main__':
    main()
