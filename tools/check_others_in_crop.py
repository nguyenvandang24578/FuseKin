"""
tools/check_others_in_crop.py -- (2026-12-14, nguoi dung duyet) Kiem tra truoc cho y tuong A (token khop cua nguoi xung quanh):
tren 4 tap test 3DPW, crop dau vao mo hinh co chua NGUOI KHAC khong, va 2D detector cua nguoi dich co bi GAN NHAM sang
nguoi ben canh khong. KHONG train, KHONG doc anh, KHONG chay mo hinh. Chi doc datalist cua dataset PW3D (cung bbox crop,
cung nguon 2D nhu luc test: OpenPose cho 3dpw / oc / pc, Higher-HRNet cho crowd) + 2D GT H36M-17 tu
tools/dump_pw3d_gt2d.py (<PW3D>/3DPW_{test|oc|pc|validation}_gt2d_h36m.json).

Do (moi mau = 1 nguoi dich):
  A. Crop co nguoi khac: so khop GT (trong anh) cua NGUOI KHAC co nhan cung anh nam trong crop 256 (phep crop cua
     dataset: bbox datalist, scale 1, khong xoay). "Co nguoi khac" = >= 3 khop cua 1 nguoi khac trong crop.
     Khop nguoi dich "sat nguoi khac" = khop GT nguoi dich cach mot xuong GT cua nguoi khac < 4% canh bbox.
  B. 2D detector (12 khop chi: vai, khuyu, co tay, hong, goi, co chan) so voi GT:
       sot    : do tin cay < nguong cua dataset (0.05)
       lech   : cach GT nguoi dich > tau (= --tau x canh bbox)
       nham   : lech VA gan mot khop GT cua nguoi khac hon gan khop GT cua chinh minh
LUU Y: 3DPW chi co nhan cho toi da vai nguoi / anh -> nguoi qua duong KHONG nhan khong duoc tinh -> so A, B la CAN DUOI.
Khop hong OpenPose / COCO va hong H36M (tu mesh) khac dinh nghia vai pixel -> tau du lon de khong tinh nham.

Chay (env FuseKin, tu goc repo; can file gt2d, neu thieu: python tools/dump_pw3d_gt2d.py --tags test oc pc validation):
  python tools/check_others_in_crop.py --cfg config/train_sf_jotrsup_fix_no3dpw256k_128k.yml
"""
import argparse
import json
import os
import os.path as osp
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')

p = argparse.ArgumentParser()
p.add_argument('--cfg', required=True, help='YAML cua run (lay pw3d_2d_source, jotr_data_root)')
p.add_argument('--sets', default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
p.add_argument('--tau', type=float, default=0.10, help='nguong lech = tau x canh lon bbox crop')
p.add_argument('--near', type=float, default=0.04, help='khop dich "sat nguoi khac" neu cach xuong nguoi khac < near x canh')
p.add_argument('--min_other_joints', type=int, default=3)
p.add_argument('--out', default='output/check_others_in_crop')
args = p.parse_args()

from core.config import cfg, update_config  # noqa: E402
update_config(args.cfg)
import __init_path  # noqa: F401,E402
from utils.jotr_dataset import get_test_dataset  # noqa: E402
from utils.preprocessing import gen_trans_from_patch_cv  # noqa: E402

TAG = {'3dpw': 'test', '3dpw-oc': 'oc', '3dpw-pc': 'pc', '3dpw-crowd': 'validation'}
LIMB = ('L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist',
        'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle')
H36M_BONES = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
              (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16))
L = []


def log(s=''):
    print(s)
    L.append(s)


def seg_dist(pt, a, b):
    d = b - a
    t = np.clip(((pt - a) @ d) / max(d @ d, 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(pt - a - t * d))


def run(name):
    ds = get_test_dataset(name, None)
    pw = ds.dataset                                                       # PW3D ben trong Human36M17Dataset
    gpath = osp.join(cfg.DATASET.jotr_data_root, 'PW3D', f'3DPW_{TAG[name]}_gt2d_h36m.json')
    if not osp.isfile(gpath):
        raise FileNotFoundError(f'{gpath} khong co -> chay: python tools/dump_pw3d_gt2d.py --tags {TAG[name]}')
    with open(gpath) as f:
        G = {k: np.asarray(v, dtype=np.float32) for k, v in json.load(f).items()}
    h36 = pw.h36m_joints_name
    by_img = defaultdict(list)
    for d in pw.datalist:
        by_img[d['img_path']].append(d)
    use_hh = pw.is_crowd and pw.data_split == 'validation' and not getattr(pw, 'use_halpe26', False)
    S = defaultdict(list)
    n_skip = 0
    for d in pw.datalist:
        gt = G.get(str(d['ann_id']))
        if gt is None:
            n_skip += 1
            continue
        x, y, w, h = [float(v) for v in d['bbox']]
        T = gen_trans_from_patch_cv(x + w / 2, y + h / 2, w, h, 256, 256, 1.0, 0.0)
        to_c = lambda q: np.concatenate([q[:, :2], np.ones((len(q), 1), np.float32)], 1) @ T.T
        in_c = lambda q: (q[:, 0] >= 0) & (q[:, 0] < 256) & (q[:, 1] >= 0) & (q[:, 1] < 256)
        side = max(w, h)
        others = [G[str(o['ann_id'])] for o in by_img[d['img_path']]
                  if o is not d and str(o['ann_id']) in G]
        # ---- A. nguoi khac trong crop ----
        cnt = [int((in_c(to_c(o)) & (o[:, 2] > 0)).sum()) for o in others]
        S['co_nguoi_khac'].append(float(any(c >= args.min_other_joints for c in cnt)))
        S['khop_khac_trong_crop'].append(float(sum(cnt)))
        tin = in_c(to_c(gt)) & (gt[:, 2] > 0)
        near = 0
        for j in np.where(tin)[0]:
            dmin = min([seg_dist(gt[j, :2], o[a, :2], o[b, :2]) for o in others for a, b in H36M_BONES] or [1e9])
            near += dmin < args.near * side
        S['khop_dich_sat_nguoi_khac'].append(near / max(tin.sum(), 1))
        # ---- B. 2D detector ----
        det = d['hhrnetpose'] if (use_hh and d['hhrnetpose'] is not None) else d['openpose']
        names = pw.coco_joints_name if (use_hh and d['hhrnetpose'] is not None) else pw.openpose_joints_name
        det = np.asarray(det, dtype=np.float32)
        oth_pts = np.concatenate([o[[h36.index(n) for n in LIMB], :2] for o in others], 0) if others else np.zeros((0, 2))
        swap_any = 0
        for n in LIMB:
            k, hj = names.index(n), h36.index(n)
            if gt[hj, 2] <= 0:
                continue
            if det[k, 2] < d['pose_score_thr']:
                S['sot'].append(1.0); S['lech'].append(np.nan); S['nham'].append(np.nan)
                continue
            S['sot'].append(0.0)
            ds_ = float(np.linalg.norm(det[k, :2] - gt[hj, :2]))
            do_ = float(np.min(np.linalg.norm(oth_pts - det[k, :2], axis=1))) if len(oth_pts) else 1e9
            far = ds_ > args.tau * side
            sw = far and do_ < ds_
            S['lech'].append(float(far)); S['nham'].append(float(sw))
            swap_any |= sw
        S['mau_co_khop_nham'].append(float(swap_any))
    R = {k: float(np.nanmean(v)) for k, v in S.items()}
    R['n'] = len(S['co_nguoi_khac'])
    R['bo_qua'] = n_skip
    R['nguon_2d'] = 'Higher-HRNet' if use_hh else 'OpenPose'
    return R


def main():
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        res[name] = run(name)
    log(f'===== Nguoi khac trong crop va 2D gan nham (3DPW test; tau = {args.tau} x canh bbox, '
        f'sat = {args.near} x canh; chi tinh nguoi CO NHAN -> can duoi) =====')
    log(f'{"tap":12s} {"n":>6s} {"2D":>13s} | {"crop co nguoi khac":>18s} {"khop khac/crop":>14s} '
        f'{"khop dich sat":>13s} | {"sot":>6s} {"lech":>6s} {"nham":>6s} {"mau co nham":>11s}')
    for name, r in res.items():
        log(f'{name:12s} {r["n"]:6d} {r["nguon_2d"]:>13s} | {r["co_nguoi_khac"] * 100:17.1f}% '
            f'{r["khop_khac_trong_crop"]:14.2f} {r["khop_dich_sat_nguoi_khac"] * 100:12.1f}% | '
            f'{r["sot"] * 100:5.1f}% {r["lech"] * 100:5.1f}% {r["nham"] * 100:5.1f}% {r["mau_co_khop_nham"] * 100:10.1f}%')
    log('sot / lech / nham: ti le tren 12 khop chi co nhan GT; lech, nham tinh tren khop detector CO tra ve.')
    log('nham = lech > tau VA gan khop GT cua nguoi khac hon khop GT cua chinh minh. mau co nham = >= 1 khop nham.')
    with open(osp.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    with open(osp.join(args.out, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'res': res}, f, indent=2, ensure_ascii=False)
    print('luu', args.out)


if __name__ == '__main__':
    main()
