"""
tools/check_muco_vown.py -- Kiem tra nhan V_own cua FrontSurfHead (_sf_front_loss, lib/core/base.py) tren MuCo.

Cau hoi: o luoi 16x16 dang duoc gan V_own = 1 (fg_3d) co bi NGUOI KHAC trong cung anh che khong?

Cach do (KHONG train, KHONG nap mo hinh, KHONG sua file nao cua du an):
  - Lay mau qua dung dataset luc train (get_train_dataset('MuCo'), co lat / xoay / ti le, 2D nhu YAML).
  - Tinh lai fg_3d / bg_3d GIONG _sf_front_loss, khong co occ_paste (occ_frac = 0).
  - Dung SMPL cua MOI nguoi trong anh (MuCo-3DHP.json + smpl_param.json), chieu bang camera that vao dung crop, to mat tam giac
    tu xa den gan (painter) -> ban do 256x256 "pixel nay thuoc ai".
  - Moi o fg_3d: T = so pixel bong nguoi dich (ve rieng), V = so pixel nguoi dich con thay -> phan bi nguoi khac che = (T - V) / T.

LUU Y khi doc so:
  - MuCo.load_data chi lay nguoi co Pelvis GAN CAMERA NHAT lam nguoi dich. Neu anh MuCo duoc ghep theo LOP TUNG NGUOI
    (nguoi gan nhat tren cung) thi nguoi dich khong bao gio bi che, va ti le "bi che" ben duoi la bao dong gia.
    Neu anh ghep theo do sau tung pixel thi so nay gan dung. Hinh (cot 4, o hong) dung de phan xu.
  - Mesh SMPL khong co quan ao / toc / do vat; ghe va dung cu trong anh KHONG duoc tinh.

Ra: <out>/report.txt, <out>/stats.json, <out>/xau_*.jpg (nhieu o nghi ngo nhat), <out>/ngaunhien_*.jpg, <out>/tong_hop.jpg
Moi hinh 4 cot:
  1 crop goc | 2 nhan hien tai: xanh la = fg_3d (V_own=1), do = bg_3d (V_own=0), khong to = bo qua
  3 mesh: xanh duong = nguoi dich con thay, cam = nguoi khac, hong = nguoi dich bi nguoi khac che
  4 crop goc + khung hong = o fg_3d bi che >= 50%, khung vang = o fg_3d ma bong nguoi dich < 25% o

Chay tu thu muc goc FuseKin:
  python tools/check_muco_vown.py --cfg ./config/train_ifgate_v1.yml --num 200 --num_vis 16
"""
import os
import os.path as osp
import sys

sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')      # __init_path.py (them smplpytorch vao sys.path)

import argparse


def parse_args():
    p = argparse.ArgumentParser(description='Kiem tra nhan V_own tren MuCo')
    p.add_argument('--cfg', type=str, required=True)
    p.add_argument('--num', type=int, default=200, help='so mau MuCo ngau nhien de thong ke')
    p.add_argument('--num_vis', type=int, default=16, help='so hinh: mot nua xau nhat, mot nua ngau nhien')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=str, default='output/check_muco_vown')
    return p.parse_args()


args = parse_args()

import json
import random
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm

from core.config import cfg, update_config
update_config(args.cfg)
import __init_path  # noqa: F401,E402
import data_final.MuCo.dataset as muco_mod
from models.fusekin_sf import wp_fit
from models.fusekin_v10 import view_rot_torch
from utils.jotr_dataset import get_train_dataset
from utils.transforms import cam2pixel

SZ = 256          # canh crop
G = 16            # luoi N16
CELL = SZ // G    # 16 px / o
CAP = {}          # du lieu bat duoc tu dataset (db COCO, smpl_params, do_flip)


def hook_dataset():
    """Boc 3 ten trong module MuCo (chi trong tien trinh nay) de lay lai db, smpl_params va do_flip; khong doi hanh vi."""
    orig_coco, orig_load, orig_aug = muco_mod.COCO, muco_mod.json.load, muco_mod.augmentation

    def coco(path):
        CAP['db'] = orig_coco(path)
        return CAP['db']

    def load(f):
        CAP['smpl'] = orig_load(f)
        return CAP['smpl']

    def aug(*a, **k):
        out = orig_aug(*a, **k)
        CAP['do_flip'] = bool(out[4])
        return out

    muco_mod.COCO = coco
    muco_mod.json = SimpleNamespace(load=load)
    muco_mod.augmentation = aug


def label_cells(inputs, targets, meta, J17):
    """fg_3d, bg_3d (256,) bool: chep dung logic _sf_front_loss (lib/core/base.py) voi occ_frac = 0."""
    gm = targets['smpl_mesh_cam'].float()                                       # (1, 6890, 3)
    B = gm.shape[0]
    cb = inputs['cam_bbox'].float()
    r_inv = view_rot_torch(-cb[:, 0], -cb[:, 1])
    gm_crop = torch.einsum('bij,bvj->bvi', r_inv, gm)
    gj_crop = torch.matmul(J17[None], gm_crop)

    g2_hm = targets['orig_joint_img'].float()[..., :2]
    g2 = torch.stack([g2_hm[..., 0] / cfg.output_hm_shape[2] * 2.0 - 1.0,
                      g2_hm[..., 1] / cfg.output_hm_shape[1] * 2.0 - 1.0], dim=-1)
    v2 = meta['orig_joint_trunc'].float().reshape(B, 17)
    if 'orig_joint_valid' in meta:
        v2 = v2 * meta['orig_joint_valid'].float().reshape(B, 17)
    fit_ok = (meta['is_valid_fit'].float().reshape(B) > 0.5) & (v2.sum(dim=1) >= 3.0)
    if 'smpl_valid' in meta:
        fit_ok = fit_ok & (meta['smpl_valid'].float().reshape(B) > 0.5)

    s, t = wp_fit(gj_crop[..., :2], g2, v2)
    v_xy = s * gm_crop[..., :2] + t
    gx = torch.floor((v_xy[..., 0] + 1.0) * 8.0).long()
    gy = torch.floor((v_xy[..., 1] + 1.0) * 8.0).long()
    in_g = (gx >= 0) & (gx < G) & (gy >= 0) & (gy < G) & fit_ok[:, None]
    cell = gy.clamp(0, G - 1) * G + gx.clamp(0, G - 1)
    z_v = gm_crop[..., 2]
    z_masked = torch.where(in_g, z_v, torch.full_like(z_v, 1e4))
    d_gt = z_v.new_full((B, G * G), 1e4)
    d_gt.scatter_reduce_(1, cell, z_masked, reduce='amin', include_self=True)
    has_vert = d_gt < 5e3
    hv_dil3 = F.max_pool2d(has_vert.float().reshape(B, 1, G, G), 3, stride=1, padding=1).reshape(B, -1) > 0.5
    is3d = meta['is_3D'].float().reshape(B) > 0.5
    fg = is3d[:, None] & fit_ok[:, None] & has_vert
    bg = is3d[:, None] & fit_ok[:, None] & (~hv_dil3)
    return fg[0].numpy(), bg[0].numpy()


def project_crop(mesh_mm, cam_param, trans):
    """mesh (N, 3) mm he camera that (da lat neu do_flip) -> pixel crop 256 (N, 2), do sau (N,) mm."""
    p = cam2pixel(mesh_mm, cam_param['focal'], cam_param['princpt'])
    xy1 = np.concatenate([p[:, :2], np.ones_like(p[:, :1])], axis=1)
    return np.dot(xy1, trans.T)[:, :2], mesh_mm[:, 2]


def paint(people, faces):
    """people: list (id, xy (V, 2), z (V,)). To mat tam giac cua tat ca tu xa den gan -> ban do id (256, 256), 0 = nen."""
    tri, zf, idf = [], [], []
    for pid, xy, z in people:
        t, zt = xy[faces], z[faces]                                             # (F, 3, 2), (F, 3)
        lo, hi = t.min(axis=1), t.max(axis=1)
        keep = ((zt.min(axis=1) > 100.0) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0)
                & (lo[:, 0] < SZ) & (lo[:, 1] < SZ))
        tri.append(t[keep])
        zf.append(zt[keep].mean(axis=1))
        idf.append(np.full(int(keep.sum()), pid, dtype=np.int32))
    canvas = np.zeros((SZ, SZ), dtype=np.uint8)
    if not tri:
        return canvas
    tri, zf, idf = np.concatenate(tri), np.concatenate(zf), np.concatenate(idf)
    pts = np.round(tri * 16.0).astype(np.int32)                                 # 4 bit phan le (shift = 4)
    for k in np.argsort(-zf):
        cv2.fillConvexPoly(canvas, pts[k], int(idf[k]), lineType=cv2.LINE_8, shift=4)
    return canvas


def cell_sum(mask):
    """(256, 256) bool -> (256,) so pixel True trong tung o 16x16 px."""
    return mask.reshape(G, CELL, G, CELL).sum(axis=(1, 3)).reshape(-1)


def tint(img, mask, color, a):
    img[mask] = (img[mask] * (1.0 - a) + np.array(color, dtype=np.float32) * a).astype(np.uint8)


def cells_to_px(c):
    return np.kron(c.reshape(G, G).astype(np.uint8), np.ones((CELL, CELL), dtype=np.uint8)) > 0


def render(rec):
    """4 cot, phong 2 lan. Mau BGR."""
    base = rec['img']
    p2 = base.copy()
    tint(p2, cells_to_px(rec['fg']), (60, 200, 60), 0.45)
    tint(p2, cells_to_px(rec['bg']), (50, 50, 230), 0.35)
    p3 = (base * 0.55).astype(np.uint8)
    tint(p3, rec['ids'] == 1, (230, 130, 40), 0.7)
    tint(p3, rec['ids'] > 1, (30, 150, 255), 0.7)
    tint(p3, rec['solo'] & (rec['ids'] > 1), (220, 40, 230), 0.9)
    panels = [cv2.resize(p, (2 * SZ, 2 * SZ), interpolation=cv2.INTER_LINEAR) for p in (base, p2, p3, base)]
    step = 2 * CELL
    for c in np.flatnonzero(rec['thin']):
        y, x = divmod(int(c), G)
        cv2.rectangle(panels[3], (x * step + 2, y * step + 2), ((x + 1) * step - 3, (y + 1) * step - 3), (0, 230, 255), 1)
    for c in np.flatnonzero(rec['bad']):
        y, x = divmod(int(c), G)
        cv2.rectangle(panels[3], (x * step + 1, y * step + 1), ((x + 1) * step - 2, (y + 1) * step - 2), (220, 40, 230), 2)
    head = np.full((34, 8 * SZ, 3), 255, dtype=np.uint8)
    txt = (f"{rec['name']} | nguoi khac trong anh {rec['n_other']} | fg {int(rec['fg'].sum())} o | "
           f"bi che >= 50%: {int(rec['bad'].sum())} | bong < 25% o: {int(rec['thin'].sum())} | "
           f"thieu SMPL nguoi khac: {rec['n_miss']}")
    cv2.putText(head, txt, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([head, np.concatenate(panels, axis=1)], axis=0)


def pct(a, b):
    return 100.0 * float(a) / max(float(b), 1.0)


def main():
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if cfg.DATASET.lift_only or not cfg.DATASET.fusekin_unified:
        raise SystemExit('Can YAML train Student: DATASET.fusekin_unified = True, lift_only = False')
    os.makedirs(args.out, exist_ok=True)

    hook_dataset()
    wrap = get_train_dataset('MuCo', None)
    ds = wrap.dataset
    db, smpl_params = CAP['db'], CAP['smpl']
    path2iid = {osp.join(ds.img_dir, im['file_name']): iid for iid, im in db.imgs.items()}
    J17 = torch.from_numpy(np.asarray(ds.h36m_joint_regressor, dtype=np.float32))
    faces = np.asarray(ds.face).astype(np.int64)
    order = np.random.permutation(len(ds.datalist))[:args.num]

    tot = {k: 0 for k in ('fg', 'bg', 'fg_any', 'fg_25', 'fg_50', 'fg_major_other', 'fg_thin', 'fg_zero', 'bg_other')}
    n_multi = n_touch = n_with_bad = n_miss_sample = n_fit_bad = 0
    recs, max_err = [], 0.0
    for idx in tqdm(order, desc='MuCo'):
        idx = int(idx)
        sample = wrap[idx]
        flip = CAP['do_flip']
        inputs, targets, meta = default_collate([sample])
        d = ds.datalist[idx]
        trans = np.asarray(sample[2]['img2bb_trans'], dtype=np.float64)
        fg, bg = label_cells(inputs, targets, meta, J17)
        n_fit_bad += int(not (fg.any() or bg.any()))

        # Nguoi dich = Pelvis gan camera nhat, giong MuCo.load_data
        ann_ids = db.getAnnIds(path2iid[d['img_path']])
        anns = db.loadAnns(ann_ids)
        depths = [a['keypoints_cam'][ds.muco_root_joint_idx][2] for a in anns]
        tgt = depths.index(min(depths))

        people, n_miss = [], 0
        for k, aid in enumerate(ann_ids):
            sp = d['smpl_param'] if k == tgt else smpl_params.get(str(aid))
            if sp is None:
                n_miss += 1
                continue
            mesh = ds.get_smpl_coord(sp, d['cam_param'], flip, d['img_shape'])[0]            # mm, camera that
            xy, z = project_crop(mesh, d['cam_param'], trans)
            people.append((1 if k == tgt else 2 + k, xy, z))
            if k == tgt and not cfg.DATASET.get('mocap_joint_gt', False):
                # Tu kiem: khop H36M-17 chieu lai phai trung GT 2D dataset tra ve
                j, _ = project_crop(np.dot(ds.h36m_joint_regressor, mesh), d['cam_param'], trans)
                ref = np.asarray(sample[1]['orig_joint_img'])[:, :2] * (SZ / cfg.output_hm_shape[2])
                max_err = max(max_err, float(np.abs(j - ref).max()))

        solo = paint([p for p in people if p[0] == 1], faces) == 1
        ids = paint(people, faces)
        T, V = cell_sum(solo), cell_sum(ids == 1)
        O = cell_sum(ids > 1)
        hid = np.where(T > 0, (T - V) / np.maximum(T, 1), 0.0)
        bad = fg & (hid >= 0.5)
        thin = fg & (T < 0.25 * CELL * CELL)

        n_other = len(anns) - 1
        n_multi += int(n_other > 0)
        n_touch += int(bool((ids > 1).any()))
        n_with_bad += int(bool(bad.any()))
        n_miss_sample += int(n_miss > 0)
        tot['fg'] += int(fg.sum())
        tot['bg'] += int(bg.sum())
        tot['fg_any'] += int((fg & (hid > 0)).sum())
        tot['fg_25'] += int((fg & (hid >= 0.25)).sum())
        tot['fg_50'] += int(bad.sum())
        tot['fg_major_other'] += int((fg & (O > V) & (O >= 0.5 * CELL * CELL)).sum())
        tot['fg_thin'] += int(thin.sum())
        tot['fg_zero'] += int((fg & (T == 0)).sum())
        tot['bg_other'] += int((bg & (O >= 0.5 * CELL * CELL)).sum())

        img = (sample[0]['img'].numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)[:, :, ::-1].copy()
        recs.append(dict(name=f'idx{idx}', img=img, fg=fg, bg=bg, ids=ids, solo=solo, bad=bad, thin=thin,
                         n_other=n_other, n_miss=n_miss))

    n = len(recs)
    lines = [
        f'cfg {args.cfg} | {n} mau MuCo ngau nhien (seed {args.seed}), co augmentation train, KHONG occ_paste',
        f'tu kiem phep chieu: lech toi da {max_err:.3f} px (phai < 1 px; lon hon -> KHONG tin cac so duoi)',
        f'mau khong co nhan (fit loi / < 3 khop trong crop): {n_fit_bad}',
        f'anh co >= 2 nguoi: {pct(n_multi, n):.1f}% | nguoi khac lot vao crop: {pct(n_touch, n):.1f}% | '
        f'mau thieu SMPL nguoi khac (so ben duoi la can duoi): {pct(n_miss_sample, n):.1f}%',
        '',
        f'O fg_3d (V_own = 1): {tot["fg"]}',
        f'  bi nguoi khac che chut it (> 0)     : {pct(tot["fg_any"], tot["fg"]):.2f}%',
        f'  bi nguoi khac che >= 25%            : {pct(tot["fg_25"], tot["fg"]):.2f}%',
        f'  bi nguoi khac che >= 50% (o hong)   : {pct(tot["fg_50"], tot["fg"]):.2f}%   <- so chinh',
        f'  da so pixel la nguoi khac           : {pct(tot["fg_major_other"], tot["fg"]):.2f}%',
        f'  bong nguoi dich < 25% o (o vang)    : {pct(tot["fg_thin"], tot["fg"]):.2f}%   (nhieu vien, khong do nguoi khac)',
        f'  bong nguoi dich = 0                 : {pct(tot["fg_zero"], tot["fg"]):.2f}%   (lech weak-perspective / vien)',
        f'  mau co it nhat 1 o hong             : {pct(n_with_bad, n):.1f}%',
        '',
        f'O bg_3d (V_own = 0): {tot["bg"]}',
        f'  >= 50% la nguoi khac                : {pct(tot["bg_other"], tot["bg"]):.2f}%   (vi du am kho, MAT neu bo MuCo)',
        '',
        'Nguoi dich luon la nguoi co Pelvis gan camera nhat. Hay nhin o HONG trong hinh: neu pixel that van la nguoi dich',
        'thi anh ghep theo lop tung nguoi, va ti le "bi che" o tren la bao dong gia.',
    ]
    report = '\n'.join(lines)
    print('\n' + report)
    with open(osp.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    with open(osp.join(args.out, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(tot, n=n, n_multi=n_multi, n_touch=n_touch, n_with_bad=n_with_bad, n_miss_sample=n_miss_sample,
                       n_fit_bad=n_fit_bad, max_proj_err_px=max_err, seed=args.seed), f, indent=2)

    # Hinh: mot nua xau nhat (chi mau co o hong), phan con lai lay theo thu tu ngau nhien
    worst = [i for i in sorted(range(n), key=lambda i: -int(recs[i]['bad'].sum())) if recs[i]['bad'].any()]
    worst = worst[:args.num_vis // 2]
    rnd = [i for i in range(n) if i not in worst][:max(args.num_vis - len(worst), 0)]
    thumbs = []
    for tag, group in (('xau', worst), ('ngaunhien', rnd)):
        for r, i in enumerate(group):
            im = render(recs[i])
            cv2.imwrite(osp.join(args.out, f'{tag}_{r:02d}_{recs[i]["name"]}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            thumbs.append(cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA))
    if thumbs:
        cv2.imwrite(osp.join(args.out, 'tong_hop.jpg'), np.concatenate(thumbs, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f'\nluu {args.out}: {len(worst)} hinh xau nhat, {len(rnd)} hinh ngau nhien, tong_hop.jpg, report.txt, stats.json')


if __name__ == '__main__':
    main()
