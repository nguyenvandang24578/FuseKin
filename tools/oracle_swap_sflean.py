# -*- coding: utf-8 -*-
"""(§128, 2026-12-19, nguoi dung yeu cau) Thay tung phan tham so SMPL du doan bang GT -> do sai so con lai.
KHONG train, KHONG sua model. Ckpt sflean (hoac bat ky ckpt SF nao). Cach do giong PW3D.evaluate:
  MPJPE / PA-MPJPE: 14 khop H36M (h36m_joint_regressor), goc Pelvis H36M; MPVPE: goc khop 0 cua joint_regressor SMPL.
Bien the (tat ca dung SMPL neutral + ban tay = 0 nhu mo hinh, tru dong kiem tra cuoi):
  model          : smpl_mesh_cam cua mo hinh (doi chieu, phai = base)
  base           : dung lai tu (pose du doan, shape du doan)
  pose_gt        : pose GT (ca xoay goc + than) + shape du doan
  pose_body_gt   : xoay goc du doan + 21 khop than GT + shape du doan
  pose_root_gt   : xoay goc GT + than du doan + shape du doan
  shape_gt       : pose du doan + shape GT
  pose_shape_gt  : pose GT + shape GT (neutral, ban tay 0) -> san do neutral / ban tay
  gt_full_gender : pose + shape GT day du, SMPL dung gioi tinh -> KIEM TRA ong dan (phai ~ 0)
Camera: khong co dong rieng vi mo hinh chi du doan tinh tien (tx, ty, tz) va mesh duoc tru goc truoc khi do
  -> thay camera GT cho dung so cua base (MPJPE / PA / MPVPE khong doi).

python tools/oracle_swap_sflean.py --cfg ./config/train_sflean.yml --ckpt ./experiment/sflean/checkpoint/last.pth.tar \
    --sets 3dpw,3dpw-oc,3dpw-pc,3dpw-crowd --gpu 0
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json

parser = argparse.ArgumentParser(description='Oracle thay tham so SMPL bang GT')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-pc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='all', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=0, help='0 = toan bo tap')
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out', type=str, default='output/oracle_swap/report.json')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from core.config import cfg, update_config
update_config(args.cfg)

import __init_path  # noqa: F401
from utils.jotr_dataset import get_test_dataset
from utils.img_lifter_tools import pa_errors
from models.ARTS import get_model

VARS = ('model', 'base', 'pose_gt', 'pose_body_gt', 'pose_root_gt', 'shape_gt', 'pose_shape_gt', 'gt_full_gender')


@torch.no_grad()
def run_set(name, model, dev):
    sm = model.smpl_model
    layers = sm.human_model.layer                                                    # neutral / male / female
    for _k in layers:                                                                # layer male/female mac dinh nam o CPU
        layers[_k].to(dev)
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)          # (17, 6890)
    reg_smpl0 = torch.as_tensor(np.asarray(ds.joint_regressor)[0], dtype=torch.float32, device=dev)   # (6890,)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers)

    def metrics(mesh, gt_mesh):
        j = torch.einsum('jv,bvc->bjc', reg, mesh)
        jg = torch.einsum('jv,bvc->bjc', reg, gt_mesh)
        p14 = (j - j[:, root:root + 1])[:, ev]
        g14 = (jg - jg[:, root:root + 1])[:, ev]
        mpjpe = torch.norm(p14 - g14, dim=-1).mean(-1) * 1000
        pa = pa_errors(p14, g14).float()
        mv = mesh - torch.einsum('v,bvc->bc', reg_smpl0, mesh)[:, None]
        gv = gt_mesh - torch.einsum('v,bvc->bc', reg_smpl0, gt_mesh)[:, None]
        mpvpe = torch.norm(mv - gv, dim=-1).mean(-1) * 1000
        return mpjpe, pa, mpvpe

    def smpl(aa, shape, layer):
        B = aa.shape[0]
        m, _ = layer(aa.float(), shape.float(), aa.new_zeros(B, 3).float())
        return m.float()

    def no_hand(aa):
        aa = aa.reshape(aa.shape[0], 24, 3)
        return torch.cat([aa[:, :22], torch.zeros_like(aa[:, 22:])], dim=1).reshape(-1, 72)

    R = {v: [[], [], []] for v in VARS}
    pos = 0
    for inputs, targets, meta in loader:
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
        torch.manual_seed(args.seed)
        out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                    cam_bbox=inputs['cam_bbox'].to(dev).float())
        gt_mesh = targets['smpl_mesh_cam'].to(dev).float()
        sp = [ds.datalist[int(i)]['smpl_param'] for i in idx[pos:pos + B]]
        pos += B
        pose_gt = torch.as_tensor(np.stack([np.asarray(s['pose'], dtype=np.float32).reshape(-1)[:72] for s in sp]),
                                  device=dev)
        shape_gt = torch.as_tensor(np.stack([np.asarray(s['shape'], dtype=np.float32).reshape(-1)[:10] for s in sp]),
                                   device=dev)
        genders = [str(s.get('gender', 'neutral')) for s in sp]
        aa_p = no_hand(out['smpl_pose'].float().reshape(B, 72))
        sh_p = out['smpl_shape'].float()
        aa_g = no_hand(pose_gt)
        neu = layers['neutral']
        meshes = {
            'model': out['smpl_mesh_cam'].float(),
            'base': smpl(aa_p, sh_p, neu),
            'pose_gt': smpl(aa_g, sh_p, neu),
            'pose_body_gt': smpl(torch.cat([aa_p[:, :3], aa_g[:, 3:]], 1), sh_p, neu),
            'pose_root_gt': smpl(torch.cat([aa_g[:, :3], aa_p[:, 3:]], 1), sh_p, neu),
            'shape_gt': smpl(aa_p, shape_gt, neu),
            'pose_shape_gt': smpl(aa_g, shape_gt, neu),
        }
        full = torch.zeros_like(gt_mesh)                                             # dung lai GT dung gioi tinh
        for g in set(genders):
            sel = torch.as_tensor([k for k, gg in enumerate(genders) if gg == g], device=dev, dtype=torch.long)
            lay = layers[g] if g in layers else neu
            full[sel] = smpl(pose_gt[sel], shape_gt[sel], lay)
        meshes['gt_full_gender'] = full
        for v in VARS:
            for k, t in enumerate(metrics(meshes[v], gt_mesh)):
                R[v][k].append(t.cpu())
    res = {}
    for v in VARS:
        res[v] = [float(torch.cat(R[v][k]).mean()) for k in range(3)]
    return res, len(idx)


def report(name, res, n):
    b = res['base']
    print(f'=== ORACLE THAY THAM SO: {name} ({n} mau; MPJPE / PA / MPVPE mm, 14 khop) ===')
    print(f'{"bien the":16s} | {"MPJPE":>7s} {"PA":>7s} {"MPVPE":>7s} | {"dMPJPE":>7s} {"dPA":>7s} {"dMPVPE":>7s}')
    for v, o in res.items():
        d = [o[k] - b[k] for k in range(3)]
        print(f'{v:16s} | {o[0]:7.2f} {o[1]:7.2f} {o[2]:7.2f} | {d[0]:+7.2f} {d[1]:+7.2f} {d[2]:+7.2f}')
    print('(model phai = base; gt_full_gender phai ~ 0; camera GT = base vi do sau khi tru goc)')
    print()


def main():
    dev = torch.device('cuda')
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> nap {args.ckpt} (epoch {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)} key')
    model.eval()
    allr = {}
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        res, n = run_set(name, model, dev)
        report(name, res, n)
        allr[name] = {'n': n, **res}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'ckpt': args.ckpt, 'args': vars(args), 'res': allr}, f, indent=2)
    print('===> luu', args.out)


if __name__ == '__main__':
    main()
