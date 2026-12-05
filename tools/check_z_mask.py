"""
tools/check_z_mask.py -- Kiem tra mask truc z (IMGLIFT.pseudo_z_w) cua loss lifter TRUOC khi train. Khong train, khong sua file nao.

Ba nhom kiem tra:
  [B1] Co he is_3D dung tren du lieu THAT khong: lay mau qua dung duong train (core.base.get_jotr_train_dataset ->
       DataLoader mac dinh), thong ke meta['is_3D'] theo tung bo. Ky vong: Human36M, MuCo = 1; MSCOCO, CrowdPose = 0.
  [B2] Mask 0/1 co hoat dong dung khong (so + gradient) tren gt3d that, dung CHINH ham loss cua lifter (masked_pose_err,
       pseudo_sample_w): lech z / lech xy co chu y, tron mau gia + mocap trong 1 batch, doc gradient theo tung truc.
  [B3] Anh PNG: moi bo vai mau, ve bo xuong 3D mat truoc (x-y) + mat ben (z-y), nhan is_3D va thanh "z bi phat / khong".

Chay (tu thu muc goc FuseKin):
  python tools/check_z_mask.py --cfg config/train_img_lifter_v2_no3dpw_256k_fixflip_zmask.yaml
Ket qua: in ra man hinh (PASS / FAIL) + PNG trong experiment/_check_z_mask/. Thoat ma 1 neu co FAIL.
"""
import os
import sys

sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

EXPECT = {'Human36M': 1.0, 'MuCo': 1.0, 'MSCOCO': 0.0, 'CrowdPose': 0.0}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', required=True)
    p.add_argument('--sets', default='Human36M,MuCo,MSCOCO,CrowdPose')
    p.add_argument('--n_per_set', type=int, default=32)
    p.add_argument('--n_vis', type=int, default=4)
    p.add_argument('--pseudo_z_w', type=float, default=None, help='mac dinh: lay tu cfg.IMGLIFT.pseudo_z_w')
    p.add_argument('--out_dir', default='experiment/_check_z_mask')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    return p.parse_args()


FAILS = []


def check(ok, msg):
    print(('  [PASS] ' if ok else '  [FAIL] ') + msg)
    if not ok:
        FAILS.append(msg)


def draw_skeleton(canvas, pts2d, bones, ox, oy, scale, color):
    for a, b in bones:
        p, q = pts2d[a], pts2d[b]
        cv2.line(canvas, (int(ox + p[0] * scale), int(oy + p[1] * scale)),
                 (int(ox + q[0] * scale), int(oy + q[1] * scale)), color, 2)
    for p in pts2d:
        cv2.circle(canvas, (int(ox + p[0] * scale), int(oy + p[1] * scale)), 3, color, -1)


def main():
    args = parse_args()
    from core.config import cfg, update_config
    update_config(args.cfg)
    import __init_path  # noqa: F401
    from core.base import get_jotr_train_dataset
    from models.img_lifter import masked_pose_err, pseudo_sample_w, H36M_BONES

    zw = float(cfg.IMGLIFT.get('pseudo_z_w', 1.0)) if args.pseudo_z_w is None else float(args.pseudo_z_w)
    print(f'cfg={args.cfg} | pseudo_z_w={zw} | sup3d_mocap_only={bool(cfg.TRAIN.get("sup3d_mocap_only", False))}')
    check(bool(cfg.TRAIN.get('sup3d_mocap_only', False)), 'TRAIN.sup3d_mocap_only = True (neu False thi is_3D luon 1, mask khong co tac dung)')
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    # ---------------- B1: is_3D tren du lieu that ----------------
    print('\n[B1] meta[is_3D] theo tung bo (qua dung duong train):')
    samples = {}                     # ten -> dict(gt3d (n,17,3), is3d (n,), valid (n,))
    for name in args.sets.split(','):
        ds = get_jotr_train_dataset(name, args)
        idx = rng.choice(len(ds), size=min(args.n_per_set, len(ds)), replace=False).tolist()
        sub = torch.utils.data.Subset(ds, idx)
        ld = DataLoader(sub, batch_size=len(idx), shuffle=False, num_workers=args.workers)
        inputs, targets, meta = next(iter(ld))
        has_key = 'is_3D' in meta
        check(has_key, f'{name}: meta co key is_3D (qua wrapper Human36M17Dataset / lift_only)')
        if not has_key:
            continue
        is3d = meta['is_3D'].float().reshape(-1)
        vals = sorted(set(is3d.tolist()))
        exp = EXPECT.get(name)
        check(exp is None or vals == [exp], f'{name}: is_3D = {vals} (ky vong [{exp}]) tren {len(idx)} mau')
        samples[name] = {'gt3d': targets['orig_joint_cam'].float(), 'is3d': is3d,
                         'valid': meta['is_valid_fit'].float().reshape(-1), 'img': inputs['img'].float()}
        g = samples[name]['gt3d']
        print(f'     {name}: gt3d {tuple(g.shape)}, |z| TB {g[..., 2].abs().mean() * 1000:.0f} mm, |x| TB {g[..., 0].abs().mean() * 1000:.0f} mm, '
              f'valid {int(samples[name]["valid"].sum())}/{len(idx)}')

    if not samples:
        print('Khong co mau nao -> dung.')
        sys.exit(1)

    # ---------------- B2: so + gradient ----------------
    print(f'\n[B2] Mask so + gradient (pseudo_z_w = {zw}) tren gt3d that, tron mau gia + mocap trong 1 batch:')
    gt = torch.cat([v['gt3d'] for v in samples.values()], 0)
    is3d = torch.cat([v['is3d'] for v in samples.values()], 0)
    perm = torch.as_tensor(rng.permutation(len(gt)))                 # xao tron: mask phai di theo MAU, khong theo vi tri
    gt, is3d = gt[perm], is3d[perm]
    pseudo, mocap = is3d < 0.5, is3d > 0.5
    print(f'     batch: {int(pseudo.sum())} mau gia (is_3D=0), {int(mocap.sum())} mau mocap (is_3D=1)')

    off = torch.zeros_like(gt)
    off[..., 2] = 0.1                                                # chi lech z 100 mm moi khop
    err_z = masked_pose_err(gt + off, gt, is3d, zw) * 1000
    exp_pseudo_z = 100.0 * zw
    check(torch.allclose(err_z[mocap], torch.full_like(err_z[mocap], 100.0), atol=1e-2) if mocap.any() else True,
          f'lech CHI z 100 mm: mau mocap bi phat day du ({err_z[mocap].mean().item() if mocap.any() else 0:.2f} mm, ky vong 100)')
    check(torch.allclose(err_z[pseudo], torch.full_like(err_z[pseudo], exp_pseudo_z), atol=1e-2) if pseudo.any() else True,
          f'lech CHI z 100 mm: mau gia bi phat {err_z[pseudo].mean().item() if pseudo.any() else 0:.2f} mm (ky vong {exp_pseudo_z:.0f})')

    off = torch.zeros_like(gt)
    off[..., 0] = 0.1                                                # chi lech x 100 mm
    err_x = masked_pose_err(gt + off, gt, is3d, zw) * 1000
    check(torch.allclose(err_x, torch.full_like(err_x, 100.0), atol=1e-2),
          f'lech CHI x 100 mm: MOI mau (gia lan mocap) van bi phat day du ({err_x.min().item():.2f}..{err_x.max().item():.2f} mm, ky vong 100)')

    pred = (gt + 0.05 * torch.randn_like(gt)).requires_grad_(True)
    masked_pose_err(pred, gt, is3d, zw).sum().backward()
    gz = pred.grad[..., 2].abs().sum(-1)                             # (B,) tong |grad z| theo mau
    gxy = pred.grad[..., :2].abs().sum((-1, -2))
    if pseudo.any():
        exp0 = zw == 0.0
        check((gz[pseudo].max().item() == 0.0) if exp0 else (gz[pseudo].min().item() > 0.0),
              f'gradient z mau gia: max {gz[pseudo].max().item():.2e}, min {gz[pseudo].min().item():.2e} ({"ky vong = 0" if exp0 else "ky vong > 0"})')
        check(gxy[pseudo].min().item() > 0.0, f'gradient x, y mau gia van > 0 (min {gxy[pseudo].min().item():.2e})')
    if mocap.any():
        check(gz[mocap].min().item() > 0.0, f'gradient z mau mocap > 0 (min {gz[mocap].min().item():.2e})')

    # zw = 1 hoac is3d None phai trung khop hanh vi cu
    old = torch.norm(gt + 0.05 - gt, dim=-1).mean(-1)
    new1 = masked_pose_err(gt + 0.05, gt, is3d, 1.0)
    new_none = masked_pose_err(gt + 0.05, gt, None, zw)
    check(torch.allclose(old, new1) and torch.allclose(old, new_none), 'pseudo_z_w = 1 hoac is3d = None: trung khop 100% voi cong thuc cu')
    sw = pseudo_sample_w(is3d, zw)
    if sw is not None:
        check(torch.all(sw[mocap] == 1.0) and torch.all(sw[pseudo] == zw), f'trong so mau (cho loss goc): mocap = 1, gia = {zw}')

    # ---------------- B3: PNG ----------------
    print(f'\n[B3] Ve PNG vao {args.out_dir}/')
    for name, v in samples.items():
        n = min(args.n_vis, len(v['gt3d']))
        W, H = 360, 360
        canvas = np.full((H * 2, W * n, 3), 255, np.uint8)
        for k in range(n):
            g = v['gt3d'][k].numpy()
            flag = float(v['is3d'][k])
            wz = flag + (1 - flag) * zw
            sc = 160.0 / max(np.abs(g).max(), 1e-3)
            front = np.stack([g[:, 0], g[:, 1]], -1)                 # x-y (y xuong)
            side = np.stack([g[:, 2], g[:, 1]], -1)                  # z-y
            ox = k * W + W // 2
            draw_skeleton(canvas, front, H36M_BONES, ox, H // 2, sc, (200, 120, 0))
            draw_skeleton(canvas, side, H36M_BONES, ox, H + H // 2, sc, (0, 0, 220) if wz < 1 else (0, 150, 0))
            cv2.putText(canvas, f'{name} #{k} is_3D={int(flag)}', (k * W + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(canvas, 'mat truoc x-y: luon bi phat', (k * W + 8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 120, 0), 1)
            cv2.putText(canvas, f'mat ben z-y: he so phat z = {wz:g}' + ('  (BI MASK)' if wz < 1 else ''),
                        (k * W + 8, H + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220) if wz < 1 else (0, 150, 0), 1)
        path = os.path.join(args.out_dir, f'zmask_{name}.png')
        cv2.imwrite(path, canvas)
        print('     ', path)

    # luoi gradient theo mau (xanh = z duoc phat, do = z bi mask, o 1 dong / mau)
    n_show = min(len(gt), 48)
    bar = np.full((n_show * 14 + 20, 520, 3), 255, np.uint8)
    cv2.putText(bar, 'grad |z| / |x,y| tung mau (do: is_3D=0, xanh: is_3D=1)', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    gmax = max(float(gz.max()), float(gxy.max()), 1e-9)
    for r in range(n_show):
        col = (0, 0, 220) if pseudo[r] else (0, 150, 0)
        y0 = 20 + r * 14
        cv2.rectangle(bar, (10, y0), (10 + int(240 * float(gxy[r]) / gmax), y0 + 5), (200, 120, 0), -1)
        cv2.rectangle(bar, (10, y0 + 6), (10 + int(240 * float(gz[r]) / gmax), y0 + 11), col, -1)
        cv2.putText(bar, f'#{r} is_3D={int(is3d[r])} gz={float(gz[r]):.1e}', (270, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
    cv2.imwrite(os.path.join(args.out_dir, 'zmask_gradient_per_sample.png'), bar)
    print('      ', os.path.join(args.out_dir, 'zmask_gradient_per_sample.png'))

    print('\n=== KET LUAN: ' + ('TAT CA PASS -> mask hoat dong dung, co the train.' if not FAILS else f'{len(FAILS)} FAIL -> KHONG train, xem cac dong [FAIL] o tren.'))
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
