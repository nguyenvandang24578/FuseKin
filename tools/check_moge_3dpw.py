"""
tools/check_moge_3dpw.py -- Kiem tra MoGe-2 co du thong tin hinh hoc o co tay chan tren 3DPW
(2026-12-12, nguoi dung duyet; thiet ke: 03_MODEL_ARCHITECTURE_IDEA.md muc 10).
Chi doc du lieu + chay MoGe-2 dong bang; KHONG dung mo hinh FuseKin (chi dung lop SMPL de tao GT).
Do 3 thu, tach theo trang thai khop GT (thay / tu che / bi nguoi khac che):
  (1) Align (scale + tinh tien, dang dong) giua diem MoGe tai pixel GT cua khop va khop GT -> phan du (mm).
  (2) Thu tu truoc / sau giua cap khop cung nguoi chenh > --pair_thr (m) theo GT.
  (3) Huong doan chi tu normal (truc = vector rieng nho nhat cua sum n n^T) so voi xuong GT,
      va kha nang go mo ho truoc / sau (xuong lat dau truc z cho cung hinh chieu).
Luu y: trang thai khop lay tu z-buffer GT (chi nguoi CO nhan trong 3DPW; nguoi qua duong khong nhan -> khong tinh la che).
Chay (env moge, tu thu muc FuseKin):
  python tools/check_moge_3dpw.py --split validation --seqs courtyard_hug_00 --stride 10 --max_imgs 60 --vis 10
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np
import torch
from scipy.ndimage import minimum_filter

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
sys.path.insert(0, osp.join(ROOT, 'lib'))
from core.config import cfg          # noqa: E402
from utils.smpl import SMPL          # noqa: E402

H36M = ('Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip', 'L_Knee', 'L_Ankle', 'Torso', 'Neck', 'Nose', 'Head_top',
        'L_Shoulder', 'L_Elbow', 'L_Wrist', 'R_Shoulder', 'R_Elbow', 'R_Wrist')
GROUP = {'than': (0, 1, 4, 7, 8, 9, 10, 11, 14), 'tay': (12, 13, 15, 16), 'chan': (2, 3, 5, 6)}
BONES = {'canh tay T': (11, 12), 'cang tay T': (12, 13), 'canh tay P': (14, 15), 'cang tay P': (15, 16),
         'dui P': (1, 2), 'cang chan P': (2, 3), 'dui T': (4, 5), 'cang chan T': (5, 6)}
KEY_PAIRS = [(13, 8), (16, 8), (12, 8), (15, 8), (5, 0), (2, 0), (6, 0), (3, 0), (13, 16), (6, 3)]
ST = ('thay', 'tu che', 'nguoi khac che', 'ngoai anh')
ST_COL = ((80, 200, 80), (0, 170, 255), (40, 40, 230), (150, 150, 150))   # BGR


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--split', default='validation', choices=['train', 'validation', 'test'])
    p.add_argument('--seqs', default='', help='danh sach sequence, phay ngan cach ("" = tat ca)')
    p.add_argument('--stride', type=int, default=10, help='lay 1 khung / stride trong moi sequence')
    p.add_argument('--max_imgs', type=int, default=60)
    p.add_argument('--moge', default='microsoft/moge-2-vitl-normal')
    p.add_argument('--use_gt_fov', action='store_true', help='truyen FOV that cua 3DPW cho MoGe (mac dinh: MoGe tu doan)')
    p.add_argument('--res_level', type=int, default=9)
    p.add_argument('--no_fp16', action='store_true')
    p.add_argument('--pair_thr', type=float, default=0.10, help='cap khop chenh sau > nguong nay (m) moi tinh thu tu')
    p.add_argument('--self_thr', type=float, default=0.20, help='be mat cua chinh nguoi do o truoc khop > nguong -> tu che')
    p.add_argument('--win', type=int, default=2, help='ban kinh cua so lay median quanh pixel khop')
    p.add_argument('--ds', type=int, default=2, help='he so thu nho luoi z-buffer GT')
    p.add_argument('--vis', type=int, default=10, help='so nguoi luu hinh')
    p.add_argument('--img_root', default='', help='thu muc anh ("" = thu lan luot cac vi tri quen thuoc)')
    p.add_argument('--out', default=osp.join(ROOT, 'output', 'check_moge'))
    return p.parse_args()


def find_img(args, seq, fname):
    cands = [osp.join(args.img_root, seq, fname)] if args.img_root else []
    base = cfg.DATASET.jotr_data_root
    cands += [osp.join(base, 'PW3D', 'imageFiles', seq, fname), osp.join(base, 'PW3D', 'data', 'imageFiles', seq, fname),
              osp.join(base, seq, fname)]
    for c in cands:
        if osp.isfile(c):
            return c
    return None


def load_split(args):
    path = osp.join(cfg.DATASET.jotr_data_root, 'PW3D', f'3DPW_latest_{args.split}.json')
    with open(path) as f:
        db = json.load(f)
    seqs = {s for s in args.seqs.split(',') if s}
    imgs = {im['id']: im for im in db['images'] if not seqs or im['sequence'] in seqs}
    anns = {}
    for a in db['annotations']:
        if a['image_id'] in imgs:
            anns.setdefault(a['image_id'], []).append(a)
    by_seq = {}
    for iid, im in imgs.items():
        if iid in anns:
            by_seq.setdefault(im['sequence'], []).append(im)
    out = []
    for s in sorted(by_seq):
        lst = sorted(by_seq[s], key=lambda im: im['file_name'])
        out += lst[::max(1, args.stride)]
    return out[:args.max_imgs], anns


def gt_person(smpl, reg, ann):
    """Mesh (6890, 3) va 17 khop H36M (17, 3) trong he camera 3DPW (met)."""
    sp = ann['smpl_param']
    pose = torch.FloatTensor(sp['pose']).view(1, -1)
    shape = torch.FloatTensor(sp['shape']).view(1, -1)
    trans = torch.FloatTensor(sp['trans']).view(1, 3)
    with torch.no_grad():
        mesh, _ = smpl.layer[sp['gender']](pose, shape, trans)
    mesh = mesh.numpy().reshape(-1, 3).astype(np.float64)
    if np.median(mesh[:, 2]) > 50:          # phong truong hop lop SMPL tra mm
        mesh = mesh / 1000.0
    return mesh, reg @ mesh


def proj(X, f, c):
    z = np.maximum(X[..., 2], 1e-6)
    return np.stack([f[0] * X[..., 0] / z + c[0], f[1] * X[..., 1] / z + c[1]], -1)


def gt_zbuffer(meshes, f, c, H, W, ds):
    """z-buffer GT bang cach rai dinh mesh len luoi thu nho; tra zbuf (h, w), owner (h, w), zp (P, h, w)."""
    h, w = (H + ds - 1) // ds, (W + ds - 1) // ds
    zp = np.full((len(meshes), h, w), np.inf)
    for i, m in enumerate(meshes):
        uv = proj(m, f, c) / ds
        ui, vi = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h) & (m[:, 2] > 0)
        np.minimum.at(zp[i], (vi[ok], ui[ok]), m[ok, 2])
        zp[i] = minimum_filter(zp[i], size=5, mode='constant', cval=np.inf)   # lap lo hong giua cac dinh
    zbuf = zp.min(0)
    owner = np.where(np.isfinite(zbuf), zp.argmin(0), -1)
    return zbuf, owner, zp


def joint_status(J, uv, p, zbuf, owner, zp, H, W, ds, self_thr):
    st = np.zeros(len(J), int)
    for j in range(len(J)):
        u, v = uv[j]
        if not (0 <= u < W and 0 <= v < H) or J[j, 2] <= 0:
            st[j] = 3
            continue
        cv_, cu = int(v) // ds, int(u) // ds
        o = owner[cv_, cu]
        if o >= 0 and o != p and zbuf[cv_, cu] < J[j, 2]:
            st[j] = 2
        elif np.isfinite(zp[p, cv_, cu]) and zp[p, cv_, cu] < J[j, 2] - self_thr:
            st[j] = 1
    return st


def sample(arr, u, v, r):
    H, W = arr.shape[:2]
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < W and 0 <= v < H):
        return np.full(arr.shape[2], np.nan)
    patch = arr[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].reshape(-1, arr.shape[2])
    patch = patch[np.isfinite(patch).all(1)]
    return np.median(patch, 0) if len(patch) else np.full(arr.shape[2], np.nan)


def limb_axis(normal, owner, p, uv0, uv1, ds):
    """Truc doan chi tu normal trong dai hep doc xuong 2D GT, chi lay pixel thuoc chinh nguoi p (owner GT)."""
    d = uv1 - uv0
    L = np.linalg.norm(d)
    if L < 15:
        return None, 0
    d = d / L
    q = np.array([-d[1], d[0]])
    hw = max(2.0, 0.10 * L)
    H, W = normal.shape[:2]
    ns = []
    for t in np.linspace(0.2, 0.8, 13):
        for o in np.linspace(-hw, hw, 5):
            u, v = uv0 + t * L * d + o * q
            ui, vi = int(round(u)), int(round(v))
            if not (0 <= ui < W and 0 <= vi < H) or owner[vi // ds, ui // ds] != p:
                continue
            n = normal[vi, ui]
            if np.isfinite(n).all() and np.linalg.norm(n) > 0.5:
                ns.append(n / np.linalg.norm(n))
    if len(ns) < 15:
        return None, len(ns)
    N = np.array(ns)
    _, vec = np.linalg.eigh(N.T @ N)
    return vec[:, 0], len(ns)


def angle(a, b, absdot=False):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    c = abs(c) if absdot else c
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def save_vis(path, img, normal, depth, bbox, uv, st, s):
    x, y, w, h = [int(v) for v in bbox]
    pad = int(0.15 * max(w, h))
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return
    rgb = img[y0:y1, x0:x1].copy()
    nm = normal[y0:y1, x0:x1].copy()
    nm = np.where(np.isfinite(nm), nm, 0.0)
    nmv = cv2.cvtColor(((nm * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    dp = depth[y0:y1, x0:x1].copy()
    fin = np.isfinite(dp)
    dv = np.zeros(dp.shape, np.uint8)
    if fin.any():
        lo, hi = np.percentile(dp[fin], [2, 60])           # thang mau theo vung nguoi -> thay chenh lech trong 1 nguoi
        dv[fin] = (255 * (1 - np.clip((dp[fin] - lo) / max(hi - lo, 1e-3), 0, 1))).astype(np.uint8)
    dvv = cv2.applyColorMap(dv, cv2.COLORMAP_TURBO)
    for j, (u, v) in enumerate(uv):
        if st[j] == 3:
            continue
        pt = (int(u - x0), int(v - y0))
        for im in (rgb, nmv, dvv):
            cv2.circle(im, pt, max(3, (y1 - y0) // 80), ST_COL[st[j]], -1)
    panel = np.concatenate([rgb, nmv, dvv], 1)
    sc = 900.0 / panel.shape[1] if panel.shape[1] > 900 else 1.0
    panel = cv2.resize(panel, None, fx=sc, fy=sc)
    cv2.putText(panel, f's={s:.3f}' if s == s else 's=nan', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imwrite(path, panel)


def fmt(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return 'n=0'
    return f'TB {x.mean():.1f} | trung vi {np.median(x):.1f} | n={len(x)}'


def main():
    args = parse()
    os.makedirs(osp.join(args.out, 'vis'), exist_ok=True)
    from moge.model.v2 import MoGeModel
    dev = torch.device('cuda')
    model = MoGeModel.from_pretrained(args.moge).to(dev).eval()
    smpl = SMPL()
    reg = np.load(osp.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')).astype(np.float64)
    imgs, anns = load_split(args)
    print(f'[check_moge] {len(imgs)} anh, split {args.split}, seqs {args.seqs or "tat ca"}, moge {args.moge}, '
          f'gt_fov {args.use_gt_fov}')

    rec = []        # moi nguoi: dict
    n_vis, t0 = 0, time.time()
    for k, im in enumerate(imgs):
        path = find_img(args, im['sequence'], im['file_name'])
        if path is None:
            print(f'  [bo qua] khong tim thay anh {im["sequence"]}/{im["file_name"]}')
            continue
        img = cv2.imread(path)
        H, W = img.shape[:2]
        f = np.array(im['cam_param']['focal'], float)
        c = np.array(im['cam_param']['princpt'], float)
        t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(dev).float().permute(2, 0, 1) / 255.0
        kw = dict(resolution_level=args.res_level, use_fp16=not args.no_fp16)
        if args.use_gt_fov:
            kw['fov_x'] = float(np.degrees(2 * np.arctan(W / (2 * f[0]))))
        with torch.no_grad():
            out = model.infer(t, **kw)
        pts = out['points'].float().cpu().numpy()
        nor = out['normal'].float().cpu().numpy() if 'normal' in out else None
        dep = out['depth'].float().cpu().numpy()
        pts[~np.isfinite(pts).all(-1)] = np.nan
        if nor is None:
            raise RuntimeError('checkpoint MoGe khong co normal -> dung ban *-normal')

        people = anns[im['id']]
        gts = [gt_person(smpl, reg, a) for a in people]
        zbuf, owner, zp = gt_zbuffer([g[0] for g in gts], f, c, H, W, args.ds)
        for p, (a, (mesh, J)) in enumerate(zip(people, gts)):
            uv = proj(J, f, c)
            st = joint_status(J, uv, p, zbuf, owner, zp, H, W, args.ds, args.self_thr)
            P = np.stack([sample(pts, u, v, args.win) for u, v in uv])
            ok = (st == 0) & np.isfinite(P).all(1)
            s, tt, Pa = np.nan, np.full(3, np.nan), np.full_like(P, np.nan)
            if ok.sum() >= 4:
                A, B = P[ok], J[ok]
                am, bm = A.mean(0), B.mean(0)
                s = float(((A - am) * (B - bm)).sum() / max(((A - am) ** 2).sum(), 1e-9))
                tt = bm - s * am
                Pa = s * P + tt
            bones = {}
            for name, (i0, i1) in BONES.items():
                if st[i0] != 0 or st[i1] != 0:
                    continue
                ax, n_px = limb_axis(nor, owner, p, uv[i0], uv[i1], args.ds)
                b = J[i1] - J[i0]
                bones[name] = dict(b=b, ax=ax, n_px=n_px, bm=Pa[i1] - Pa[i0])
            rec.append(dict(seq=im['sequence'], file=im['file_name'], pid=p, J=J, st=st, P=P, Pa=Pa, s=s, bones=bones))
            if n_vis < args.vis and np.isfinite(s):
                save_vis(osp.join(args.out, 'vis', f'{im["sequence"]}_{osp.splitext(im["file_name"])[0]}_p{p}.jpg'),
                         img, nor, dep, a['bbox'], uv, st, s)
                n_vis += 1
        if k % 10 == 0:
            print(f'  {k + 1}/{len(imgs)} anh, {len(rec)} nguoi, {time.time() - t0:.0f}s')
    if not rec:
        print('[check_moge] khong co mau nao')
        return
    report(args, rec)


def report(args, rec):
    L = []
    pr = lambda *x: (print(*x), L.append(' '.join(str(v) for v in x)))
    fit = [r for r in rec if np.isfinite(r['s'])]
    pr(f'\n===== KET QUA ({len(rec)} nguoi, fit duoc {len(fit)}; anh {len({(r["seq"], r["file"]) for r in rec})}) =====')
    stc = np.concatenate([r['st'] for r in rec])
    pr('Trang thai khop GT: ' + ', '.join(f'{ST[i]} {np.mean(stc == i) * 100:.1f}%' for i in range(4)))
    sv = np.array([r['s'] for r in fit])
    pr(f'Scale s sau Align: trung vi {np.median(sv):.3f}, p10-p90 {np.percentile(sv, 10):.3f}-{np.percentile(sv, 90):.3f} '
       f'(1.0 = MoGe dung ty le met)')

    # (1) phan du sau Align, va sau khi tru do lech theo tung khop (do sau duoi da, uoc tren chinh du lieu nay)
    E = np.stack([r['J'] - r['Pa'] for r in fit])                    # (N, 17, 3) met
    S = np.stack([r['st'] for r in fit])
    off = np.array([np.nanmedian(np.where((S[:, j] == 0)[:, None], E[:, j], np.nan), 0) for j in range(17)])
    off = np.nan_to_num(off)
    pr('\n(1) Phan du sau Align (mm). "tru lech" = tru do lech trung vi theo tung khop (mang se hoc duoc).')
    for g, idx in GROUP.items():
        for stt in (0, 1, 2):
            m = np.isin(np.arange(17), idx)[None] & (S == stt)
            if not m.any():
                continue
            e_raw = np.linalg.norm(E[m], axis=-1) * 1000
            e_off = np.linalg.norm((E - off[None])[m], axis=-1) * 1000
            ez = np.abs((E - off[None])[m][:, 2]) * 1000
            pr(f'  {g:5s} | {ST[stt]:15s} | 3D tho: {fmt(e_raw)} | 3D tru lech: {fmt(e_off)} | rieng do sau: {fmt(ez)}')

    # (2) thu tu truoc / sau
    pr(f'\n(2) Dung thu tu truoc/sau, cap khop cung nguoi, ca hai "thay", chenh GT > {args.pair_thr * 100:.0f} cm')
    acc_all, acc_raw, per_pair = [], [], {}
    for r in fit:
        z_gt, z_pr, z_rw = r['J'][:, 2], r['Pa'][:, 2] + off[:, 2], r['Pa'][:, 2]
        for i in range(17):
            for j in range(i + 1, 17):
                if r['st'][i] or r['st'][j] or abs(z_gt[i] - z_gt[j]) <= args.pair_thr:
                    continue
                if not (np.isfinite(z_pr[i]) and np.isfinite(z_pr[j])):
                    continue
                g = np.sign(z_gt[i] - z_gt[j])
                acc_all.append(np.sign(z_pr[i] - z_pr[j]) == g)
                acc_raw.append(np.sign(z_rw[i] - z_rw[j]) == g)
                for a, b in KEY_PAIRS:
                    if {a, b} == {i, j}:
                        per_pair.setdefault((a, b), []).append(np.sign(z_pr[i] - z_pr[j]) == g)
    if acc_all:
        pr(f'  Tat ca cap: {np.mean(acc_all) * 100:.1f}% (tru lech) | {np.mean(acc_raw) * 100:.1f}% (tho) | n={len(acc_all)} '
           f'(doan bua = 50%)')
    for (a, b), v in per_pair.items():
        pr(f'  {H36M[a]:>10s} vs {H36M[b]:<10s}: {np.mean(v) * 100:.1f}% (n={len(v)})')

    # (3) huong doan chi
    pr('\n(3) Huong doan chi (do). normal: truc tu normal (khong dau); 2D: doan nam trong mat phang anh (moc so sanh);'
       '\n    depth: vector giua 2 diem be mat da Align. "go mo ho": chi xuong co |b_z| > 0.3 (chui ra truoc / sau ro).')
    for name in BONES:
        an, a2, ad, rn, rd = [], [], [], [], []
        for r in fit:
            bo = r['bones'].get(name)
            if bo is None:
                continue
            b = bo['b'] / np.linalg.norm(bo['b'])
            b2 = np.array([b[0], b[1], 0.0])
            a2.append(angle(b2, b, absdot=True))
            if bo['ax'] is not None:
                an.append(angle(bo['ax'], b, absdot=True))
            if np.isfinite(bo['bm']).all():
                ad.append(angle(bo['bm'], b))
            if abs(b[2]) > 0.3:
                bf = np.array([b[0], b[1], -b[2]])
                if bo['ax'] is not None:
                    rn.append(abs(np.dot(bo["ax"], b)) > abs(np.dot(bo["ax"], bf)))
                if np.isfinite(bo['bm']).all():
                    rd.append(np.sign(bo['bm'][2]) == np.sign(b[2]))
        if not a2:
            continue
        go = f'go mo ho: normal {np.mean(rn) * 100:.0f}% (n={len(rn)}), depth {np.mean(rd) * 100:.0f}% (n={len(rd)})' \
            if rn or rd else 'go mo ho: n=0'
        pr(f'  {name:12s} | normal {fmt(an)} | 2D {fmt(a2)} | depth {fmt(ad)} | {go}')
    pr('  Ghi chu: "go mo ho" cua normal dung = truc gan xuong that hon xuong lat (vuong goc normal nhieu hon).')

    with open(osp.join(args.out, 'report.txt'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    np.save(osp.join(args.out, 'records.npy'), np.array(rec, dtype=object), allow_pickle=True)
    print(f'\n[check_moge] luu {osp.join(args.out, "report.txt")}, records.npy, vis/')


if __name__ == '__main__':
    main()
