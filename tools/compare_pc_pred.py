"""
tools/compare_pc_pred.py -- So 2 mo hinh tren CUNG tung mau / tung khop cua 3DPW-PC: phan chenh nam o dau?

Chi doc 2 file pred.npz do tools/diag_vown_pc.py luu. Khong can GPU, khong nap mo hinh.
Quy uoc: delta = B - A (duong = B kem hon). Dat A = sflean_v2_psmesh, B = ifgate_v1.

  1. Tach theo phep can: MPJPE -> sau khi xoay cung theo THAN (Pelvis, 2 hong, co, 2 vai) -> PA. Phan mat di sau khi xoay
     theo than = loi HUONG XOAY toan than; phan con lai o PA = loi DANG.
  2. Tach theo loai khop: phan dong gop cua moi loai CONG LAI DUNG BANG delta (14 khop).
  3. Truc anh (xy) va do sau (z), nham trai / phai, goc xoay than, theo ten khop, theo sequence, do tap trung cua delta.

Chay:
  python tools/compare_pc_pred.py --a output/diag_vown_3dpw-pc_sflean_v2_psmesh/pred.npz \
      --b output/diag_vown_3dpw-pc_ifgate_v1/pred.npz
"""
import argparse
import os
import os.path as osp

import numpy as np

JNAME = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
         'LShoulder', 'LElbow', 'LWrist', 'RShoulder', 'RElbow', 'RWrist')
TORSO = [0, 1, 4, 8, 11, 14]
LR = ((1, 4), (2, 5), (3, 6), (11, 14), (12, 15), (13, 16))
CLS = ('thay ro', 'nguoi khac che', 'tu che', 'bien / nua che', 'ngoai crop')


def rot_fit(X, Y):
    """R (N, 3, 3) cuc tieu ||X R^T - Y|| quanh goc toa do (Pelvis), det = +1."""
    U, _, Vt = np.linalg.svd(np.einsum('nki,nkj->nij', X, Y))
    V = np.swapaxes(Vt, 1, 2)
    D = np.tile(np.eye(3), (len(X), 1, 1))
    D[:, 2, 2] = np.sign(np.linalg.det(V @ np.swapaxes(U, 1, 2)))
    return V @ D @ np.swapaxes(U, 1, 2)


def procrustes(X, Y):
    """Can ti le + xoay + tinh tien, tra X da can (N, K, 3)."""
    mx, my = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    X0, Y0 = X - mx, Y - my
    R = rot_fit(X0, Y0)
    XR = np.einsum('nij,nkj->nki', R, X0)
    s = (XR * Y0).sum((1, 2)) / np.maximum((X0 ** 2).sum((1, 2)), 1e-12)
    return s[:, None, None] * XR + my


def err(a, b):
    return np.linalg.norm(a - b, axis=-1) * 1000.0


def analyse(P, G, ev):
    """P, G (N, 17, 3) met, goc Pelvis."""
    R = rot_fit(P[:, TORSO], G[:, TORSO])
    Pt = np.einsum('nij,nkj->nki', R, P)
    ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)))
    sw = P.copy()
    for i, j in LR:
        sw[:, [i, j]] = P[:, [j, i]]
    e = err(P, G)
    return dict(e=e[:, ev], et=err(Pt, G)[:, ev], ep=err(procrustes(P[:, ev], G[:, ev]), G[:, ev]), ang=ang,
                xy=np.linalg.norm((P - G)[:, ev, :2], axis=-1) * 1000.0, z=np.abs((P - G)[:, ev, 2]) * 1000.0,
                swap=err(sw, G)[:, ev].mean(1) < 0.8 * e[:, ev].mean(1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--a', required=True, help='pred.npz mo hinh A (moc)')
    p.add_argument('--b', required=True, help='pred.npz mo hinh B')
    p.add_argument('--out', default='output/compare_pc_pred')
    args = p.parse_args()
    A, B = np.load(args.a), np.load(args.b)
    if not np.array_equal(A['index'], B['index']):
        raise SystemExit('2 file khong cung tap mau (index lech): chay lai voi cung --set / --num / --seed')
    gt_gap = float(np.abs(A['gt'] - B['gt']).max()) * 1000.0
    if gt_gap > 0.1:
        raise SystemExit(f'GT 2 file lech {gt_gap:.2f} mm')
    G, ev = A['gt'].astype(np.float64), A['eval_joint'].astype(int)
    a, b = (analyse(X['pred'].astype(np.float64), G, ev) for X in (A, B))
    N, K = a['e'].shape
    na, nb = str(A['name']), str(B['name'])
    L = []

    def log(s=''):
        print(s)
        L.append(s)

    log(f'A = {na} | B = {nb} | {N} mau, 14 khop | delta = B - A, mm, duong = B kem hon')
    log(f'lifter lech giua 2 lan chay: toi da {err(A["lift"], B["lift"]).max():.2f} mm (nen ~ 0: cung dau vao)')

    log('\n1. Huong xoay toan than hay dang?')
    m = [(k, a[t].mean(), b[t].mean()) for k, t in (('MPJPE', 'e'), ('sau xoay theo than', 'et'), ('PA-MPJPE', 'ep'))]
    for k, x, y in m:
        log(f'  {k:20s} A {x:6.2f} | B {y:6.2f} | delta {y - x:+.2f}')
    d0, dt = m[0][2] - m[0][1], m[1][2] - m[1][1]
    log(f'  -> do huong xoay than: {d0 - dt:+.2f} | con lai sau khi xoay dung than: {dt:+.2f}')
    log(f'  goc lech huong than (do): trung vi A {np.median(a["ang"]):.1f} / B {np.median(b["ang"]):.1f} | '
        f'% mau > 30 do: A {100 * (a["ang"] > 30).mean():.1f} / B {100 * (b["ang"] > 30).mean():.1f} | '
        f'% mau > 90 do: A {100 * (a["ang"] > 90).mean():.1f} / B {100 * (b["ang"] > 90).mean():.1f}')
    log(f'  % mau doi trai <-> phai thi loi giam > 20%: A {100 * a["swap"].mean():.1f} / B {100 * b["swap"].mean():.1f}')
    log(f'  mat phang anh (xy): A {a["xy"].mean():.2f} / B {b["xy"].mean():.2f} ({(b["xy"] - a["xy"]).mean():+.2f}) | '
        f'do sau |z|: A {a["z"].mean():.2f} / B {b["z"].mean():.2f} ({(b["z"] - a["z"]).mean():+.2f})')

    log('\n2. Loai khop (cot "dong gop" cong lai = delta MPJPE / PA)')
    uv = A['uv'][:, ev]
    inside = ((uv >= 3) & (uv < 253)).all(-1)
    c0 = A['cls'][:, ev]
    cls = np.select([c0 == 1, c0 == 2, c0 == 3, inside], [0, 1, 2, 3], default=4)
    log(f'  {"loai":16s} {"% khop":>7s} | {"A":>7s} {"B":>7s} {"delta":>7s} {"dong gop":>9s} | '
        f'{"PA A":>7s} {"PA B":>7s} {"dong gop":>9s}')
    for k, nm in enumerate(CLS):
        q = cls == k
        if not q.any():
            continue
        log(f'  {nm:16s} {100 * q.mean():6.1f}% | {a["e"][q].mean():7.2f} {b["e"][q].mean():7.2f} '
            f'{(b["e"] - a["e"])[q].mean():+7.2f} {(b["e"] - a["e"])[q].sum() / (N * K):+9.2f} | '
            f'{a["ep"][q].mean():7.2f} {b["ep"][q].mean():7.2f} {(b["ep"] - a["ep"])[q].sum() / (N * K):+9.2f}')

    log('\n3. Theo khop (delta MPJPE | delta PA)')
    log('  ' + ' | '.join(f'{JNAME[j]} {(b["e"] - a["e"])[:, i].mean():+.1f} / {(b["ep"] - a["ep"])[:, i].mean():+.1f}'
                          for i, j in enumerate(ev)))

    d, dp = b['e'].mean(1) - a['e'].mean(1), b['ep'].mean(1) - a['ep'].mean(1)
    log('\n4. Theo sequence')
    for s in np.unique(A['seq']):
        q = A['seq'] == s
        log(f'  {s:32s} n {int(q.sum()):4d} | MPJPE A {a["e"][q].mean():6.1f} -> B {b["e"][q].mean():6.1f} ({d[q].mean():+6.2f}) | '
            f'PA ({dp[q].mean():+6.2f}) | dong gop {d[q].sum() / N:+.2f}')

    log('\n5. Do tap trung')
    o = np.sort(d)[::-1]
    k = max(N // 10, 1)
    log(f'  trung vi delta {np.median(d):+.2f} | B kem hon o {100 * (d > 0).mean():.1f}% mau')
    log(f'  10% mau B thua nhieu nhat dong gop {o[:k].sum() / N:+.2f} | 10% mau B thang nhieu nhat dong gop {o[-k:].sum() / N:+.2f}')
    n_occ = (A['cls'] == 2).sum(1)
    for nm, q in (('0 khop bi che', n_occ == 0), ('1-2 khop', (n_occ > 0) & (n_occ < 3)), ('>= 3 khop', n_occ >= 3)):
        if q.any():
            log(f'  mau co {nm:14s} n {int(q.sum()):4d} | delta MPJPE {d[q].mean():+6.2f} / PA {dp[q].mean():+6.2f} | '
                f'dong gop {d[q].sum() / N:+.2f}')
    w = np.argsort(-d)[:15]
    log('  15 mau B thua nhieu nhat (idx: delta): ' + ', '.join(f'{int(A["index"][i])}: {d[i]:+.0f}' for i in w))

    os.makedirs(args.out, exist_ok=True)
    with open(osp.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print(f'\nluu {args.out}/report.txt')


if __name__ == '__main__':
    main()
