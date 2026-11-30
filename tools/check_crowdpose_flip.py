"""
tools/check_crowdpose_flip.py -- Kiem chung thuc nghiem loi lat khop trong CrowdPose (crowdpose_flip_pairs).

Muc dich:
  Kiem tra gia thuyet: trong data_final/CrowdPose/dataset.py (ke thua tu JOTR/dataloader/CrowdPose.py dong 43),
  crowdpose_flip_pairs = ((0, 1), (1, 2), (3, 4), (5, 6), (6, 7), (8, 9), (10, 11)) co phai la bug go nham chi so
  (chong chi so 1 va 6 -> xoay vong khop vai-khuyu-co tay-hong khi do_flip=True) hay khong, truoc khi sua code train.

Ba phep kiem tra doc lap tren du lieu CrowdPose train that:
  [1] Bang anh xa chi so ly thuyet sau vong lap flip: in ro moi ten khop SMPL-30 dang nhan toa do cua khop nao.
  [2] Doi chieu dinh luong (px tren luoi heatmap 64x64) giua nhan cham tay hand30 va hinh chieu 30 khop Mesh SMPL
      (get_smpl_coord -> cam2pixel -> affine crop, dung cong thuc loss sup2d_hand_label) tren cung N mau o 3 che do:
        (A) do_flip = False (moc goc chua lat -> kiem tra thu tu crowdpose_joints_name co khop JSON goc khong)
        (B) do_flip = True + JOTR goc: ((0,1), (1,2), (3,4), (5,6), (6,7), (8,9), (10,11))
        (C) do_flip = True + 6 cap chuan: ((0,1), (2,3), (4,5), (6,7), (8,9), (10,11))
      (Tuy chon --also_coco de in them MSCOCO lam moc doi chung.)
  [3] Xuat anh PNG truc quan (--num_vis, mac dinh 6) vao <out_dir>: ghep 3 cot tren anh crop 256x256 da lat ngang:
        Cot 1: Mesh SMPL chieu 2D (do_flip=True)
        Cot 2: Nhan tay hand30 lat theo JOTR cu (7 cap chong)
        Cot 3: Nhan tay hand30 lat theo 6 cap chuan

Chay (tu thu muc goc FuseKin, khong sua bat ky file nao cua du an):
  python tools/check_crowdpose_flip.py --cfg config/train_v11_sb_jotrsup_clean5_64k.yml --n 500 --num_vis 6
"""
import os
import os.path as osp
import sys

sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
import cv2
import numpy as np


JOTR_ORIG_PAIRS = ((0, 1), (1, 2), (3, 4), (5, 6), (6, 7), (8, 9), (10, 11))
FIXED_6_PAIRS = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11))

# Cac khop can to mau noi bat tren anh ve de nhin ro su trao vi tri Hong <-> Co tay <-> Khuyu <-> Vai
HIGHLIGHT_JOINTS = ('L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip')
SHORT_LABEL = {
    'L_Shoulder': 'L_Sho', 'R_Shoulder': 'R_Sho',
    'L_Elbow': 'L_Elb', 'R_Elbow': 'R_Elb',
    'L_Wrist': 'L_Wri', 'R_Wrist': 'R_Wri',
    'L_Hip': 'L_Hip', 'R_Hip': 'R_Hip',
    'L_Knee': 'L_Kne', 'R_Knee': 'R_Kne',
    'L_Ankle': 'L_Ank', 'R_Ankle': 'R_Ank',
    'Head_top': 'Head', 'Neck': 'Neck', 'Pelvis': 'Pelv',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', required=True, help='YAML bat ky co jotr_data_root, vd config/train_v11_sb_jotrsup_clean5_64k.yml')
    p.add_argument('--n', type=int, default=500, help='So mau co fit sach (< clean_thr px khi khong lat) de thong ke')
    p.add_argument('--clean_thr', type=float, default=2.5,
                   help='Chi chon mau co sai so fit no-flip < nguong nay (px luoi 64) de Mesh SMPL la moc tham chieu sach')
    p.add_argument('--num_vis', type=int, default=6, help='So anh PNG minh hoa xuat ra out_dir (0 = khong ve)')
    p.add_argument('--also_coco', action='store_true', help='Chay them MSCOCO de doi chung coco_flip_pairs')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out_dir', default='experiment/_check_crowdpose_flip')
    return p.parse_args()


def print_permutation_trace(joints_name, pairs, title):
    """Mo phong chinh xac vong lap for (a, b) in flip_pairs tren mang ten khop ban dau."""
    arr = list(joints_name)
    for a, b in pairs:
        arr[a], arr[b] = arr[b], arr[a]

    # Phao chieu guong dung nghia: khe L_X sau khi lat anh ngang PHAI chua toa do goc cua R_X (va nguoc lai)
    def expected_source(slot_name):
        if slot_name.startswith('L_'):
            return 'R_' + slot_name[2:]
        if slot_name.startswith('R_'):
            return 'L_' + slot_name[2:]
        return slot_name

    print(f'\n=== [1] Mo phong hoan vi chi so: {title} ===')
    print(f'  Cap hoan vi: {pairs}')
    print(f'  {"Idx":>3s} | {"Khe dich (sau flip)":<14s} | {"Thuc te nhan khop goc":<20s} | {"Dung phai nhan":<16s} | Ket qua')
    print('  ' + '-' * 76)
    n_bad = 0
    for idx, slot in enumerate(joints_name):
        got = arr[idx]
        exp = expected_source(slot)
        ok = (got == exp)
        if not ok:
            n_bad += 1
        mark = 'OK' if ok else 'SAI <--- BI TRAO!'
        print(f'  {idx:3d} | {slot:<14s} | {got:<20s} | {exp:<16s} | {mark}')
    print(f'  => Tong ket: {len(joints_name) - n_bad}/{len(joints_name)} khop dung, {n_bad} khop bi trao sai.')


def fixed_bbox_from_tight(tight_bbox, img_w, img_h, in_shape):
    """Tinh bbox co dinh (scale = 1.1, khong random) giong process_bbox de moi phep so sanh cung khung crop."""
    x, y, w, h = tight_bbox
    x1 = max(0.0, float(x))
    y1 = max(0.0, float(y))
    x2 = min(float(img_w - 1), x1 + max(0.0, float(w - 1)))
    y2 = min(float(img_h - 1), y1 + max(0.0, float(h - 1)))
    if w * h <= 0 or x2 < x1 or y2 < y1:
        return None
    bw, bh = x2 - x1, y2 - y1
    cx, cy = x1 + bw * 0.5, y1 + bh * 0.5
    aspect = float(in_shape[1]) / float(in_shape[0])
    if bw > aspect * bh:
        bh = bw / aspect
    elif bw < aspect * bh:
        bw = bh * aspect
    return np.array([cx - bw * 1.1 * 0.5, cy - bh * 1.1 * 0.5, bw * 1.1, bh * 1.1], dtype=np.float32)


def make_trans(bbox, img_shape, do_flip, in_shape, gen_trans_fn):
    """Tao ma tran affine 2x3 (scale=1.0, rot=0.0) giong hach __getitem__ cua dataset."""
    img_w = float(img_shape[1])
    bb_cx = float(bbox[0] + 0.5 * bbox[2])
    bb_cy = float(bbox[1] + 0.5 * bbox[3])
    if do_flip:
        bb_cx = img_w - bb_cx - 1.0
    return gen_trans_fn(bb_cx, bb_cy, float(bbox[2]), float(bbox[3]),
                        int(in_shape[1]), int(in_shape[0]), 1.0, 0.0)


def project_smpl30_hm(ds, smpl_param, cam_param, do_flip, img_shape, trans, in_shape, hm_shape, cam2pixel_fn):
    """Tinh 30 khop SMPL chieu ra khung heatmap 64x64 (y het get_smpl_coord + cam2pixel trong dataset)."""
    _, smpl_joint_cam, _, _ = ds.get_smpl_coord(smpl_param, cam_param, do_flip, img_shape)
    j2d = cam2pixel_fn(smpl_joint_cam, cam_param['focal'], cam_param['princpt'])[:, :2]
    xy1 = np.concatenate([j2d, np.ones_like(j2d[:, :1])], axis=1)
    xy = np.dot(trans, xy1.T).T[:, :2]
    xy[:, 0] = xy[:, 0] / float(in_shape[1]) * float(hm_shape[2])
    xy[:, 1] = xy[:, 1] / float(in_shape[0]) * float(hm_shape[1])
    return xy.astype(np.float32)


def build_hand30_hm(raw_joint_img, raw_joint_valid, src_names, dst_names, flip_pairs,
                    do_flip, img_shape, trans, in_shape, hm_shape, transform_db_fn):
    """Mo phong Y HET _jotr_posefix_input(..., return_hand=True) truoc buoc PoseFix."""
    j_img = raw_joint_img.copy().astype(np.float32)
    j_val = raw_joint_valid.copy().astype(np.float32)
    if do_flip:
        j_img[:, 0] = float(img_shape[1]) - 1.0 - j_img[:, 0]
        for a, b in flip_pairs:
            j_img[a, :], j_img[b, :] = j_img[b, :].copy(), j_img[a, :].copy()
            j_val[a, :], j_val[b, :] = j_val[b, :].copy(), j_val[a, :].copy()

    xy1 = np.concatenate([j_img[:, :2], np.ones_like(j_img[:, :1])], axis=1)
    j_img[:, :2] = np.dot(trans, xy1.T).T[:, :2]
    j_img[:, 0] = j_img[:, 0] / float(in_shape[1]) * float(hm_shape[2])
    j_img[:, 1] = j_img[:, 1] / float(in_shape[0]) * float(hm_shape[1])

    trunc = j_val * (
        (j_img[:, 0] >= 0) * (j_img[:, 0] < hm_shape[2]) *
        (j_img[:, 1] >= 0) * (j_img[:, 1] < hm_shape[1])
    ).reshape(-1, 1).astype(np.float32)

    hand30 = transform_db_fn(j_img, src_names, dst_names)[:, :2].astype(np.float32)
    hand30_trunc = transform_db_fn(trunc, src_names, dst_names).reshape(-1).astype(np.float32)
    return hand30, hand30_trunc


def draw_panel(patch_rgb, pts_hm, valid30, joints_name, title, in_shape, hm_shape):
    """Ve cac khop hop le + xuong + nhan ten khop len anh crop BGR 256x256."""
    canvas = patch_rgb[:, :, ::-1].copy().astype(np.uint8)
    sx = float(in_shape[1]) / float(hm_shape[2])
    sy = float(in_shape[0]) / float(hm_shape[1])
    pts_px = np.stack([pts_hm[:, 0] * sx, pts_hm[:, 1] * sy], axis=-1)

    name_to_idx = {n: i for i, n in enumerate(joints_name)}
    bones = [
        ('L_Shoulder', 'R_Shoulder'), ('L_Shoulder', 'L_Elbow'), ('L_Elbow', 'L_Wrist'),
        ('R_Shoulder', 'R_Elbow'), ('R_Elbow', 'R_Wrist'),
        ('L_Hip', 'R_Hip'), ('L_Shoulder', 'L_Hip'), ('R_Shoulder', 'R_Hip'),
        ('L_Hip', 'L_Knee'), ('L_Knee', 'L_Ankle'), ('R_Hip', 'R_Knee'), ('R_Knee', 'R_Ankle'),
        ('Neck', 'Head_top'), ('Pelvis', 'Neck'),
    ]
    for a_name, b_name in bones:
        ia, ib = name_to_idx[a_name], name_to_idx[b_name]
        if valid30[ia] > 0 and valid30[ib] > 0:
            pa = (int(round(pts_px[ia, 0])), int(round(pts_px[ia, 1])))
            pb = (int(round(pts_px[ib, 0])), int(round(pts_px[ib, 1])))
            col = (0, 200, 0) if a_name.startswith('L_') else ((0, 140, 255) if a_name.startswith('R_') else (220, 220, 0))
            cv2.line(canvas, pa, pb, col, 2, cv2.LINE_AA)

    for i, name in enumerate(joints_name):
        if valid30[i] <= 0 or name not in SHORT_LABEL:
            continue
        p = (int(round(pts_px[i, 0])), int(round(pts_px[i, 1])))
        is_hi = name in HIGHLIGHT_JOINTS
        if name.startswith('L_'):
            col = (60, 255, 60)
        elif name.startswith('R_'):
            col = (40, 100, 255)
        else:
            col = (255, 255, 80)
        cv2.circle(canvas, p, 4 if is_hi else 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3 if is_hi else 2, col, -1, cv2.LINE_AA)
        if is_hi:
            lbl = SHORT_LABEL[name]
            cv2.putText(canvas, lbl, (p[0] + 4, p[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(canvas, lbl, (p[0] + 4, p[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    header = np.zeros((28, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([header, canvas], axis=0)


def main():
    args = parse_args()
    from core.config import cfg, update_config
    update_config(args.cfg)
    cfg.DATASET.jotr_strict = False
    cfg.DATASET.fit_err_thr = 0.0
    import __init_path  # noqa: F401
    from torchvision import transforms
    from utils.jotr_dataset import TRAIN_DATASETS
    from utils.preprocessing import load_img, generate_patch_image, gen_trans_from_patch_cv
    from utils.transforms import cam2pixel, transform_joint_to_other_db

    os.makedirs(args.out_dir, exist_ok=True)
    in_shape = cfg.input_img_shape
    hm_shape = cfg.output_hm_shape

    ds = TRAIN_DATASETS['CrowdPose'](transforms.ToTensor(), 'train')
    cp_names = ds.crowdpose_joints_name
    smpl30_names = ds.joints_name

    # [1] In bang truy vet chi so ly thuyet
    print_permutation_trace(cp_names, JOTR_ORIG_PAIRS, 'CrowdPose JOTR goc (hien tai trong code)')
    print_permutation_trace(cp_names, FIXED_6_PAIRS, 'CrowdPose sua thanh 6 cap roi nhau')

    # [2] Do sai so px (luoi 64x64) giua Mesh SMPL va hand30 tren du lieu CrowdPose that
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(ds.datalist))

    cp_in_smpl30 = [smpl30_names.index(n) for n in cp_names]
    sum_noflip = np.zeros(len(cp_names), dtype=np.float64)
    sum_jotr = np.zeros(len(cp_names), dtype=np.float64)
    sum_fixed = np.zeros(len(cp_names), dtype=np.float64)
    cnt_noflip = np.zeros(len(cp_names), dtype=np.float64)
    cnt_jotr = np.zeros(len(cp_names), dtype=np.float64)
    cnt_fixed = np.zeros(len(cp_names), dtype=np.float64)

    vis_saved = 0
    picked = 0
    scanned = 0

    for idx in order:
        d = ds.datalist[int(idx)]
        na = d.get('neural_annot_result')
        if na is None:
            continue
        img_shape = d['img_shape']
        bbox = fixed_bbox_from_tight(d['tight_bbox'], img_shape[1], img_shape[0], in_shape)
        if bbox is None:
            continue
        scanned += 1

        # Buoc A: kiem tra do_flip = False truoc
        trans0 = make_trans(bbox, img_shape, False, in_shape, gen_trans_from_patch_cv)
        mesh0 = project_smpl30_hm(ds, na['smpl_param'], na['cam_param'], False, img_shape, trans0,
                                  in_shape, hm_shape, cam2pixel)
        h0, v0 = build_hand30_hm(d['joint_img'], d['joint_valid'], cp_names, smpl30_names,
                                 JOTR_ORIG_PAIRS, False, img_shape, trans0, in_shape, hm_shape,
                                 transform_joint_to_other_db)
        v0_cp = v0[cp_in_smpl30]
        if v0_cp.sum() < 10:
            continue
        err0_cp = np.linalg.norm(mesh0[cp_in_smpl30] - h0[cp_in_smpl30], axis=-1)
        mean_err0 = float((err0_cp * v0_cp).sum() / v0_cp.sum())
        if mean_err0 > args.clean_thr:
            continue

        # Buoc B & C: cung mau do nhung chay do_flip = True voi 2 bo flip_pairs
        trans1 = make_trans(bbox, img_shape, True, in_shape, gen_trans_from_patch_cv)
        mesh1 = project_smpl30_hm(ds, na['smpl_param'], na['cam_param'], True, img_shape, trans1,
                                  in_shape, hm_shape, cam2pixel)
        h_jotr, v_jotr = build_hand30_hm(d['joint_img'], d['joint_valid'], cp_names, smpl30_names,
                                         JOTR_ORIG_PAIRS, True, img_shape, trans1, in_shape, hm_shape,
                                         transform_joint_to_other_db)
        h_fix, v_fix = build_hand30_hm(d['joint_img'], d['joint_valid'], cp_names, smpl30_names,
                                       FIXED_6_PAIRS, True, img_shape, trans1, in_shape, hm_shape,
                                       transform_joint_to_other_db)

        vf_cp = v_fix[cp_in_smpl30]
        err_jotr_cp = np.linalg.norm(mesh1[cp_in_smpl30] - h_jotr[cp_in_smpl30], axis=-1)
        err_fix_cp = np.linalg.norm(mesh1[cp_in_smpl30] - h_fix[cp_in_smpl30], axis=-1)

        # Cong theo khe hop le cua tung phuong an (de thay dung sai so ma loss nhan duoc)
        vj_cp = v_jotr[cp_in_smpl30]
        sum_noflip += err0_cp * v0_cp
        cnt_noflip += v0_cp
        sum_jotr += err_jotr_cp * vj_cp
        cnt_jotr += vj_cp
        sum_fixed += err_fix_cp * vf_cp
        cnt_fixed += vf_cp
        picked += 1

        # [3] Ve anh minh hoa 3 cot tren anh that da lat ngang
        if vis_saved < args.num_vis and vf_cp[:8].sum() == 8 and osp.isfile(d['img_path']):
            raw_img = load_img(d['img_path'])
            patch_flip, _, _ = generate_patch_image(raw_img, bbox, 1.0, 0.0, True, in_shape)
            ej = float((err_jotr_cp * vj_cp).sum() / max(vj_cp.sum(), 1.0))
            ef = float((err_fix_cp * vf_cp).sum() / max(vf_cp.sum(), 1.0))
            p1 = draw_panel(patch_flip, mesh1, v_fix, smpl30_names,
                            f'1. SMPL Mesh flip (err0={mean_err0:.2f}px)', in_shape, hm_shape)
            p2 = draw_panel(patch_flip, h_jotr, v_jotr, smpl30_names,
                            f'2. JOTR cu 7 cap (err={ej:.2f}px)', in_shape, hm_shape)
            p3 = draw_panel(patch_flip, h_fix, v_fix, smpl30_names,
                            f'3. Sua 6 cap (err={ef:.2f}px)', in_shape, hm_shape)
            sep = np.full((p1.shape[0], 4, 3), 255, dtype=np.uint8)
            grid = np.concatenate([p1, sep, p2, sep, p3], axis=1)
            out_png = osp.join(args.out_dir, f'crowdpose_flip_{vis_saved:02d}_ann{d.get("ann_id", idx)}.png')
            cv2.imwrite(out_png, grid)
            vis_saved += 1

        if picked >= args.n:
            break

    print(f'\n=== [2] Sai so TB tung khop so voi Mesh SMPL (px tren luoi 64x64) | n = {picked} mau sach (quet {scanned}) ===')
    print(f'  {"Khop (SMPL-30)":<14s} | {"(A) Khong lat":>14s} | {"(B) Flip JOTR cu":>17s} | {"(C) Flip 6 cap":>15s} | Ghi chu')
    print('  ' + '-' * 84)
    for k, name in enumerate(cp_names):
        e0 = sum_noflip[k] / max(cnt_noflip[k], 1.0)
        ej = sum_jotr[k] / max(cnt_jotr[k], 1.0)
        ef = sum_fixed[k] / max(cnt_fixed[k], 1.0)
        note = '<-- BI TRAO KHOP!' if ej > e0 * 3.0 and ej > 4.0 else 'ok'
        print(f'  {name:<14s} | {e0:11.2f} px | {ej:14.2f} px | {ef:12.2f} px | {note}')
    print('  ' + '-' * 84)
    all0 = sum_noflip.sum() / max(cnt_noflip.sum(), 1.0)
    allj = sum_jotr.sum() / max(cnt_jotr.sum(), 1.0)
    allf = sum_fixed.sum() / max(cnt_fixed.sum(), 1.0)
    print(f'  {"TRUNG BINH 15":<14s} | {all0:11.2f} px | {allj:14.2f} px | {allf:12.2f} px |')
    if vis_saved > 0:
        print(f'\n=== [3] Da luu {vis_saved} anh doi chieu 3 cot tai: {args.out_dir}/crowdpose_flip_*.png ===')

    if args.also_coco:
        ds_c = TRAIN_DATASETS['MSCOCO'](transforms.ToTensor(), 'train')
        cc_names = ds_c.coco_joints_name
        print_permutation_trace(cc_names, ds_c.coco_flip_pairs, 'MSCOCO coco_flip_pairs (doi chung)')


if __name__ == '__main__':
    main()
