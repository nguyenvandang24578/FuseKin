"""
tools/check_sam2_occlusion.py -- (2026-12-14, nguoi dung duyet) Kiem tra: mask SAM2 tung nguoi co suy ra dung khop nao bi
NGUOI KHAC che khong? KHONG train, KHONG dung mo hinh FuseKin. Chi doc anh + nhan COCO train2017 va chay SAM2 dong bang.

Cach lam (moi anh co >= --min_people nguoi):
  1. Chay SAM2 cho TUNG nguoi trong anh (iscrowd = 0, co keypoint). Prompt theo --pos:
       all     : moi khop co nhan (v = 1 hoac 2) la diem duong (giong detector: dua ca khop bi che) -- thuc te nhat
       visible : chi khop v = 2 la diem duong (ORACLE: da biet khop nao thay, chi de so)
       center  : chi 1-2 diem giua than (giua 2 vai, giua 2 hong), khong dung tung khop
     Diem am = moi khop co nhan cua NGUOI KHAC trong anh. Them bbox neu --use_box. Lay 3 mask, chon bang
     choose_mask (tools/sam_pointer_masks_3dpw.py): nhieu diem duong / it diem am nhat, giu vung lien thong.
  2. Moi khop co nhan cua nguoi dich: lay cua so (2r+1)^2 quanh khop (anh goc), xem pixel thuoc mask cua ai:
       thuoc mask nguoi dich (>= 50% cua so)      -> du doan THAY
       khong thuoc nguoi dich, thuoc nguoi khac    -> du doan BI NGUOI KHAC CHE
       khong thuoc ai                             -> NEN (khong ket luan)
  3. So voi co v cua COCO: v = 2 thay, v = 1 bi che (v = 1 gom CA tu che va vat che, khong chi nguoi che).
  4. Lam lai buoc 2 voi mask GT COCO (segmentation) -> muc tran cua cach "so huu pixel" khi mask hoan hao.
     Them IoU SAM2 vs mask GT tung nguoi.
Ket qua: <out>/report.txt, <out>/vis/*.jpg (--vis N anh; khop: xanh = dung, do = sai, xam = nen; vong = v = 1).
  (2026-12-14) --save_crops N: voi N nguoi dau tien (>= 5 khop), cat crop 256x256 GIONG dau vao mo hinh test
  (process_bbox is_3dpw_test -> bbox vuong x1.1, gen_trans_from_patch_cv, khong xoay / lat) va luu o <out>/crops/:
    <anh>_<ann>.npz : img (256,256,3) uint8 BGR | sam_target, sam_others, gt_target, gt_others (256,256) uint8 0/1
                      (others = hop mask moi nguoi khac) | kp (17,3) = x, y crop + co v COCO | cls (17,) du doan SAM2
                      (0 thay, 1 nguoi khac che, 2 nen, -1 khong nhan)
    <anh>_<ann>.jpg : xem nhanh [crop | SAM2 dich | SAM2 nguoi khac | GT dich | chong + khop] (mask hien trang = 1).
  (2026-12-14) --crop_first: CROP TRUOC roi moi dua vao SAM2 (giong mo hinh chi thay crop). Moi nguoi dich: crop vuong
  (process_bbox is_3dpw_test, x1.1) ra --sam_crop_size px; SAM2 tren crop, prompt = bbox nguoi dich trong crop + khop
  nguoi dich (diem duong, theo --pos) + khop nguoi khac trong crop (diem am). Nguoi khac co >= 2 khop / bbox chong lan
  crop cung duoc SAM2 tren CUNG crop (prompt bbox + khop cua ho, diem am = khop nguoi dich). Phan loai khop trong crop.
  Mask GT cat cung phep. Luu crop (--save_crops) o 256 x 256 (mask thu nho nearest).
  (2026-12-14) --seg yolo: thay SAM2 bang YOLO-seg (ultralytics, --yolo_model, mac dinh yolov8m-seg.pt nhu yolo_seg/test.py)
  chay tren ANH GOC (sac, du ngu canh), chi lop nguoi, retina_masks (mask o do phan giai anh goc). Ghep instance YOLO voi
  nguoi co nhan bang Hungarian tren diem = IoU bbox + 0.5 x ti le khop co nhan nam trong mask (IoU bbox < 0.3 -> khong
  ghep -> mask rong). Instance YOLO KHONG ghep duoc (nguoi khong co keypoint) van tinh la "nguoi khac". Crop (--save_crops)
  cat tu ANH GOC theo dung phep crop cua mo hinh. Bo qua --crop_first / --pos.
  CANH BAO: YOLO-seg duoc train tren mask nguoi COCO train2017 -> do tren train2017 la LAC QUAN (ro ri); dung
  --split val2017 (neu co annotations/person_keypoints_val2017.json + images/val2017) de so cong bang.

Chay (moi truong co sam2, vd env da dung cho tools/sam_pointer_masks_3dpw.py; tu goc repo):
  python tools/check_sam2_occlusion.py --max_imgs 200 --pos all --vis 12
  python tools/check_sam2_occlusion.py --max_imgs 200 --pos center --vis 12 --out output/check_sam2_occ_center
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import cv2
import numpy as np

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
sys.path.insert(0, osp.join(ROOT, 'lib'))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

KP = ('nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder', 'l_elbow', 'r_elbow', 'l_wrist',
      'r_wrist', 'l_hip', 'r_hip', 'l_knee', 'r_knee', 'l_ankle', 'r_ankle')
CLS = ('thay', 'nguoi khac che', 'nen')


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--coco_root', default='', help="thu muc MSCOCO ('' = cfg.DATASET.jotr_data_root/MSCOCO)")
    p.add_argument('--max_imgs', type=int, default=200)
    p.add_argument('--min_people', type=int, default=2, help='chi lay anh co >= so nguoi nay (iscrowd 0, >= 5 khop)')
    p.add_argument('--pos', default='all', choices=['all', 'visible', 'center'])
    p.add_argument('--use_box', action='store_true', help='them bbox vao prompt SAM2')
    p.add_argument('--win', type=int, default=2, help='ban kinh cua so quanh khop (pixel anh goc)')
    p.add_argument('--sam_model', default='facebook/sam2.1-hiera-large')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--vis', type=int, default=12)
    p.add_argument('--save_crops', type=int, default=0, help='so nguoi luu crop 256 + mask nhi phan 0/1 (0 = tat)')
    p.add_argument('--crop_first', action='store_true', help='crop tung nguoi TRUOC roi moi chay SAM2 tren crop')
    p.add_argument('--seg', default='sam2', choices=['sam2', 'yolo'], help='mo hinh tao mask')
    p.add_argument('--yolo_model', default='yolov8m-seg.pt')
    p.add_argument('--yolo_conf', type=float, default=0.25)
    p.add_argument('--yolo_imgsz', type=int, default=1024)
    p.add_argument('--split', default='train2017', help='train2017 | val2017')
    p.add_argument('--sam_crop_size', type=int, default=512, help='kich thuoc crop dua vao SAM2 (luu ra 256)')
    p.add_argument('--out', default=osp.join(ROOT, 'output', 'check_sam2_occ'))
    return p.parse_args()


def load_coco(args):
    from pycocotools.coco import COCO
    root = args.coco_root
    if not root:
        from core.config import cfg
        root = osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO')
    db = COCO(osp.join(root, 'annotations', f'person_keypoints_{args.split}.json'))
    imgs = []
    for iid in db.getImgIds():
        anns = [a for a in db.loadAnns(db.getAnnIds(imgIds=iid, iscrowd=False)) if a['num_keypoints'] >= 5]
        if len(anns) >= args.min_people:
            imgs.append(iid)
    rng = np.random.RandomState(args.seed)
    imgs = list(rng.choice(imgs, min(args.max_imgs, len(imgs)), replace=False))
    return db, root, imgs


def kps(a):
    return np.asarray(a['keypoints'], dtype=np.float32).reshape(17, 3)


def prompt_pos(a, mode):
    k = kps(a)
    if mode == 'center':
        out = []
        for i, j in ((5, 6), (11, 12)):                       # giua 2 vai, giua 2 hong
            if k[i, 2] > 0 and k[j, 2] > 0:
                out.append(((k[i, :2] + k[j, :2]) / 2).tolist())
        return out
    keep = k[:, 2] >= (2 if mode == 'visible' else 1)
    return k[keep, :2].tolist()


def owner_at(masks, x, y, r):
    """Ti le pixel trong cua so thuoc moi mask -> (P,) float."""
    H, W = masks.shape[1:]
    x0, x1 = max(int(round(x)) - r, 0), min(int(round(x)) + r + 1, W)
    y0, y1 = max(int(round(y)) - r, 0), min(int(round(y)) + r + 1, H)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(len(masks))
    return masks[:, y0:y1, x0:x1].reshape(len(masks), -1).mean(1)


def classify(masks, p, x, y, r):
    """0 = thay, 1 = nguoi khac che, 2 = nen."""
    o = owner_at(masks, x, y, r)
    if o[p] >= 0.5:
        return 0
    others = np.delete(o, p)
    if len(others) and others.max() >= 0.5:
        return 1
    return 2


def save_vis(path, img, masks, anns, pred, gtv):
    over = img.copy()
    rng = np.random.RandomState(1)
    for m in masks:
        col = rng.randint(60, 255, 3)
        over[m] = (0.45 * over[m] + 0.55 * col).astype(np.uint8)
    for a, pr, gv in zip(anns, pred, gtv):
        k = kps(a)
        for j in range(17):
            if k[j, 2] == 0:
                continue
            ok = (pr[j] == 0 and gv[j] == 2) or (pr[j] == 1 and gv[j] == 1)
            col = (150, 150, 150) if pr[j] == 2 else ((60, 200, 60) if ok else (40, 40, 230))
            c = (int(k[j, 0]), int(k[j, 1]))
            cv2.circle(over, c, 4, col, -1)
            if gv[j] == 1:
                cv2.circle(over, c, 8, (0, 170, 255), 2)
    cv2.imwrite(path, np.concatenate([img, over], 1))


def crop_person(img, masks_s, masks_g, p, a, cls_p):
    """Crop nguoi p giong dau vao mo hinh luc test; tra dict (anh + mask 0/1 + khop) va anh xem nhanh."""
    from core.config import cfg
    from utils.preprocessing import process_bbox, gen_trans_from_patch_cv
    H, W = img.shape[:2]
    bb = process_bbox(np.asarray(a['bbox'], dtype=np.float32), W, H, is_3dpw_test=True)
    if bb is None:
        return None, None
    oh, ow = int(cfg.input_img_shape[0]), int(cfg.input_img_shape[1])
    T = gen_trans_from_patch_cv(bb[0] + bb[2] / 2, bb[1] + bb[3] / 2, bb[2], bb[3], ow, oh, 1.0, 0.0)
    warp = lambda m: cv2.warpAffine(m.astype(np.uint8), T, (ow, oh), flags=cv2.INTER_NEAREST)
    others = lambda M: (np.delete(M, p, axis=0).any(0) if len(M) > 1 else np.zeros_like(M[0]))
    out = {'img': cv2.warpAffine(img, T, (ow, oh), flags=cv2.INTER_LINEAR),
           'sam_target': warp(masks_s[p]), 'sam_others': warp(others(masks_s)),
           'gt_target': warp(masks_g[p]), 'gt_others': warp(others(masks_g))}
    k = kps(a)
    xy = np.concatenate([k[:, :2], np.ones((17, 1), np.float32)], 1) @ T.T
    out['kp'] = np.concatenate([xy, k[:, 2:3]], 1).astype(np.float32)
    out['cls'] = np.where(k[:, 2] > 0, cls_p, -1).astype(np.int8)
    show = lambda m: cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    over = out['img'].copy()
    over[out['sam_target'] > 0] = (0.5 * over[out['sam_target'] > 0] + [0, 110, 0]).astype(np.uint8)
    over[out['sam_others'] > 0] = (0.5 * over[out['sam_others'] > 0] + [0, 0, 110]).astype(np.uint8)
    for j in range(17):
        if k[j, 2] == 0:
            continue
        c = (int(out['kp'][j, 0]), int(out['kp'][j, 1]))
        col = {0: (60, 220, 60), 1: (40, 40, 240), 2: (160, 160, 160)}[int(cls_p[j])]
        cv2.circle(over, c, 3, col, -1)
        if k[j, 2] == 1:
            cv2.circle(over, c, 6, (0, 170, 255), 1)
    panel = np.concatenate([out['img'], show(out['sam_target']), show(out['sam_others']), show(out['gt_target']), over], 1)
    return out, panel


def yolo_masks(model, img, anns, args):
    """[seg yolo] Mask YOLO-seg tren anh goc, ghep voi nguoi co nhan. Tra (P + E, H, W) bool: P mask theo thu tu anns
    (rong neu khong ghep), sau do E instance khong ghep (nguoi khong co nhan, van la 'nguoi khac')."""
    from scipy.optimize import linear_sum_assignment
    H, W = img.shape[:2]
    r = model(img, classes=[0], conf=args.yolo_conf, imgsz=args.yolo_imgsz, retina_masks=True, verbose=False)[0]
    P = len(anns)
    if r.masks is None or len(r.masks) == 0:
        return np.zeros((P, H, W), bool)
    dm = r.masks.data.cpu().numpy() > 0.5
    if dm.shape[1:] != (H, W):                                        # phong khi khong dung retina_masks
        dm = np.stack([cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for m in dm])
    db_ = r.boxes.xyxy.cpu().numpy()
    S = np.zeros((P, len(dm)))
    for i, a in enumerate(anns):
        x, y, w, h = a['bbox']
        k = kps(a)
        k = k[k[:, 2] > 0]
        for j, (bx0, by0, bx1, by1) in enumerate(db_):
            ix = max(0, min(x + w, bx1) - max(x, bx0)); iy = max(0, min(y + h, by1) - max(y, by0))
            iou = ix * iy / max(w * h + (bx1 - bx0) * (by1 - by0) - ix * iy, 1e-6)
            if iou < 0.3:
                continue
            xs = np.clip(k[:, 0].astype(int), 0, W - 1); ys = np.clip(k[:, 1].astype(int), 0, H - 1)
            S[i, j] = iou + 0.5 * (dm[j][ys, xs].mean() if len(k) else 0.0)
    ri, ci = linear_sum_assignment(-S)
    out = np.zeros((P, H, W), bool)
    used = set()
    for i, j in zip(ri, ci):
        if S[i, j] > 0:
            out[i] = dm[j]
            used.add(j)
    extra = [dm[j] for j in range(len(dm)) if j not in used]
    return np.concatenate([out, np.stack(extra)], 0) if extra else out


def tally(rows, idx_pred):
    """rows: list (v, pred_sam, pred_gtmask). Tra bang 2 x 3 (v=2 / v=1) x (thay / nguoi khac che / nen)."""
    t = np.zeros((2, 3), int)
    for r in rows:
        t[0 if r[0] == 2 else 1, r[idx_pred]] += 1
    return t


def fmt_table(name, t, pr):
    pr(f'  {name}')
    pr(f'    {"":12s}' + ''.join(f'{c:>16s}' for c in CLS))
    for i, lab in enumerate(('COCO v=2 thay', 'COCO v=1 che')):
        pr(f'    {lab:12s}' + ''.join(f'{t[i, j]:16d}' for j in range(3)))
    vis_ok, occ_ok = t[0, 0], t[1, 1]
    n_dec = t[:, :2].sum()
    acc = (vis_ok + occ_ok) / max(n_dec, 1)
    rec = occ_ok / max(t[1].sum(), 1)                  # trong cac khop v=1, bao nhieu bi bao "nguoi khac che"
    prec = occ_ok / max(t[:, 1].sum(), 1)              # trong cac khop bao "nguoi khac che", bao nhieu la v=1
    nen = t[:, 2].sum() / max(t.sum(), 1)
    pr(f'    dung (bo nen) {acc * 100:.1f}% | bat duoc che (recall v=1) {rec * 100:.1f}% | '
       f'bao che dung (precision) {prec * 100:.1f}% | ti le nen {nen * 100:.1f}%')
    return dict(acc=acc, recall=rec, precision=prec, bg=nen)


def run_crop_first(args, pred, db, root, imgs):
    """[crop_first] Moi nguoi dich: crop truoc, SAM2 tren crop (prompt bbox + diem). Tra rows, ious, per_joint."""
    from core.config import cfg
    from utils.preprocessing import process_bbox, gen_trans_from_patch_cv
    from sam_pointer_masks_3dpw import choose_mask
    S, O = int(args.sam_crop_size), int(cfg.input_img_shape[0])
    r = max(1, int(round(args.win * S / 256)))                         # cua so tinh theo crop 256
    rows, ious, per_joint = [], [], {j: [] for j in range(17)}
    n_crop, n_vis, t0 = 0, 0, time.time()
    os.makedirs(osp.join(args.out, 'crops'), exist_ok=True)
    for n, iid in enumerate(imgs):
        info = db.loadImgs(int(iid))[0]
        img = cv2.imread(osp.join(root, 'images', args.split, info['file_name']))
        if img is None:
            continue
        H, W = img.shape[:2]
        anns = [a for a in db.loadAnns(db.getAnnIds(imgIds=int(iid), iscrowd=False)) if a['num_keypoints'] > 0]
        gts = [db.annToMask(a).astype(np.uint8) for a in anns]
        for p, a in enumerate(anns):
            bb = process_bbox(np.asarray(a['bbox'], dtype=np.float32), W, H, is_3dpw_test=True)
            if bb is None:
                continue
            T = gen_trans_from_patch_cv(bb[0] + bb[2] / 2, bb[1] + bb[3] / 2, bb[2], bb[3], S, S, 1.0, 0.0)
            crop = cv2.warpAffine(img, T, (S, S), flags=cv2.INTER_LINEAR)
            to_c = lambda xy: np.concatenate([xy, np.ones((len(xy), 1), np.float32)], 1) @ T.T
            inside = lambda q: (q[:, 0] >= 0) & (q[:, 0] < S) & (q[:, 1] >= 0) & (q[:, 1] < S)

            def box_c(b):
                x, y, w, h = b['bbox']
                c = to_c(np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]], np.float32))
                x0, y0 = np.clip(c[:, 0].min(), 0, S - 1), np.clip(c[:, 1].min(), 0, S - 1)
                x1, y1 = np.clip(c[:, 0].max(), 0, S - 1), np.clip(c[:, 1].max(), 0, S - 1)
                return np.array([x0, y0, x1, y1], np.float32) if (x1 - x0) > 4 and (y1 - y0) > 4 else None

            def kp_c(b, mode):
                k = kps(b)
                if mode == 'center':
                    q = np.asarray(prompt_pos(b, 'center'), np.float32).reshape(-1, 2)
                else:
                    q = k[k[:, 2] >= (2 if mode == 'visible' else 1), :2]
                q = to_c(q) if len(q) else np.zeros((0, 2), np.float32)
                return q[inside(q)] if len(q) else q

            # nguoi co mat trong crop: nguoi dich + nguoi khac co >= 2 khop trong crop hoac bbox chong lan crop
            members = [p] + [i for i, b in enumerate(anns) if i != p and
                             (len(kp_c(b, 'all')) >= 2 or box_c(b) is not None)]
            pred.set_image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            ms = []
            for i in members:
                b = anns[i]
                pos = kp_c(b, args.pos if i == p else 'all').tolist()
                neg = [q for jj in members if jj != i for q in kp_c(anns[jj], 'all').tolist()]
                kw = {'multimask_output': True}
                bx = box_c(b)
                if bx is not None:
                    kw['box'] = bx
                if pos or neg:
                    kw['point_coords'] = np.asarray(pos + neg, np.float32)
                    kw['point_labels'] = np.asarray([1] * len(pos) + [0] * len(neg), np.int32)
                if 'box' not in kw and not pos:
                    ms.append(np.zeros((S, S), bool))
                    continue
                masks, sc, _ = pred.predict(**kw)
                masks, sc = np.asarray(masks), np.asarray(sc).reshape(-1)
                m = choose_mask(masks, sc, pos, neg)[0] if pos else masks[int(np.argmax(sc))].astype(bool)
                ms.append(m)
            ms = np.stack(ms)
            gm = np.stack([cv2.warpAffine(gts[i], T, (S, S), flags=cv2.INTER_NEAREST) > 0 for i in members])
            ious.append((ms[0] & gm[0]).sum() / max((ms[0] | gm[0]).sum(), 1))
            k = kps(a)
            kc = to_c(k[:, :2])
            cls_p = np.full(17, 2)
            for j in range(17):
                if k[j, 2] == 0 or not inside(kc[j:j + 1])[0]:
                    continue
                cs = classify(ms, 0, kc[j, 0], kc[j, 1], r)
                cg = classify(gm, 0, kc[j, 0], kc[j, 1], r)
                rows.append((int(k[j, 2]), cs, cg))
                per_joint[j].append((int(k[j, 2]), cs))
                cls_p[j] = cs
            if n_crop < args.save_crops and a['num_keypoints'] >= 5:
                rs = lambda m: cv2.resize(m.astype(np.uint8), (O, O), interpolation=cv2.INTER_NEAREST)
                oth = lambda M: M[1:].any(0) if len(M) > 1 else np.zeros_like(M[0])
                c = {'img': cv2.resize(crop, (O, O), interpolation=cv2.INTER_AREA),
                     'sam_target': rs(ms[0]), 'sam_others': rs(oth(ms)), 'gt_target': rs(gm[0]), 'gt_others': rs(oth(gm)),
                     'kp': np.concatenate([kc * (O / S), k[:, 2:3]], 1).astype(np.float32),
                     'cls': np.where(k[:, 2] > 0, cls_p, -1).astype(np.int8)}
                show = lambda m: cv2.cvtColor((m * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                over = c['img'].copy()
                for key, col in (('sam_target', (0, 200, 0)), ('sam_others', (0, 0, 230))):
                    mm = c[key] > 0
                    over[mm] = (0.35 * over[mm] + 0.65 * np.array(col)).astype(np.uint8)
                for j in range(17):
                    if c['cls'][j] < 0:
                        continue
                    pt = (int(c['kp'][j, 0]), int(c['kp'][j, 1]))
                    cv2.circle(over, pt, 3, {0: (60, 255, 60), 1: (255, 60, 255), 2: (200, 200, 200)}[int(c['cls'][j])], -1)
                    if k[j, 2] == 1:
                        cv2.circle(over, pt, 6, (0, 170, 255), 1)
                name = osp.join(args.out, 'crops', f'{int(iid)}_{a["id"]}')
                np.savez_compressed(name + '.npz', **c)
                cv2.imwrite(name + '.jpg', np.concatenate(
                    [c['img'], show(c['sam_target']), show(c['sam_others']), show(c['gt_target']), over], 1))
                n_crop += 1
        if n % 20 == 0:
            print(f'  {n + 1}/{len(imgs)} anh, {len(rows)} khop, {time.time() - t0:.0f}s')
    return rows, ious, per_joint


def main():
    args = parse()
    os.makedirs(osp.join(args.out, 'vis'), exist_ok=True)
    import torch  # noqa: F401
    from sam_pointer_masks_3dpw import choose_mask
    if args.seg == 'yolo':
        from ultralytics import YOLO
        ymodel = YOLO(args.yolo_model)
        pred = None
        args.crop_first = False                                       # YOLO luon chay tren anh goc
    else:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        pred = SAM2ImagePredictor.from_pretrained(args.sam_model, device=args.device)
    db, root, imgs = load_coco(args)
    print(f'[check_sam2_occ] {len(imgs)} anh (>= {args.min_people} nguoi), pos={args.pos}, box={args.use_box}')

    if args.crop_first:
        rows, ious, per_joint = run_crop_first(args, pred, db, root, imgs)
        imgs_iter = []
    else:
        imgs_iter = imgs
        rows, ious, per_joint = [], [], {j: [] for j in range(17)}
    n_crop = 0
    if args.save_crops > 0:
        os.makedirs(osp.join(args.out, 'crops'), exist_ok=True)
    n_vis, t0 = 0, time.time()
    for n, iid in enumerate(imgs_iter):
        info = db.loadImgs(int(iid))[0]
        img = cv2.imread(osp.join(root, 'images', args.split, info['file_name']))
        if img is None:
            print('  [bo qua] khong doc duoc', info['file_name'])
            continue
        anns = [a for a in db.loadAnns(db.getAnnIds(imgIds=int(iid), iscrowd=False)) if a['num_keypoints'] > 0]
        sam_m, gt_m = [], []
        if args.seg == 'yolo':
            sam_m = yolo_masks(ymodel, img, anns, args)                # (P + E, H, W): P theo anns, E nguoi khong nhan
            gt_m = np.stack([db.annToMask(a).astype(bool) for a in anns])
        else:
            pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for a in (anns if args.seg == 'sam2' else []):
            pos = prompt_pos(a, args.pos)
            neg = [q for b in anns if b is not a for q in kps(b)[kps(b)[:, 2] > 0, :2].tolist()]
            x, y, w, h = a['bbox']
            kw = {'multimask_output': True}
            if pos:
                kw['point_coords'] = np.asarray(pos + neg, dtype=np.float32)
                kw['point_labels'] = np.asarray([1] * len(pos) + [0] * len(neg), dtype=np.int32)
            if args.use_box or not pos:
                kw['box'] = np.array([x, y, x + w, y + h], dtype=np.float32)
            masks, sc, _ = pred.predict(**kw)
            masks, sc = np.asarray(masks), np.asarray(sc).reshape(-1)
            if pos:
                m, _ = choose_mask(masks, sc, pos, neg)
            else:
                m = masks[int(np.argmax(sc))].astype(bool)
            sam_m.append(m)
            gt_m.append(db.annToMask(a).astype(bool))
        if args.seg == 'sam2':
            sam_m, gt_m = np.stack(sam_m), np.stack(gt_m)
        img_pred, img_gtv = [], []
        for p, a in enumerate(anns):
            k = kps(a)
            inter = (sam_m[p] & gt_m[p]).sum()
            ious.append(inter / max((sam_m[p] | gt_m[p]).sum(), 1))
            pr_p = np.full(17, 2)
            for j in range(17):
                if k[j, 2] == 0:
                    continue
                cs = classify(sam_m, p, k[j, 0], k[j, 1], args.win)
                cg = classify(gt_m, p, k[j, 0], k[j, 1], args.win)
                rows.append((int(k[j, 2]), cs, cg))
                per_joint[j].append((int(k[j, 2]), cs))
                pr_p[j] = cs
            img_pred.append(pr_p)
            img_gtv.append(k[:, 2].astype(int))
            if n_crop < args.save_crops and a['num_keypoints'] >= 5:
                c, panel = crop_person(img, sam_m, gt_m, p, a, pr_p)
                if c is not None:
                    name = osp.join(args.out, 'crops', f'{int(iid)}_{a["id"]}')
                    np.savez_compressed(name + '.npz', **c)
                    cv2.imwrite(name + '.jpg', panel)
                    n_crop += 1
        if n_vis < args.vis:
            save_vis(osp.join(args.out, 'vis', f'{int(iid)}.jpg'), img, sam_m, anns, img_pred, img_gtv)
            n_vis += 1
        if n % 20 == 0:
            print(f'  {n + 1}/{len(imgs)} anh, {len(rows)} khop, {time.time() - t0:.0f}s')

    L = []
    pr = lambda s='': (print(s), L.append(s))
    pr(f'===== KET QUA: {len(imgs)} anh COCO {args.split} (>= {args.min_people} nguoi), {len(ious)} nguoi, {len(rows)} khop co nhan; '
       f'pos={args.pos}, box={args.use_box}, cua so r={args.win}, crop_first={args.crop_first}'
       f'{f" (SAM2 tren crop {args.sam_crop_size}px, prompt bbox + diem)" if args.crop_first else ""}'
       f'{f" | seg=YOLO {args.yolo_model} (anh goc)" if args.seg == "yolo" else ""} | split={args.split} =====')
    v = np.array([r[0] for r in rows])
    pr(f'Co COCO: v=2 (thay) {np.mean(v == 2) * 100:.1f}% | v=1 (che, gom tu che / vat che / nguoi che) {np.mean(v == 1) * 100:.1f}%')
    pr(f'IoU mask {args.seg.upper()} vs mask GT COCO (nguoi khong ghep duoc = mask rong, IoU 0): TB {np.mean(ious):.3f} | trung vi {np.median(ious):.3f} | '
       f'< 0.5: {np.mean(np.array(ious) < 0.5) * 100:.1f}% so nguoi')
    pr()
    res = {'sam2': fmt_table(f'So huu pixel theo MASK {args.seg.upper()}', tally(rows, 1), pr),
           'gt_mask': fmt_table('So huu pixel theo MASK GT COCO (muc tran)', tally(rows, 2), pr)}
    tg = tally(rows, 2)
    pr(f'  -> Trong cac khop v=1, phan nam tren mask GT cua NGUOI KHAC (che do nguoi): '
       f'{tg[1, 1] / max(tg[1].sum(), 1) * 100:.1f}% (phan con lai: tu che / vat che / sat mep -> cach nay khong bat duoc)')
    pr()
    pr(f'Theo khop ({args.seg.upper()}): ti le v=1 | recall che | precision che')
    for j in range(17):
        r = per_joint[j]
        if not r:
            continue
        vv = np.array([a for a, _ in r]); cc = np.array([b for _, b in r])
        rec = np.mean(cc[vv == 1] == 1) if (vv == 1).any() else float('nan')
        prec = np.mean(vv[cc == 1] == 1) if (cc == 1).any() else float('nan')
        pr(f'  {KP[j]:11s} {np.mean(vv == 1) * 100:5.1f}% | {rec * 100:5.1f}% | {prec * 100:5.1f}%')
    with open(osp.join(args.out, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    with open(osp.join(args.out, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'res': res, 'iou_mean': float(np.mean(ious))}, f, indent=2)
    print(f'[check_sam2_occ] luu {args.out}/report.txt, vis/')


if __name__ == '__main__':
    main()
