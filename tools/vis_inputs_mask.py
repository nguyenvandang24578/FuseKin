"""
tools/vis_inputs_mask.py -- (2026-12-14, nguoi dung yeu cau) Ve 4 dau vao cua mo hinh cho tung nguoi tren tap test 3DPW:
  (1) anh RGB crop 256 (dung crop cua dataset), (2) mask nguoi dich (YOLO-seg tren ANH GOC roi cat cung phep crop),
  (3) 2D detector tren crop (OpenPose / Higher-HRNet nhu luc test) + do nhin thay theo mask
      (xanh = khop nam tren mask cua chinh nguoi do, do = ngoai mask -> bi che, rong = detector sot),
  (4) 3D tu Refiner 2D + ImgLifter DONG BANG (giong V11Net.lift: K, S cua YAML, gop 'mean'), chong 3D GT (xam).
  (2026-12-14) O (3) them HINH CHIEU 3D lifter (dau x, chieu yeu fit vao 2D hop le) to mau theo mask; khop detector SOT
  co dau x to + ten khop -> xem khop bi sot roi trong hay ngoai mask.
KHONG train, KHONG dung Student. Chi nap lifter (MODEL.imglift_checkpoint cua YAML) va YOLO-seg.

Chay (env FuseKin co them ultralytics; tu goc repo):
  python tools/vis_inputs_mask.py --cfg config/train_sf_jotrsup_fix_no3dpw256k_128k.yml \
      --sets 3dpw-oc,3dpw-pc,3dpw-crowd --num 6 --gpu 0
  --mask none : bo qua YOLO (khong can ultralytics), chi ve RGB / 2D / 3D.
Ket qua: <out>/<tap>_<ann_id>.jpg
"""
import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, './lib')
sys.path.insert(0, './')
sys.path.insert(0, './main')

p = argparse.ArgumentParser()
p.add_argument('--cfg', required=True)
p.add_argument('--sets', default='3dpw-oc,3dpw-pc,3dpw-crowd')
p.add_argument('--num', type=int, default=6, help='so nguoi ngau nhien moi tap')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--mask', default='yolo', choices=['yolo', 'none'])
p.add_argument('--yolo_model', default='yolov8m-seg.pt')
p.add_argument('--yolo_imgsz', type=int, default=1024)
p.add_argument('--yolo_conf', type=float, default=0.10, help='(sua 2026-12-14: 0.25 -> 0.10) giu nguoi bi che, it tin cay')
p.add_argument('--yolo_iou', type=float, default=0.90, help='nguong NMS (mac dinh ultralytics 0.7); cao = giu nguoi chong nhau')
p.add_argument('--min_kp_in', type=float, default=0.5,
               help='mask tot nhat chua < ti le khop 2D nay -> coi la KHONG CO MASK (do nhin thay = khong biet)')
p.add_argument('--dilate', type=int, default=0, help='no mask nguoi dich (pixel crop 256) truoc khi xet khop')
p.add_argument('--azim', type=float, default=-70.0, help='goc nhin 3D')
p.add_argument('--out', default='output/vis_inputs')
p.add_argument('--gpu', default='0')
args = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from core.config import cfg, update_config  # noqa: E402
update_config(args.cfg)
import __init_path  # noqa: F401,E402
from utils.jotr_dataset import get_test_dataset  # noqa: E402
from utils.preprocessing import gen_trans_from_patch_cv  # noqa: E402
from utils.img_lifter_tools import load_img_lifter, load_frozen_refiner, refiner_inputs, lifter_det  # noqa: E402
from models.img_lifter import ImgLifter, aggregate  # noqa: E402

BONES = ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
         (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16))
LEFT = {4, 5, 6, 11, 12, 13}
NAMES = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
         'LShoul', 'LElbow', 'LWrist', 'RShoul', 'RElbow', 'RWrist')


def load_lifter(dev):
    lifter, ck = load_img_lifter(cfg.MODEL.imglift_checkpoint, dev)
    refiner = load_frozen_refiner(cfg.MODEL.get('imglift_refiner_checkpoint', '') or ck['refiner_ckpt'], dev)
    return lifter, refiner


@torch.no_grad()
def run_lifter(lifter, refiner, img, p2, jm, cam_bbox):
    """Giong V11Net.lift (eval): img (1,3,256,256), p2 (1,17,2) [-1,1], jm (1,17), cam_bbox (1,3) -> (17,3) met."""
    nc = int(getattr(lifter, 'num_ctx', 0))
    xy, log_b, f8, fj = refiner_inputs(refiner, img, p2, jm, 17 + nc)
    cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(jm, nc), cam_bbox)
    gen = torch.Generator(device=img.device)
    gen.manual_seed(0)
    hyp = lifter.sample(cond7, fj, f8, K=int(cfg.MODEL.imglift_K), S=int(cfg.MODEL.imglift_S), eta=1.0, generator=gen)
    pose = aggregate(hyp, xy, log_b, 'mean')
    return (pose - pose[:, 0:1])[0].cpu().numpy(), xy[0, :17].cpu().numpy()


def yolo_target_mask(model, img_bgr, tight_bbox, kp_img, center):
    """Mask YOLO-seg (anh goc) cua nguoi dich + hop mask nguoi khac. Tra (target, others, iou, ti le khop trong mask).
    [sua 2026-12-14] Chon instance chua NHIEU KHOP 2D DETECTOR (dau vao, anh goc) cua nguoi dich nhat; IoU bbox chi
    de phan xu khi hoa (truoc day chi IoU -> hai nguoi sat nhau bi chon nham, vd courtyard_dancing).
    [sua 2026-12-14, nguoi dung de xuat] Khi hoa so khop: uu tien mask co trong tam GAN TAM CROP (center, anh goc) hon,
    roi moi den IoU bbox."""
    H, W = img_bgr.shape[:2]
    r = model(img_bgr, classes=[0], conf=args.yolo_conf, iou=args.yolo_iou, imgsz=args.yolo_imgsz,
              retina_masks=True, verbose=False)[0]
    if r.masks is None or len(r.masks) == 0:
        return np.zeros((H, W), bool), np.zeros((H, W), bool), 0.0, 0.0
    m = r.masks.data.cpu().numpy() > 0.5
    if m.shape[1:] != (H, W):
        m = np.stack([cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0 for x in m])
    x, y, w, h = [float(v) for v in tight_bbox]
    xs = np.clip(np.round(kp_img[:, 0]).astype(int), 0, W - 1)
    ys = np.clip(np.round(kp_img[:, 1]).astype(int), 0, H - 1)
    best, bi, biou, bfr = None, 0, 0.0, 0.0
    for i, (a, b, c, d) in enumerate(r.boxes.xyxy.cpu().numpy()):
        ix = max(0.0, min(x + w, c) - max(x, a)); iy = max(0.0, min(y + h, d) - max(y, b))
        iou = ix * iy / max(w * h + (c - a) * (d - b) - ix * iy, 1e-6)
        fr = float(m[i][ys, xs].mean()) if len(kp_img) else 0.0
        yy, xx = np.nonzero(m[i])
        dc = float(np.hypot(xx.mean() - center[0], yy.mean() - center[1])) if len(xx) else 1e9
        key = (round(fr, 3), -dc, iou)                     # 1) khop trong mask, 2) gan tam crop, 3) IoU bbox
        if best is None or key > best:
            best, bi, biou, bfr = key, i, iou, fr
    if bfr < args.min_kp_in:
        # [sua 2026-12-14] khong instance nao chua du khop cua nguoi dich (YOLO bo sot nguoi nay) -> KHONG gan bua:
        # target rong, moi instance la nguoi khac
        return np.zeros((H, W), bool), m.any(0), biou, bfr
    others = np.delete(m, bi, axis=0).any(0) if len(m) > 1 else np.zeros((H, W), bool)
    return m[bi], others, biou, bfr


def wp_project(lift, j2, jm):
    """[2026-12-14] Chieu yeu 3D lifter (17,3) xuong crop: fit s, t (binh phuong toi thieu) tu XY cua 3D sang 2D detector
    hop le (pixel crop 256), giong y tuong SFHead.project / wp_fit. Tra (17,2) pixel crop hoac None neu < 2 khop."""
    v = jm > 0
    if v.sum() < 2:
        return None
    X, x = lift[v, :2], j2[v]
    Xc, xc = X - X.mean(0), x - x.mean(0)
    sc = float((Xc * xc).sum() / max((Xc ** 2).sum(), 1e-9))
    t = x.mean(0) - sc * X.mean(0)
    return sc * lift[:, :2] + t


def mask_at(mask, q):
    return bool(mask[min(max(int(round(q[1])), 0), 255), min(max(int(round(q[0])), 0), 255)])


def draw3d(ax, P, col, lw, alpha=1.0, ls='-'):
    # he camera (x phai, y xuong, z sau) -> ve (x, z, -y)
    for a, b in BONES:
        c = col if col != 'auto' else ('#1f6feb' if (a in LEFT or b in LEFT) else '#d1213a')
        ax.plot([P[a, 0], P[b, 0]], [P[a, 2], P[b, 2]], [-P[a, 1], -P[b, 1]], color=c, lw=lw, alpha=alpha, ls=ls)


def panel(path, title, crop_rgb, tmask, omask, j2, jm, vis, lift, gt, proj):
    fig = plt.figure(figsize=(16, 4.4))
    ax = fig.add_subplot(1, 4, 1); ax.imshow(crop_rgb); ax.set_title('(1) RGB crop'); ax.axis('off')
    ax = fig.add_subplot(1, 4, 2)
    mk = np.zeros((*tmask.shape, 3), np.float32); mk[omask] = (0.45, 0.45, 0.45); mk[tmask] = (1, 1, 1)
    ax.imshow(mk); ax.set_title('(2) mask: trang = nguoi dich, xam = nguoi khac'); ax.axis('off')
    ax = fig.add_subplot(1, 4, 3); ax.imshow(crop_rgb); ax.imshow(tmask, alpha=0.25, cmap='Greens')
    for a, b in BONES:
        if jm[a] > 0 and jm[b] > 0:
            ax.plot(j2[[a, b], 0], j2[[a, b], 1], color='#1f6feb' if (a in LEFT or b in LEFT) else '#d1213a', lw=2)
    for j in range(17):
        if jm[j] <= 0:
            continue
        col = '#f5c400' if vis is None else ('#2fbf71' if vis[j] else '#ff2d55')
        ax.scatter(j2[j, 0], j2[j, 1], s=40, c=col, edgecolors='white', linewidths=1, zorder=3)
    # [2026-12-14] hinh chieu 3D lifter (dau x): mau theo mask tai diem chieu; khop detector SOT ve x to + vien den
    extra = ''
    if proj is not None:
        has_m = vis is not None
        n_in = n_out = 0
        for j in range(17):
            if has_m:
                inside = mask_at(tmask, proj[j])
                col = '#2fbf71' if inside else '#ff2d55'
            else:
                col = '#f5c400'
            big = jm[j] <= 0
            ax.scatter(proj[j, 0], proj[j, 1], marker='x', s=90 if big else 35, c=col, linewidths=3 if big else 1.5, zorder=4)
            if big:
                ax.annotate(NAMES[j], (proj[j, 0], proj[j, 1]), color='black', fontsize=7, xytext=(3, 3),
                            textcoords='offset points', backgroundcolor='white')
                if has_m:
                    n_in += inside; n_out += (not inside)
        if has_m and (n_in + n_out):
            extra = f' | khop SOT chieu 3D: {n_out} ngoai / {n_in} trong mask'
    ax.set_xlim(0, 256); ax.set_ylim(256, 0)
    if vis is None:
        ax.set_title('(3) 2D (cham) + chieu 3D (x) | vang = khong biet' + extra, fontsize=9)
    else:
        n_occ = int(((jm > 0) & (~vis)).sum())
        ax.set_title(f'(3) 2D (cham) + chieu 3D (x) | do ngoai mask ({n_occ}){extra}', fontsize=9)
    ax.axis('off')
    ax = fig.add_subplot(1, 4, 4, projection='3d')
    draw3d(ax, gt, '#888888', 2, alpha=0.6, ls='--')
    draw3d(ax, lift, 'auto', 2.5)
    lim = 0.9
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=12, azim=args.azim)
    err = np.linalg.norm(lift - gt, axis=1).mean() * 1000
    ax.set_title(f'(4) 3D lifter (mau) vs GT (xam) | MPJPE17 {err:.0f} mm')
    ax.set_xlabel('x'); ax.set_ylabel('z (sau)'); ax.set_zlabel('-y')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device('cuda')
    lifter, refiner = load_lifter(dev)
    ymodel = None
    if args.mask == 'yolo':
        from ultralytics import YOLO
        ymodel = YOLO(args.yolo_model)
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        ds = get_test_dataset(name, None)
        ds.keep_vis_info = True                                               # giu meta img2bb_trans (phep crop that)
        pw = ds.dataset
        reg = np.asarray(ds.h36m_joint_regressor, dtype=np.float32)
        idx = np.random.RandomState(args.seed).choice(len(ds), min(args.num, len(ds)), replace=False)
        for i in idx:
            inputs, targets, meta = ds[int(i)]
            d = pw.datalist[int(i)]
            img = torch.as_tensor(inputs['img'])[None].to(dev).float()
            j = torch.as_tensor(inputs['joints'], dtype=torch.float32)[None].to(dev)
            jm = torch.as_tensor(inputs['joints_mask'], dtype=torch.float32).reshape(1, 17).to(dev)
            cb = torch.as_tensor(inputs['cam_bbox'], dtype=torch.float32)[None].to(dev)
            lift, _ = run_lifter(lifter, refiner, img, j[..., :2], jm, cb)
            gt = reg @ np.asarray(targets['smpl_mesh_cam'], dtype=np.float32)
            gt = gt - gt[0:1]
            crop_rgb = np.clip(inputs['img'].permute(1, 2, 0).numpy() if torch.is_tensor(inputs['img'])
                               else np.transpose(inputs['img'], (1, 2, 0)), 0, 1)
            j2 = (j[0, :, :2].cpu().numpy() + 1.0) / 2.0 * 256.0                     # [-1, 1] -> pixel crop 256
            jmn = jm[0].cpu().numpy()
            tmask = np.zeros((256, 256), bool); omask = np.zeros((256, 256), bool); iou = float('nan'); kfr = float('nan')
            if ymodel is not None:
                full = cv2.imread(d['img_path'])
                if 'img2bb_trans' in meta:
                    # [sua 2026-12-14] crop that cua dataset luc test: bbox tinh lai tu 2D detector (get_bbox +
                    # process_bbox), KHONG phai d['bbox'] -> dung dung ma tran crop dataset tra ve
                    T = np.asarray(meta['img2bb_trans'], dtype=np.float32).reshape(2, 3)
                else:
                    x, y, w, h = [float(v) for v in d['bbox']]
                    T = gen_trans_from_patch_cv(x + w / 2, y + h / 2, w, h, 256, 256, 1.0, 0.0)
                    print('  [canh bao] meta khong co img2bb_trans -> dung bbox datalist, mask co the lech')
                # khop 2D detector (hop le) doi tu crop ve anh goc de chon dung instance YOLO
                Ti = cv2.invertAffineTransform(T)
                kv = j2[jmn > 0]
                kp_img = (np.concatenate([kv, np.ones((len(kv), 1), np.float32)], 1) @ Ti.T) if len(kv) else np.zeros((0, 2))
                ctr = Ti @ np.array([128.0, 128.0, 1.0], np.float32)                 # tam crop -> anh goc
                tm, om, iou, kfr = yolo_target_mask(ymodel, full, d['tight_bbox'], kp_img, ctr)
                tmask = cv2.warpAffine(tm.astype(np.uint8), T, (256, 256), flags=cv2.INTER_NEAREST) > 0
                omask = cv2.warpAffine(om.astype(np.uint8), T, (256, 256), flags=cv2.INTER_NEAREST) > 0
                if args.dilate > 0:
                    k = np.ones((2 * args.dilate + 1,) * 2, np.uint8)
                    tmask = cv2.dilate(tmask.astype(np.uint8), k) > 0
            no_mask = ymodel is not None and not tmask.any()
            vis = np.array([bool(tmask[min(max(int(round(q[1])), 0), 255), min(max(int(round(q[0])), 0), 255)])
                            for q in j2]) if (ymodel is not None and not no_mask) else None   # None = khong biet
            title = (f'{name} | ann {d["ann_id"]} | {osp.basename(osp.dirname(d["img_path"]))}/{osp.basename(d["img_path"])}'
                     f' | IoU bbox YOLO {iou:.2f} | khop 2D trong mask chon {kfr * 100:.0f}%'
                     f'{" -> KHONG CO MASK (nhin thay = khong biet)" if no_mask else ""} | khop detector sot {int((jmn <= 0).sum())}')
            proj = wp_project(lift, j2, jmn)
            panel(osp.join(args.out, f'{name}_{d["ann_id"]}.jpg'), title, crop_rgb, tmask, omask, j2, jmn, vis, lift, gt, proj)
            print('luu', name, d['ann_id'])


if __name__ == '__main__':
    main()
