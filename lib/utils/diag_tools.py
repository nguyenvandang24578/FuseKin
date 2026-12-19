"""
lib/utils/diag_tools.py -- Ham dung chung cho 3 script chan doan (chi DOC, khong sua model / checkpoint):
  main/diag_refiner_calib.py   : hieu chinh log_b cua Refiner2D + soft-argmax vs giai ma theo mode (khop da dinh)
  main/diag_gap.py             : khoang cach train - test cua Refiner2D va ImgLifter (tren tap da thay / chua thay)
  main/diag_diffusion_ablate.py: ImgLifter dung K / S / eta nao, diffusion co dong gop so voi hoi quy mot buoc khong

Quy uoc don vi (giong lib/models/refiner2d.py):
  - toa do chuan hoa [-1, 1] trong crop 256; o luoi g <-> p = (g + 0.5) / W * 2 - 1; luoi W = H = 64 -> 1 o = 4 px crop.
  - err / b o day tinh theo O LUOI, doi sang px crop bang px_per_cell = 256 / W khi in.
Phan thong ke (numpy) va giai ma (torch) KHONG phu thuoc repo -> kiem thu duoc doc lap. Cac ham nap du lieu import
lazy (core.config, utils.jotr_dataset, utils.img_lifter_tools) nen chi chay duoc trong repo.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

H36M_NAMES = ('Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip', 'L_Knee', 'L_Ankle', 'Torso', 'Neck', 'Nose',
              'Head_top', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'R_Shoulder', 'R_Elbow', 'R_Wrist')


# ---------------------------------------------------------------------------------------------------------------
# Thong ke (numpy)
# ---------------------------------------------------------------------------------------------------------------
def rankdata(x):
    """Hang trung binh (1-based), xu ly dong hang (log_b bi clamp [-6, 6] nen co the co nhieu gia tri bang nhau)."""
    x = np.asarray(x, dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    avg = (cum - counts + cum - 1) / 2.0 + 1.0
    return avg[inv]


def spearman(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def auroc(score, label):
    """AUROC cua `score` cao -> label True (Mann-Whitney). nan neu thieu mot lop."""
    label = np.asarray(label, dtype=bool)
    n1 = int(label.sum())
    n0 = int(len(label) - n1)
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block_bootstrap_ci(d, block=20, n_boot=2000, seed=0):
    """TB cua d va khoang tin cay 95% bang bootstrap THEO KHOI lien tiep (khung hinh ke nhau tuong quan manh nen
    bootstrap tung mau se qua hep). Tra (mean, lo, hi)."""
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    starts = np.arange(0, n, max(int(block), 1))
    sums = np.array([d[s:s + block].sum() for s in starts])
    cnts = np.array([len(d[s:s + block]) for s in starts], dtype=np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(starts), size=(int(n_boot), len(starts)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def calib_report(err, log_b, px_per_cell, far_px=20.0, n_bins=10):
    """Hieu chinh cua log_b. err (N,) o luoi, log_b (N,). Loss cua Refiner la err / b + log b (err detach) nen nghiem
    toi uu la b = E[err | dau vao]: bang do tin cay = so sanh TB err va TB b trong tung phan vi cua log_b.
      ratio = err_mean / b_mean (1.0 = hieu chinh; > 1 = qua tu tin, loi that lon hon b)
      ece_px = sum_k (n_k / N) * |err_mean_k - b_mean_k|  (px crop)
      spearman = hang(log_b) vs hang(err); auroc_far = log_b co phat hien khop sai > far_px khong."""
    err = np.asarray(err, dtype=np.float64)
    log_b = np.asarray(log_b, dtype=np.float64)
    n = len(err)
    if n == 0:
        return {'n': 0, 'bins': []}
    b = np.exp(log_b)
    far = err * px_per_cell > far_px
    bins, ece = [], 0.0
    for chunk in np.array_split(np.argsort(log_b, kind='mergesort'), int(n_bins)):
        if len(chunk) == 0:
            continue
        e, bb = err[chunk], b[chunk]
        ece += len(chunk) / n * abs(e.mean() - bb.mean())
        bins.append({'n': int(len(chunk)), 'log_b_lo': float(log_b[chunk].min()), 'log_b_hi': float(log_b[chunk].max()),
                     'b_px': float(bb.mean() * px_per_cell), 'err_px': float(e.mean() * px_per_cell),
                     'err_med_px': float(np.median(e) * px_per_cell), 'ratio': float(e.mean() / max(bb.mean(), 1e-9)),
                     'far_rate': float(far[chunk].mean())})
    return {'n': int(n), 'err_px': float(err.mean() * px_per_cell), 'b_px': float(b.mean() * px_per_cell),
            'ratio': float(err.mean() / max(b.mean(), 1e-9)), 'ece_px': float(ece * px_per_cell),
            'spearman': spearman(log_b, err), 'auroc_far': auroc(log_b, far), 'far_rate': float(far.mean()),
            'far_px': float(far_px), 'bins': bins}


def group_report(err, log_b, group, names, px_per_cell):
    """Tong hop err / b theo nhom (vd tung khop, khop co / sot detector). group (N,) so nguyen."""
    rows = []
    err, log_b, group = np.asarray(err, float), np.asarray(log_b, float), np.asarray(group)
    for g, name in enumerate(names):
        m = group == g
        if m.sum() == 0:
            continue
        rows.append({'name': name, 'n': int(m.sum()), 'err_px': float(err[m].mean() * px_per_cell),
                     'b_px': float(np.exp(log_b[m]).mean() * px_per_cell),
                     'ratio': float(err[m].mean() / max(np.exp(log_b[m]).mean(), 1e-9)),
                     'spearman': spearman(log_b[m], err[m])})
    return rows


def mode_report(errs, mass_r, edges=(0.0, 0.5, 0.8, 0.95, 1.0001)):
    """Loi theo muc 'dom' cua heatmap. mass_r = khoi xac suat trong ban kinh R quanh dinh: thap = lan / nhieu dinh.
    errs: {ten: (N,) loi o luoi}. Tra danh sach dong theo khoang mass_r (TB va trung vi tung cach giai ma)."""
    mass_r = np.asarray(mass_r, dtype=np.float64)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mass_r >= lo) & (mass_r < hi)
        if m.sum() == 0:
            continue
        row = {'bin': f'{lo:.2f}-{min(hi, 1.0):.2f}', 'n': int(m.sum()), 'share': float(m.mean())}
        for k, v in errs.items():
            v = np.asarray(v, dtype=np.float64)
            row[k + '_mean'], row[k + '_med'] = float(v[m].mean()), float(np.median(v[m]))
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Giai ma heatmap (torch). prob (B, J, H, W) tong = 1 tren (H, W); toa do tra ve theo CHI SO O LUOI (x, y).
# ---------------------------------------------------------------------------------------------------------------
def argmax2d(m):
    B, J, H, W = m.shape
    idx = m.flatten(2).argmax(-1)
    return idx % W, idx // W                                               # qx, qy (B, J) long


def gaussian_1d(sigma, device, dtype):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    g = torch.exp(-x ** 2 / (2.0 * sigma ** 2))
    return g / g.sum()


def smooth_prob(prob, sigma):
    """(p * G_sigma)(x_i) = sum_j p_j exp(-|x_i - x_j|^2 / (2 sigma^2)) (chuan hoa kenh): ky vong cua do tuong
    dong Gauss tai x_i = dang don gian cua 'expected OKS' voi sigma khong doi (ProbPose Eq. 5). Padding 0."""
    B, J, H, W = prob.shape
    g = gaussian_1d(sigma, prob.device, prob.dtype)
    r = (len(g) - 1) // 2
    x = prob.reshape(B * J, 1, H, W)
    x = F.conv2d(x, g.view(1, 1, 1, -1), padding=(0, r))
    x = F.conv2d(x, g.view(1, 1, -1, 1), padding=(r, 0))
    return x.reshape(B, J, H, W)


def parabolic_refine(m, qx, qy):
    """Noi suy parabol 1 chieu quanh dinh nguyen (qx, qy) -> (x, y) float; do lech toi da +-0.5 o."""
    B, J, H, W = m.shape
    mp = F.pad(m, (1, 1, 1, 1), mode='replicate')
    bi = torch.arange(B, device=m.device).view(B, 1).expand(B, J)
    ji = torch.arange(J, device=m.device).view(1, J).expand(B, J)
    c = mp[bi, ji, qy + 1, qx + 1]
    l, r = mp[bi, ji, qy + 1, qx], mp[bi, ji, qy + 1, qx + 2]
    u, d = mp[bi, ji, qy, qx + 1], mp[bi, ji, qy + 2, qx + 1]

    def off(a, cc, b):
        # Parabol qua (-1, a), (0, cc), (1, b): dinh o x = 0.5 * (a - b) / (a - 2 cc + b)
        den = a - 2.0 * cc + b
        ok = den.abs() > 1e-12
        o = torch.where(ok, 0.5 * (a - b) / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))
        return o.clamp(-0.5, 0.5)

    return qx.to(m.dtype) + off(l, c, r), qy.to(m.dtype) + off(u, c, d)


def mass_within(prob, px, py, radius):
    """Tong xac suat trong dia ban kinh `radius` (o luoi) quanh (px, py). (B, J)."""
    B, J, H, W = prob.shape
    gy = torch.arange(H, device=prob.device, dtype=prob.dtype).view(1, 1, H, 1)
    gx = torch.arange(W, device=prob.device, dtype=prob.dtype).view(1, 1, 1, W)
    d2 = (gx - px.view(B, J, 1, 1).to(prob.dtype)) ** 2 + (gy - py.view(B, J, 1, 1).to(prob.dtype)) ** 2
    return (prob * (d2 <= radius ** 2).to(prob.dtype)).sum((-1, -2))


@torch.no_grad()
def soft_argmax(prob):
    B, J, H, W = prob.shape
    gy = torch.arange(H, device=prob.device, dtype=prob.dtype).view(1, 1, H, 1)
    gx = torch.arange(W, device=prob.device, dtype=prob.dtype).view(1, 1, 1, W)
    return torch.stack([(prob * gx).sum((-1, -2)), (prob * gy).sum((-1, -2))], -1)


@torch.no_grad()
def decode_variants(prob, radius=4.0, sigmas=(1.5, 2.5)):
    """Cac cach giai ma khac soft-argmax: 'peak' (argmax nguyen o) va 'eoks_<sigma>' (argmax cua heatmap lam tron Gauss
    + noi suy parabol = xap xi expected-OKS). Kem 'mass_R' = khoi xac suat trong ban kinh `radius` quanh dinh."""
    px, py = argmax2d(prob)
    out = {'peak': torch.stack([px, py], -1).to(prob.dtype), 'mass_R': mass_within(prob, px, py, radius)}
    for s in sigmas:
        sm = smooth_prob(prob, float(s))
        qx, qy = argmax2d(sm)
        x, y = parabolic_refine(sm, qx, qy)
        out[f'eoks_{float(s):g}'] = torch.stack([x, y], -1)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Nap du lieu / chay Refiner theo dung quy uoc cua repo (import lazy)
# ---------------------------------------------------------------------------------------------------------------
_WORKER_SEED = [0]


def _worker_init(worker_id):
    np.random.seed(_WORKER_SEED[0] + worker_id)


def make_loader(name, kind, max_samples, seed, batch_size, ocpc_mode='all'):
    """kind 'test' (get_test_dataset; GT 3D = regressor x mesh) | 'train' (get_train_dataset; GT = orig_joint_cam,
    co augmentation). Lay max_samples mau: test = cach deu (3DPW sap theo chuoi, lay N dau se lech 1 chuoi),
    train = ngau nhien co seed. Tra (loader, regressor | None, so mau day du, so mau dung)."""
    import random
    from torch.utils.data import DataLoader, Subset
    from core.config import cfg
    from utils.jotr_dataset import get_test_dataset, get_train_dataset
    _WORKER_SEED[0] = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    reg = None
    if kind == 'test':
        cfg.DATASET.pw3d_ocpc_test_only = (ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
        ds = get_test_dataset(name, None)
        reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32)
    else:
        ds = get_train_dataset(name, None)
    n = len(ds)
    if max_samples and max_samples < n:
        if kind == 'test':
            idx = np.linspace(0, n - 1, int(max_samples)).astype(int).tolist()
        else:
            idx = sorted(random.Random(seed).sample(range(n), int(max_samples)))
        ds = Subset(ds, idx)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=cfg.DATASET.workers,
                        worker_init_fn=_worker_init)
    return loader, reg, n, len(ds)


def unpack_batch(inputs, targets, meta, kind, reg, dev):
    """Tra dict tensor tren dev, hoac None neu batch khong con mau hop le. Khoa:
    img, j2 (B,17,2) dau vao detector, jm (B,17) mask detector, cam, gt17 (B,17,3) root-relative (met),
    g2 (B,17,2) GT 2D [-1,1] | None, gin (B,17) bool khop GT nam trong crop | None (giong mask loss cua Refiner)."""
    from core.config import cfg
    img = inputs['img'].to(dev).float()
    B = img.shape[0]
    d = {'img': img,
         'j2': inputs['joints'].to(dev).float()[..., :2],
         'jm': inputs['joints_mask'].to(dev).float().reshape(B, 17),
         'cam': inputs['cam_bbox'].to(dev).float()}
    if kind == 'test':
        gt17 = torch.einsum('jk,bkc->bjc', reg.to(dev), targets['smpl_mesh_cam'].to(dev).float())
    else:
        gt17 = targets['orig_joint_cam'].to(dev).float()
    d['gt17'] = gt17 - gt17[:, 0:1]
    d['g2'] = d['gin'] = None
    if 'orig_joint_img' in targets:                 # test: can cfg.DATASET.pw3d_test_gt2d = True
        hm = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], dtype=torch.float32, device=dev)
        d['g2'] = targets['orig_joint_img'].to(dev).float()[..., :2] / hm * 2 - 1
        d['gin'] = meta['orig_joint_trunc'].to(dev).float().reshape(B, 17) > 0
    if kind == 'train':                             # bo mau mesh khong tin duoc (giong eval_img_lifter --train_sets)
        keep = meta['is_valid_fit'].to(dev).float().reshape(B) > 0
        if not bool(keep.any()):
            return None
        if not bool(keep.all()):
            d = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in d.items()}
    return d


@torch.no_grad()
def run_refiner(refiner, d, n_points=17):
    """Nhu utils.img_lifter_tools.refiner_inputs nhung tra them `out` (logits, xy_grid ...).
    Tra out, xy (B,P,2), log_b (B,P), f8, feat_j (da noi F16 neu use_f16_feat)."""
    from utils.img_lifter_tools import _maybe_cat_f16
    out = refiner(d['img'], d['j2'] * (d['jm'] > 0).unsqueeze(-1).float(), d['jm'].unsqueeze(-1), return_feats=True)
    assert out['xy'].shape[1] >= n_points, f'Refiner chi co {out["xy"].shape[1]} diem, can {n_points}'
    xy = out['xy'].float()[:, :n_points]
    fj = _maybe_cat_f16(out, xy, out['feat_j'].float()[:, :n_points])
    return out, xy, out['log_b'].float()[:, :n_points], out['f8'].float(), fj


@torch.no_grad()
def joint_records(out, d, decode=False, radius=4.0, sigmas=(1.5, 2.5), J=17):
    """Ban ghi tung khop (chi khop GT nam trong crop) o dang numpy phang. Don vi o luoi (px = o * 256 / W).
      err (soft-argmax cua Refiner), log_b, det (detector co khop), joint (chi so khop),
      det_err (loi dau vao detector, chi co nghia khi det), [decode] mass_R, err_peak, err_eoks_<s>."""
    logits = out['logits'][:, :J]
    B, _, H, W = logits.shape
    dev = logits.device
    scale = torch.tensor([W, H], device=dev, dtype=torch.float32)
    tg = (d['g2'] + 1.0) * 0.5 * scale - 0.5
    xy_grid = out['xy_grid'].float()[:, :J]
    rec = {'err': (xy_grid - tg).norm(dim=-1), 'log_b': out['log_b'].float()[:, :J], 'det': d['jm'] > 0,
           'joint': torch.arange(J, device=dev).view(1, J).expand(B, J),
           'det_err': (((d['j2'] + 1.0) * 0.5 * scale - 0.5) - tg).norm(dim=-1)}
    if decode:
        prob = F.softmax(logits.flatten(2).float(), dim=-1).view(B, J, H, W)
        dec = decode_variants(prob, radius, sigmas)
        rec['mass_R'] = dec['mass_R']
        for k, v in dec.items():
            if k != 'mass_R':
                rec['err_' + k] = (v - tg).norm(dim=-1)
    valid = d['gin']
    return {k: v[valid].detach().cpu().numpy() for k, v in rec.items()}, 256.0 / W


def cat_records(parts):
    parts = [p for p in parts if p and len(next(iter(p.values()))) > 0]
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def refiner_path_from_ckpt(lifter_ckpt):
    import torch as _t
    return _t.load(lifter_ckpt, map_location='cpu', weights_only=False)['refiner_ckpt']


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (isinstance(o, float) and math.isnan(o)) or (isinstance(o, np.floating) and np.isnan(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return o
