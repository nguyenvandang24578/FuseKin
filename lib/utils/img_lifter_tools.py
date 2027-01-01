"""
lib/utils/img_lifter_tools.py -- Tien ich chung cho main/train_img_lifter.py va main/eval_img_lifter.py (ImgLifter).

eval_img_lifter: tren loader 3DPW (dau vao OpenPose / HHRNet nhu benchmark):
  OpenPose -> Refiner 2D (dong bang) -> ImgLifter (K gia thuyet, S buoc DDIM) -> gop 'mean' / 'jpma'
  GT 3D = H36M regressor x mesh GT, root-relative (cung dinh nghia mesh voi muc tieu train).
  Bao MPJPE17 / PA-MPJPE17 (mm) cho mean, jpma, oracle min-K (chi do tiem nang) va (tuy chon) lifter cu voi OpenPose.
  ablate_img=True: dat dac trung anh cua lifter (f8, feat_j) = 0, giu 2D Refiner -> do lifter co dung anh khong.
  SD lifter (IMGLIFT.sd_enable, 2026-11-15): sd_enc khac None -> f8 lay tu SDFeatureEncoder (lib/models/sd_feature.py)
  thay f8 Refiner; ablate_sd=True: chi f8 SD = 0 (giu feat_j Refiner) -> do dong gop rieng cua SD.
"""
import numpy as np
import torch
import torch.nn.functional as F

from core.config import cfg
from models.img_lifter import ImgLifter, aggregate


def imglift_arch():
    L = cfg.IMGLIFT
    use_f16 = bool(L.get('use_f16_feat', False))
    fch = int(cfg.REFINE2D.deconv_ch) + (1024 if use_f16 else 0)
    arch = {'dim': int(L.embed_dim), 'depth': int(L.depth), 'num_heads': int(L.num_heads),
            'mlp_ratio': float(L.mlp_ratio), 'drop_path': float(L.drop_path), 'timesteps': int(L.timesteps),
            'scale': float(L.scale), 'feat_j_ch': fch, 'num_ctx': int(L.num_ctx),
            'markov': bool(L.markov_layer), 'markov_gate_b': bool(L.markov_gate_b),
            'markov_iters': int(L.markov_iters), 'markov_gate_positive': bool(L.markov_gate_positive),
            'bone_paper': bool(L.bone_paper), 'markov_msg_norm': bool(L.markov_msg_norm),
            'glob_img': bool(L.get('vit_glob_img', False)), 'use_f16_feat': use_f16}
    if bool(L.get('direct_mode', False)):
        arch['direct_mode'] = True
    if bool(L.get('direct_ray_zbin', False)):
        arch['ray_zbin'] = True
        arch['zbins'] = int(L.get('direct_zbins', 64))
        arch['zrange'] = float(L.get('direct_zrange', 1.0))
    return arch


def build_img_lifter(arch=None):
    a = dict(arch or imglift_arch())
    if bool(a.get('direct_mode', False)):
        from models.direct_lifter import DirectImgLifter
        return DirectImgLifter(num_joints=17, dim=a['dim'], depth=a['depth'], num_heads=a['num_heads'],
                               mlp_ratio=a['mlp_ratio'], drop_path=a['drop_path'], feat_j_ch=a['feat_j_ch'],
                               num_ctx=int(a.get('num_ctx', 0)),
                               markov=bool(a.get('markov', False)), markov_gate_b=bool(a.get('markov_gate_b', False)),
                               markov_iters=int(a.get('markov_iters', 0)),
                               markov_gate_positive=bool(a.get('markov_gate_positive', False)),
                               bone_paper=bool(a.get('bone_paper', False)),
                               markov_msg_norm=bool(a.get('markov_msg_norm', False)),
                               glob_img=bool(a.get('glob_img', False)),
                               use_f16_feat=bool(a.get('use_f16_feat', False)),
                               ray_zbin=bool(a.get('ray_zbin', False)),
                               zbins=int(a.get('zbins', 64)),
                               zrange=float(a.get('zrange', 1.0)))
    return ImgLifter(num_joints=17, dim=a['dim'], depth=a['depth'], num_heads=a['num_heads'],
                     mlp_ratio=a['mlp_ratio'], drop_path=a['drop_path'], timesteps=a['timesteps'],
                     scale=a['scale'], feat_j_ch=a['feat_j_ch'], num_ctx=int(a.get('num_ctx', 0)),   # ckpt cu: 0
                     markov=bool(a.get('markov', False)), markov_gate_b=bool(a.get('markov_gate_b', False)),
                     markov_iters=int(a.get('markov_iters', 0)),
                     markov_gate_positive=bool(a.get('markov_gate_positive', False)),
                     bone_paper=bool(a.get('bone_paper', False)),
                     markov_msg_norm=bool(a.get('markov_msg_norm', False)),
                     glob_img=bool(a.get('glob_img', False)),
                     use_f16_feat=bool(a.get('use_f16_feat', False)))


def load_img_lifter(path, dev):
    """Nap checkpoint train_img_lifter: 'model_state' = trong so EMA (dung de danh gia), nap strict."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    arch = ck['imglift_arch']
    cfg.IMGLIFT.use_f16_feat = bool(arch.get('use_f16_feat', False))
    cfg.IMGLIFT.vit_glob_img = bool(arch.get('glob_img', False))
    cfg.IMGLIFT.direct_mode = bool(arch.get('direct_mode', False))
    cfg.IMGLIFT.direct_ray_zbin = bool(arch.get('ray_zbin', False))
    if cfg.IMGLIFT.direct_ray_zbin:
        cfg.IMGLIFT.direct_zbins = int(arch.get('zbins', 64))
        cfg.IMGLIFT.direct_zrange = float(arch.get('zrange', 1.0))
    model = build_img_lifter(arch)
    model.load_state_dict(ck['model_state'], strict=True)
    kind = 'DirectImgLifter' if cfg.IMGLIFT.direct_mode else 'ImgLifter'
    print(f'===> Nap {kind} {path} (epoch {ck.get("epoch")}, refiner {ck.get("refiner_ckpt")})')
    return model.to(dev).eval(), ck


def sd_arch():
    """Kien truc / quy uoc SDFeatureEncoder tu cfg.IMGLIFT (luu ck['sd_arch'] de eval / resume dung lai)."""
    L = cfg.IMGLIFT
    return {'num_joints': 17, 'lora_rank': int(L.sd_lora_rank), 'hm_size': int(L.sd_hm_size),
            'hm_sigma': float(L.sd_hm_sigma), 'hm_mask_det': bool(L.sd_hm_mask_det),
            'train_control': str(L.sd_train_control), 'ctrl_in_init': str(L.sd_ctrl_in_init),
            'latent_scale': float(L.sd_latent_scale), 'img_pm1': bool(L.sd_img_pm1), 'bf16': bool(L.sd_bf16),
            'grad_ckpt': bool(L.sd_grad_ckpt)}


def build_sd(arch, sd_ckpt, dev, log=print):
    """Xay SDFeatureEncoder, nap SD goc (sd_ckpt) + LoRA, dua len dev. Trong so train chua nap (xem load_sd_lifter)."""
    from models.sd_feature import build_sd_encoder
    return build_sd_encoder(arch, sd_ckpt, log=log).to(dev)


def load_sd_lifter(ck, dev, sd_ckpt='', log=print):
    """Checkpoint train_img_lifter co 'sd_arch' -> SDFeatureEncoder (EMA, eval) | None neu khong phai SD lifter.
    sd_ckpt rong = duong dan SD goc luu trong ck['sd_ckpt']."""
    if 'sd_arch' not in ck:
        return None
    m = build_sd(ck['sd_arch'], sd_ckpt or ck['sd_ckpt'], dev, log=log)
    m.load_trainable_state(ck['sd_state'])
    for p in m.parameters():
        p.requires_grad = False
    return m.eval()


def sd_image_feat(sd_enc, img, xy, det, ablate=False):
    """f8 SD (B,2048,8,8) float32 tu anh + 17 khop dau cua xy Refiner ([-1,1]) + det (B,>=17).
    ablate=True: tra 0 (khong chay SD)."""
    B = img.shape[0]
    if ablate:
        return torch.zeros(B, 2048, 8, 8, device=img.device, dtype=torch.float32)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bool(sd_enc.bf16)):
        f8 = sd_enc(img, xy[:, :17], det[:, :17])
    return f8.float()


def load_frozen_refiner(path, dev):
    from utils.refiner2d_tools import load_refiner
    model, _ = load_refiner(path, dev)
    for p in model.parameters():
        p.requires_grad = False
    return model.eval()


def _maybe_cat_f16(out, xy, fj):
    """ImgLifter v2 (IMGLIFT.use_f16_feat): lay mau song tuyen f16 (1024x16x16) tai xy da sua, noi sau fj (256 -> 1280)."""
    if not bool(cfg.IMGLIFT.get('use_f16_feat', False)):
        return fj
    f16 = out['f16'].float()
    grid = xy.detach().to(f16.dtype)[:, :, None, :]
    fj16 = F.grid_sample(f16, grid, mode='bilinear', padding_mode='zeros',
                         align_corners=False).squeeze(-1).transpose(1, 2)
    return torch.cat([fj, fj16.float()], dim=-1)


@torch.no_grad()
def refiner_inputs(refiner, img, j2, jm, n_points=17):
    """j2 (B,17,2) [-1,1], jm (B,17) -> xy (B,P,2), log_b (B,P), f8 (B,2048,8,8), feat_j (B,P,C), P = n_points.
    n_points = 17: chi 17 khop. n_points = 17 + num_ctx: them diem day cua Refiner day (lam token ngu canh)."""
    out = refiner(img, j2 * (jm > 0).unsqueeze(-1).float(), jm.unsqueeze(-1), return_feats=True)
    assert out['xy'].shape[1] >= n_points, f'Refiner chi co {out["xy"].shape[1]} diem, ImgLifter can {n_points}'
    xy = out['xy'].float()[:, :n_points]
    fj = _maybe_cat_f16(out, xy, out['feat_j'].float()[:, :n_points])
    return xy, out['log_b'].float()[:, :n_points], out['f8'].float(), fj


def refiner_inputs_train(refiner, img, j2, jm, n_points=17, return_feat_j_grad=False):
    """Nhu refiner_inputs nhung CO gradient (IMGLIFT.refiner_finetune, 2026-11-12). Tra xy, log_b, f8, feat_j, out.
    xy, log_b detach (2D do loss 2D cua Refiner dinh nghia); f8 giu gradient -> loss 3D cua lifter day backbone;
    return_feat_j_grad=True -> lay feat_j_grad (co grad ve deconv/backbone) thay vi feat_j detach."""
    out = refiner(img, j2 * (jm > 0).unsqueeze(-1).float(), jm.unsqueeze(-1),
                  return_feats=True, return_feat_j_grad=return_feat_j_grad)
    assert out['xy'].shape[1] >= n_points, f'Refiner chi co {out["xy"].shape[1]} diem, ImgLifter can {n_points}'
    xy = out['xy'].float()[:, :n_points].detach()
    fj_key = 'feat_j_grad' if return_feat_j_grad else 'feat_j'
    fj = _maybe_cat_f16(out, xy, out[fj_key].float()[:, :n_points])
    return xy, out['log_b'].float()[:, :n_points].detach(), out['f8'].float(), fj, out


def lifter_det(jm, num_ctx=0):
    """Co phat hien cho cond7: 17 khop = (jm > 0); diem day khong co OpenPose -> 0. jm (B,17) -> (B,17+num_ctx)."""
    det = jm > 0
    if num_ctx:
        det = torch.cat([det, det.new_zeros(det.shape[0], int(num_ctx))], dim=1)
    return det


def pa_errors(pred, gt):
    """Procrustes (scale + xoay + dich) tung mau, giong compute_similarity_transform (SPIN). (B,J,3) met -> (B,) mm."""
    X = pred.double() - pred.double().mean(1, keepdim=True)
    Y = gt.double() - gt.double().mean(1, keepdim=True)
    var_x = (X ** 2).sum((1, 2)).clamp_min(1e-12)
    Km = X.transpose(1, 2) @ Y                                              # (B,3,3)
    U, _, Vh = torch.linalg.svd(Km)
    V = Vh.transpose(1, 2)
    Z = torch.eye(3, dtype=X.dtype, device=X.device).repeat(X.shape[0], 1, 1)
    Z[:, -1, -1] = torch.sign(torch.det(U @ V.transpose(1, 2)))
    R = V @ Z @ U.transpose(1, 2)
    s = torch.einsum('bii->b', R @ Km) / var_x
    aligned = s[:, None, None] * (X @ R.transpose(1, 2)) + gt.double().mean(1, keepdim=True)
    return (torch.norm(aligned - gt.double(), dim=-1).mean(-1) * 1000).float()


def reproj_errors(pred, g2, valid):
    """Do khop 2D cua pose 3D: fit weak-perspective (scale + dich, least squares tren khop valid) tu XY cua pred
    sang GT 2D g2 ([-1,1] crop), roi do loi tung khop. pred (B,17,3); g2 (B,17,2); valid (B,17) -> (B,) px crop 256.
    Chi do HINH DANG pose so voi 2D (s, t toi uu cho tung mau), khong do vi tri / do sau tuyet doi."""
    w = valid.float()
    ws = w.sum(1).clamp_min(1.0)
    P = pred[..., :2].float()
    Pm = (w[..., None] * P).sum(1, keepdim=True) / ws[:, None, None]
    gm = (w[..., None] * g2).sum(1, keepdim=True) / ws[:, None, None]
    Pc, gc = P - Pm, g2 - gm
    s = (w * (Pc * gc).sum(-1)).sum(1) / (w * (Pc ** 2).sum(-1)).sum(1).clamp_min(1e-8)
    proj = s[:, None, None] * Pc + gm
    e = torch.norm(proj - g2, dim=-1) * 128.0                               # [-1,1] -> px crop 256
    return (e * w).sum(1) / ws


@torch.no_grad()
def eval_img_lifter(lifter, refiner, loader, dev, regressor, K=10, S=4, eta=1.0, jpma_max_b=3.0,
                    ablate_img=False, old_lifter=None, max_samples=0, seed=0, train_split=False,
                    sd_enc=None, ablate_sd=False):
    """train_split=True (2026-11-05, do loi dau vao tren tap TRAIN): GT = targets['orig_joint_cam'] (muc tieu train
    lifter, H36M-17 tu mesh, root-relative), bo mau is_valid_fit = 0; regressor khong dung (None)."""
    from models.ARTS import diff_lift
    lifter.eval()
    reg = None if train_split else torch.as_tensor(regressor, dtype=torch.float32, device=dev)
    n_skip = 0
    acc = {}
    cur = {'jm': None}                                                      # mask detector cua batch hien tai
    hm = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], dtype=torch.float32, device=dev)

    def add(name, pred, gt17, g2=None, gin=None, log_sig=None):
        diff = pred - gt17
        e = (torch.norm(diff, dim=-1).mean(-1) * 1000).cpu().numpy()
        p = pa_errors(pred, gt17).cpu().numpy()
        exy = (torch.norm(diff[:, 1:, :2], dim=-1).mean(-1) * 1000).cpu().numpy()
        ez = (diff[:, 1:, 2].abs().mean(-1) * 1000).cpu().numpy()
        acc.setdefault(name, {'mpjpe': [], 'pa': [], 'reproj': [], 'xy': [], 'z': [], 'sig': [], 'ae': [],
                              'miss': [0.0, 0], 'vis': [0.0, 0]})
        acc[name]['mpjpe'].append(e)
        acc[name]['pa'].append(p)
        acc[name]['xy'].append(exy)
        acc[name]['z'].append(ez)
        if log_sig is not None:
            acc[name]['sig'].append(torch.exp(log_sig[:, 1:]).reshape(-1).cpu().numpy())
            acc[name]['ae'].append(diff[:, 1:].abs().reshape(-1).cpu().numpy())
        ej = torch.norm(diff, dim=-1) * 1000                                # (B,17) mm, tach khop detector sot / co
        miss = cur['jm'] <= 0
        acc[name]['miss'][0] += float(ej[miss].sum()); acc[name]['miss'][1] += int(miss.sum())
        acc[name]['vis'][0] += float(ej[~miss].sum()); acc[name]['vis'][1] += int((~miss).sum())
        if g2 is not None:                                                  # (chan doan 1) lech pha 3D - 2D
            acc[name]['reproj'].append(reproj_errors(pred, g2, gin).cpu().numpy())

    seen = 0
    for bi, (inputs, targets, meta) in enumerate(loader):
        if max_samples and seen >= max_samples:
            break
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        j2 = inputs['joints'].to(dev).float()[..., :2]
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
        cam = inputs['cam_bbox'].to(dev).float()
        if train_split:
            gt17 = targets['orig_joint_cam'].to(dev).float()
        else:
            gt17 = torch.einsum('jk,bkc->bjc', reg, targets['smpl_mesh_cam'].to(dev).float())
        gt17 = gt17 - gt17[:, 0:1]
        g2 = gin = None
        if 'orig_joint_img' in targets:                                     # can cfg.DATASET.pw3d_test_gt2d
            g2 = targets['orig_joint_img'].to(dev).float()[..., :2] / hm * 2 - 1
            gin = meta['orig_joint_trunc'].to(dev).float().reshape(B, 17) > 0
        if train_split:                                                     # bo mau mesh khong tin duoc
            keep = meta['is_valid_fit'].to(dev).float().reshape(B) > 0
            n_skip += int((~keep).sum())
            if not bool(keep.any()):
                continue
            img, j2, jm, cam, gt17 = img[keep], j2[keep], jm[keep], cam[keep], gt17[keep]
            if g2 is not None:
                g2, gin = g2[keep], gin[keep]
            B = img.shape[0]
        cur['jm'] = jm
        if g2 is not None:
            add('gt3d_san', gt17, gt17, g2, gin)       # san: GT 3D (weak-perspective) vs GT 2D (phoi canh)

        nc = int(getattr(lifter, 'num_ctx', 0))
        xy, log_b, f8, fj = refiner_inputs(refiner, img, j2, jm, 17 + nc)
        if sd_enc is not None:                                              # SD lifter: f8 tu SD thay Refiner
            f8 = sd_image_feat(sd_enc, img, xy, lifter_det(jm, 0), ablate=ablate_sd)
        if ablate_img:
            f8, fj = torch.zeros_like(f8), torch.zeros_like(fj)
        cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(jm, nc), cam)
        if getattr(lifter, 'direct_mode', False):
            pred, log_sig = lifter(cond7, fj, f8, return_sigma=True)
            add('mean', pred, gt17, g2, gin, log_sig=log_sig)
        else:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed) + bi)                                 # nhieu co dinh -> lap lai duoc
            hyp = lifter.sample(cond7, fj, f8, K=K, S=S, eta=eta, generator=gen)   # (B,K,17,3)
            add('mean', aggregate(hyp, xy, log_b, 'mean'), gt17, g2, gin)
            add('jpma', aggregate(hyp, xy, log_b, 'jpma', jpma_max_b), gt17, g2, gin)
            if g2 is not None:                                              # tung gia thuyet le (truoc khi gop)
                add('hyp_don_le', hyp[:, 0], gt17, g2, gin)
            if K > 1:                                                       # oracle: gia thuyet gan GT nhat (CHI do tiem nang)
                e_k = torch.norm(hyp - gt17[:, None], dim=-1).mean(-1)      # (B,K)
                best = hyp[torch.arange(B, device=dev), e_k.argmin(1)]
                add('oracle_minK', best, gt17, g2, gin)
        if old_lifter is not None:
            add('old_lifter_op', diff_lift(old_lifter, j2, jm.unsqueeze(-1), cam), gt17, g2, gin)
        seen += B

    def summ(v):
        d = {'mpjpe17': float(np.concatenate(v['mpjpe']).mean()),
             'pa_mpjpe17': float(np.concatenate(v['pa']).mean()),
             'err_xy': float(np.concatenate(v['xy']).mean()),
             'err_z': float(np.concatenate(v['z']).mean())}
        if v['reproj']:
            d['reproj_px'] = float(np.concatenate(v['reproj']).mean())
        if v['sig']:
            sa = np.concatenate(v['sig'])
            ae = np.concatenate(v['ae'])
            std_s, std_a = float(sa.std()), float(ae.std())
            d['sig_mm'] = float(sa.mean() * 1000.0)
            d['corr_sig'] = float(((sa - sa.mean()) * (ae - ae.mean())).mean() / (std_s * std_a + 1e-8))
        d['mpjpe_miss'] = v['miss'][0] / max(v['miss'][1], 1)               # khop detector sot (thuong bi che)
        d['mpjpe_vis'] = v['vis'][0] / max(v['vis'][1], 1)
        d['miss_ratio'] = v['miss'][1] / max(v['miss'][1] + v['vis'][1], 1)
        return d
    eff_k = 1 if getattr(lifter, 'direct_mode', False) else K
    eff_s = 1 if getattr(lifter, 'direct_mode', False) else S
    return {'n': seen, 'K': eff_k, 'S': eff_s, 'ablate_img': bool(ablate_img), 'n_skip_invalid': n_skip,
            'sd': sd_enc is not None, 'ablate_sd': bool(ablate_sd and sd_enc is not None),
            'direct_mode': bool(getattr(lifter, 'direct_mode', False)),
            'res': {k: summ(v) for k, v in acc.items()}}


def format_eval(name, r):
    s = f'[{name}] n={r["n"]} K={r["K"]} S={r["S"]}' + (' | DIRECT' if r.get('direct_mode') else '') + (
        f' | bo {r["n_skip_invalid"]} mau is_valid_fit=0' if r.get('n_skip_invalid') else '') + (
        ' | ABLATE anh (f8, feat_j = 0)' if r['ablate_img'] else '') + (
        (' | f8 = SD' + (' | ABLATE SD (f8 = 0, giu feat_j)' if r.get('ablate_sd') else '')) if r.get('sd') else '')
    lines = [s]
    for k, v in r['res'].items():
        xz = f' | xy/z {v["err_xy"]:5.1f}/{v["err_z"]:5.1f}' if 'err_xy' in v else ''
        sg = f' | sig {v["sig_mm"]:4.1f}mm (r={v["corr_sig"]:.2f})' if 'corr_sig' in v else ''
        rp = f' | lech 2D {v["reproj_px"]:5.2f} px' if 'reproj_px' in v else ''
        ms = (f' | khop sot {v["mpjpe_miss"]:6.2f} / co {v["mpjpe_vis"]:6.2f}' if 'mpjpe_miss' in v else '')
        lines.append(f'  {k:<14} MPJPE17 {v["mpjpe17"]:7.2f} | PA {v["pa_mpjpe17"]:6.2f}{xz}{sg}{rp}{ms}')
    if any('reproj_px' in v for v in r['res'].values()):
        lines.append('  (lech 2D: fit scale + dich toi uu tu XY pose 3D sang GT 2D mesh, px crop 256; gt3d_san = muc san '
                     'do chieu phoi canh)')
    v0 = next(iter(r['res'].values()), None)
    if v0 is not None and 'miss_ratio' in v0:
        lines.append(f'  (khop sot / co: MPJPE tung khop, mm, theo mask detector OpenPose / HHRNet; ty le khop sot '
                     f'{100 * v0["miss_ratio"]:.1f}%)')
    return '\n'.join(lines)
