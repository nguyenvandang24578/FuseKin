"""
main/train_img_lifter.py -- Train ImgLifter (lib/models/img_lifter.py): diffusion 2D -> 3D CO ANH, thay DiffLifter cu.

Moi batch: anh + 2D (GT + PoseFix kieu JOTR, giong luc train Refiner) -> Refiner 2D DONG BANG -> xy, log_b, f8, feat_j
-> ImgLifter hoc khu nhieu x0. Muc tieu = orig_joint_cam cua mau fusekin_unified = H36M-17 tinh tu mesh (met,
root-relative) -> cung dinh nghia khop mesh voi GT 3DPW. Tap train theo DATASET.train_list; co the them 3dpw-train.
  - IMGLIFT.input_drop_prob: bo ngau nhien khop dau vao Refiner (det = 0) giong detector bo sot luc test.
  - IMGLIFT.train_xy_noise: cong nhieu Gauss std = train_xy_noise x b vao xy Refiner (Refiner chay tren anh no
    da hoc -> loi nho hon test; nhieu bu khoang cach).
EMA (IMGLIFT.ema_decay): 'model_state' trong checkpoint = trong so EMA (dung danh gia); 'raw_model_state' de resume.
IMGLIFT.refiner_finetune (2026-11-12, mac dinh TAT): mo khoa Refiner, train cung lifter (loss 3D qua f8 + loss 2D Refiner);
  Refiner EMA luu moi epoch thanh checkpoint/refiner_epoch_XX.pth.tar va refiner_last.pth.tar, ck['refiner_ckpt'] tro toi do.
IMGLIFT.kd_teacher_ckpt (2026-11-12, mac dinh TAT): KD tu lifter teacher GT 2D (dong bang) sang lifter nay, cung t / nhieu,
  MSE token an 17 khop da layer_norm x IMGLIFT.kd_w. IMGLIFT.init_ckpt: khoi tao tu last.pth.tar cua run khac.
IMGLIFT.sd_enable (2026-11-15, mac dinh TAT): SD lifter -- f8 lay tu SDFeatureEncoder (Stable Diffusion 1.5 + ControlNet,
  lib/models/sd_feature.py) thay f8 Refiner; train LoRA + outmodules + kp_lifting (+ ControlNet theo sd_train_control)
  cung lifter, EMA rieng cho phan SD; ck luu 'sd_arch', 'sd_ckpt', 'sd_state' (EMA, chi tham so train), last them
  'sd_raw_state'. IMGLIFT.grad_accum: tich luy gradient (1 = nhu cu).
Moi epoch: danh gia nhanh tren IMGLIFT.eval_sets (chi LOG). Bao ket qua theo EPOCH CUOI (lich co dinh).

Chay:
  python main/train_img_lifter.py --cfg config/train_img_lifter_jotr.yaml --exp_name img_lifter_jotr --gpu 0
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import copy
import math
import json
import random

parser = argparse.ArgumentParser(description='Train ImgLifter')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--gpu', type=str, default='0')
parser.add_argument('--exp_name', type=str, required=True, help='experiment/<exp_name> (doc trong core/config.py)')
parser.add_argument('--seed', type=int, default=123)
parser.add_argument('--resume_training', action='store_true', help='tiep tuc tu checkpoint/last.pth.tar')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from core.config import cfg, update_config
update_config(args.cfg)
assert cfg.DATASET.fusekin_unified, 'ImgLifter dung mau fusekin_unified (anh + 2D + GT 3D tu mesh)'
cfg.DATASET.pw3d_test_gt2d = True          # tap danh gia 3DPW tra GT 2D -> log lech 2D (reproj)
assert cfg.IMGLIFT.refiner_ckpt, 'Can IMGLIFT.refiner_ckpt (checkpoint Refiner 2D target mesh)'

import __init_path  # noqa: F401
from core.base import get_dataloader
from models.img_lifter import ImgLifter
from models.fusekin_v11 import _batch_occ_paste
from utils.jotr_dataset import get_test_dataset
from utils.img_lifter_tools import (build_img_lifter, imglift_arch, load_frozen_refiner, refiner_inputs,
                                    refiner_inputs_train, lifter_det, eval_img_lifter, format_eval,
                                    load_img_lifter, sd_arch, build_sd, sd_image_feat)
from models.refiner2d import refiner_losses

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
DEVICE = torch.device('cuda')
L = cfg.IMGLIFT


def nt_xent(a, b, tau):
    """NT-Xent doi xung (giong lop SimCLR trong DPMesh/common/nets/loss.py). a, b (n, D): 2 goc nhin cua cung n mau.
    Duong = (a_i, b_i) va (b_i, a_i); am = 2(n - 1) vector con lai; cosine / tau."""
    n = a.shape[0]
    z = F.normalize(torch.cat([a, b], 0), dim=-1)                              # (2n, D)
    sim = z @ z.t() / float(tau)
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float('-inf'))   # bo chinh no
    ar = torch.arange(n, device=z.device)
    return F.cross_entropy(sim, torch.cat([ar + n, ar]))


def main():
    log_path = os.path.join(cfg.output_dir, 'log.txt')

    def log(msg):
        print(msg)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')

    log(f'cfg={args.cfg} | IMGLIFT={json.dumps(dict(L), default=str)} | TRAIN lr={cfg.TRAIN.lr} '
        f'lr_step={cfg.TRAIN.lr_step} end_epoch={cfg.TRAIN.end_epoch} batch={cfg.TRAIN.batch_size}')
    refiner = load_frozen_refiner(L.refiner_ckpt, DEVICE)
    FT_REF = bool(L.get('refiner_finetune', False))
    DIRECT = bool(L.get('direct_mode', False))
    OCC_P = float(L.get('occ_paste_prob', 0.0))
    BN_TRAIN = bool(L.get('refiner_bb_bn_train', False))
    ema_ref, ref_arch, NUM_DENSE_REF = None, None, 0
    if FT_REF:
        # Mo khoa Refiner; neu refiner_bb_bn_train=True thi bat BN backbone train (thich nghi occ_paste / 3D)
        ref_arch = torch.load(L.refiner_ckpt, map_location='cpu', weights_only=False)['refine2d_arch']
        NUM_DENSE_REF = int(ref_arch.get('num_dense', 0))
        if BN_TRAIN:
            refiner.bb_bn_eval = False
        for p in refiner.parameters():
            p.requires_grad = True
        refiner.train()
        ema_ref = copy.deepcopy(refiner).eval()
        for p in ema_ref.parameters():
            p.requires_grad = False
        log(f'===> Fine-tune Refiner cung lifter: {sum(p.numel() for p in refiner.parameters()) / 1e6:.2f}M tham so, '
            f'bb_bn_train={BN_TRAIN}, occ_paste={OCC_P}, arch {ref_arch}, loss 2D x {float(L.refiner_loss_w)}')
    model = build_img_lifter().to(DEVICE)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad = False
    kind = 'DirectImgLifter' if DIRECT else 'ImgLifter'
    log(f'{kind}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M tham so')
    SD = bool(L.get('sd_enable', False))
    if DIRECT:
        assert not SD, 'direct_mode chua ho tro sd_enable'
        assert not L.get('kd_teacher_ckpt', ''), 'direct_mode khong dung KD'
    sd_enc = sd_ema = None
    sd_pairs = []
    if SD:
        assert not FT_REF, 'sd_enable khong dung chung refiner_finetune (f8 Refiner khong con dung)'
        assert not L.get('kd_teacher_ckpt', ''), 'sd_enable chua ho tro KD'
        assert not L.get('init_ckpt', ''), 'sd_enable chua ho tro init_ckpt'
        assert L.sd_ckpt, 'Can IMGLIFT.sd_ckpt (control_sd15_openpose.pth)'
        sd_enc = build_sd(sd_arch(), L.sd_ckpt, DEVICE, log=log)
        sd_enc.train()
        sd_ema = copy.deepcopy(sd_enc).eval()                               # EMA chi cap nhat tham so train
        for p in sd_ema.parameters():
            p.requires_grad = False
        de, dm = dict(sd_ema.named_parameters()), dict(sd_enc.named_parameters())
        sd_pairs = [(de[n], dm[n]) for n in sd_enc._trainable_names]
    if FT_REF:
        # Nhom tham so: lifter (lr TRAIN.lr) | head Refiner | backbone Refiner (lr nho, giu dac trung pretrain)
        lr_h = cfg.TRAIN.lr * float(L.refiner_lr_scale)
        lr_b = lr_h * float(cfg.REFINE2D.bb_lr_scale)
        wd_r = float(cfg.REFINE2D.weight_decay)
        opt = torch.optim.AdamW([{'params': list(model.parameters())},
                                 {'params': refiner.head_parameters(), 'lr': lr_h, 'weight_decay': wd_r},
                                 {'params': refiner.backbone_parameters(), 'lr': lr_b, 'weight_decay': wd_r}],
                                lr=cfg.TRAIN.lr, weight_decay=float(L.weight_decay))
        log(f'===> lr lifter {cfg.TRAIN.lr:.1e} | head Refiner {lr_h:.1e} | backbone Refiner {lr_b:.1e}')
    elif SD:
        # Nhom tham so: lifter (TRAIN.lr) | SD train (TRAIN.lr x sd_lr_scale; DPMesh lr_backbone = lr), cung weight decay
        lr_sd = cfg.TRAIN.lr * float(L.sd_lr_scale)
        opt = torch.optim.AdamW([{'params': list(model.parameters())},
                                 {'params': sd_enc.trainable_parameters(), 'lr': lr_sd}],
                                lr=cfg.TRAIN.lr, weight_decay=float(L.weight_decay))
        log(f'===> lr lifter {cfg.TRAIN.lr:.1e} | SD {lr_sd:.1e} | lr_step {list(cfg.TRAIN.lr_step)} x {cfg.TRAIN.lr_factor}'
            f' | grad_accum {int(L.grad_accum)} -> batch hieu dung {cfg.TRAIN.batch_size * int(L.grad_accum)}')
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.TRAIN.lr, weight_decay=float(L.weight_decay))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=list(cfg.TRAIN.lr_step), gamma=cfg.TRAIN.lr_factor)

    _, train_loader = get_dataloader(args, cfg.DATASET.train_list, is_train=True)
    eval_loaders = {}
    for name in list(L.eval_sets or []):
        ds = get_test_dataset(name, None)
        reg = ds.h36m_joint_regressor
        if L.eval_max_samples and L.eval_max_samples < len(ds):
            ds = Subset(ds, list(range(int(L.eval_max_samples))))
        eval_loaders[name] = (DataLoader(ds, batch_size=cfg.TEST.batch_size, shuffle=False,
                                         num_workers=cfg.DATASET.workers), reg)

    begin = 1
    last_path = os.path.join(cfg.checkpoint_dir, 'last.pth.tar')
    # [save_best_set] luu best.pth.tar theo mpjpe17 (gop mean) cua 1 tap danh gia nhanh; [save_epoch_ckpt] bat/tat epoch_XX
    SAVE_EP = bool(L.get('save_epoch_ckpt', True))
    BEST_SET = str(L.get('save_best_set', '') or '')
    if BEST_SET:
        assert BEST_SET in list(L.eval_sets or []), f'IMGLIFT.save_best_set={BEST_SET} phai nam trong eval_sets {list(L.eval_sets)}'
    best_path = os.path.join(cfg.checkpoint_dir, 'best.pth.tar')
    best_val, best_ep = float('inf'), -1
    # [pseudo_z_w] che truc z tren mau 3D gia; neu is_3D khong ve 0 o COCO / CrowdPose thi mask am tham khong co tac dung -> dung ngay
    PSEUDO_ZW = float(L.get('pseudo_z_w', 1.0))
    if PSEUDO_ZW != 1.0:
        assert bool(cfg.TRAIN.get('sup3d_mocap_only', False)), \
            'IMGLIFT.pseudo_z_w != 1 can TRAIN.sup3d_mocap_only: True (de is_3D = 0 o MSCOCO / CrowdPose)'
    if args.resume_training:
        ck = torch.load(last_path, map_location='cpu', weights_only=False)
        # Cac co moi khong doi shape tham so: phai kiem tra metadata, strict=True chua du.
        saved_arch = dict(ck['imglift_arch'])
        for key, default in (('num_ctx', 0), ('markov', False), ('markov_gate_b', False),
                             ('markov_iters', 0), ('markov_gate_positive', False), ('bone_paper', False),
                             ('markov_msg_norm', False), ('glob_img', False), ('use_f16_feat', False),
                             ('direct_mode', False), ('ray_zbin', False)):
            saved_arch.setdefault(key, default)
        cur_arch = imglift_arch()
        cur_arch.setdefault('direct_mode', False)
        cur_arch.setdefault('ray_zbin', False)
        if saved_arch != cur_arch:
            raise ValueError('YAML khac kien truc/quy uoc Markov cua checkpoint; hay tao run moi')
        model.load_state_dict(ck['raw_model_state'], strict=True)
        ema.load_state_dict(ck['model_state'], strict=True)
        if SD:
            assert ck.get('sd_arch') == sd_arch(), f'YAML khac sd_arch cua checkpoint: {ck.get("sd_arch")} vs {sd_arch()}'
            sd_enc.load_trainable_state(ck['sd_raw_state'])
            sd_ema.load_trainable_state(ck['sd_state'])
        else:
            assert 'sd_arch' not in ck, 'checkpoint la SD lifter nhung YAML tat sd_enable'
        if FT_REF:
            assert 'refiner_raw_state' in ck, 'checkpoint khong co Refiner fine-tune -> hay tao run moi'
            refiner.load_state_dict(ck['refiner_raw_state'], strict=True)
            ema_ref.load_state_dict(ck['refiner_ema_state'], strict=True)
        opt.load_state_dict(ck['optim_state'])
        sched.load_state_dict(ck['sched_state'])
        begin = ck['epoch'] + 1
        best_val, best_ep = float(ck.get('best_mpjpe', float('inf'))), int(ck.get('best_epoch', -1))
        log(f'===> resume tu epoch {ck["epoch"]}' + (f' | best {BEST_SET} {best_val:.2f} (ep{best_ep})' if BEST_SET else ''))

    if L.get('init_ckpt', '') and not args.resume_training:
        # Khoi tao tu run khac (vd ftref last): lifter raw + EMA (+ Refiner raw + EMA), KHONG nap optimizer / lich lr
        ick = torch.load(L.init_ckpt, map_location='cpu', weights_only=False)
        ia = dict(ick['imglift_arch'])
        for key, default in (('num_ctx', 0), ('markov', False), ('markov_gate_b', False),
                             ('markov_iters', 0), ('markov_gate_positive', False), ('bone_paper', False),
                             ('markov_msg_norm', False), ('glob_img', False), ('use_f16_feat', False),
                             ('direct_mode', False), ('ray_zbin', False)):
            ia.setdefault(key, default)
        cur_arch_i = imglift_arch()
        cur_arch_i.setdefault('direct_mode', False)
        cur_arch_i.setdefault('ray_zbin', False)
        if ia != cur_arch_i:
            raise ValueError(f'init_ckpt khac kien truc YAML: {ia} vs {cur_arch_i}')
        model.load_state_dict(ick['raw_model_state'], strict=True)
        ema.load_state_dict(ick['model_state'], strict=True)
        if FT_REF:
            assert 'refiner_raw_state' in ick, 'init_ckpt khong co Refiner fine-tune (can run refiner_finetune)'
            refiner.load_state_dict(ick['refiner_raw_state'], strict=True)
            ema_ref.load_state_dict(ick['refiner_ema_state'], strict=True)
        log(f'===> Khoi tao tu {L.init_ckpt} (epoch {ick.get("epoch")}), optimizer / lich lr bat dau lai')
        del ick

    KD = bool(L.get('kd_teacher_ckpt', ''))
    NCE_MODE = str(L.get('kd_nce_mode', 'sample'))
    assert NCE_MODE in ('sample', 'joint'), f'IMGLIFT.kd_nce_mode phai la sample | joint: {NCE_MODE}'
    NCE_FEAT = str(L.get('kd_nce_feat', 'hidden'))
    assert NCE_FEAT in ('hidden', 'f8'), f'IMGLIFT.kd_nce_feat phai la hidden | f8: {NCE_FEAT}'
    KD_F8_W = float(L.get('kd_f8_w', 0.0))
    if KD and (KD_F8_W > 0 or (float(L.kd_nce_w) > 0 and NCE_FEAT == 'f8')):
        assert FT_REF, 'KD tren f8 can IMGLIFT.refiner_finetune (f8 student phai co gradient vao backbone Refiner)'
    # Gia tri InfoNCE khi dac trung ngau nhien (de doc log): 1 vector / mau = log(2B - 1), muc khop = log(17 B)
    NCE_REF = math.log(max(17 * cfg.TRAIN.batch_size, 2)) if (NCE_FEAT == 'hidden' and NCE_MODE == 'joint') else \
        math.log(max(2 * cfg.TRAIN.batch_size - 1, 2))
    teacher = t_refiner = None
    if KD:
        # Teacher lifter GT 2D + Refiner cua no, dong bang (luon eval)
        teacher, tck = load_img_lifter(L.kd_teacher_ckpt, DEVICE)
        for p in teacher.parameters():
            p.requires_grad = False
        t_refiner = load_frozen_refiner(tck['refiner_ckpt'], DEVICE)
        assert int(teacher.num_ctx) == int(L.num_ctx), 'teacher va student phai cung num_ctx'
        log(f'===> KD lifter: teacher {L.kd_teacher_ckpt} (epoch {tck.get("epoch")}, refiner {tck["refiner_ckpt"]}), '
            f'kd_w (token an) {float(L.kd_w)} | kd_f8_w {KD_F8_W} | InfoNCE w {float(L.kd_nce_w)} tau '
            f'{float(L.kd_nce_tau)} tren {NCE_FEAT}' + (f' mode {NCE_MODE}' if NCE_FEAT == 'hidden' else ''))
        del tck

    decay = float(L.ema_decay)
    for epoch in range(begin, cfg.TRAIN.end_epoch + 1):
        model.train()
        if FT_REF:
            refiner.train()
        if SD:
            sd_enc.train()
        ACC = max(int(L.get('grad_accum', 1)), 1)
        n_iter = len(train_loader)
        run, nb = {'loss_mm': 0.0, 'xy_err_px': 0.0, 'bone': 0.0, 'angle': 0.0, 'total': 0.0,
                   'ref_loss': 0.0, 'ref_px': 0.0, 'kd': 0.0, 'kd_nce': 0.0, 'kd_f8': 0.0,
                   'nll': 0.0, 'err_xy_mm': 0.0, 'err_z_mm': 0.0, 'sig_mm': 0.0,
                   'zbin': 0.0, 'zstd_mm': 0.0}, 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        for i, (inputs, targets, meta) in enumerate(pbar):
            img = inputs['img'].to(DEVICE).float()
            B = img.shape[0]
            j2 = inputs['joints'].to(DEVICE).float()[..., :2]                     # GT + PoseFix [-1,1]
            jm = inputs['joints_mask'].to(DEVICE).float().reshape(B, 17)
            cam = inputs['cam_bbox'].to(DEVICE).float()
            gt3d = targets['orig_joint_cam'].to(DEVICE).float()                   # (B,17,3) met, dinh nghia mesh
            valid = meta['is_valid_fit'].to(DEVICE).float().reshape(B)
            is3d = meta['is_3D'].to(DEVICE).float().reshape(B) if 'is_3D' in meta else None   # 1 = mocap, 0 = 3D gia
            if PSEUDO_ZW != 1.0:
                assert is3d is not None, 'meta khong co is_3D -> khong che z duoc'
                if i == 0 and epoch == begin:
                    log(f'[mask z] batch dau: {int((is3d < 0.5).sum())}/{B} mau 3D gia (is_3D = 0), '
                        f'{int((is3d > 0.5).sum())}/{B} mau mocap (is_3D = 1); pseudo_z_w = {PSEUDO_ZW}')
            drop = (torch.rand_like(jm) < float(L.input_drop_prob)).float() * (jm > 0).float()
            jm_in = jm * (1 - drop)                                               # detector "bo sot"
            img_in = img
            if OCC_P > 0.0:
                img_in, jm_occ, _ = _batch_occ_paste(img, j2, jm_in.unsqueeze(-1), OCC_P)
                jm_in = jm_occ.squeeze(-1)
            NC = int(L.num_ctx)                                                   # >0: them diem day lam ngu canh
            if FT_REF:
                xy, log_b, f8, fj, ref_out = refiner_inputs_train(
                    refiner, img_in, j2, jm_in, 17 + NC, return_feat_j_grad=DIRECT)
            else:
                xy, log_b, f8, fj = refiner_inputs(refiner, img_in, j2, jm_in, 17 + NC)
            if float(L.train_xy_noise) > 0:                                       # b: o luoi 64 -> [-1,1] = / 32
                b = torch.exp(log_b).clamp(max=8.0)                               # chan 8 o (32 px): log_b toi da 6
                xy = xy + torch.randn_like(xy) * (b / 32.0 * float(L.train_xy_noise)).unsqueeze(-1)
            if SD:
                # f8 SD tu cung xy (da cong nhieu) + det (sau input_drop) ma lifter thay -> thay f8 Refiner
                f8 = sd_image_feat(sd_enc, img, xy, lifter_det(jm_in, 0))
            cond7 = ImgLifter.make_cond7(xy, log_b, lifter_det(jm_in, NC), cam)
            if KD:
                # Cung buoc t va cung nhieu cho teacher / student -> token an so sanh duoc
                kd_t = torch.randint(0, model.num_timesteps, (B,), device=DEVICE).long()
                kd_noise = torch.randn(B, 17, 3, device=DEVICE)
                loss, _, h_s = model.loss(gt3d, cond7, fj, f8, valid, w_bone=float(L.w_bone),
                                          w_angle=float(L.w_angle), t=kd_t, noise=kd_noise, return_hidden=True)
                with torch.no_grad():
                    # Dau vao teacher: GT 2D giong input_2d_gt (mask = khop trong khung x hop le), khong nhieu
                    hm_k = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], device=DEVICE,
                                        dtype=torch.float32)
                    tgm = (meta['orig_joint_trunc'].to(DEVICE).float().reshape(B, 17) > 0).float()
                    if 'orig_joint_valid' in meta:
                        tgm = tgm * (meta['orig_joint_valid'].to(DEVICE).float().reshape(B, 17) > 0).float()
                    tg2 = targets['orig_joint_img'].to(DEVICE).float()[..., :2] / hm_k * 2 - 1
                    tg2 = tg2 * tgm.unsqueeze(-1)
                    xy_t, lb_t, f8_t, fj_t = refiner_inputs(t_refiner, img, tg2, tgm, 17 + NC)
                    cond_t = ImgLifter.make_cond7(xy_t, lb_t, lifter_det(tgm, NC), cam)
                    _, _, h_t = teacher.loss(gt3d, cond_t, fj_t, f8_t, valid, t=kd_t, noise=kd_noise,
                                             return_hidden=True)
                D = h_s.shape[-1]
                kd_e = (F.layer_norm(h_s.float(), (D,)) - F.layer_norm(h_t.float(), (D,))).pow(2).mean((1, 2))   # (B,)
                kd_loss = (kd_e * valid).sum() / valid.sum().clamp_min(1.0)
                loss = loss + float(L.kd_w) * kd_loss
                run['kd'] += float(kd_loss)
                if KD_F8_W > 0:
                    # KD tren f8 Refiner: f8 student (2D nhieu, CO gradient) ~ f8 teacher (GT 2D). Chuan hoa L2 theo kenh
                    # tai tung o -> ||.||^2 = 2 - 2 cos; trung binh 64 o; chi mau is_valid_fit
                    f8_e = (F.normalize(f8.float(), dim=1) - F.normalize(f8_t.float(), dim=1)).pow(2).sum(1).mean((1, 2))
                    f8_loss = (f8_e * valid).sum() / valid.sum().clamp_min(1.0)
                    loss = loss + KD_F8_W * f8_loss
                    run['kd_f8'] += float(f8_loss)
                if float(L.kd_nce_w) > 0:
                    keep = valid > 0
                    n_k = int(keep.sum())
                    if n_k == 0:
                        nce = loss.new_zeros(())
                    elif NCE_FEAT == 'f8':
                        # 1 vector / mau = f8 flatten (2048 x 8 x 8), khong phu thuoc t
                        nce = nt_xent(f8[keep].float().flatten(1), f8_t[keep].float().flatten(1), L.kd_nce_tau)
                    elif NCE_MODE == 'sample':
                        # 1 vector / mau = 17 token an noi lai
                        nce = nt_xent(h_s[keep].float().reshape(n_k, -1), h_t[keep].float().reshape(n_k, -1),
                                      L.kd_nce_tau)
                    else:
                        # 'joint': student (b, j) phai gan teacher (b, j) hon moi token teacher khac trong batch
                        zs = F.normalize(h_s[keep].float().reshape(-1, D), dim=-1)     # (N, D), N = so mau x 17
                        zt = F.normalize(h_t[keep].float().reshape(-1, D), dim=-1)
                        logits = zs @ zt.t() / float(L.kd_nce_tau)
                        nce = F.cross_entropy(logits, torch.arange(zs.shape[0], device=DEVICE))
                    loss = loss + float(L.kd_nce_w) * nce
                    run['kd_nce'] += float(nce)
            elif DIRECT:
                loss, _, _ = model.loss(gt3d, cond7, fj, f8, valid,
                                        w_bone=float(L.w_bone), w_angle=float(L.w_angle),
                                        w_nll=float(L.direct_nll_w),
                                        w_zbin=float(L.get('direct_zbin_w', 0.2)),
                                        is3d=is3d, pseudo_z_w=PSEUDO_ZW)
            else:
                loss, _ = model.loss(gt3d, cond7, fj, f8, valid,
                                     w_bone=float(L.w_bone), w_angle=float(L.w_angle),   # 0 = tat (chi MPJPE)
                                     is3d=is3d, pseudo_z_w=PSEUDO_ZW)
            if FT_REF:
                # Loss 2D Refiner giong train_refiner2d.py (target 'mesh'): 17 khop tu mesh GT (+ diem day);
                # khop bi bo o dau vao (input_drop) van duoc giam sat
                hm2 = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], device=DEVICE, dtype=torch.float32)
                rtg = targets['orig_joint_img'].to(DEVICE).float()[..., :2] / hm2 * 2 - 1
                rva = (meta['orig_joint_trunc'].to(DEVICE).float().reshape(B, 17) > 0).float()
                if NUM_DENSE_REF:
                    assert 'dense_img' in targets, 'refiner_finetune voi Refiner day can DATASET.dense2d_vertex_file'
                    rtg = torch.cat([rtg, targets['dense_img'].to(DEVICE).float() / hm2 * 2 - 1], 1)
                    rva = torch.cat([rva, (meta['dense_trunc'].to(DEVICE).float().reshape(B, -1) > 0).float()], 1)
                R = cfg.REFINE2D
                ref_loss, ref_parts = refiner_losses(ref_out, rtg, rva, sigma=float(R.heat_sigma),
                                                     w_coord=float(R.w_coord), w_heat=float(R.w_heat),
                                                     w_nll=float(R.w_nll))
                loss = loss + float(L.refiner_loss_w) * ref_loss
                run['ref_loss'] += float(ref_loss)
                run['ref_px'] += ref_parts['err_px']
            # Tich luy gradient: ACC = 1 -> giong het ban cu (zero_grad, backward, step, EMA moi batch)
            if i % ACC == 0:
                opt.zero_grad()
            (loss / ACC if ACC > 1 else loss).backward()
            do_step = (i + 1) % ACC == 0 or (i + 1) == n_iter
            if do_step:
                opt.step()
            with torch.no_grad():
                if do_step:
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
                    if FT_REF:
                        for pe, pm in zip(ema_ref.parameters(), refiner.parameters()):
                            pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
                        for be, bm in zip(ema_ref.buffers(), refiner.buffers()):
                            be.copy_(bm)
                    for pe, pm in sd_pairs:                                     # SD: chi tham so train
                        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
                g2 = targets['orig_joint_img'].to(DEVICE).float()[..., :2]
                g2 = g2 / torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], device=DEVICE) * 2 - 1
                gv = meta['orig_joint_trunc'].to(DEVICE).float().reshape(B, 17)
                xy_err = (torch.norm(xy[:, :17] - g2, dim=-1) * gv).sum() / gv.sum().clamp_min(1) * 128.0
            tm = model.last_terms                                                 # tung thanh phan, chua nhan trong so
            run['loss_mm'] += tm['mpjpe'] * 1000
            run['bone'] += tm.get('bone', 0.0)
            run['angle'] += tm.get('angle', 0.0)
            run['nll'] += tm.get('nll', 0.0)
            run['err_xy_mm'] += tm.get('err_xy_mm', 0.0)
            run['err_z_mm'] += tm.get('err_z_mm', 0.0)
            run['sig_mm'] += tm.get('sig_mm', 0.0)
            run['zbin'] += tm.get('zbin', 0.0)
            run['zstd_mm'] += tm.get('zstd_mm', 0.0)
            run['total'] += tm['total']
            for k_m in ('n_valid', 'n_pseudo', 's_mocap', 's_pxy', 's_pfull'):   # theo doi mask z
                run[k_m] = run.get(k_m, 0.0) + tm.get(k_m, 0.0)
            run['xy_err_px'] += float(xy_err)
            nb += 1
            if i % cfg.TRAIN.print_freq == 0:
                pbar.set_postfix_str(f'MPJPE x0 {run["loss_mm"] / nb:.1f} mm | loi 2D Refiner (+nhieu) '
                                     f'{run["xy_err_px"] / nb:.1f} px')
        sched.step()
        count = max(nb, 1)
        bone_log = (f' | bone paper {run["bone"] / count:.4f} (khong don vi)' if model.bone_paper else
                    f' | bone {run["bone"] / count * 1000:.2f} mm')
        log(f'Epoch {epoch} | lr {opt.param_groups[0]["lr"]:.2e} | MPJPE x0 (train, moi t) '
            f'{run["loss_mm"] / count:.2f} mm | loi 2D Refiner {run["xy_err_px"] / count:.2f} px'
            + (bone_log + f' | angle (cos^2) {run["angle"] / count:.4f}'
               f' | w*bone {float(L.w_bone) * run["bone"] / count:.5f}'
               f' | w*angle {float(L.w_angle) * run["angle"] / count:.5f} | total {run["total"] / count:.5f}'
               if float(L.w_bone) > 0 or float(L.w_angle) > 0 else '')
            + (f' | xy/z {run["err_xy_mm"] / count:.1f}/{run["err_z_mm"] / count:.1f} mm'
               f' | sig {run["sig_mm"] / count:.1f} mm (nll {run["nll"] / count:.3f})' if DIRECT else '')
            + (f' | zbin ce {run["zbin"] / count:.3f} (zstd {run["zstd_mm"] / count:.1f} mm)'
               if DIRECT and bool(L.get('direct_ray_zbin', False)) else '')
            + (f' | Refiner: loss 2D {run["ref_loss"] / count:.4f}, loi {run["ref_px"] / count:.2f} px (target mesh)'
               if FT_REF else '')
            + (f' | KD: mse {run["kd"] / count:.4f} (x kd_w {float(L.kd_w)} = {float(L.kd_w) * run["kd"] / count:.5f})'
               if KD else '')
            + (f' | KD f8: {run["kd_f8"] / count:.4f} (x {KD_F8_W} = {KD_F8_W * run["kd_f8"] / count:.5f}; 0 = trung, 2 = vuong goc)'
               if KD and KD_F8_W > 0 else '')
            + (f' | InfoNCE {run["kd_nce"] / count:.4f} (x {float(L.kd_nce_w)} = '
               f'{float(L.kd_nce_w) * run["kd_nce"] / count:.5f}; tren {NCE_FEAT}, muc ngau nhien ~{NCE_REF:.2f})'
               if KD and float(L.kd_nce_w) > 0 else ''))

        if PSEUDO_ZW != 1.0 or run.get('n_pseudo', 0.0) > 0:
            n_v = max(run.get('n_valid', 0.0), 1.0)
            n_p = run.get('n_pseudo', 0.0)
            n_m = max(n_v - n_p, 1.0)
            log(f'  [mask z] epoch {epoch}: mau 3D gia {100 * n_p / n_v:.1f}% | mocap xyz {run.get("s_mocap", 0.0) / n_m:.1f} mm'
                f' | gia: xy {run.get("s_pxy", 0.0) / max(n_p, 1.0):.1f} mm, xyz {run.get("s_pfull", 0.0) / max(n_p, 1.0):.1f} mm'
                f' (xyz - xy lon = z mau gia khong bi phat, dung ky vong khi pseudo_z_w = 0)')

        ref_ep_path = ref_last_path = L.refiner_ckpt
        if FT_REF:
            # Refiner EMA, CUNG dinh dang train_refiner2d.py -> load_frozen_refiner(ck['refiner_ckpt']) nap duoc.
            # Duong dan tuong doi theo goc repo (giong IMGLIFT.refiner_ckpt trong YAML)
            ref_save = {'epoch': epoch, 'model_state': ema_ref.state_dict(), 'refine2d_arch': ref_arch,
                        'cfg_file': args.cfg, 'init_refiner_ckpt': L.refiner_ckpt}
            ref_ep_abs = os.path.join(cfg.checkpoint_dir, f'refiner_epoch_{epoch:02d}.pth.tar')
            ref_last_abs = os.path.join(cfg.checkpoint_dir, 'refiner_last.pth.tar')
            if SAVE_EP:
                torch.save(ref_save, ref_ep_abs)
            torch.save(ref_save, ref_last_abs)
            ref_ep_path = os.path.relpath(ref_ep_abs if SAVE_EP else ref_last_abs, cfg.root_dir)
            ref_last_path = os.path.relpath(ref_last_abs, cfg.root_dir)
        ck = {'epoch': epoch, 'model_state': ema.state_dict(), 'imglift_arch': imglift_arch(),
              'refiner_ckpt': ref_ep_path, 'cfg_file': args.cfg}
        if SD:
            ck.update({'sd_arch': sd_arch(), 'sd_ckpt': L.sd_ckpt, 'sd_state': sd_ema.trainable_state()})
        if SAVE_EP:
            torch.save(ck, os.path.join(cfg.checkpoint_dir, f'epoch_{epoch:02d}.pth.tar'))
        last_ck = {**ck, 'refiner_ckpt': ref_last_path, 'raw_model_state': model.state_dict(),
                   'optim_state': opt.state_dict(), 'sched_state': sched.state_dict()}
        if SD:
            last_ck['sd_raw_state'] = sd_enc.trainable_state()
        if FT_REF:
            last_ck['refiner_raw_state'] = refiner.state_dict()
            last_ck['refiner_ema_state'] = ema_ref.state_dict()
        if not BEST_SET:
            torch.save(last_ck, last_path)

        for ei, (name, (loader, reg)) in enumerate(eval_loaders.items()):
            r = eval_img_lifter(ema, ema_ref if FT_REF else refiner, loader, DEVICE, reg, K=int(L.eval_K), S=int(L.eval_S),
                                eta=float(L.eta), jpma_max_b=float(L.jpma_max_b), sd_enc=sd_ema)
            log(format_eval(f'{name} ep{epoch} (danh gia nhanh, EMA)', r))
            if BEST_SET and name == BEST_SET:
                cur = float(r['res']['mean']['mpjpe17'])
                if cur < best_val:
                    best_val, best_ep = cur, epoch
                    best_ck = {**ck, 'best_mpjpe': best_val, 'best_set': BEST_SET}
                    if FT_REF:
                        # Refiner EMA cua epoch best (refiner_epoch_XX co the khong duoc luu)
                        ref_best_abs = os.path.join(cfg.checkpoint_dir, 'refiner_best.pth.tar')
                        torch.save(ref_save, ref_best_abs)
                        best_ck['refiner_ckpt'] = os.path.relpath(ref_best_abs, cfg.root_dir)
                    torch.save(best_ck, best_path)
                    log(f'===> best {BEST_SET} mpjpe17 {best_val:.2f} (ep{epoch}) -> {best_path}')
                else:
                    log(f'===> best {BEST_SET} giu nguyen {best_val:.2f} (ep{best_ep}), ep{epoch} = {cur:.2f}')
            if SD and ei == 0 and bool(L.get('sd_eval_ablate', False)):
                # Chan doan som: f8 SD = 0 (giu feat_j Refiner) -> SD co dong gop khong
                r = eval_img_lifter(ema, refiner, loader, DEVICE, reg, K=int(L.eval_K), S=int(L.eval_S),
                                    eta=float(L.eta), jpma_max_b=float(L.jpma_max_b), sd_enc=sd_ema, ablate_sd=True)
                log(format_eval(f'{name} ep{epoch} (danh gia nhanh, EMA, ABLATE SD)', r))
        if BEST_SET:
            # last luu SAU danh gia de giu best_mpjpe / best_epoch khi resume
            last_ck.update({'best_mpjpe': best_val, 'best_epoch': best_ep})
            torch.save(last_ck, last_path)
    log('Xong. Bao ket qua bang main/eval_img_lifter.py voi checkpoint/last.pth.tar (epoch cuoi).')


if __name__ == '__main__':
    main()
