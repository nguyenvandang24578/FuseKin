"""
Huan luyen / danh gia Teacher va Student FuseKin.
  - Teacher_Trainer: anh + GT 3D (che ngau nhien mot phan khop) -> mesh.
  - Student_Trainer: anh + 2D -> DiffLifter -> mesh; KD feature tu Teacher (tuy chon).
  - Tester: danh gia dataset.evaluate tren cfg.DATASET.test_list.
Loss mesh va loss chieu 2D dung quy uoc khop H36M-17 hoi quy tu mesh, giong GT va dataset.evaluate.
"""
import contextlib
import os
import pickle
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

import models
from core.config import cfg
from core.loss import JOTRCoordLoss, JOTRParamLoss, AutomaticWeightedLoss, CoordLoss
from data_final.dataset import MultipleDatasets
from funcs_utils import get_optimizer, get_scheduler, count_parameters, lr_check
from models.teacher_student import LEGACY_KEY_PARTS
from utils.joint_relation import joint_relation_matrix
from utils.jotr_dataset import get_test_dataset as get_jotr_test_dataset
from utils.jotr_dataset import get_train_dataset as get_jotr_train_dataset
from utils.jotr_evaluation import evaluate_3dpw_subset


def get_dataloader(args, dataset_names, is_train):
    dataset_split = 'TRAIN' if is_train else 'TEST'
    if is_train:
        batch_per_dataset = cfg[dataset_split].batch_size // len(dataset_names)
    else:
        batch_per_dataset = cfg[dataset_split].batch_size
        
    dataset_list, dataloader_list = [], []

    print(f"==> Preparing {dataset_split} Dataloader...")
    if is_train:
        dataset_list = [get_jotr_train_dataset(name, args) for name in dataset_names]
    else:
        dataset_list = [get_jotr_test_dataset(name, args) for name in dataset_names]
    for name, dataset in zip(dataset_names, dataset_list):
        print("# of {} {} data: {}".format(dataset_split, name, len(dataset)))
        dataloader = DataLoader(dataset,
                                batch_size=batch_per_dataset,
                                shuffle=cfg[dataset_split].shuffle,
                                num_workers=cfg.DATASET.workers,
                                pin_memory=False)
        dataloader_list.append(dataloader)

    if not is_train:
        return dataset_list, dataloader_list
    else:
        mix = cfg.TRAIN.get('mix_mode', 'ratio')
        if mix in ('full', 'jotr'):
            # Duyet het du lieu moi epoch (khong lay mau co hoan lai), xao tron
            if mix == 'full':
                trainset_loader = MultipleDatasets(dataset_list, make_same_len=False)
            else:
                g3 = [ds for n, ds in zip(dataset_names, dataset_list) if n in ('Human36M', 'MuCo')]
                g2 = [ds for n, ds in zip(dataset_names, dataset_list) if n not in ('Human36M', 'MuCo')]
                assert g3 and g2, f"mix_mode 'jotr' can ca bo 3D (Human36M / MuCo) lan bo 2D: {dataset_names}"
                trainset_loader = MultipleDatasets([MultipleDatasets(g3, make_same_len=False),
                                                    MultipleDatasets(g2, make_same_len=False)], make_same_len=True)
            n_tot = len(trainset_loader)
            for name, ds in zip(dataset_names, dataset_list):
                print(f'# [{mix}] {name}: {len(ds)} mau')
            bs = batch_per_dataset * len(dataset_names)
            print(f'# [{mix}] mau / epoch: {n_tot} -> {n_tot // bs} iter / epoch (batch {bs})')
            batch_generator = DataLoader(dataset=trainset_loader, batch_size=bs, shuffle=True,
                                         num_workers=cfg.DATASET.workers, pin_memory=False)
            return dataset_list, batch_generator
        ratio = list(cfg.TRAIN.get('dataset_ratio', []) or [])
        if ratio:
            # Tron theo ti le: noi cac bo (khong lap), moi mau trong so = ti le bo / so mau bo
            assert len(ratio) == len(dataset_list), f'TRAIN.dataset_ratio {ratio} phai co {len(dataset_list)} phan tu'
            trainset_loader = MultipleDatasets(dataset_list, make_same_len=False)
            rs = np.asarray(ratio, dtype=np.float64) / float(sum(ratio))
            weights = np.concatenate([np.full(len(ds), r / len(ds)) for ds, r in zip(dataset_list, rs)])
            n_ep = int(cfg.TRAIN.get('samples_per_epoch', 0)) or len(trainset_loader)
            sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(weights), num_samples=n_ep,
                                                             replacement=True)
            for name, ds, r in zip(dataset_names, dataset_list, rs):
                print(f'# ti le {name}: {r:.2f} ({len(ds)} mau) -> ~{r * n_ep / len(ds):.2f} lan / epoch')
            print(f'# mau / epoch: {n_ep}')
            batch_generator = DataLoader(dataset=trainset_loader,
                                         batch_size=batch_per_dataset * len(dataset_names), sampler=sampler,
                                         num_workers=cfg.DATASET.workers, pin_memory=False)
            return dataset_list, batch_generator
        trainset_loader = MultipleDatasets(dataset_list, make_same_len=True)
        batch_generator = DataLoader(dataset=trainset_loader, \
                          batch_size=batch_per_dataset * len(dataset_names), \
                          shuffle=cfg[dataset_split].shuffle, \
                          num_workers=cfg.DATASET.workers, pin_memory=False)
        return dataset_list, batch_generator


_RESUME_CKPT = None   # checkpoint dang resume (de Trainer nap AWL / projector / optimizer sau khi tao du nhom)


def _restore_resume_state(trainer, student=False):
    """Nap AWL, projector KD (Student) va optimizer tu checkpoint dang resume, SAU khi Trainer da them du nhom tham so."""
    global _RESUME_CKPT
    ck = _RESUME_CKPT
    _RESUME_CKPT = None   # giai phong bo nho GPU sau khi nap xong
    if ck is None:
        print('===> [resume] khong co checkpoint de nap AWL/optimizer')
        return
    if 'awl_state_dict' in ck:
        trainer.awl.load_state_dict(ck['awl_state_dict'])
        print('===> [resume] da nap AWL')
    if student and getattr(trainer, 'ema_params', None) is not None:
        trainer.ema_step = int(ck.get('ema_step', 0))
        raw_sd = ck.get('raw_train_state_dict', None)
        if raw_sd is not None:
            raw_net = trainer.model.module if hasattr(trainer.model, 'module') else trainer.model
            with torch.no_grad():
                for k, p in raw_net.named_parameters():
                    if p.requires_grad and k in raw_sd:
                        p.data.copy_(raw_sd[k].to(device=p.device, dtype=p.dtype))
            print(f'===> [resume] da khoi phuc trong so train tho va EMA (ema_step={trainer.ema_step})')
    if student and ck.get('projector_state_dict'):
        psd = ck['projector_state_dict']
        keys = [k for k in ('proj', 'joint', 'global', 'res') if f'{k}.1.weight' in psd]   # giu dung thu tu luc tao
        mods = {}
        for k in keys:
            C = psd[f'{k}.1.weight'].shape[0]
            mods[k] = torch.nn.Sequential(torch.nn.LayerNorm(C, elementwise_affine=False), torch.nn.Linear(C, C))
        trainer.feat_projector = torch.nn.ModuleDict(mods).cuda()
        trainer.feat_projector.load_state_dict(psd)
        trainer.optimizer.add_param_group({'params': trainer.feat_projector.parameters(),
                                           'lr': trainer.optimizer.param_groups[0]['lr'], 'weight_decay': 0})
        print(f'===> [resume] da nap projector KD: {keys}')
    try:
        trainer.optimizer.load_state_dict(ck['optim_state_dict'])
        for state in trainer.optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.cuda()
        print(f'===> [resume] da nap optimizer ({len(trainer.optimizer.param_groups)} nhom), '
              f'lr = {trainer.optimizer.param_groups[0]["lr"]:.2e}')
    except (ValueError, KeyError) as e:
        print(f'===> [resume] CANH BAO: khong nap duoc optimizer ({str(e)[:100]}) -> dung optimizer moi')


def _make_optimizer(model):
    """Nhu get_optimizer; neu v3_bb_finetune: backbone (tru module ghep heatmap) co lr = TRAIN.lr * v3_bb_lr_scale
    (khoa 'lr_scale' trong param group, lr_warmup cung ton trong)."""
    if not cfg.MODEL.v3_bb_finetune:
        return get_optimizer(model=model)
    opt_name = str(cfg.TRAIN.optimizer).lower()
    assert opt_name in ('adam', 'adamw'), 'v3_bb_finetune hien chi ho tro optimizer adam / adamw'
    bb, rest = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (bb if name.startswith('backbone.') and not name.startswith('backbone.heat_fuse.') else rest).append(p)
    scale = float(cfg.MODEL.v3_bb_lr_scale)
    groups = [{'params': rest}, {'params': bb, 'lr': cfg.TRAIN.lr * scale, 'lr_scale': scale}]
    if opt_name == 'adamw':
        # AdamW nhu JOTR / DPMesh (common/base.py): weight decay cho moi tham so model; nhom AWL them sau voi wd = 0
        wd = float(cfg.TRAIN.get('weight_decay', 0.0))
        print(f'===> Optimizer AdamW (wd={wd:g}): {len(rest)} tensor lr={cfg.TRAIN.lr:.1e} | backbone {len(bb)} tensor lr x{scale}')
        return torch.optim.AdamW(groups, lr=cfg.TRAIN.lr, weight_decay=wd)
    print(f'===> Optimizer: {len(rest)} tensor lr={cfg.TRAIN.lr:.1e} | backbone {len(bb)} tensor lr x{scale}')
    return torch.optim.Adam(groups, lr=cfg.TRAIN.lr)


def prepare_network(args, load_dir='', is_train=True):
    dataset_names = cfg.DATASET.train_list if is_train else cfg.DATASET.test_list
    dataset_list, dataloader = get_dataloader(args, dataset_names, is_train)
    model, criterion, optimizer, lr_scheduler = None, None, None, None
    loss_history, test_error_history = [], {'surface': [], 'joint': []}

    if is_train or load_dir:
        print(f"==> Preparing {cfg.MODEL.name} MODEL...")
        model = models.ARTS.get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim)
        print('# of model parameters: {}'.format(count_parameters(model)))
        model = model.cuda()

    if is_train:
        optimizer = _make_optimizer(model)
        lr_scheduler = get_scheduler(optimizer=optimizer)

    if load_dir and (not is_train or args.resume_training):
        print('==> Loading checkpoint')
        model = load_model_weights(model, load_dir)
        checkpoint = torch.load(load_dir, map_location='cuda', pickle_module=_PickleShim, weights_only=False)

        if is_train:
            # Trainer them nhom tham so (AWL, projector KD) vao optimizer SAU khi tao -> o day so nhom
            # chua khop -> hoan nap optimizer, Trainer se nap lai sau khi tao du nhom (xem _restore_resume_state).
            global _RESUME_CKPT
            _RESUME_CKPT = checkpoint
            try:
                optimizer.load_state_dict(checkpoint['optim_state_dict'])
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if torch.is_tensor(v):
                            state[k] = v.cuda()
            except (ValueError, KeyError) as e:
                print(f'===> Hoan nap optimizer (se nap sau khi them AWL/projector): {str(e)[:80]}')
            curr_lr = 0.0
            for param_group in optimizer.param_groups:
                curr_lr = param_group['lr']

            lr_state = checkpoint['scheduler_state_dict']
            lr_state['milestones'], lr_state['gamma'] = Counter(cfg.TRAIN.lr_step), cfg.TRAIN.lr_factor
            lr_scheduler.load_state_dict(lr_state)

            loss_history = checkpoint['train_log']
            test_error_history = checkpoint['test_log']
            cfg.TRAIN.begin_epoch = checkpoint['epoch'] + 1
            print('===> resume from epoch {:d}, current lr: {:.0e}, milestones: {}, lr factor: {:.0e}'
                  .format(cfg.TRAIN.begin_epoch, curr_lr, lr_state['milestones'], lr_state['gamma']))

    return dataloader, dataset_list, model, criterion, optimizer, lr_scheduler, loss_history, test_error_history


# ============================================================
# Loss cung quy uoc khop voi GT (H36M-17 hoi quy tu mesh)
# ============================================================
def _h36m_proj_heatmap(J_h36m, mesh_abs):
    """H36M-17 hoi quy tu mesh TUYET DOI (camera) -> chieu phoi canh giong get_coord -> toa do output_hm_shape."""
    j = torch.matmul(J_h36m[None, :, :], mesh_abs)
    x = j[:, :, 0] / (j[:, :, 2] + 1e-4) * cfg.DATASET.focal[0] + cfg.DATASET.princpt[0]
    y = j[:, :, 1] / (j[:, :, 2] + 1e-4) * cfg.DATASET.focal[1] + cfg.DATASET.princpt[1]
    x = x / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
    y = y / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
    return torch.stack((x, y), 2)


def _mesh_for_loss(J_h36m, pred_mesh, mesh_abs=None):
    """Mesh pred cho loss mesh, cung goc voi GT: GT = mesh_tuyet_doi - J_h36m[0] @ mesh_tuyet_doi (pelvis H36M).
    Model tra mesh tru pelvis SMPL (lech pelvis H36M ~38 mm) -> doi goc sang pelvis H36M.
    Dung mesh tuyet doi (smpl_mesh_cam_render) neu co de khop tuyet doi (tong hang pelvis H36M = 0.9996)."""
    if mesh_abs is not None:
        return mesh_abs - torch.matmul(J_h36m[None, 0:1, :], mesh_abs)
    return pred_mesh - torch.matmul(J_h36m[None, 0:1, :], pred_mesh)


def _proj_for_loss(J_h36m, model_output):
    """2D pred cho loss chieu: H36M-17 hoi quy tu mesh tuyet doi (pose detach luc train), giong GT 2D
    (= chieu J_h36m @ mesh). Truoc 2026-10-25 dung khop SMPL-30 chon theo ten -> lech TB 68 mm."""
    return _h36m_proj_heatmap(J_h36m, model_output['smpl_mesh_cam_render_det'])


def _smpl_hard_losses(trainer, model_output, targets, meta, gt_fit_joint_cam, fit_joint_trunc, is_valid_fit):
    """5 loss voi GT (dung chung Teacher / Student). Tra (loss_dict chua qua AWL, pred_pose_rootrel)."""
    pred_mesh = model_output['smpl_mesh_cam']
    # H36M-17 hoi quy tu mesh pred, root-relative (giong GT fit_joint_cam)
    pred_pose = torch.matmul(trainer.J_regressor[None, :, :], pred_mesh)
    pred_pose = pred_pose - pred_pose[:, 0:1, :]
    jvalid = fit_joint_trunc * is_valid_fit[:, None, None]
    # [sup3d_mocap_only / sup2d_hand_label] (2026-12-01): is3d = 1 (H36M / MuCo), 0 (MSCOCO / CrowdPose)
    sup3d = bool(cfg.TRAIN.get('sup3d_mocap_only', False))
    sup2d_hand = bool(cfg.TRAIN.get('sup2d_hand_label', False))
    is3d = meta['is_3D'].cuda().float().reshape(-1) if (sup3d or sup2d_hand) else None
    mesh_valid = is_valid_fit[:, None, None]
    if sup3d:
        jvalid = jvalid * is3d[:, None, None]
        mesh_valid = mesh_valid * is3d[:, None, None]
    coord = trainer.jotr_coord_loss(pred_pose, gt_fit_joint_cam, jvalid)              # (B, J, 3)
    log_sigma = _joint_log_sigma(trainer)
    if log_sigma is None:
        loss_smpl_joint_cam = coord.mean()
        ps_mesh_j3d_w = float(cfg.TRAIN.get('sup3d_pseudo_mesh_j3d_w', 0.0)) if sup3d else 0.0
        if ps_mesh_j3d_w > 0.0:
            # [2026-12-25] Them loss khop 3D gia (MSCOCO / CrowdPose, is_3D = 0) cho mesh SMPL (cung huong ctx_3d)
            jvalid_ps = fit_joint_trunc * is_valid_fit[:, None, None] * (1.0 - is3d)[:, None, None]
            coord_ps = trainer.jotr_coord_loss(pred_pose, gt_fit_joint_cam, jvalid_ps)
            denom_ps = (jvalid_ps.float().sum() * 3.0).clamp_min(1.0)
            loss_smpl_joint_cam = loss_smpl_joint_cam + ps_mesh_j3d_w * (coord_ps.sum() / denom_ps)
    else:
        # [E] Do bat dinh tung khop. KHONG dua NLL (|e| / sigma + log sigma, co the AM) vao AWL: AWL gia dinh loss >= 0,
        # loss am -> 0.5 / p^2 no tung (log epoch 6-11: trong so smpl_joint_cam 43 -> 7.5e5) -> train vo.
        # Cach moi: (1) AWL nhan L1 co trong so khop w = exp(-log_sigma) (detach, chuan hoa trung binh = 1) -> luon >= 0,
        # cung thang do voi v2; (2) log_sigma hoc rieng bang NLL tren loi detach (grad chi vao log_sigma),
        # cong NGOAI AWL qua khoa 'joint_sigma_nll' (xem _apply_awl).
        vj = jvalid.reshape(coord.shape[0], -1)
        err_j = coord.mean(-1)                                                       # (B, J)
        w = torch.exp(-log_sigma.detach())
        w = w / w.mean()
        loss_smpl_joint_cam = (err_j * w[None]).mean()
        nll = (err_j.detach() * torch.exp(-log_sigma)[None] + log_sigma[None]) * vj
        sigma_nll = nll.sum() / vj.sum().clamp_min(1.0)
    fit_pose_valid = meta['fit_param_valid'].cuda() * is_valid_fit[:, None]
    if bool(cfg.MODEL.get('sf_res24_pose_mocap_only', False)) and ('sf_res24_delta' in model_output):
        # [§127] tuy chon: chi tinh smpl_pose dau ra res24 cuoi tren mau mocap (mac dinh False = ca 4 bo)
        fit_pose_valid = fit_pose_valid * meta['is_3D'].cuda().float().reshape(-1)[:, None]
    fit_shape_valid = is_valid_fit[:, None]
    if 'smpl_valid' in meta:
        # [§92] fit SMPL lech mocap > 25 mm / khong co fit -> tat loss pose / shape / mesh, giu loss khop (nhu JOTR)
        sv = meta['smpl_valid'].cuda().float().reshape(-1)
        fit_pose_valid = fit_pose_valid * sv[:, None]
        fit_shape_valid = fit_shape_valid * sv[:, None]
        mesh_valid = mesh_valid * sv[:, None, None]
    if bool(cfg.MODEL.get('v12_rotmat_loss', False)):
        from models.fusekin_v11 import aa_to_rotmat_safe
        B_p = fit_pose_valid.shape[0]
        if 'smpl_rotmat' in model_output:
            R_pred = model_output['smpl_rotmat'].float()
        else:
            R_pred = aa_to_rotmat_safe(model_output['smpl_pose'].float().reshape(-1, 3)).reshape(B_p, 24, 3, 3)
        with torch.no_grad():
            R_gt = aa_to_rotmat_safe(targets['pose_param'].cuda().float().reshape(-1, 3)).reshape(B_p, 24, 3, 3)
            rot_valid = fit_pose_valid.float().reshape(B_p, 24, 3)[:, :, :1, None]
        smpl_pose_loss = (F.l1_loss(R_pred, R_gt, reduction='none') * rot_valid).mean()
    else:
        smpl_pose_loss = trainer.jotr_param_loss(model_output['smpl_pose'], targets['pose_param'].cuda(),
                                                 fit_pose_valid).mean()
    smpl_shape_loss = trainer.jotr_param_loss(model_output['smpl_shape'], targets['shape_param'].cuda(),
                                              fit_shape_valid).mean()
    mesh_loss = trainer.coordLoss(_mesh_for_loss(trainer.J_regressor, pred_mesh, model_output['smpl_mesh_cam_render']),
                                  targets['smpl_mesh_cam'].cuda(), mesh_valid)
    # Loss chieu 2D: phep chieu phoi canh cua model (focal/princpt trong cfg.DATASET), toa do he heatmap
    proj_valid = meta['orig_joint_trunc'].cuda()
    if sup2d_hand:
        proj_valid = proj_valid * is3d[:, None, None]          # H36M-17 (nhan mocap) chi con tren H36M / MuCo
    norm_valid = bool(cfg.TRAIN.get('sup_norm_valid', False))
    if sup2d_hand and norm_valid:
        # [sup_norm_valid] chia theo tong so toa do hop le (x, y) -> moi khop hop le tren COCO/CrowdPose (SMPL-30)
        # co trong so ngang 1:1 voi moi khop hop le tren H36M/MuCo (H36M-17), khong bi chia 30 lam nhe di mot nua.
        c17 = trainer.jotr_coord_loss(
            _proj_for_loss(trainer.J_regressor, model_output),
            targets['orig_joint_img'].cuda()[:, :, :2],
            proj_valid)
        proj30 = _h36m_proj_heatmap(trainer.J_smpl30, model_output['smpl_mesh_cam_render_det'])
        h30_trunc = meta['hand30_trunc'].cuda().float()
        c30 = trainer.jotr_coord_loss(proj30, targets['hand30_img'].cuda().float(), h30_trunc)
        denom_proj = (proj_valid.float().sum() + h30_trunc.sum()).clamp_min(1.0) * 2.0
        loss_body_joint_proj = (c17.sum() + c30.sum()) / denom_proj
    else:
        loss_body_joint_proj = trainer.jotr_coord_loss(
            _proj_for_loss(trainer.J_regressor, model_output),
            targets['orig_joint_img'].cuda()[:, :, :2],
            proj_valid).mean()
        if sup2d_hand:
            # MSCOCO / CrowdPose: 30 khop SMPL chieu tu mesh pred (he camera crop) vs nhan tay doi ten SMPL-30 (nhu JOTR)
            proj30 = _h36m_proj_heatmap(trainer.J_smpl30, model_output['smpl_mesh_cam_render_det'])
            loss_body_joint_proj = loss_body_joint_proj + trainer.jotr_coord_loss(
                proj30, targets['hand30_img'].cuda().float(), meta['hand30_trunc'].cuda().float()).mean()
    loss_dict = {
        'smpl_joint_cam': loss_smpl_joint_cam,
        'smpl_pose': smpl_pose_loss,
        'smpl_shape': smpl_shape_loss,
        'mesh_loss': mesh_loss,
        'body_joint_proj': loss_body_joint_proj,
    }
    if log_sigma is not None:
        loss_dict['joint_sigma_nll'] = sigma_nll      # [E] cong ngoai AWL
    return loss_dict, pred_pose


def _joint_log_sigma(trainer):
    net = trainer.model.module if hasattr(trainer.model, 'module') else trainer.model
    return getattr(net.smpl_model, 'joint_log_sigma', None)


def _hard_losses(trainer, model_output, targets, meta, gt_fit_joint_cam, fit_joint_trunc, is_valid_fit):
    """5 loss voi GT cho uoc luong cuoi; neu co tinh chinh lap [D]: cong ca cac buoc truoc voi trong so
    gamma^(so buoc con lai), chuan hoa theo tong trong so (ReFit giam sat moi buoc)."""
    final, _ = _smpl_hard_losses(trainer, model_output, targets, meta, gt_fit_joint_cam, fit_joint_trunc, is_valid_fit)
    hist = model_output.get('refine_history')
    if not hist:
        return final
    g = float(cfg.MODEL.v3_refine_gamma)
    T = len(hist)
    tot = dict(final)
    wsum = 1.0
    for i, out in enumerate(hist):
        w = g ** (T - i)
        li, _ = _smpl_hard_losses(trainer, out, targets, meta, gt_fit_joint_cam, fit_joint_trunc, is_valid_fit)
        for k in tot:
            tot[k] = tot[k] + w * li[k]
        wsum += w
    return {k: v / wsum for k, v in tot.items()}


def _v9_rel_loss(model_output, gt_pose_input, valid_joint, targets, meta):
    """v9 reliability (2026-11-14): v9_rel_pred (B, 17, 2) = log loi DU DOAN [3D lifter (met), 2D Refiner ([-1, 1])].
    Nhan = log loi THAT tren tap train (detach): |lifter - GT 3D| (root-relative), |xy Refiner - GT 2D|.
    Tra (loss, stats); stats co tuong quan Pearson log loi du doan / that (3D) de theo doi."""
    pred = model_output['v9_rel_pred'].float()
    with torch.no_grad():
        e3 = torch.norm(model_output['lifted_joints_3d'].float() - gt_pose_input.float(), dim=-1)      # (B, 17) met
        g2 = targets['orig_joint_img'].cuda().float()[..., :2]                                         # khung output_hm
        g2 = torch.stack([g2[..., 0] / cfg.output_hm_shape[2] * 2 - 1, g2[..., 1] / cfg.output_hm_shape[1] * 2 - 1], -1)
        e2 = torch.norm(model_output['v9_ref_xy'].float() - g2, dim=-1)                                # (B, 17)
        v2 = meta['orig_joint_trunc'].cuda().float().reshape(e2.shape)
        if 'orig_joint_valid' in meta:
            v2 = v2 * meta['orig_joint_valid'].cuda().float().reshape(e2.shape)
        v3 = valid_joint.float()
        t3 = torch.log(e3.clamp_min(1e-3))
        t2 = torch.log(e2.clamp_min(1e-3))
    l3 = F.smooth_l1_loss(pred[..., 0], t3, reduction='none')
    l2 = F.smooth_l1_loss(pred[..., 1], t2, reduction='none')
    loss = (l3 * v3).sum() / v3.sum().clamp_min(1.0) + (l2 * v2).sum() / v2.sum().clamp_min(1.0)
    with torch.no_grad():
        m = v3 > 0
        a, b = pred[..., 0][m], t3[m]
        corr = ((a - a.mean()) * (b - b.mean())).mean() / (a.std(unbiased=False) * b.std(unbiased=False) + 1e-8)
        g = model_output['v9_rel_gate'].float()
    stats = {'v9_rel': float(loss), 'v9_rel_corr3d': float(corr),
             'v9_g3': float(g[..., 0].mean()), 'v9_g2': float(g[..., 1].mean())}
    return loss, stats


def _v10_jre_loss(model_output, gt_pose_input, valid_joint, targets, meta):
    """[RR-FuseKin Module 1] Giam sat JRE pred (B, 17, 2) = (r3D, r2D) in (0, 1)^2:
      - Nhan r3D* = exp(-||lift_used - GT_3D||_2 / tau3d) tren khop co GT 3D hop le & khong bi drop3d.
      - Nhan r2D* = exp(-||xy_2D - GT_2D||_2 / tau2d) * op_vis tren khop co GT 2D trong khung crop.
    Tra (loss, stats)."""
    pred = model_output['v10_jre_pred'].float()
    tau3 = float(cfg.MODEL.get('v10_rr_tau3d', 0.08))
    tau2 = float(cfg.MODEL.get('v10_rr_tau2d', 0.08))
    with torch.no_grad():
        e3 = torch.norm(model_output['v10_lift_used'].float() - gt_pose_input.float(), dim=-1)          # (B, 17) met
        keep3 = model_output['v10_keep3d'].float().reshape(e3.shape)
        v3 = valid_joint.float().reshape(e3.shape) * keep3
        t3 = torch.exp(-e3 / tau3)

        if bool(cfg.TRAIN.get('sup2d_aux_hand', False)) and ('hand17_img' in targets):
            g2 = targets['hand17_img'].cuda().float()[..., :2]
            v2 = meta['hand17_trunc'].cuda().float().reshape(e3.shape)
        else:
            g2 = targets['orig_joint_img'].cuda().float()[..., :2]
            v2 = meta['orig_joint_trunc'].cuda().float().reshape(e3.shape)
            if 'orig_joint_valid' in meta:
                v2 = v2 * meta['orig_joint_valid'].cuda().float().reshape(e3.shape)
        g2 = torch.stack([g2[..., 0] / cfg.output_hm_shape[2] * 2 - 1,
                          g2[..., 1] / cfg.output_hm_shape[1] * 2 - 1], dim=-1)
        op_xy = model_output['v10_op_xy'].float()
        op_vis = (model_output['v10_op_vis'].float().reshape(e3.shape) > 0).float()
        e2 = torch.norm(op_xy - g2, dim=-1)
        t2 = torch.exp(-e2 / tau2) * op_vis
    l3 = F.smooth_l1_loss(pred[..., 0], t3, reduction='none', beta=0.05)
    l2 = F.smooth_l1_loss(pred[..., 1], t2, reduction='none', beta=0.05)
    loss = (l3 * v3).sum() / v3.sum().clamp_min(1.0) + (l2 * v2).sum() / v2.sum().clamp_min(1.0)
    with torch.no_grad():
        m3 = v3 > 0
        if int(m3.sum()) > 1:
            a, b = pred[..., 0][m3], t3[m3]
            corr = ((a - a.mean()) * (b - b.mean())).mean() / (a.std(unbiased=False) * b.std(unbiased=False) + 1e-8)
        else:
            corr = pred.new_zeros(())
        w3d = model_output['v10_w3d'].float()
    stats = {
        'v10_jre': float(loss),
        'v10_r3d_corr': float(corr),
        'v10_r3d': float(pred[..., 0].mean()),
        'v10_r2d': float(pred[..., 1].mean()),
        'v10_w3d': float(w3d.mean()),
    }
    return loss, stats


def _sf_rr_layer_loss(model_output, gt_pose_input, valid_joint):
    """[sf_layer_rr] (2026-12-07, §80) Giam sat r3D cham lai moi tang GD2 cua SF:
      nhan r* = exp(-||j3d dau vao tang - GT_3D||_2 / v10_rr_tau3d), cung dang voi r3D cua _v10_jre_loss;
      valid_joint da loc mocap (sup3d_mocap_only). Tra (loss, stats)."""
    pred = model_output['sf_rr_layers'].float()                                         # (B, L, 17)
    tau3 = float(cfg.MODEL.get('v10_rr_tau3d', 0.08))
    with torch.no_grad():
        e = torch.norm(model_output['sf_rr_j3d_in'].float() - gt_pose_input.float()[:, None], dim=-1)   # (B, L, 17)
        t = torch.exp(-e / tau3)
        v = valid_joint.float().reshape(pred.shape[0], 1, -1).expand_as(pred)
    l = F.smooth_l1_loss(pred, t, reduction='none', beta=0.05)
    loss = (l * v).sum() / v.sum().clamp_min(1.0)
    stats = {'sf_rr': float(loss)}
    with torch.no_grad():
        for li in range(pred.shape[1]):
            stats[f'sf_r{li}'] = float(pred[:, li].mean())
        m = v[:, -1] > 0
        if int(m.sum()) > 1:
            a, b = pred[:, -1][m], t[:, -1][m]
            stats['sf_r_corr'] = float(((a - a.mean()) * (b - b.mean())).mean()
                                       / (a.std(unbiased=False) * b.std(unbiased=False) + 1e-8))
    return loss, stats


def _sf_sign_loss(model_output, gt_pose_input, valid_joint, valid_ps=None, ps_w=0.0):
    """[SF-lean §123] BCE dau do sau tung xuong o moi tang GD2: nhan = 1 neu dau dz cua xuong DAU VAO tang khac dau
    dz GT (can lat). Chi xuong co |dz GT| > TRAIN.sf_sign_min_dz va ca 2 dau khop hop le. valid_ps: mau 3D gia
    (COCO / CrowdPose, §103) voi trong so ps_w. Tra (loss, stats); acc_in / acc_out = ti le dung dau truoc / sau tang."""
    from models.img_lifter import H36M_BONES
    pi = [p for p, _ in H36M_BONES]
    ci = [c for _, c in H36M_BONES]
    logit = model_output['sf_sign_logits'].float()                                     # (B, L, 16)
    bz = model_output['sf_sign_bz'].float()                                            # (B, L, 16)
    gt = gt_pose_input.float()
    dzg = gt[:, ci, 2] - gt[:, pi, 2]                                                   # (B, 16)
    thr = float(cfg.TRAIN.get('sf_sign_min_dz', 0.03))
    sg = torch.sign(dzg)[:, None]                                                       # (B, 1, 16)
    tgt = (torch.sign(bz) != sg).float()                                                # 1 = can lat
    pos_w = float(cfg.TRAIN.get('sf_sign_pos_w', 1.0))
    pw_t = logit.new_tensor(pos_w) if pos_w != 1.0 else None
    bce = F.binary_cross_entropy_with_logits(logit, tgt, pos_weight=pw_t, reduction='none')   # (B, L, 16)

    def bmask(vj):
        vj = vj.float()
        return (vj[:, ci] * vj[:, pi] * (dzg.abs() > thr).float())[:, None].expand_as(bce)

    def red(m):
        return (bce * m).sum() / m.sum().clamp_min(1.0)
    m3 = bmask(valid_joint)
    loss = red(m3)
    if valid_ps is not None and ps_w > 0.0:
        loss = loss + ps_w * red(bmask(valid_ps))
    stats = {'sf_sign': float(loss)}
    with torch.no_grad():
        m = m3 > 0
        n = m.float().sum().clamp_min(1.0)
        s_in = torch.sign(bz)
        s_out = s_in * torch.sign(1.0 - 2.0 * torch.sigmoid(logit))
        stats['sf_sign_acc_in'] = float(((s_in == sg) & m).float().sum() / n)
        stats['sf_sign_acc_out'] = float(((s_out == sg) & m).float().sum() / n)
        stats['sf_sign_tgt'] = float((tgt * m.float()).sum() / n)
    return loss, stats


def _sf_front_loss(trainer, model_output, targets, meta, cam_bbox, is_valid_fit):
    """[sflean_v2] Giam sat FrontSurfHead tren luoi 16x16 (N16) bang nhan tu sinh online tren GPU tu mesh SMPL:
      - Xoay mesh GT bang view_rot_torch(-dx, -dy) ve he tia nhin crop, fit weak-perspective (s, t) vao orig_joint_img,
        chieu 6890 dinh len 16x16, lay min(z) -> d_front_gt va dinh thang min(z) -> p_part_gt (1..14).
      - Mau mocap (is_3D == 1): o nguoi sach -> V_own* = 1, D_front*, P_part* (1..14); o nen ngoai dilate3 -> 0.
      - Mau 2D (is_3D == 0): chi phat V_own* = 0, P_part* = 0 o nen xa nguoi (ngoai dilate5) de khong ep vat che that = 1.
      - Moi mau: o bi dan che khuat (sf_occ_frac16 >= 0.5) -> V_own* = 0, P_part* = 0 (khong phat D_front).
      - Can bang 50/50 giua tap o duong (nguoi dich) va tap o am (nen + vat che). Tra (loss, stats)."""
    from models.fusekin_v10 import view_rot_torch
    from models.fusekin_sf import wp_fit
    v_logit = model_output['sf_front_vown'].float()                                     # (B, 1, 16, 16)
    d_pred = model_output['sf_front_depth'].float()                                     # (B, 1, 16, 16)
    p_logit = model_output['sf_front_part'].float()                                     # (B, 15, 16, 16)
    B = v_logit.shape[0]
    dev = v_logit.device
    net = trainer.model.module if hasattr(trainer.model, 'module') else trainer.model

    with torch.no_grad():
        occ_frac = model_output.get('sf_occ_frac16', None)
        if occ_frac is None:
            occ_frac = v_logit.new_zeros(B, 1, 16, 16)
        else:
            occ_frac = occ_frac.to(dev).float()
        is_occ = (occ_frac >= 0.5).reshape(B, 256)
        is_edge = ((occ_frac > 0.0) & (occ_frac < 0.5)).reshape(B, 256)

        vert_pid = net.smpl_model.vert_part_id.to(dev)                                  # (6890,) in 1..14
        gm = targets['smpl_mesh_cam'].to(dev).float()                                   # (B, 6890, 3)
        cb = cam_bbox.to(dev).float()
        r_inv = view_rot_torch(-cb[:, 0], -cb[:, 1])
        gm_crop = torch.einsum('bij,bvj->bvi', r_inv, gm)
        gj_crop = torch.matmul(trainer.J_regressor[None], gm_crop)                      # (B, 17, 3)

        g2_hm = targets['orig_joint_img'].to(dev).float()[..., :2]
        g2 = torch.stack([g2_hm[..., 0] / cfg.output_hm_shape[2] * 2.0 - 1.0,
                          g2_hm[..., 1] / cfg.output_hm_shape[1] * 2.0 - 1.0], dim=-1)
        v2 = meta['orig_joint_trunc'].to(dev).float().reshape(B, 17)
        if 'orig_joint_valid' in meta:
            v2 = v2 * meta['orig_joint_valid'].to(dev).float().reshape(B, 17)
        fit_ok = (is_valid_fit.to(dev).float().reshape(B) > 0.5) & (v2.sum(dim=1) >= 3.0)
        if 'smpl_valid' in meta:
            fit_ok = fit_ok & (meta['smpl_valid'].to(dev).float().reshape(B) > 0.5)

        s, t = wp_fit(gj_crop[..., :2], g2, v2)
        v_xy = s * gm_crop[..., :2] + t                                                 # (B, 6890, 2)
        gx = torch.floor((v_xy[..., 0] + 1.0) * 8.0).long()
        gy = torch.floor((v_xy[..., 1] + 1.0) * 8.0).long()
        in_g = (gx >= 0) & (gx < 16) & (gy >= 0) & (gy < 16) & fit_ok[:, None]
        cell = gy.clamp(0, 15) * 16 + gx.clamp(0, 15)

        z_v = gm_crop[..., 2]
        z_masked = torch.where(in_g, z_v, torch.full_like(z_v, 1e4))
        d_gt = z_v.new_full((B, 256), 1e4)
        d_gt.scatter_reduce_(1, cell, z_masked, reduce='amin', include_self=True)
        has_vert = (d_gt < 5e3)
        d_gt = torch.where(has_vert, d_gt, torch.zeros_like(d_gt))

        z_quant = ((z_v.clamp(-5.0, 5.0) + 5.0) * 1e6).long()
        pid_exp = vert_pid[None].expand(B, -1)
        big_key = int(1 << 60)
        v_key = torch.where(in_g, z_quant * 32 + pid_exp, torch.full_like(z_quant, big_key))
        best_key = torch.full((B, 256), big_key, dtype=torch.long, device=dev)
        best_key.scatter_reduce_(1, cell, v_key, reduce='amin', include_self=True)
        p_gt = torch.where(has_vert, best_key % 32, torch.zeros_like(best_key))

        hv_map = has_vert.float().reshape(B, 1, 16, 16)
        hv_dil3 = (F.max_pool2d(hv_map, kernel_size=3, stride=1, padding=1).reshape(B, 256) > 0.5)
        hv_dil5 = (F.max_pool2d(hv_map, kernel_size=5, stride=1, padding=2).reshape(B, 256) > 0.5)
        if 'is_3D' in meta:
            is3d = (meta['is_3D'].to(dev).float().reshape(B) > 0.5)
        else:
            is3d = torch.ones(B, dtype=torch.bool, device=dev)

        fg_3d = is3d[:, None] & fit_ok[:, None] & has_vert & (~is_occ) & (~is_edge)
        bg_3d = is3d[:, None] & fit_ok[:, None] & (~hv_dil3) & (~is_occ) & (~is_edge)
        bg_2d = (~is3d[:, None]) & fit_ok[:, None] & (~hv_dil5) & (~is_occ) & (~is_edge)
        occ_all = fit_ok[:, None] & is_occ
        neg_all = (bg_3d | bg_2d | occ_all) & (~fg_3d)

        m_pos = fg_3d.float()
        m_neg = neg_all.float()
        n_pos = m_pos.sum().clamp_min(1.0)
        n_neg = m_neg.sum().clamp_min(1.0)
        v_tgt = m_pos
        p_tgt = torch.where(fg_3d, p_gt, torch.zeros_like(p_gt))

    v_flat = v_logit.reshape(B, 256)
    d_flat = d_pred.reshape(B, 256)
    bce_v = F.binary_cross_entropy_with_logits(v_flat, v_tgt, reduction='none')
    loss_v = 0.5 * (bce_v * m_pos).sum() / n_pos + 0.5 * (bce_v * m_neg).sum() / n_neg
    l_d = F.smooth_l1_loss(d_flat, d_gt, reduction='none', beta=0.05) * 5.0
    loss_d = (l_d * m_pos).sum() / n_pos
    ce_p = F.cross_entropy(p_logit, p_tgt.reshape(B, 16, 16), reduction='none').reshape(B, 256)
    loss_p = 0.5 * (ce_p * m_pos).sum() / n_pos + 0.5 * (ce_p * m_neg).sum() / n_neg
    loss = loss_v + loss_d + 0.5 * loss_p

    with torch.no_grad():
        vp = (v_flat > 0.0).float()
        acc_v = 0.5 * ((vp == 1.0).float() * m_pos).sum() / n_pos + 0.5 * ((vp == 0.0).float() * m_neg).sum() / n_neg
        d_mm = ((d_flat - d_gt).abs() * m_pos).sum() / n_pos * 1000.0
        pp = p_logit.argmax(dim=1).reshape(B, 256)
        acc_p = ((pp == p_gt).float() * m_pos).sum() / n_pos
    stats = {
        'sf_front': float(loss.detach().item()),
        'sf_vown_acc': float(acc_v.item()),
        'sf_dfront_mm': float(d_mm.item()),
        'sf_part_acc': float(acc_p.item()),
    }
    return loss, stats


def _init_dino_teacher(trainer, n16_ch):
    """[sflean_dinov3] Nap lazy DINOv3 ViT-S/16 dong bang + projector Conv1x1 ngoai SFNet."""
    if trainer.dino_teacher is not None:
        return
    repo = str(cfg.TRAIN.get('sf_dino_repo', 'dinov3'))
    ckpt = str(cfg.TRAIN.get('sf_dino_ckpt', ''))
    dino_dim = int(cfg.TRAIN.get('sf_dino_dim', 384))
    assert ckpt and os.path.isfile(ckpt), f'[sflean_dinov3] khong thay weights: {ckpt}'
    import sys as _sys
    repo_abs = os.path.abspath(repo)
    if repo_abs not in _sys.path:
        _sys.path.insert(0, repo_abs)
    from dinov3.hub.backbones import dinov3_vits16
    teacher = dinov3_vits16(pretrained=True, weights=ckpt).cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    proj = torch.nn.Conv2d(n16_ch, dino_dim, kernel_size=1).cuda()
    trainer.dino_teacher = teacher
    trainer.dino_proj = proj
    trainer.optimizer.add_param_group({
        'params': trainer.dino_proj.parameters(),
        'lr': trainer.optimizer.param_groups[0]['lr'],
        'weight_decay': float(cfg.TRAIN.get('weight_decay', 1e-4)),
    })
    print(f'===> [sflean_dinov3] DINOv3 ViT-S/16 dong bang tu {ckpt} | proj {n16_ch}->{dino_dim} (chi train)')


def _sf_dino_kd_loss(trainer, model_output, input_image):
    """[sflean_dinov3] Cosine KD giua N16 (B,256,16,16) qua Conv1x1 va patch token DINOv3 anh sach (B,384,16,16)."""
    n16 = model_output['sf_n16']                                     # (B, C_s, H, W), voi 256x256 -> H=W=16
    _init_dino_teacher(trainer, int(n16.shape[1]))
    B, _, H, W = n16.shape
    mean = input_image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = input_image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (input_image.float() - mean) / std
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
            feats = trainer.dino_teacher.forward_features(x)
        tok = feats['x_norm_patchtokens'].float()                    # (B, H*W, C_t)
        assert tok.shape[1] == H * W, f'[sflean_dinov3] so patch {tok.shape[1]} != {H}x{W}'
        t_map = tok.transpose(1, 2).reshape(B, -1, H, W)             # (B, C_t, H, W)
    s_map = trainer.dino_proj(n16.float())                           # (B, C_t, H, W)
    dist = 1.0 - F.cosine_similarity(s_map, t_map, dim=1)            # (B, H, W) trong [0, 2]
    if bool(cfg.TRAIN.get('sf_dino_mask_occ', False)) and 'sf_occ_frac16' in model_output:
        occ = model_output['sf_occ_frac16'].squeeze(1).float()       # (B, H, W)
        w = (occ < 0.05).float()
        loss = (dist * w).sum() / w.sum().clamp_min(1.0)
    else:
        loss = dist.mean()
    stats = {'sf_dino_kd': float(loss.detach().item())}
    rel_w = float(cfg.TRAIN.get('sf_dino_rel_w', 0.0))
    if rel_w > 0.0:
        # [2026-12-28] Relational / Patch-Affinity KD: khop ma tran tuong dong (H*W, H*W) giua N16 va DINOv3 anh sach
        s_tok = F.normalize(s_map.flatten(2).transpose(1, 2), dim=-1)   # (B, 256, C_t)
        t_tok = F.normalize(t_map.flatten(2).transpose(1, 2), dim=-1)   # (B, 256, C_t)
        s_aff = torch.bmm(s_tok, s_tok.transpose(1, 2))                 # (B, 256, 256)
        t_aff = torch.bmm(t_tok, t_tok.transpose(1, 2))                 # (B, 256, 256)
        loss_rel = F.smooth_l1_loss(s_aff, t_aff, beta=0.1)
        loss = loss + rel_w * loss_rel
        stats['sf_dino_rel'] = float(loss_rel.detach().item())
    return loss, stats


def _sf_bone_nce_loss(model_output, gt_pose_input, valid_joint):
    """[sflean_v2] Ban vector hoa 100% tren GPU (khong for k / nonzero / item): SupCon / Multi-Positive InfoNCE
    tren dac trung anh doc than xuong (sf_bone_nce, (B, 16, 128)):
      - Moi xuong k co |dz_GT| > sf_sign_min_dz tren mau mocap sach (khong bi mieng dan che):
        + Positive: mau khac trong batch co CUNG xuong k va CUNG dau sign(dz_GT).
        + Negative: mau trong batch co CUNG xuong k nhung NGUOC dau sign(dz_GT) + mau co xuong k bi dan che
                    + pool toi da 64 dac trung o bi dan che tren N16 (sf_nce_grid16).
      - Chi chay luc train (0 tham so / 0 FLOPs luc test). Tra (loss, stats)."""
    from models.img_lifter import H36M_BONES
    z_bone = F.normalize(model_output['sf_bone_nce'].float(), dim=-1)                   # (B, 16, 128)
    B, K, D = z_bone.shape
    b_xy = model_output['sf_bone_xy'].float()                                           # (B, 16, 2)
    dev = z_bone.device
    occ_frac = model_output.get('sf_occ_frac16', None)
    z_occ_pool = None
    pool_valid = None
    if occ_frac is not None:
        occ_f = occ_frac.to(dev).float()
        with torch.no_grad():
            occ_at_b = F.grid_sample(occ_f, b_xy[:, :, None, :], mode='bilinear',
                                     align_corners=False).squeeze(-1).squeeze(1)        # (B, 16)
            occ_flat = (occ_f.reshape(-1) >= 0.5)                                       # (B * 256,)
        if 'sf_nce_grid16' in model_output:
            m_pool = min(64, int(occ_flat.shape[0]))
            with torch.no_grad():
                scores = torch.rand(occ_flat.shape[0], device=dev) * occ_flat.float() - (~occ_flat).float()
                top_idx = scores.topk(m_pool, dim=0).indices                            # (m_pool,)
                pool_valid = occ_flat[top_idx]                                          # (m_pool,)
            zg = model_output['sf_nce_grid16'].float().reshape(-1, D)[top_idx]          # (m_pool, D)
            z_occ_pool = F.normalize(zg, dim=-1)
    else:
        occ_at_b = z_bone.new_zeros(B, K)

    pi = [p for p, _ in H36M_BONES]
    ci = [c for _, c in H36M_BONES]
    gt = gt_pose_input.float()
    dzg = gt[:, ci, 2] - gt[:, pi, 2]                                                   # (B, 16)
    thr = float(cfg.TRAIN.get('sf_sign_min_dz', 0.03))
    tau = float(cfg.TRAIN.get('sf_nce_tau', 0.10))
    vj = valid_joint.float()
    clean_k = ((vj[:, pi] * vj[:, ci] > 0.5) & (dzg.abs() > thr) & (occ_at_b < 0.25)).transpose(0, 1)   # (K, B)
    occ_k = (occ_at_b >= 0.5).transpose(0, 1)                                           # (K, B)
    sign_k = (dzg > 0).transpose(0, 1)                                                  # (K, B)

    z_k = z_bone.transpose(0, 1)                                                        # (K, B, D)
    cos_bb = torch.bmm(z_k, z_k.transpose(1, 2))                                        # (K, B, B)
    diag = torch.eye(B, dtype=torch.bool, device=dev)[None]                             # (1, B, B)
    clean_i = clean_k[:, :, None]                                                       # (K, B, 1)
    clean_j = clean_k[:, None, :]                                                       # (K, 1, B)
    same_s = clean_i & clean_j & (sign_k[:, :, None] == sign_k[:, None, :]) & (~diag)
    opp_s = clean_i & clean_j & (sign_k[:, :, None] != sign_k[:, None, :])
    occ_j = clean_i & occ_k[:, None, :]

    if z_occ_pool is not None:
        m_ext = z_occ_pool.shape[0]
        cos_ext = torch.einsum('kbd,md->kbm', z_k, z_occ_pool)                          # (K, B, m_ext)
        cos_all = torch.cat([cos_bb, cos_ext], dim=-1)                                  # (K, B, B + m_ext)
        ext_f = torch.zeros(K, B, m_ext, dtype=torch.bool, device=dev)
        ext_t = clean_i & pool_valid[None, None, :]
        mask_pos = torch.cat([same_s, ext_f], dim=-1)
        mask_neg = torch.cat([opp_s | occ_j, ext_t], dim=-1)
    else:
        cos_all = cos_bb
        mask_pos = same_s
        mask_neg = opp_s | occ_j

    val_a = clean_k & mask_pos.any(dim=-1) & mask_neg.any(dim=-1)                       # (K, B)
    md = mask_pos | mask_neg
    lg = cos_all / tau
    log_den = torch.logsumexp(lg.masked_fill(~md, -1e9), dim=-1, keepdim=True)
    mp_f = mask_pos.float()
    lk = -((lg - log_den) * mp_f).sum(dim=-1) / mp_f.sum(dim=-1).clamp_min(1.0)         # (K, B)
    va_f = val_a.float()
    cnt_k = va_f.sum(dim=-1)                                                            # (K,)
    has_k = (cnt_k > 0)
    loss_k = (lk * va_f).sum(dim=-1) / cnt_k.clamp_min(1.0)                             # (K,)
    loss = (loss_k * has_k.float()).sum() / has_k.float().sum().clamp_min(1.0)

    with torch.no_grad():
        mp_v = (mask_pos & val_a[:, :, None]).float()
        mn_v = (mask_neg & val_a[:, :, None]).float()
        pos_mean = (cos_all * mp_v).sum(dim=(1, 2)) / mp_v.sum(dim=(1, 2)).clamp_min(1.0)
        neg_mean = (cos_all * mn_v).sum(dim=(1, 2)) / mn_v.sum(dim=(1, 2)).clamp_min(1.0)
        gap = ((pos_mean - neg_mean) * has_k.float()).sum() / has_k.float().sum().clamp_min(1.0)
    return loss, {'sf_nce': float(loss.detach().item()), 'sf_nce_gap': float(gap.item())}


def _sf_joint_nce_loss(model_output, targets, meta):
    """[§133 sflean_v3] Joint-Identity & Occluder Multi-Positive InfoNCE vector hoa 100% tren GPU (ca 4 bo train):
      - Lay mau sf_jnce_map16 (B, 128, 16, 16) tai khop 2D GT sach (orig_joint_img tren mocap, hand17_img tren COCO/Crowd).
      - Moi khop sach (b, j) khong bi mieng dan occ_paste che (va V_own > 0.35 tren mau 2D tu nhien):
        + Positive: khop cung loai j sach tren cac mau khac trong batch.
        + Negative: 16 loai khop khac j' != j (bo cap cung anh nam sat < 0.18 de khong day cung 1 o N16)
                    + cac khop bi dan che occ_paste + toi da 64 o N16 bi dan vat che (occ_frac16 >= 0.5).
      - Chi chay luc train (0 tham so / 0 FLOPs luc test). Tra (loss, stats)."""
    jmap = model_output['sf_jnce_map16'].float()                                        # (B, 128, 16, 16)
    B, D, _, _ = jmap.shape
    dev = jmap.device
    with torch.no_grad():
        if bool(cfg.TRAIN.get('sup2d_aux_hand', False)) and ('hand17_img' in targets):
            g2 = targets['hand17_img'].to(dev).float()[..., :2]
            v2 = meta['hand17_trunc'].to(dev).float().reshape(B, 17)
        else:
            g2 = targets['orig_joint_img'].to(dev).float()[..., :2]
            v2 = meta['orig_joint_trunc'].to(dev).float().reshape(B, 17)
            if 'orig_joint_valid' in meta:
                v2 = v2 * meta['orig_joint_valid'].to(dev).float().reshape(B, 17)
        g2 = torch.stack([g2[..., 0] / cfg.output_hm_shape[2] * 2.0 - 1.0,
                          g2[..., 1] / cfg.output_hm_shape[1] * 2.0 - 1.0], dim=-1)
        g2_cl = g2.clamp(-1.0 + 1e-4, 1.0 - 1e-4)                                       # (B, 17, 2)

    zf = F.grid_sample(jmap, g2_cl[:, :, None, :], mode='bilinear', align_corners=False)
    z_j = F.normalize(zf.squeeze(-1).transpose(1, 2), dim=-1)                           # (B, 17, 128)

    occ_frac = model_output.get('sf_occ_frac16', None)
    z_occ_pool = None
    pool_valid = None
    if occ_frac is not None:
        occ_f = occ_frac.to(dev).float()
        with torch.no_grad():
            occ_at_j = F.grid_sample(occ_f, g2_cl[:, :, None, :], mode='bilinear',
                                     align_corners=False).squeeze(-1).squeeze(1)        # (B, 17)
            occ_flat = (occ_f.reshape(-1) >= 0.5)                                       # (B * 256,)
            m_pool = min(64, int(occ_flat.shape[0]))
            scores = torch.rand(occ_flat.shape[0], device=dev) * occ_flat.float() - (~occ_flat).float()
            top_idx = scores.topk(m_pool, dim=0).indices                                # (m_pool,)
            pool_valid = occ_flat[top_idx]                                              # (m_pool,)
        zg = jmap.permute(0, 2, 3, 1).reshape(-1, D)[top_idx]                           # (m_pool, 128)
        z_occ_pool = F.normalize(zg, dim=-1)
    else:
        occ_at_j = z_j.new_zeros(B, 17)

    with torch.no_grad():
        if 'sf_front_vown' in model_output:
            vown_map = torch.sigmoid(model_output['sf_front_vown'].detach().float())
            vown_j = F.grid_sample(vown_map, g2_cl[:, :, None, :], mode='bilinear',
                                   align_corners=False).squeeze(-1).squeeze(1)          # (B, 17)
            if 'is_3D' in meta:
                is3d = (meta['is_3D'].to(dev).float().reshape(B, 1) > 0.5)
            else:
                is3d = torch.ones(B, 1, dtype=torch.bool, device=dev)
            vis_ok = is3d | (vown_j > 0.35)
        else:
            vis_ok = torch.ones(B, 17, dtype=torch.bool, device=dev)

        N = B * 17
        clean = ((v2 > 0.5) & (occ_at_j < 0.20) & vis_ok).reshape(N)                    # (N,)
        pasted = ((v2 > 0.5) & (occ_at_j >= 0.5)).reshape(N)                            # (N,)
        jid = torch.arange(17, device=dev)[None, :].expand(B, 17).reshape(N)            # (N,)
        dist_jj = torch.cdist(g2_cl, g2_cl, p=2)                                        # (B, 17, 17)
        far_4d = torch.ones(B, 17, B, 17, dtype=torch.bool, device=dev)
        idx_b = torch.arange(B, device=dev)
        far_4d[idx_b, :, idx_b, :] = (dist_jj >= 0.18)                                  # tranh day cung o N16
        far_nn = far_4d.reshape(N, N)

        same_j = (jid[:, None] == jid[None, :])
        diag = torch.eye(N, dtype=torch.bool, device=dev)
        clean_a = clean[:, None]
        clean_b = clean[None, :]
        pos_nn = clean_a & clean_b & same_j & (~diag)
        neg_nn = (clean_a & clean_b & (~same_j) & far_nn) | (clean_a & pasted[None, :] & far_nn)

    z_flat = z_j.reshape(N, D)
    cos_nn = z_flat @ z_flat.transpose(0, 1)                                            # (N, N)
    if z_occ_pool is not None:
        m_ext = z_occ_pool.shape[0]
        cos_ext = z_flat @ z_occ_pool.transpose(0, 1)                                   # (N, m_ext)
        cos_all = torch.cat([cos_nn, cos_ext], dim=-1)                                  # (N, N + m_ext)
        ext_pos = torch.zeros(N, m_ext, dtype=torch.bool, device=dev)
        ext_neg = clean_a & pool_valid[None, :]
        mask_pos = torch.cat([pos_nn, ext_pos], dim=-1)
        mask_neg = torch.cat([neg_nn, ext_neg], dim=-1)
    else:
        cos_all = cos_nn
        mask_pos = pos_nn
        mask_neg = neg_nn

    tau = float(cfg.TRAIN.get('sf_jnce_tau', 0.10))
    val_a = clean & mask_pos.any(dim=-1) & mask_neg.any(dim=-1)                         # (N,)
    md = mask_pos | mask_neg
    lg = cos_all / tau
    log_den = torch.logsumexp(lg.masked_fill(~md, -1e9), dim=-1, keepdim=True)
    mp_f = mask_pos.float()
    la = -((lg - log_den) * mp_f).sum(dim=-1) / mp_f.sum(dim=-1).clamp_min(1.0)         # (N,)
    va_f = val_a.float()
    loss = (la * va_f).sum() / va_f.sum().clamp_min(1.0) + 0.0 * jmap.sum()

    with torch.no_grad():
        mp_v = (mask_pos & val_a[:, None]).float()
        mn_v = (mask_neg & val_a[:, None]).float()
        pos_mean = (cos_all * mp_v).sum() / mp_v.sum().clamp_min(1.0)
        neg_mean = (cos_all * mn_v).sum() / mn_v.sum().clamp_min(1.0)
        gap = (pos_mean - neg_mean) * (va_f.sum() > 0).float()
    return loss, {'sf_jnce': float(loss.detach().item()), 'sf_jnce_gap': float(gap.item())}


def _v9_gate_loss(model_output, gt_pose_input, valid_joint):
    """[H2 v9_gate] (2026-11-17, PLAN_H1H2.md muc 6): BCE giua cong g (B, 17) va nhan mem g* (detach).
    g* = e_s~^2 / (e_s~^2 + e_l~^2): e_s = loi j3d_s (ctx_3d), e_l = loi lifter, MOI KHOP j chuan hoa bang trung binh
    loi cua chinh nguon do o khop j tren batch (mask valid x keep) -> E[g*] ~ 0.5 o moi khop, cong hoc "nguon nao sai
    bat thuong o khop nay" thay vi "khop nay kho". Bo Pelvis (loi 0) va khop mat 3D (keep = 0, g da = 0).
    Tra (loss, stats)."""
    g = model_output['v9_gate'].float().squeeze(-1)                                    # (B, 17), da nhan keep
    keep = model_output['v9_gate_keep'].float().reshape(g.shape)
    with torch.no_grad():
        gt = gt_pose_input.float()
        es = torch.norm(model_output['ctx_3d'].float() - gt, dim=-1)                  # (B, 17) met
        el = torch.norm(model_output['v9_lift_rel'].float() - gt, dim=-1)
        m = valid_joint.float() * keep
        m = torch.cat([torch.zeros_like(m[:, :1]), m[:, 1:]], dim=1)                   # bo Pelvis
        cnt = m.sum(0).clamp_min(1.0)                                                  # (17,)
        ms = ((es * m).sum(0) / cnt).clamp_min(1e-4)
        ml = ((el * m).sum(0) / cnt).clamp_min(1e-4)
        es2, el2 = (es / ms) ** 2, (el / ml) ** 2
        gstar = torch.where(m > 0, es2 / (es2 + el2 + 1e-8), torch.full_like(es2, 0.5))
        em = torch.norm(model_output['v9_j3d_mix'].float() - gt, dim=-1)
        msum = m.sum().clamp_min(1.0)
    bce = F.binary_cross_entropy(g.clamp(1e-6, 1 - 1e-6), gstar, reduction='none')
    loss = (bce * m).sum() / m.sum().clamp_min(1.0)
    stats = {'v9_gate_bce': float(loss), 'v9_gate_mean': float((g.detach() * m).sum() / msum),
             'v9_gstar_mean': float((gstar * m).sum() / msum),
             'v9_mix_mm': float((em * m).sum() / msum * 1000), 'v9_js_mm': float((es * m).sum() / msum * 1000),
             'v9_lift_mm': float((el * m).sum() / msum * 1000)}
    return loss, stats


def _v9_reproj_loss(model_output, targets, meta):
    """v9 reproj (2026-11-14): giam sat cac vi tri lay mau lai v9_rp_xy (B, L, 17, 2) [-1, 1] bang GT 2D (orig_joint_img),
    mask orig_joint_trunc x orig_joint_valid. Tra (loss, stats); stats: loi px (crop 256) cua xy Refiner va lop cuoi."""
    xy = model_output['v9_rp_xy'].float()
    with torch.no_grad():
        if bool(cfg.TRAIN.get('sup2d_aux_hand', False)) and ('hand17_img' in targets):
            g2 = targets['hand17_img'].cuda().float()[..., :2]
            v = meta['hand17_trunc'].cuda().float().reshape(g2.shape[:2])
        else:
            g2 = targets['orig_joint_img'].cuda().float()[..., :2]
            v = meta['orig_joint_trunc'].cuda().float().reshape(g2.shape[:2])
            if 'orig_joint_valid' in meta:
                v = v * meta['orig_joint_valid'].cuda().float().reshape(g2.shape[:2])
        g2 = torch.stack([g2[..., 0] / cfg.output_hm_shape[2] * 2 - 1, g2[..., 1] / cfg.output_hm_shape[1] * 2 - 1], -1)
        nv = v.sum().clamp_min(1.0)
    err = F.smooth_l1_loss(xy, g2[:, None].expand_as(xy), reduction='none', beta=0.05).sum(-1)   # (B, L, 17)
    loss = (err * v[:, None]).sum() / (nv * xy.shape[1])
    with torch.no_grad():
        half = cfg.input_img_shape[1] / 2.0                                       # [-1, 1] -> px crop
        px_ref = (torch.norm(model_output['v9_rp_ref'].float() - g2, dim=-1) * v).sum() / nv * half
        px_last = (torch.norm(xy[:, -1] - g2, dim=-1) * v).sum() / nv * half
    return loss, {'v9_rp': float(loss), 'v9_rp_px_ref': float(px_ref), 'v9_rp_px': float(px_last)}


def _v11_ctx_reproj_loss(model_output, targets, meta):
    """[G1, v11_ctx_reproj_w] (2026-12-02) Loss chieu 2D truc tiep cho khung xuong ctx (v11_ctx_proj (B, 17, 2), khung
    output_hm): H36M / MuCo so 2D mocap (orig_joint_img); MSCOCO / CrowdPose so nhan tay hand17 (khi sup2d_aux_hand).
    SmoothL1 (beta 0.05) tren toa do [-1, 1], trung binh theo khop hop le. Tra (loss, loi px crop 256)."""
    pred = model_output['v11_ctx_proj'].float()
    with torch.no_grad():
        if bool(cfg.TRAIN.get('sup2d_aux_hand', False)) and ('hand17_img' in targets):
            g2 = targets['hand17_img'].cuda().float()[..., :2]
            v = meta['hand17_trunc'].cuda().float().reshape(g2.shape[:2])
        else:
            g2 = targets['orig_joint_img'].cuda().float()[..., :2]
            v = meta['orig_joint_trunc'].cuda().float().reshape(g2.shape[:2])
            if 'orig_joint_valid' in meta:
                v = v * meta['orig_joint_valid'].cuda().float().reshape(g2.shape[:2])
        nv = v.sum().clamp_min(1.0)
    W, H = float(cfg.output_hm_shape[2]), float(cfg.output_hm_shape[1])
    pn = torch.stack([pred[..., 0] / W * 2 - 1, pred[..., 1] / H * 2 - 1], -1)
    gn = torch.stack([g2[..., 0] / W * 2 - 1, g2[..., 1] / H * 2 - 1], -1)
    err = F.smooth_l1_loss(pn, gn, reduction='none', beta=0.05).sum(-1)              # (B, 17)
    loss = (err * v).sum() / nv
    with torch.no_grad():
        px = (torch.norm(pn - gn, dim=-1) * v).sum() / nv * (cfg.input_img_shape[1] / 2.0)
    return loss, float(px)


def _depth_loss(model_output, gt_rootrel, valid_joint):
    """[C] CE mem cho phan bo do sau tung khop: muc tieu Gauss quanh do sau GT (sigma = 1 bin). Tra (loss, mm)."""
    logits = model_output['depth_logits'].float()                                   # (B, J, bins)
    bins, R = logits.shape[-1], float(cfg.MODEL.v3_depth_range)
    centers = torch.linspace(-R, R, bins, device=logits.device)
    z = gt_rootrel[..., 2].float().clamp(-R, R)
    width = 2 * R / (bins - 1)
    target = torch.softmax(-((centers[None, None] - z[..., None]) / width) ** 2 / 2, -1)
    ce = -(target * torch.log_softmax(logits, -1)).sum(-1)                         # (B, J)
    v = valid_joint.float()
    loss = (ce * v).sum() / v.sum().clamp_min(1.0)
    with torch.no_grad():
        err = ((model_output['depth_exp'].float() - z).abs() * v).sum() / v.sum().clamp_min(1.0) * 1000
    return loss, float(err)


def _if_intj3d_loss(model_output, gt_pose_input, valid_joint, n_valid, n_3d_samples, priv_beta,
                    valid_ps=None, n_valid_ps=None, n_ps_samples=1.0, ps_skel_w=0.0):
    """[if_internal_j3d] Giam sat J17 noi bo (SmoothL1) va phan bo do sau 1D z_logits (CE mem Gauss sigma = 1 bin)
    qua cac tang L0..L3 voi trong so v3_refine_gamma. Bo Pelvis (khop 0 = 0 co dinh) khoi CE do sau 1D."""
    j3d_all = model_output['if_j3d_int_layers'].float()                             # (B, L, 17, 3)
    z_logits_all = model_output['if_z_logits_layers'].float()                       # (B, L, 17, bins)
    B, L, _, bins = z_logits_all.shape
    gma = float(cfg.MODEL.v3_refine_gamma)
    R = float(cfg.MODEL.get('if_internal_zrange', 1.0))
    gt = gt_pose_input.float()

    j_tot, w_sum = j3d_all.new_zeros(()), 0.0
    for li in range(L):
        wl = gma ** (L - 1 - li)
        e17 = F.smooth_l1_loss(j3d_all[:, li], gt, reduction='none', beta=priv_beta).mean(-1)
        l_i = ((e17 * valid_joint).sum(-1) / n_valid).sum() / n_3d_samples
        if ps_skel_w > 0.0 and valid_ps is not None:
            l_ps = ((e17 * valid_ps).sum(-1) / n_valid_ps).sum() / n_ps_samples
            l_i = l_i + ps_skel_w * l_ps
        j_tot = j_tot + wl * l_i
        w_sum += wl
    loss_j3d = j_tot / max(w_sum, 1e-6)

    centers = torch.linspace(-R, R, bins, device=z_logits_all.device)
    z_gt = gt[..., 2].clamp(-R, R)
    width = 2.0 * R / max(bins - 1, 1)
    sup3d_only = bool(cfg.TRAIN.get('sup3d_mocap_only', False))
    norm_valid = bool(cfg.TRAIN.get('sup_norm_valid', False))
    with torch.no_grad():
        target = torch.softmax(-((centers[None, None] - z_gt[..., None]) / width) ** 2 / 2.0, dim=-1)
        vz = valid_joint.float().clone()
        vz[:, 0] = 0.0
        nvz = vz.sum(-1).clamp_min(1.0)
        n3_z = ((vz.sum(-1) > 0).float().sum().clamp_min(1.0) if (sup3d_only and norm_valid) else float(B))
        if ps_skel_w > 0.0 and valid_ps is not None:
            vz_ps = valid_ps.float().clone()
            vz_ps[:, 0] = 0.0
            nvz_ps = vz_ps.sum(-1).clamp_min(1.0)
            nps_z = ((vz_ps.sum(-1) > 0).float().sum().clamp_min(1.0) if norm_valid else float(B))
    ce_all = -(target[:, None] * F.log_softmax(z_logits_all, dim=-1)).sum(-1)       # (B, L, 17)
    z_tot = z_logits_all.new_zeros(())
    for li in range(L):
        wl = gma ** (L - 1 - li)
        ce_i = ce_all[:, li]
        lz_i = ((ce_i * vz).sum(-1) / nvz).sum() / n3_z
        if ps_skel_w > 0.0 and valid_ps is not None:
            lz_ps = ((ce_i * vz_ps).sum(-1) / nvz_ps).sum() / nps_z
            lz_i = lz_i + ps_skel_w * lz_ps
        z_tot = z_tot + wl * lz_i
    loss_zbin = z_tot / max(w_sum, 1e-6)

    with torch.no_grad():
        denom_z = vz.sum().clamp_min(1.0)
        err_z_mm = (((j3d_all[:, -1, :, 2] - gt[..., 2]).abs() * vz).sum() / denom_z).item() * 1000.0
        z_std_last = model_output['if_z_std'].float().squeeze(-1)
        std_z_mm = ((z_std_last * vz).sum() / denom_z).item() * 1000.0
    stats = {
        'intj3d': float(loss_j3d.detach().item()),
        'intz_ce': float(loss_zbin.detach().item()),
        'intz_mm': float(err_z_mm),
        'intz_std': float(std_z_mm),
    }
    return loss_j3d, loss_zbin, stats


def _noisy_2d(pose2d, mask):
    """[E] Nhieu 2D luc train Student (tren ti le v3_pose2d_noise_prob mau): jitter cac khop hop le
    (std v3_pose2d_noise_std, toa do [-1,1]) + mat khop ngau nhien (v3_pose2d_drop_prob, khong mat pelvis)."""
    p = float(cfg.MODEL.v3_pose2d_noise_prob)
    if p <= 0:
        return pose2d, mask
    B, J = pose2d.shape[:2]
    sel = (torch.rand(B, 1, 1, device=pose2d.device) < p).float()
    m = mask.reshape(B, J, 1)
    valid = (m > 0).float()
    xy = pose2d[..., :2] + torch.randn_like(pose2d[..., :2]) * float(cfg.MODEL.v3_pose2d_noise_std) * valid * sel
    drop = (torch.rand(B, J, 1, device=pose2d.device) < float(cfg.MODEL.v3_pose2d_drop_prob)).float() * sel
    drop[:, 0] = 0
    m = m * (1 - drop)
    out = pose2d.clone()
    out[..., :2] = xy * (m > 0).float()
    if out.shape[-1] >= 3:
        out[..., 2:3] = out[..., 2:3] * (m > 0).float()
    return out, m.reshape(mask.shape)


def _apply_awl(trainer, loss_dict):
    """Trong so shape (shape_param_loss_w) roi AWL. Tra (tong loss, dict loss da qua AWL)."""
    loss_dict = dict(loss_dict)
    sigma_nll = loss_dict.pop('joint_sigma_nll', None)   # [E] khong qua AWL (co the am)
    if cfg.MODEL.get('v7_no_pose_param_loss', False):
        # v7: goc do IK quyet dinh -> bo loss tham so pose (mau thuan voi IK); van giu trong loss_terms de log
        loss_dict.pop('smpl_pose', None)
    if cfg.TRAIN.get('no_mesh_loss', False):
        # [§92] bo loss dinh mesh khoi AWL / tong loss (JOTR khong co); van log trong loss_terms
        loss_dict.pop('mesh_loss', None)
    if trainer.shape_loss_w <= 0:
        loss_dict.pop('smpl_shape')   # bo han khoi AWL (giu voi gia tri 0 -> trong so AWL ve vo cung -> NaN)
    elif trainer.shape_loss_w != 1.0:
        loss_dict['smpl_shape'] = loss_dict['smpl_shape'] * trainer.shape_loss_w
    for k, v in loss_dict.items():   # AWL chi dung voi loss >= 0 (xem experiment.md muc 38)
        if float(v.detach()) < 0:
            raise RuntimeError(f'Loss {k} = {float(v):.4f} < 0 dua vao AWL -> trong so AWL se no')
    loss_dict = trainer.awl(loss_dict)
    total = sum(loss_dict.values())
    if sigma_nll is not None:
        total = total + sigma_nll
    return total, loss_dict


def _log_awl(trainer):
    """In / log trong so hieu dung cua AWL (0.5 / p^2) theo tung loss."""
    if not hasattr(trainer.awl, 'keys'):
        return
    awl_w = {k: (0.5 / (p.detach() ** 2)).item() for k, p in zip(trainer.awl.keys, trainer.awl.params)}
    print('  AWL trong so: ' + ' | '.join(f'{k}: {v:.3f}' for k, v in awl_w.items()))
    bad = {k: v for k, v in awl_w.items() if v > 10.0}
    if bad:   # binh thuong ~0.3-3; > 10 = dau hieu loss dua vao AWL bi am / sai thang (su co 2026-10-26)
        print(f'  [CANH BAO] trong so AWL bat thuong {bad} -> kiem tra loss tuong ung (phai >= 0)')
    if cfg.TRAIN.wandb:
        wandb.log({f'awl_w/{k}': v for k, v in awl_w.items()})


def _init_common(trainer, args, load_dir):
    """Phan khoi tao chung Teacher / Student: du lieu, model, loss, AWL, trong so shape."""
    trainer.batch_generator, trainer.dataset_list, trainer.model, trainer.loss, trainer.optimizer, \
        trainer.lr_scheduler, trainer.loss_history, trainer.error_history = \
        prepare_network(args, load_dir=load_dir, is_train=True)
    trainer.main_dataset = trainer.dataset_list[0]
    trainer.print_freq = cfg.TRAIN.print_freq
    # H36M-17 regressor (17, 6890): GT 3D / 2D va dataset.evaluate cung dung regressor nay
    trainer.J_regressor = torch.Tensor(trainer.main_dataset.joint_regressor_human36).cuda()
    if cfg.TRAIN.get('sup2d_hand_label', False):
        # [sup2d_hand_label] regressor 30 khop SMPL (30, 6890) giong JOTR (utils/smpl.py)
        from utils.smpl import SMPL as _SMPL30
        trainer.J_smpl30 = torch.Tensor(_SMPL30().joint_regressor).cuda()
        print(f'===> sup2d_hand_label: J_smpl30 {tuple(trainer.J_smpl30.shape)}')
    trainer.jotr_coord_loss = JOTRCoordLoss()
    trainer.jotr_param_loss = JOTRParamLoss()
    trainer.coordLoss = CoordLoss(has_valid=True)
    # Loss tham so shape (beta): beta GT 3DPW thuoc SMPL theo GIOI TINH, model dung SMPL NEUTRAL -> co the
    # day sai kich thuoc co the. 1.0 = binh thuong; 0 = bo han (shape chi hoc qua loss joint/mesh).
    trainer.shape_loss_w = float(cfg.MODEL.get('shape_param_loss_w', 1.0))
    if trainer.shape_loss_w != 1.0:
        print(f'===> loss smpl_shape: trong so = {trainer.shape_loss_w}'
              + (' (TAT - khong dua vao AWL)' if trainer.shape_loss_w <= 0 else ''))


def _init_wandb():
    if cfg.TRAIN.wandb:
        wandb.init(config=cfg, project=cfg.MODEL.name, name='ARTS/' + cfg.output_dir.split('/')[-1],
                   dir=cfg.output_dir, job_type="training", reinit=True)


class Teacher_Trainer:
    def __init__(self, args, load_dir):
        _init_common(self, args, load_dir)
        self.model = torch.nn.DataParallel(self.model).cuda()
        self.awl = AutomaticWeightedLoss(5).cuda()  # 5 loss: joint_cam, pose, shape, mesh, body_joint_proj
        self.optimizer.add_param_group({'params': self.awl.parameters(), 'weight_decay': 0})

        # ---- Ep Teacher phai dung anh: che (dat 0) mot phan khop GT luc train ----
        # Moi loss van so voi GT SACH -> model buoc phai doc anh de doan lai khop bi che.
        self.joint_corrupt_prob = float(cfg.MODEL.get('teacher_joint_corrupt_prob', 0.0))
        self.joint_corrupt_warmup_epochs = int(cfg.MODEL.get('teacher_joint_corrupt_warmup_epochs', 0))
        if self.joint_corrupt_prob > 0:
            print(f'===> Teacher che khop: prob={self.joint_corrupt_prob}, warmup={self.joint_corrupt_warmup_epochs} epoch')
        # ---- Head tham do anh: doan joint 3D chi tu token anh ----
        self.img_probe = bool(cfg.MODEL.get('img_probe', False))
        self.img_probe_w = float(cfg.MODEL.get('img_probe_w', 0.1))
        if self.img_probe:
            print(f'===> Teacher head tham do anh BAT: weight={self.img_probe_w}')

        # Resume: nap AWL + optimizer (sau khi da them nhom AWL vao optimizer)
        if getattr(args, 'resume_training', False) and load_dir:
            _restore_resume_state(self)
        _init_wandb()

    @contextlib.contextmanager
    def ema_scope(self):
        yield None

    def _corrupt_joints(self, joints3d, epoch):
        """joints3d: (B,17,3) GT root-relative, met. Tra BAN SAO da che (dat 0) mot phan khop
        (khong che root vi root = 0 san). Chi dung lam INPUT; moi loss van so voi GT sach."""
        if self.joint_corrupt_prob <= 0:
            return joints3d
        B, J, _ = joints3d.shape
        prob = self.joint_corrupt_prob
        if self.joint_corrupt_warmup_epochs > 0:
            prob = prob * min(1.0, float(epoch) / self.joint_corrupt_warmup_epochs)
        if prob <= 0:
            return joints3d
        mask = (torch.rand(B, J, 1, device=joints3d.device) < prob).float()
        mask[:, 0, :] = 0.0
        return joints3d * (1.0 - mask)

    def train(self, epoch):
        self.model.train()
        lr_check(self.optimizer, epoch)
        running_loss = 0.0
        run_extra = {}   # loss / MPJPE head tham do anh, tich luy theo epoch
        batch_generator = tqdm(self.batch_generator)
        for i, (inputs, targets, meta) in enumerate(batch_generator):
            input_image = inputs['img'].cuda().float()
            gt_orig_joint_cam = targets['orig_joint_cam'].cuda()     # H36M-17 tu mesh GT, met, root-relative
            gt_fit_joint_cam = targets['fit_joint_cam'].cuda()
            fit_joint_trunc = meta['fit_joint_trunc'].cuda()
            is_valid_fit = meta['is_valid_fit'].cuda()

            teacher_gt_pose3d = gt_orig_joint_cam - gt_orig_joint_cam[:, 0:1, :]
            teacher_model_input = self._corrupt_joints(teacher_gt_pose3d, epoch)
            # PE vi tri khop lay tu 2D Halpe (nhieu), cung nguon voi Student
            model_output = self.model(input_image, teacher_model_input, is_train=True,
                                      pose_2d=inputs['joints'].cuda().float(),
                                      joints_mask=inputs['joints_mask'].cuda().float(),
                                      cam_bbox=inputs['cam_bbox'].cuda().float() if 'cam_bbox' in inputs else None)

            loss_terms = _hard_losses(self, model_output, targets, meta, gt_fit_joint_cam, fit_joint_trunc,
                                      is_valid_fit)
            loss, _ = _apply_awl(self, loss_terms)

            extra_stats = {}
            if 'depth_logits' in model_output:
                vj = (fit_joint_trunc.squeeze(-1) if fit_joint_trunc.dim() == 3 else fit_joint_trunc) * is_valid_fit[:, None]
                d_loss, d_mm = _depth_loss(model_output, teacher_gt_pose3d, vj)
                loss = loss + float(cfg.MODEL.v3_depth_loss_w) * d_loss
                extra_stats['depth_loss'] = d_loss.item()
                extra_stats['depth_err_mm'] = d_mm
            if self.img_probe:
                valid_joint = fit_joint_trunc.squeeze(-1) if fit_joint_trunc.dim() == 3 else fit_joint_trunc
                valid_joint = valid_joint * is_valid_fit[:, None]
                n_valid_tot = valid_joint.sum().clamp_min(1.0)
                probe_pred = model_output['img_probe_joints']
                probe_err = F.smooth_l1_loss(probe_pred, teacher_gt_pose3d, reduction='none', beta=0.05).mean(-1)
                probe_loss = (probe_err * valid_joint).sum() / n_valid_tot
                loss = loss + self.img_probe_w * probe_loss
                with torch.no_grad():
                    extra_stats['probe_loss'] = probe_loss.item()
                    extra_stats['probe_mpjpe_mm'] = (((probe_pred - teacher_gt_pose3d).norm(dim=-1) * 1000.0)
                                                     * valid_joint).sum().item() / n_valid_tot.item()
            for k_, v_ in extra_stats.items():
                run_extra[k_] = run_extra.get(k_, 0.0) + v_
            if extra_stats and cfg.TRAIN.wandb:
                wandb.log({f'train_loss/{k_}': v_ for k_, v_ in extra_stats.items()})
            if extra_stats and i % self.print_freq == 0:
                batch_generator.set_postfix_str(' '.join(f'{k_}: {v_:.3f}' for k_, v_ in extra_stats.items()))

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            running_loss += float(loss.detach().item())
            if cfg.TRAIN.wandb:
                wandb.log({
                    'train_loss/smpl_joint_cam': loss_terms['smpl_joint_cam'].detach(),
                    'train_loss/smpl_pose': loss_terms['smpl_pose'].detach(),
                    'train_loss/smpl_shape': loss_terms['smpl_shape'].detach(),
                    'train_loss/mesh': loss_terms['mesh_loss'].detach(),
                    'train_loss/body_joint_proj': loss_terms['body_joint_proj'].detach(),
                })
            if i % self.print_freq == 0:
                batch_generator.set_description(
                    f'Epoch{epoch}_({i}/{len(batch_generator)}) => '
                    f'smpl3d: {loss_terms["smpl_joint_cam"].item():.3f} '
                    f'smpl: {(loss_terms["smpl_pose"] + loss_terms["smpl_shape"]).item():.3f} '
                    f'mesh: {loss_terms["mesh_loss"].item():.3f} '
                    f'proj: {loss_terms["body_joint_proj"].item():.3f} '
                    f'tl: {loss.detach().item():.3f}'
                )

        self.loss_history.append(running_loss / len(batch_generator))
        print(f'Epoch{epoch} Loss: {self.loss_history[-1]:.4f}')
        if run_extra:
            print('  ' + ' | '.join(f'{k_}: {v_ / len(batch_generator):.4f}' for k_, v_ in run_extra.items()))
        _log_awl(self)


def _select_errors(results):
    """(joint_error, surface_error) dung de chon checkpoint best (main/train.py).
    cfg.TEST.select_dataset rong -> trung binh moi test_list (nhu cu); khac rong -> CHI dataset do (vd '3dpw-val')."""
    sel = cfg.TEST.get('select_dataset', '')
    if sel:
        assert sel in results, f"TEST.select_dataset='{sel}' khong nam trong DATASET.test_list {list(results)}"
        chosen = {sel: results[sel]}
    else:
        chosen = results
    joint_error = sum(item['mpjpe'] for item in chosen.values()) / len(chosen)
    surface_error = sum(item['mpvpe'] for item in chosen.values()) / len(chosen)
    print(f'  -> chon best theo: {list(chosen)} | MPJPE {joint_error:.2f} | MPVPE {surface_error:.2f}')
    return joint_error, surface_error


class Tester:
    """Danh gia Teacher / Student tren cfg.DATASET.test_list (dataset.evaluate, 14 khop, mm)."""
    def __init__(self, args, load_dir=''):
        self.val_loaders, self.val_datasets, self.model, _, _, _, _, _ = \
            prepare_network(args, load_dir=load_dir, is_train=False)
        self.print_freq = cfg.TRAIN.print_freq
        if self.model:
            self.model = torch.nn.DataParallel(self.model).cuda()
        self.surface_error = 9999.9
        self.joint_error = 9999.9

    def test(self, epoch, current_model=None):
        if current_model:
            self.model = current_model
        self.model.eval()
        results = {}
        for dataset_name, dataset, loader in zip(cfg.DATASET.test_list, self.val_datasets, self.val_loaders):
            metrics = evaluate_3dpw_subset(self.model, dataset, loader)
            results[dataset_name] = metrics
            print(f'{dataset_name}: MPJPE={metrics["mpjpe"]:.2f}, PA-MPJPE={metrics["pa_mpjpe"]:.2f}, '
                  f'MPVPE={metrics["mpvpe"]:.2f}')
        if results:
            self.joint_error, self.surface_error = _select_errors(results)
        return results


Teacher_Tester = Tester
Student_Tester = Tester


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # ckpt lưu bằng NumPy 2.x, môi trường đang là NumPy 1.x
        if module.startswith('numpy._core'):
            module = module.replace('numpy._core', 'numpy.core', 1)
        return super().find_class(module, name)

class _PickleShim:
    Unpickler = _NumpyCompatUnpickler
    load = pickle.load
    Pickler = pickle.Pickler
    dump = pickle.dump


def validate_spread_gate_checkpoint(model, checkpoint):
    # Real/zero co cung shape tham so, can metadata de tranh nap nham YAML.
    if getattr(model, 'mode', None) != 'student':
        return
    # Khong de loader strict=False bo qua nhanh spread cu roi bao ket qua sai.
    state = checkpoint
    if isinstance(checkpoint, dict):
        for key in ('model_state_dict', 'state_dict', 'model'):
            if key in checkpoint:
                state = checkpoint[key]
                break
    if isinstance(state, dict) and any(key.startswith(('spread_proj.', 'module.spread_proj.')) for key in state):
        raise ValueError('Checkpoint cong embedding spread cu khong con ho tro; dung source/YAML cua run cu')
    metadata = checkpoint.get('spread_gate_config') if isinstance(checkpoint, dict) else None
    if not getattr(model, 'diff_spread_gate', False):
        if metadata is not None:
            raise ValueError('Checkpoint gate can YAML da bat difflift_spread_gate')
        return
    gate = model.smpl_model.fusion.cfcer.blocks[0].image_gate
    expected = {'zero_std': gate.zero_spread, 'hidden': gate.net[0].out_features}
    if metadata != expected:
        raise ValueError(f'Checkpoint gate/YAML khong khop: checkpoint={metadata}, YAML={expected}')


def load_model_weights(model, ckpt_path, skip_prefixes=('pose_lifter.', 'pmce_lifter.', 'hyp_selector.')):
    """Nap checkpoint Teacher / Student. Bo qua key cua module da bo (LEGACY_KEY_PARTS, lifter cu)."""
    ckpt = torch.load(ckpt_path, map_location='cpu', pickle_module=_PickleShim, weights_only=False)
    validate_spread_gate_checkpoint(model, ckpt)
    state = ckpt
    if isinstance(ckpt, dict):
        for k in ('model_state_dict', 'state_dict', 'model'):
            if k in ckpt:
                state = ckpt[k]
                break

    # 1) bo prefix 'module.' (DataParallel)
    state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
    # 2) ckpt cu luu module nay la 'teacher_model.', code hien tai la 'smpl_model.'
    old_p, new_p = 'teacher_model.', 'smpl_model.'
    state = {(new_p + k[len(old_p):] if k.startswith(old_p) else k): v for k, v in state.items()}

    # 3) loc: bo lifter cu, module kien truc cu, key lech shape
    own = model.state_dict()
    # V8 / V9 / V10 / V11 / V12: ten 'smpl_model.shape_head.' / 'vposer.' trung LEGACY_KEY_PARTS cua Student cu -> KHONG loc legacy
    is_v8 = getattr(model, 'mode', '') in ('v8', 'v9', 'v10', 'v11', 'v12')
    filtered, skipped, legacy, shape_bad = {}, [], [], []
    for k, v in state.items():
        if k.startswith(skip_prefixes):
            skipped.append(k)
        elif not is_v8 and k.startswith('smpl_model.') and any(p in k for p in LEGACY_KEY_PARTS):
            legacy.append(k)
        elif k in own and own[k].shape != v.shape:
            shape_bad.append((k, tuple(v.shape), tuple(own[k].shape)))
        else:
            filtered[k] = v

    # 4) nap
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    missing = [k for k in missing if not k.startswith(skip_prefixes)]

    # 4b) Chuan hoa anh cua backbone (backbone.input_mean / input_std) chi co trong checkpoint moi.
    #     Checkpoint cu (backbone ngau nhien, KHONG chuan hoa) khong co 2 key nay -> dat ve khong chuan hoa.
    norm_keys = ('backbone.input_mean', 'backbone.input_std')
    if hasattr(model, 'backbone') and hasattr(model.backbone, 'set_input_normalization'):
        if not any(k in state for k in norm_keys):
            model.backbone.set_input_normalization(imagenet=False)
            print('[load_model_weights] checkpoint khong co chuan hoa anh cho backbone -> dung anh [0,1] nhu luc train cu')
        else:
            print(f'[load_model_weights] backbone dung chuan hoa tu checkpoint: '
                  f'mean={model.backbone.input_mean.flatten().tolist()}')
    missing = [k for k in missing if k not in norm_keys]

    print(f'[load_model_weights] {ckpt_path}: nap {len(filtered)} tensor, bo {len(skipped)} (lifter cu) + '
          f'{len(legacy)} (module kien truc cu)')
    print(f'[load_model_weights] missing={len(missing)}, unexpected={len(unexpected)}, shape_mismatch={len(shape_bad)}')
    if shape_bad:
        print('  shape mismatch (5 dau):', shape_bad[:5])
    if missing:
        print('  MISSING   (10 dau):', sorted(missing)[:10])
    if unexpected:
        print('  UNEXPECTED(10 dau):', sorted(unexpected)[:10])

    # 5) dung ngay neu nap chua du
    assert not shape_bad, f'Co key lech shape: {shape_bad[:3]}'
    missing_core = [k for k in missing if k.startswith(('smpl_model.', 'backbone.'))]
    hint = ''
    if any('fusion.projector_student.' in k for k in missing_core):
        hint = ' -> Model la STUDENT nhung checkpoint khong co encoder cua Student (co the la checkpoint TEACHER).'
    elif any('fusion.joint_proj.' in k or 'fusion.norm_joint_proj.' in k for k in missing_core):
        hint = ' -> Model la TEACHER nhung checkpoint khong co encoder cua Teacher (co the la checkpoint STUDENT).'
    assert not missing_core, \
        f'Checkpoint {ckpt_path} chua nap du smpl_model/backbone{hint} Thieu (5 dau): {missing_core[:5]}'
    return model


class Student_Trainer:
    def __init__(self, args, load_dir):
        _init_common(self, args, load_dir)
        # student_use_kd = False -> baseline: KHONG dung Teacher (khong KD, khong khoi tao tu Teacher),
        # chi train bang hard loss + privileged loss (so voi GT 3D).
        self.use_kd = bool(cfg.MODEL.get('student_use_kd', True))
        resume = bool(getattr(args, 'resume_training', False))

        if self.use_kd:
            teacher_ckpt = cfg.MODEL.get('TEACHER', '')
            assert teacher_ckpt, 'Can dat cfg.MODEL.TEACHER (checkpoint cua Teacher_Trainer)'
            from models.ARTS import ARTS
            old_mode = cfg.MODEL.name
            cfg.MODEL.name = 'teacher'
            self.teacher = ARTS(num_joint=17, embed_dim=cfg.MODEL.hpe_dim)
            cfg.MODEL.name = old_mode
            load_model_weights(self.teacher, teacher_ckpt)

            # Student va Teacher cung kien truc (chi khac bo ma hoa joint, gate) -> khoi tao Student tu Teacher.
            if not resume and cfg.MODEL.get('init_student_from_teacher', True):
                missing, unexpected = self.model.smpl_model.load_state_dict(
                    self.teacher.smpl_model.state_dict(), strict=False)
                # Chi cho phep khac bo ma hoa joint, gate va head tham do anh cua Teacher.
                bad_missing = [k for k in missing if not k.startswith('fusion.projector_student.')
                               and not (k.startswith('fusion.cfcer.blocks.') and '.image_gate.' in k)]
                bad_unexpected = [k for k in unexpected
                                  if not k.startswith(('fusion.joint_proj.', 'fusion.norm_joint_proj.', 'probe_'))]
                if bad_missing or bad_unexpected:
                    raise RuntimeError(f'Khoi tao Student tu Teacher sai kien truc: '
                                       f'missing={bad_missing[:5]}, unexpected={bad_unexpected[:5]}')
                print(f'===> Student smpl_model khoi tao tu Teacher | missing={len(missing)} '
                      f'(joint encoder/gate Student), unexpected={len(unexpected)} (joint encoder/probe Teacher)')
                if cfg.MODEL.v3_bb_finetune or cfg.MODEL.v3_bb_heatmap:
                    # [A] Teacher da fine-tune backbone / heat_fuse -> smpl_model cua Teacher quen feature cua
                    # backbone DO; Student phai nhan dung backbone nay, khong giu SPIN goc.
                    self.model.backbone.load_state_dict(self.teacher.backbone.state_dict(), strict=True)
                    print('===> [A] Student backbone (+ heat_fuse) khoi tao tu Teacher')

            self.teacher = torch.nn.DataParallel(self.teacher).cuda()
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad = False
        else:
            self.teacher = None
            print('===> Student KHONG Teacher: khong KD, khong khoi tao tu Teacher (loss = kd_hard_w*hard + privileged)')

        # ---------------- KD feature ----------------
        # loss = kd_hard_w*hard + kd_lambda*KD_feat + privileged
        # KD o 3 diem noi: proj (token joint sau encoder), joint (token joint sau fusion), global (feature toan cuc).
        self.kd_feat_dist = cfg.MODEL.get('kd_feat_dist', 'mse')            # 'mse' (qua projector) | 'cos'
        self.kd_lambda = float(cfg.MODEL.get('kd_lambda', 1.0))
        self.kd_hard_w = float(cfg.MODEL.get('kd_hard_w', 1.0))
        self.w_proj = float(cfg.MODEL.get('kd_w_proj', 1.0))
        self.w_joint = float(cfg.MODEL.get('kd_w_joint', 1.0))
        self.w_global = float(cfg.MODEL.get('kd_w_global', 1.0))
        self.kd_joint_relation = bool(cfg.MODEL.get('kd_joint_relation', False))
        self.kd_joint_relation_log_grad = bool(cfg.MODEL.get('kd_joint_relation_log_grad', False))
        if self.kd_joint_relation:
            if not self.use_kd:
                raise ValueError('kd_joint_relation can student_use_kd=True')
            if self.w_joint <= 0:
                raise ValueError('kd_joint_relation can kd_w_joint > 0')
        self.feat_projector = None   # tao luc batch dau tien (biet so kenh); train.py tu luu 'projector_state_dict'
        self.dino_teacher = None     # [sflean_dinov3] nap lazy o batch dau khi TRAIN.sf_dino_w > 0
        self.dino_proj = None
        if self.use_kd:
            print(f'===> KD feat | dist={self.kd_feat_dist} | lambda={self.kd_lambda} | hard_w={self.kd_hard_w} | '
                  f'w_proj={self.w_proj} w_joint={self.w_joint} w_global={self.w_global}')
            if self.kd_joint_relation:
                print('     KD joint = relation: MSE cosine(LN(token)), bo duong cheo/cap khop GT khong hop le; '
                      'khong qua projector joint, global KD giu nguyen')
                print(f'     Log gradient tai fusion (batch dau moi epoch): {self.kd_joint_relation_log_grad}')

        self.model = torch.nn.DataParallel(self.model).cuda()
        self.awl = AutomaticWeightedLoss(5).cuda()
        self.optimizer.add_param_group({'params': self.awl.parameters(), 'weight_decay': 0})

        # [§133] EMA trong so cho Student (chi tham so requires_grad, tiet kiem VRAM; mac dinh 0.0 = tat)
        self.ema_decay = float(cfg.TRAIN.get('ema_decay', 0.0))
        self.ema_step = 0
        self.ema_params = None
        if self.ema_decay > 0.0:
            raw_net = self.model.module if hasattr(self.model, 'module') else self.model
            self.ema_params = {k: p.detach().clone().float()
                               for k, p in raw_net.named_parameters() if p.requires_grad}
            print(f'===> [EMA] Student EMA bat: decay={self.ema_decay} ({len(self.ema_params)} tensor train)')

        # Resume: nap AWL + projector KD + optimizer (+ khoi phuc raw_train_state_dict neu bat EMA)
        if resume and load_dir:
            _restore_resume_state(self, student=True)
        _init_wandb()

    def _update_ema(self):
        if self.ema_params is None:
            return
        self.ema_step += 1
        d = min(self.ema_decay, (1.0 + self.ema_step) / (10.0 + self.ema_step))
        raw_net = self.model.module if hasattr(self.model, 'module') else self.model
        with torch.no_grad():
            for k, p in raw_net.named_parameters():
                if p.requires_grad and k in self.ema_params:
                    self.ema_params[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @contextlib.contextmanager
    def ema_scope(self):
        """Hoan doi tam thoi tham so train sang trong so EMA khi danh gia va luu checkpoint."""
        if self.ema_params is None:
            yield None
            return
        raw_net = self.model.module if hasattr(self.model, 'module') else self.model
        backup = {}
        with torch.no_grad():
            for k, p in raw_net.named_parameters():
                if p.requires_grad and k in self.ema_params:
                    backup[k] = p.detach().clone()
                    p.data.copy_(self.ema_params[k].to(device=p.device, dtype=p.dtype))
        try:
            yield backup
        finally:
            with torch.no_grad():
                for k, p in raw_net.named_parameters():
                    if p.requires_grad and k in backup:
                        p.data.copy_(backup[k])

    # ---------------- KD feature ----------------
    def _ensure_projectors(self, s_out):
        """Tao projector (LN khong affine -> Linear khoi tao identity) cho moi diem noi, lan dau goi."""
        if self.feat_projector is not None:
            return
        mods = {}
        for key, out_key in (('proj', 'feat_joint_in'), ('joint', 'feat_joint'), ('global', 'feat_global')):
            C = s_out[out_key].shape[-1]
            lin = torch.nn.Linear(C, C)
            with torch.no_grad():
                lin.weight.copy_(torch.eye(C))
                lin.bias.zero_()
            mods[key] = torch.nn.Sequential(torch.nn.LayerNorm(C, elementwise_affine=False), lin)
        self.feat_projector = torch.nn.ModuleDict(mods).cuda()
        self.optimizer.add_param_group({'params': self.feat_projector.parameters(),
                                        'lr': self.optimizer.param_groups[0]['lr'], 'weight_decay': 0})
        print(f'===> Tao feat_projector: ' + ', '.join(f'{k}: {m[1].in_features}' for k, m in mods.items()))

    def _kd_dist(self, key, s, t):
        """Khoang cach Student->Teacher theo kenh cuoi, tra ve shape s.shape[:-1].
        'cos': 1 - cos(LN(s), LN(t)) (nhu cu, de bao hoa ~0).
        'mse': MSE(Linear(LN(s)), LN(t)) -> khong bao hoa, projector hoc them do lon/xoay."""
        t = F.layer_norm(t.detach(), t.shape[-1:])
        if self.kd_feat_dist == 'cos':
            return 1.0 - F.cosine_similarity(F.layer_norm(s, s.shape[-1:]), t, dim=-1)
        return ((self.feat_projector[key](s) - t) ** 2).mean(-1)

    def _kd_joint_relation(self, s, t, valid_joint):
        """MSE quan he token trong cung mau; tra loss va tong trong so cap, shape (B,).
        Mask la GT nhu loss joint cu, khong phai confidence detector. Ca i->j va j->i
        deu tinh; chia dung so cap nen tuong duong trung binh tam giac tren.
        """
        if s.ndim != 3 or t.ndim != 3 or s.shape[:2] != t.shape[:2]:
            raise ValueError('KD relation can token Student/Teacher (B,J,C) voi cung B,J')
        if valid_joint.shape != s.shape[:2]:
            raise ValueError('Mask KD relation phai co shape (B,J)')
        # Tinh FP32 de on dinh LN/cosine; ep kieu van giu gradient Student.
        rs = joint_relation_matrix(s)
        with torch.no_grad():
            rt = joint_relation_matrix(t.detach())
            mask = valid_joint.detach().to(device=s.device, dtype=torch.float32)
            off_diag = 1.0 - torch.eye(s.shape[1], device=s.device, dtype=torch.float32)
            pair_mask = mask[:, :, None] * mask[:, None, :] * off_diag
            pair_count = pair_mask.sum(dim=(1, 2))
        # Mau co duoi 2 khop hop le: tu so=0, loss=0, khong chia cho 0.
        per_sample = (((rs - rt) ** 2) * pair_mask).sum(dim=(1, 2)) / pair_count.clamp_min(1.0)
        return per_sample, pair_count

    def _v6_j29_loss(self, pred29, targets, is_valid_fit, beta, idx=None):
        """v6: smooth-L1 giua 29 diem dua vao IK va GT29 tu mesh GT (J_regressor SMPL x mesh + 5 dinh dau chi),
        goc = Pelvis H36M cua mesh GT (cung he voi pose lifter root-relative). Chi mau is_valid_fit.
        Tra (loss, loi TB mm)."""
        net = self.model.module if hasattr(self.model, 'module') else self.model
        with torch.no_grad():
            gm = targets['smpl_mesh_cam'].cuda().float()                          # (B, V, 3) met
            g17 = torch.matmul(self.J_regressor[None], gm)
            g29 = net.smpl_model.hybrik.joints29_from_mesh(gm) - g17[:, 0:1]
        if idx is not None:                                   # v7: chi cac diem dau chi
            pred29, g29 = pred29[:, idx], g29[:, idx]
        err = F.smooth_l1_loss(pred29.float(), g29, reduction='none', beta=beta).mean(-1).mean(-1)   # (B,)
        w = is_valid_fit.float().reshape(-1)
        loss = (err * w).sum() / w.sum().clamp_min(1.0)
        with torch.no_grad():
            mm = (torch.norm(pred29.float() - g29, dim=-1).mean(-1) * w).sum() / w.sum().clamp_min(1.0) * 1000
        return loss, float(mm)

    def train(self, epoch):
        self.model.train()
        if self.teacher is not None:
            self.teacher.eval()
        lr_check(self.optimizer, epoch)
        # beta cua smooth L1 cho privileged loss (don vi met)
        priv_beta = cfg.MODEL.get('priv_beta', 0.05)

        running_loss = 0.0
        running = {}   # tich luy cac so hang de in / log theo epoch
        batch_generator = tqdm(self.batch_generator)
        for i, (inputs, targets, meta) in enumerate(batch_generator):
            input_image = inputs['img'].cuda().float()
            input_pose2d = inputs['joints'].cuda().float()
            joints_mask = inputs['joints_mask'].cuda().float()
            input_pose2d, joints_mask = _noisy_2d(input_pose2d, joints_mask)       # [E] (0 = tat)
            gt_orig_joint_cam = targets['orig_joint_cam'].cuda()
            gt_fit_joint_cam = targets['fit_joint_cam'].cuda()
            fit_joint_trunc = meta['fit_joint_trunc'].cuda()
            is_valid_fit = meta['is_valid_fit'].cuda()
            gt_pose_input = gt_orig_joint_cam - gt_orig_joint_cam[:, 0:1, :]
            cam_bbox = inputs['cam_bbox'].cuda().float()

            extra_in = {}
            if 'joints30' in inputs:                           # [§92 heatmap_30] heatmap 30 khop SMPL cho backbone
                extra_in = {'joints30': inputs['joints30'].cuda().float(),
                            'joints30_mask': inputs['joints30_mask'].cuda().float()}
            if 'jpose' in inputs:                              # [§95] pose 3D JOTR tinh san (MODEL.jotr_pose_cache)
                extra_in['jpose'] = inputs['jpose'].cuda().float()
            if 'vrot_flag' in inputs:                          # [§95b] JOTR online: mau co nhan xoay view_rot
                extra_in['vrot_flag'] = inputs['vrot_flag'].cuda().float()
            if 'lnoise_flag' in inputs:                        # [§100] nhieu do sau pose lifter, chi mau H36M
                extra_in['lnoise_flag'] = inputs['lnoise_flag'].cuda().float()
            model_output = self.model(input_image, input_pose2d, is_train=True, joints_mask=joints_mask,
                                      cam_bbox=cam_bbox, **extra_in)

            # ---------- mask khop hop le ----------
            valid_joint = fit_joint_trunc.squeeze(-1) if fit_joint_trunc.dim() == 3 else fit_joint_trunc
            valid_joint = valid_joint * is_valid_fit[:, None]
            sup3d_only = bool(cfg.TRAIN.get('sup3d_mocap_only', False))
            norm_valid = bool(cfg.TRAIN.get('sup_norm_valid', False))
            # [§103] loss 3D khung xuong tren mau 3D gia (is_3D = 0), chuan hoa rieng, trong so ps_skel_w
            ps_skel_w = float(cfg.TRAIN.get('sup3d_pseudo_skel_w', 0.0)) if sup3d_only else 0.0
            if ps_skel_w > 0.0:
                valid_ps = valid_joint * (1.0 - meta['is_3D'].cuda().float())[:, None]
                n_valid_ps = valid_ps.sum(-1).clamp_min(1.0)
                n_ps_samples = ((valid_ps.sum(-1) > 0).float().sum().clamp_min(1.0)
                                if norm_valid else float(input_image.shape[0]))

                def _ps_skel(err):
                    # err (B, 17) -> loss TB tren mau 3D gia (0 neu batch khong co mau gia)
                    return ((err * valid_ps).sum(-1) / n_valid_ps).sum() / n_ps_samples
            if sup3d_only:
                # [sup3d_mocap_only] loss 3D (ctx_3d, j17_layers, JRE-r3D, privileged) chi tren H36M / MuCo
                valid_joint = valid_joint * meta['is_3D'].cuda().float()[:, None]
            n_valid = valid_joint.sum(-1).clamp_min(1.0)       # (B,); mau khong co khop hop le -> loss = 0
            n_3d_samples = ((valid_joint.sum(-1) > 0).float().sum().clamp_min(1.0)
                            if (sup3d_only and norm_valid) else float(input_image.shape[0]))

            # loi joint dau vao Student (DiffLifter) so voi GT, mm
            with torch.no_grad():
                _lerr = torch.norm(model_output['lifted_joints_3d'] - gt_pose_input, dim=-1)
                lift_err_mm = float(((_lerr * valid_joint).sum() / valid_joint.sum().clamp_min(1.0)).item() * 1000)

            # ---------- KD feature (Teacher nhan GT 3D, khong grad) ----------
            zeros_b = torch.zeros(input_image.shape[0], device=input_image.device)
            kd_relation_pairs = zeros_b
            if self.use_kd:
                with torch.no_grad():
                    t_out = self.teacher(input_image, gt_pose_input, is_train=False,
                                         pose_2d=input_pose2d, joints_mask=joints_mask, cam_bbox=cam_bbox)
                self._ensure_projectors(model_output)
                sw = valid_joint.sum(-1) / n_valid                                             # (B,) 1 | 0
                kd_proj_ps = (self._kd_dist('proj', model_output['feat_joint_in'], t_out['feat_joint_in'])
                              * valid_joint).sum(-1) / n_valid
                if self.kd_joint_relation:
                    kd_joint_ps, kd_relation_pairs = self._kd_joint_relation(
                        model_output['feat_joint'], t_out['feat_joint'], valid_joint)
                else:
                    kd_joint_ps = (self._kd_dist('joint', model_output['feat_joint'], t_out['feat_joint'])
                                   * valid_joint).sum(-1) / n_valid
                kd_global_ps = self._kd_dist('global', model_output['feat_global'], t_out['feat_global']) * sw
            else:
                kd_proj_ps = kd_joint_ps = kd_global_ps = zeros_b
            kd_loss = (self.w_proj * kd_proj_ps + self.w_joint * kd_joint_ps + self.w_global * kd_global_ps).mean()

            # ---------- privileged reconstruction (Student -> GT 3D) ----------
            privileged_error = F.smooth_l1_loss(
                model_output['privileged_3d'], gt_pose_input, reduction='none', beta=priv_beta).mean(-1)
            privileged_loss = ((privileged_error * valid_joint).sum(-1) / n_valid).sum() / n_3d_samples
            # v5: 3D giai ma tu ctx (sau HyperGCN) cung giam sat GT nhu privileged
            ctx_loss = privileged_loss.new_zeros(())
            if 'ctx_3d' in model_output:
                ctx_error = F.smooth_l1_loss(
                    model_output['ctx_3d'], gt_pose_input, reduction='none', beta=priv_beta).mean(-1)
                ctx_loss = ((ctx_error * valid_joint).sum(-1) / n_valid).sum() / n_3d_samples
                if ps_skel_w > 0.0:
                    ctx_loss = ctx_loss + ps_skel_w * _ps_skel(ctx_error)                   # [§103]

            # ---------- hard loss ----------
            loss_terms = _hard_losses(self, model_output, targets, meta, gt_fit_joint_cam, fit_joint_trunc,
                                      is_valid_fit)
            hard_loss, _ = _apply_awl(self, loss_terms)
            # v7_no_privileged: bo loss privileged (Student khong duoc giao viec tai tao pose)
            priv_w = 0.0 if cfg.MODEL.get('v7_no_privileged', False) else 1.0
            loss = self.kd_hard_w * hard_loss + self.kd_lambda * kd_loss + priv_w * privileged_loss
            if 'ctx_3d' in model_output:
                loss = loss + float(cfg.MODEL.v5_ctx_loss_w) * ctx_loss
            # v6: giam sat truc tiep 29 diem dua vao IK (IK HybrIK detach mot phan gradient -> can loss rieng)
            j29_stats = {}
            if 'v6_j29' in model_output:
                j29_loss, j29_mm = self._v6_j29_loss(model_output['v6_j29'], targets, is_valid_fit, priv_beta)
                loss = loss + float(cfg.MODEL.v6_j29_loss_w) * j29_loss
                j29_stats = {'v6_j29': j29_loss.item(), 'v6_j29_mm': j29_mm}
            if 'v7_j29' in model_output:                       # v7: J29 chi 7 diem dau chi + rang buoc dbeta
                from models.teacher_student import V7_LIMB_IDX
                j29_loss, j29_mm = self._v6_j29_loss(model_output['v7_j29'], targets, is_valid_fit, priv_beta,
                                                     idx=V7_LIMB_IDX)
                db_loss = (model_output['v7_dbeta'] ** 2).mean()
                loss = loss + float(cfg.MODEL.v7_j29_loss_w) * j29_loss + float(cfg.MODEL.v7_dbeta_w) * db_loss
                j29_stats = {'v6_j29': j29_loss.item(), 'v6_j29_mm': j29_mm, 'v7_dbeta': db_loss.item(),
                             'v7_beta0': model_output['v7_beta0'].norm(dim=-1).mean().item()}
            depth_stats = {}
            if 'depth_logits' in model_output:
                d_loss, d_mm = _depth_loss(model_output, gt_pose_input, valid_joint)
                loss = loss + float(cfg.MODEL.v3_depth_loss_w) * d_loss
                depth_stats = {'depth_loss': d_loss.item(), 'depth_err_mm': d_mm}
            # v9 reliability: giam sat do tin cay tung khop bang loi THAT cua lifter 3D / Refiner 2D (MODEL.v9_rel_w)
            rel_stats = {}
            if 'v9_rel_pred' in model_output:
                rel_loss, rel_stats = _v9_rel_loss(model_output, gt_pose_input, valid_joint, targets, meta)
                loss = loss + float(cfg.MODEL.v9_rel_w) * rel_loss
            # v9 reproj: giam sat vi tri lay mau lai trong khoi fuse bang GT 2D (MODEL.v9_reproj_w)
            rp_stats = {}
            if 'v9_rp_xy' in model_output:
                rp_loss, rp_stats = _v9_reproj_loss(model_output, targets, meta)
                loss = loss + float(cfg.MODEL.v9_reproj_w) * rp_loss
            # [H1a v9_ik_res29] loss J29 DU 29 diem o moi lop decoder (he so v3_refine_gamma, chuan hoa) + phat delta than
            h1_stats = {}
            if 'v9_j29_layers' in model_output:
                lays = model_output['v9_j29_layers']
                gma, T = float(cfg.MODEL.v3_refine_gamma), len(lays) - 1
                j29_tot, j29_ws, j29_mm_last = 0.0, 0.0, 0.0
                for li, j29l in enumerate(lays):
                    wl = gma ** (T - li)
                    l_, j29_mm_last = self._v6_j29_loss(j29l, targets, is_valid_fit, priv_beta)
                    j29_tot, j29_ws = j29_tot + wl * l_, j29_ws + wl
                j29_all = j29_tot / j29_ws
                res_reg = model_output['v9_res29_reg']
                loss = loss + float(cfg.MODEL.v9_j29_all_w) * j29_all + float(cfg.MODEL.v9_res29_reg_w) * res_reg
                h1_stats = {'v9_j29_all': float(j29_all), 'v9_j29_all_mm': j29_mm_last, 'v9_res29_reg': float(res_reg)}
            # [H2 v9_gate] BCE cong theo khop (nhan mem chuan hoa theo khop)
            gate_stats = {}
            if 'v9_gate' in model_output:
                g_loss, gate_stats = _v9_gate_loss(model_output, gt_pose_input, valid_joint)
                loss = loss + float(cfg.MODEL.v9_gate_w) * g_loss
            # [H2b v9_vis_aux] loss phu: khop 3D tu luot fuse khong 3D (100% mau) vs GT
            vis_stats = {}
            if 'v9_j3d_vis' in model_output:
                v_err = F.smooth_l1_loss(model_output['v9_j3d_vis'], gt_pose_input, reduction='none',
                                         beta=priv_beta).mean(-1)
                vis_loss = ((v_err * valid_joint).sum(-1) / n_valid).mean()
                loss = loss + float(cfg.MODEL.v9_vis_aux_w) * vis_loss
                vis_stats = {'v9_vis': float(vis_loss)}
            # [V10] giam sat khop 3D cua cac lop decoder trung gian (lop cuoi da co ctx_3d)
            if 'v10_j17_layers' in model_output and len(model_output['v10_j17_layers']) > 1:
                j17_hist = model_output['v10_j17_layers'][:-1]
                gma10, T10 = float(cfg.MODEL.v3_refine_gamma), len(j17_hist)
                j17_tot, j17_ws = 0.0, 0.0
                for li, j17l in enumerate(j17_hist):
                    wl = gma10 ** (T10 - li)
                    e17 = F.smooth_l1_loss(j17l, gt_pose_input, reduction='none', beta=priv_beta).mean(-1)
                    l17 = ((e17 * valid_joint).sum(-1) / n_valid).sum() / n_3d_samples
                    if ps_skel_w > 0.0:
                        l17 = l17 + ps_skel_w * _ps_skel(e17)                                   # [§103]
                    j17_tot, j17_ws = j17_tot + wl * l17, j17_ws + wl
                loss = loss + float(cfg.MODEL.get('v10_j17_all_w', 1.0)) * (j17_tot / j17_ws)
            # [V10 RR-FuseKin] giam sat JRE (r3D, r2D)
            jre_stats = {}
            if 'v10_jre_pred' in model_output:
                jre_loss, jre_stats = _v10_jre_loss(model_output, gt_pose_input, valid_joint, targets, meta)
                loss = loss + float(cfg.MODEL.get('v10_rr_loss_w', 0.2)) * jre_loss
            # [sf_layer_rr] (§80) giam sat r3D cham lai moi tang GD2
            sf_stats = {}
            sf_rr_w = float(cfg.MODEL.get('sf_rr_layer_w', 0.0))
            if sf_rr_w > 0.0 and 'sf_rr_layers' in model_output:
                sf_rr_loss, sf_stats = _sf_rr_layer_loss(model_output, gt_pose_input, valid_joint)
                loss = loss + sf_rr_w * sf_rr_loss
            # [SF-lean §123] BCE dau do sau tung xuong moi tang
            sign_w = float(cfg.TRAIN.get('sf_sign_w', 0.0))
            if sign_w > 0.0 and 'sf_sign_logits' in model_output:
                sg_loss, sg_stats = _sf_sign_loss(model_output, gt_pose_input, valid_joint,
                                                  valid_ps if ps_skel_w > 0.0 else None, ps_skel_w)
                loss = loss + sign_w * sg_loss
                sf_stats.update(sg_stats)
            if 'sf_align_mm' in model_output:
                sf_stats['sf_align_mm0'] = float(model_output['sf_align_mm0'].float().mean().item())
                sf_stats['sf_align_mm'] = float(model_output['sf_align_mm'].float().mean().item())
            if 'if_gate_stats' in model_output:
                sf_stats.update(model_output['if_gate_stats'])
            if 'if_j3d_int_layers' in model_output:
                int_j3d_l, int_zbin_l, int_st = _if_intj3d_loss(
                    model_output, gt_pose_input, valid_joint, n_valid, n_3d_samples, priv_beta,
                    valid_ps=valid_ps if ps_skel_w > 0.0 else None,
                    n_valid_ps=n_valid_ps if ps_skel_w > 0.0 else None,
                    n_ps_samples=n_ps_samples if ps_skel_w > 0.0 else 1.0,
                    ps_skel_w=ps_skel_w,
                )
                loss = (loss
                        + float(cfg.MODEL.get('if_internal_j3d_w', 0.5)) * int_j3d_l
                        + float(cfg.MODEL.get('if_internal_zbin_w', 0.2)) * int_zbin_l)
                sf_stats.update(int_st)
            # [§127] phat nhe delta 6D cua res24 + goc bu tung khop (do)
            if 'sf_res24_delta' in model_output:
                r24_reg = (model_output['sf_res24_delta'].float() ** 2).mean()
                r24_w = float(cfg.TRAIN.get('sf_res24_reg_w', 0.0))
                if r24_w > 0.0:
                    loss = loss + r24_w * r24_reg
                with torch.no_grad():
                    jd = model_output['sf_res24_deg'].float().mean(0)                   # (22,)
                    sf_stats['sf_res24_reg'] = float(r24_reg.item())
                    sf_stats['sf_res24_deg'] = float(jd.mean().item())
                    for k in range(jd.shape[0]):
                        sf_stats[f'sf_res24_j{k}'] = float(jd[k].item())
            # [sflean_v2] Loss phu be mat lop truoc tren N16 + InfoNCE dau do sau xuong & vat che
            front_w = float(cfg.TRAIN.get('sf_front_w', 0.0))
            if front_w > 0.0 and 'sf_front_vown' in model_output:
                fr_loss, fr_stats = _sf_front_loss(self, model_output, targets, meta, cam_bbox, is_valid_fit)
                loss = loss + front_w * fr_loss
                sf_stats.update(fr_stats)
            nce_w = float(cfg.TRAIN.get('sf_nce_w', 0.0))
            if nce_w > 0.0 and 'sf_bone_nce' in model_output:
                nce_loss, nce_stats = _sf_bone_nce_loss(model_output, gt_pose_input, valid_joint)
                loss = loss + nce_w * nce_loss
                sf_stats.update(nce_stats)
            jnce_w = float(cfg.TRAIN.get('sf_jnce_w', 0.0))
            if jnce_w > 0.0 and 'sf_jnce_map16' in model_output:
                jnce_loss, jnce_stats = _sf_joint_nce_loss(model_output, targets, meta)
                loss = loss + jnce_w * jnce_loss
                sf_stats.update(jnce_stats)
            # [sflean_dinov3] KD cosine tu DINOv3 ViT-S/16 dong bang vao N16 (chi luc train)
            dino_w = float(cfg.TRAIN.get('sf_dino_w', 0.0))
            if dino_w > 0.0 and 'sf_n16' in model_output:
                dino_loss, dino_stats = _sf_dino_kd_loss(self, model_output, input_image)
                loss = loss + dino_w * dino_loss
                sf_stats.update(dino_stats)
            # [V11.2] Loss tu nhat quan khung xuong - mesh (J_h36m @ Mesh vs ctx_3d.detach()) & dieu hoa phan du 6D
            v11_stats = {}
            cons_w = float(cfg.MODEL.get('v11_consist_w', 0.0))
            if cons_w > 0.0 and 'ctx_3d' in model_output:
                pred_j17 = torch.matmul(self.J_regressor[None, :, :], model_output['smpl_mesh_cam'])
                pred_j17 = pred_j17 - pred_j17[:, 0:1, :]
                tgt_ctx = model_output['ctx_3d'].detach()
                cons_tot = F.smooth_l1_loss(pred_j17, tgt_ctx, beta=priv_beta)
                cons_ws = 1.0
                hist_m = model_output.get('refine_history') or []
                j17_all = model_output.get('v10_j17_layers') or []
                if hist_m and len(j17_all) == len(hist_m) + 2:
                    gma_c, T_c = float(cfg.MODEL.v3_refine_gamma), len(hist_m)
                    for li, (h_out, j_tgt) in enumerate(zip(hist_m, j17_all[1:-1])):
                        wl_c = gma_c ** (T_c - li)
                        pj_i = torch.matmul(self.J_regressor[None, :, :], h_out['smpl_mesh_cam'])
                        pj_i = pj_i - pj_i[:, 0:1, :]
                        cons_tot = cons_tot + wl_c * F.smooth_l1_loss(pj_i, j_tgt.detach(), beta=priv_beta)
                        cons_ws += wl_c
                cons_loss = cons_tot / cons_ws
                loss = loss + cons_w * cons_loss
                with torch.no_grad():
                    cons_mm = float((pred_j17 - tgt_ctx).norm(dim=-1).mean().item() * 1000.0)
                v11_stats['v11_cons'] = float(cons_loss.item())
                v11_stats['v11_cons_mm'] = cons_mm
            if 'v11_res6d_reg' in model_output:
                res_reg = model_output['v11_res6d_reg'].mean()
                hist_r = [h['v11_res6d_reg'].mean() for h in (model_output.get('refine_history') or [])
                          if 'v11_res6d_reg' in h]
                if hist_r:
                    res_reg = (res_reg + sum(hist_r)) / (1.0 + len(hist_r))
                loss = loss + 0.02 * res_reg
                v11_stats['v11_res_reg'] = float(res_reg.item())
            if 'v11_ik_dbeta' in model_output:
                # [v11_ik_head] rang buoc |dbeta|^2 (trong so v7_dbeta_w, nhu v7)
                db_reg = (model_output['v11_ik_dbeta'].float() ** 2).mean()
                loss = loss + float(cfg.MODEL.v7_dbeta_w) * db_reg
                v11_stats['v11_ik_dbeta'] = float(db_reg.item())
            cr_w = float(cfg.MODEL.get('v11_ctx_reproj_w', 0.0))
            if cr_w > 0.0 and 'v11_ctx_proj' in model_output:
                # [G1] loss chieu 2D truc tiep cho khung xuong ctx (bu gradient IK chan)
                cr_loss, cr_px = _v11_ctx_reproj_loss(model_output, targets, meta)
                loss = loss + cr_w * cr_loss
                v11_stats['v11_ctx_rp'] = float(cr_loss.item())
                v11_stats['v11_ctx_rp_px'] = cr_px

            # Do gradient tai tham so fusion (KD relation): feature gather cua DataParallel la cac nhanh rieng,
            # khong dung grad theo feature joint gather de tranh log nham bang 0.
            relation_grad_stats = {}
            if self.kd_joint_relation and self.kd_joint_relation_log_grad and i == 0:
                grad_terms = {
                    'kd_rel_grad_joint': self.kd_lambda * self.w_joint * kd_joint_ps.mean(),
                    'kd_rel_grad_global': self.kd_lambda * self.w_global * kd_global_ps.mean(),
                    'kd_rel_grad_hard': self.kd_hard_w * hard_loss,
                }
                fusion_params = tuple(p for p in self.model.module.smpl_model.fusion.parameters() if p.requires_grad)
                if not fusion_params:
                    raise RuntimeError('Log gradient KD relation can tham so fusion dang train')
                for name, term in grad_terms.items():
                    grads = (torch.autograd.grad(term, fusion_params, retain_graph=True, allow_unused=True)
                             if term.requires_grad else ())
                    norms = [grad.detach().float().norm() for grad in grads if grad is not None]
                    relation_grad_stats[name] = torch.stack(norms).norm().item() if norms else 0.0
                    del grads, norms
                print(f'\nKD relation grad@fusion (da nhan trong so): '
                      f'J={relation_grad_stats["kd_rel_grad_joint"]:.3e} '
                      f'G={relation_grad_stats["kd_rel_grad_global"]:.3e} '
                      f'hard={relation_grad_stats["kd_rel_grad_hard"]:.3e}; '
                      f'cap/mau={kd_relation_pairs.mean().item():.1f}')

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self._update_ema()
            running_loss += float(loss.detach().item())

            step_stats = {
                'kd_proj': kd_proj_ps.mean().item(),
                'kd_joint': kd_joint_ps.mean().item(),
                'kd_global': kd_global_ps.mean().item(),
                'privileged_3d': privileged_loss.item(),
                'ctx_3d': ctx_loss.item(),
                'lift_err_mm': lift_err_mm,
                **depth_stats,
                **j29_stats,
                **rel_stats,
                **rp_stats,
                **h1_stats,
                **gate_stats,
                **vis_stats,
                **jre_stats,
                **sf_stats,
                **v11_stats,
            }
            if self.kd_joint_relation:
                step_stats['kd_joint_relation'] = step_stats['kd_joint']
                step_stats['kd_relation_pairs'] = kd_relation_pairs.mean().item()
            gates = [layer['spread_gate'].detach() for layer in model_output.get('feat_layers', [])
                     if 'spread_gate' in layer]
            if gates:
                gate_values = torch.stack(gates)
                step_stats.update({'gate_mean': gate_values.mean().item(),
                                   'gate_std': gate_values.std(unbiased=False).item(),
                                   'gate_min': gate_values.min().item(), 'gate_max': gate_values.max().item()})
            for k, v in step_stats.items():
                running[k] = running.get(k, 0.0) + v
            if cfg.TRAIN.wandb:
                wandb.log({
                    'train_loss/smpl_joint_cam': loss_terms['smpl_joint_cam'].item(),
                    'train_loss/smpl_pose': loss_terms['smpl_pose'].item(),
                    'train_loss/smpl_shape': loss_terms['smpl_shape'].item(),
                    'train_loss/mesh': loss_terms['mesh_loss'].item(),
                    'train_loss/body_joint_proj': loss_terms['body_joint_proj'].item(),
                    'train_loss/kd_feat': kd_loss.item(),
                    'train_loss/hard_total': hard_loss.item(),
                    'train_loss/total': loss.item(),
                    **{f'train_loss/{k}': v for k, v in step_stats.items()},
                    **{f'train_loss/{k}': v for k, v in relation_grad_stats.items()},
                })

            if i % self.print_freq == 0:
                kd_txt = f'kd {kd_loss.item():.2f} ' if self.use_kd else ''
                w3d_txt = f' w3d {jre_stats["v10_w3d"]:.2f}' if jre_stats else ''
                cons_txt = f' cons {v11_stats["v11_cons_mm"]:.0f}mm' if 'v11_cons_mm' in v11_stats else ''
                j29_txt = f' j29 {j29_stats["v6_j29_mm"]:.0f}mm' if j29_stats else ''
                batch_generator.set_description(
                    f'Ep{epoch} | tl {loss.detach().item():.2f} | '
                    f'j3d {loss_terms["smpl_joint_cam"].item():.3f} '
                    f'mesh {loss_terms["mesh_loss"].item():.3f} '
                    f'p2d {loss_terms["body_joint_proj"].item():.2f} '
                    f'{kd_txt}| lift {lift_err_mm:.0f}{w3d_txt}{cons_txt}{j29_txt}'
                )

        n_batch = len(batch_generator)
        self.loss_history.append(running_loss / n_batch)
        avg = {k: v / n_batch for k, v in running.items()}
        kd_sum = (f' | KD dist proj: {avg["kd_proj"]:.4f} | joint: {avg["kd_joint"]:.4f} | global: {avg["kd_global"]:.4f}'
                  if self.use_kd else '')
        print(f'Epoch{epoch} Loss: {self.loss_history[-1]:.4f}{kd_sum}')
        print(f'  ctx 3D: {avg.get("ctx_3d", avg["privileged_3d"]):.4f}'
              f' | loi joint dau vao (lifter): {avg["lift_err_mm"]:.1f} mm'
              + (f' | rp2d: {avg["v9_rp_px_ref"]:.1f}->{avg["v9_rp_px"]:.1f} px' if 'v9_rp_px' in avg else '')
              + (f' | do sau [C]: loss {avg["depth_loss"]:.4f}, loi {avg["depth_err_mm"]:.1f} mm' if 'depth_loss' in avg else '')
              + (f' | J29 (v6/v7): loss {avg["v6_j29"]:.4f}, loi {avg["v6_j29_mm"]:.1f} mm' if 'v6_j29' in avg else '')
              + (f' | v7: TB dbeta^2 {avg["v7_dbeta"]:.4f}, |beta0| {avg["v7_beta0"]:.2f}' if 'v7_dbeta' in avg else '')
              + (f' | RR JRE: loss {avg["v10_jre"]:.4f}, corr3d {avg["v10_r3d_corr"]:.3f}, '
                 f'r3d/r2d/w3d {avg["v10_r3d"]:.2f}/{avg["v10_r2d"]:.2f}/{avg["v10_w3d"]:.2f}'
                 if 'v10_jre' in avg else '')
              + (f' | V11 cons(Mesh-ctx): {avg["v11_cons_mm"]:.2f} mm (loss {avg["v11_cons"]:.4f})'
                 if 'v11_cons_mm' in avg else '')
              + (f' | res6d_reg: {avg["v11_res_reg"]:.4f}' if 'v11_res_reg' in avg else '')
              + (f' | sf_sign: {avg["sf_sign"]:.4f} (acc {avg["sf_sign_acc_in"]:.3f}->{avg["sf_sign_acc_out"]:.3f}, '
                 f'tgt {avg["sf_sign_tgt"]:.3f})' if 'sf_sign' in avg else '')
              + (f' | align(mesh-ctx): {avg["sf_align_mm0"]:.1f}->{avg["sf_align_mm"]:.1f} mm'
                 if 'sf_align_mm' in avg else '')
              + (f' | front: {avg["sf_front"]:.3f} (v {avg["sf_vown_acc"]:.3f}, d {avg["sf_dfront_mm"]:.1f}mm, '
                 f'p {avg["sf_part_acc"]:.3f})' if 'sf_front' in avg else '')
              + (f' | nce: {avg["sf_nce"]:.3f} (gap {avg["sf_nce_gap"]:+.3f})' if 'sf_nce' in avg else '')
              + (f' | jnce: {avg["sf_jnce"]:.3f} (gap {avg["sf_jnce_gap"]:+.3f})' if 'sf_jnce' in avg else '')
              + (f' | if_gate: {avg["if_gate_mean"]:.3f} (vis {avg["if_gate_vis"]:.3f} / occ {avg["if_gate_occ"]:.3f})'
                 if 'if_gate_mean' in avg else '')
              + (f' | intJ3D: {avg["intj3d"]:.4f}, z {avg["intz_mm"]:.1f}mm (std {avg["intz_std"]:.1f}mm, ce {avg["intz_ce"]:.3f})'
                 if 'intj3d' in avg else '')
              + (f' | dino_kd: {avg["sf_dino_kd"]:.4f}' if 'sf_dino_kd' in avg else '')
              + (f' | dino_rel: {avg["sf_dino_rel"]:.4f}' if 'sf_dino_rel' in avg else ''))
        if 'sf_res24_deg' in avg:                                                    # [§127]
            nm24 = ('Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2', 'L_Ankle', 'R_Ankle', 'Spine3',
                    'L_Foot', 'R_Foot', 'Neck', 'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder',
                    'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist')
            top = sorted(((avg.get(f'sf_res24_j{k}', 0.0), k) for k in range(len(nm24))), reverse=True)[:3]
            print(f'  res24: goc bu TB {avg["sf_res24_deg"]:.2f} do | top-3: '
                  + ', '.join(f'{nm24[k]} {d:.2f}' for d, k in top)
                  + f' | reg {avg["sf_res24_reg"]:.4f}'
                  + (f' | mesh-ctx {avg["sf_align_mm0"]:.1f}->{avg["sf_align_mm"]:.1f} mm' if 'sf_align_mm' in avg else ''))
        if 'v9_j29_all' in avg or 'v9_gate_bce' in avg or 'v9_vis' in avg:      # H1a / H2 / H2b (2026-11-17)
            print('  H1/H2:'
                  + (f' J29 29 diem: loss {avg["v9_j29_all"]:.4f}, loi lop cuoi {avg["v9_j29_all_mm"]:.1f} mm, '
                     f'phat delta than {avg["v9_res29_reg"]:.2e}' if 'v9_j29_all' in avg else '')
                  + (f' | cong: BCE {avg["v9_gate_bce"]:.4f}, g TB {avg["v9_gate_mean"]:.3f} (g* {avg["v9_gstar_mean"]:.3f}),'
                     f' loi tron / j3d_s / lifter {avg["v9_mix_mm"]:.1f} / {avg["v9_js_mm"]:.1f} / {avg["v9_lift_mm"]:.1f} mm'
                     if 'v9_gate_bce' in avg else '')
                  + (f' | vis (khong 3D): loss {avg["v9_vis"]:.4f}' if 'v9_vis' in avg else ''))
        if self.kd_joint_relation:
            print(f'  KD joint RELATION (thay MSE feature): {avg["kd_joint_relation"]:.6f} | '
                  f'cap hop le/mau: {avg["kd_relation_pairs"]:.1f}; global KD giu nguyen')
        if 'gate_mean' in avg:
            print(f'  Spread gate: mean={avg["gate_mean"]:.4f} | std={avg["gate_std"]:.4f} | '
                  f'min/max TB batch={avg["gate_min"]:.4f}/{avg["gate_max"]:.4f} | '
                  f'zero_std={cfg.MODEL.get("difflift_spread_gate_zero", False)}')
        _log_awl(self)
        if cfg.TRAIN.wandb:
            wandb.log({f'epoch_metric/{k}': v for k, v in avg.items()})
