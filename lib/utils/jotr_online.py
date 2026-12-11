"""
lib/utils/jotr_online.py (2026-12-11, §95b) -- Chay JOTR (dong bang) truc tiep trong process FuseKin de lay pose 3D dau vao Student.

JOTR va FuseKin trung ten module top-level (config, utils, nets, common) -> nap JOTR "co lap": tam go cac module trung ten cua
FuseKin khoi sys.modules + chen JOTR vao sys.path, import model JOTR, giu object model, roi TRA LAI nguyen trang FuseKin.
Code JOTR khong import muon (moi import o dau file) nen sau khi tra lai van chay dung (giu tham chieu module rieng).
Model JOTR KHONG dang ky lam submodule cua Student -> khong vao state_dict / optimizer / checkpoint.

predict(image, joints30, mask30, cam_bbox, vrot_flag):
  image (B, 3, 256, 256) [0, 1] (cung dau vao Student = dau vao JOTR); joints30 (B, 30, 2) [-1, 1] (wrapper FuseKin), mask30 (B, 30, 1)
  -> pose (B, 17, 3) H36M-17 (regressor J_regressor_h36m_correct x mesh JOTR), root-relative, met, he camera cua crop.
  cfg.MODEL.jotr_online_view_rot: mau co vrot_flag = 1 (MSCOCO / CrowdPose) xoay them view_rot(cam_bbox dx, dy) (nhu nhan).
"""
import contextlib
import importlib
import io
import os
import os.path as osp
import sys

import numpy as np
import torch

from core.config import cfg

ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))
JOTR_DIR = osp.join(ROOT, 'JOTR')
CLASH = ('config', 'utils', 'nets', 'common')
_STATE = {}


def _top(name):
    return name.split('.')[0] in CLASH


def load():
    if 'model' in _STATE:
        return _STATE['model'], _STATE['reg']
    ckpt = cfg.MODEL.get('jotr_online_ckpt', '')
    ckpt = ckpt if osp.isabs(ckpt) else osp.join(ROOT, ckpt)
    smpl_path = osp.join(ROOT, 'smplpytorch')
    human_model = osp.join(ROOT, 'data_final', 'base_data', 'human_model_files')
    for x in (ckpt, smpl_path, osp.join(human_model, 'smpl', 'VPOSER_CKPT')):
        if not osp.exists(x):
            raise FileNotFoundError(f'[jotr_online] khong tim thay {x}')
    saved = {k: v for k, v in sys.modules.items() if _top(k)}
    for k in saved:
        del sys.modules[k]
    old_path = list(sys.path)
    try:
        sys.path.insert(0, JOTR_DIR)
        jconfig = importlib.import_module('config')                 # JOTR/config.py (tu chen JOTR/common vao sys.path)
        jcfg = jconfig.cfg
        import yaml
        with open(osp.join(JOTR_DIR, 'assets', 'yaml', 'main_train.yml')) as f:
            for k, v in yaml.safe_load(f).items():
                setattr(jcfg, k, v)
        jcfg.smpl_path = smpl_path                                  # phai dat TRUOC khi import utils.smpl cua JOTR
        jcfg.human_model_path = human_model
        jcfg.render = False
        assert tuple(jcfg.output_hm_shape) == tuple(cfg.output_hm_shape), 'output_hm_shape JOTR != FuseKin'
        assert tuple(jcfg.input_img_shape) == tuple(cfg.input_img_shape), 'input_img_shape JOTR != FuseKin'
        jmodel = importlib.import_module('common.model')
        model = jmodel.get_model(30, 'test', jcfg)
    finally:
        for k in [k for k in sys.modules if _top(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
        sys.path[:] = old_path
    state = torch.load(ckpt, map_location='cpu')
    for key in ('network', 'model', 'state_dict'):
        if key in state:
            state = state[key]
            break
    state = {(k[7:] if k.startswith('module.') else k): v for k, v in state.items()}
    model.load_state_dict(state)
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad = False
    reg = np.load(osp.join(ROOT, 'data_final', 'Human36M', 'J_regressor_h36m_correct.npy')).astype(np.float32)
    _STATE['model'] = model
    _STATE['reg'] = torch.from_numpy(reg).cuda()
    print(f'[jotr_online] nap JOTR {ckpt} (dong bang, eval)')
    return _STATE['model'], _STATE['reg']


@torch.no_grad()
def predict(image, joints30, mask30, cam_bbox=None, vrot_flag=None):
    model, reg = load()
    model.eval()
    B = image.shape[0]
    m = mask30.reshape(B, 30, 1).float()
    j = joints30.reshape(B, 30, 2).float()
    hw = torch.tensor([cfg.output_hm_shape[2], cfg.output_hm_shape[1]], device=j.device, dtype=j.dtype)
    j = (j + 1.0) * 0.5 * hw * (m > 0).float()                      # [-1, 1] -> khung hm (64) nhu dataloader JOTR
    inputs = {'img': image.float(), 'joints': j, 'joints_mask': m}
    # VPoser cua JOTR (decode) in shape moi buoc tren server -> nuot stdout trong luc chay JOTR (tqdm ghi stderr, khong anh huong)
    with torch.cuda.amp.autocast(enabled=True), contextlib.redirect_stdout(io.StringIO()):
        out = model(inputs, {}, {}, 'test')
    mesh = out['smpl_mesh_cam'].float()                              # (B, 6890, 3) root-relative (Pelvis SMPL)
    p = torch.einsum('jk,bkc->bjc', reg.to(mesh.device), mesh)
    p = p - p[:, 0:1]
    if bool(cfg.MODEL.get('jotr_online_view_rot', False)) and vrot_flag is not None and cam_bbox is not None:
        from models.fusekin_v10 import view_rot_torch
        cb = cam_bbox.float()
        R = view_rot_torch(cb[:, 0], cb[:, 1]).to(p.dtype)          # (B, 3, 3) giong R nhan (da gom xoay aug)
        pr = torch.einsum('bij,bkj->bki', R, p)
        f = (vrot_flag.reshape(B, 1, 1).float() > 0.5).to(p.dtype)
        p = f * pr + (1 - f) * p
    return p.detach()
