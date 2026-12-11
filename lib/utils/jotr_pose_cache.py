"""
lib/utils/jotr_pose_cache.py (2026-12-11, §95) -- Doc cache pose 3D 17 khop cua JOTR (tinh san boi JOTR/cache_pose_fusekin.py).

Cache: <MODEL.jotr_pose_cache>/jpose_<ten bo>.pkl = dict { khoa_anh : (tight_bbox (n, 4) float32, pose (n, 17, 3) float32) }
  - khoa_anh = 2 thanh phan cuoi cua duong dan anh (khac nhau giua 2 may / 2 thu muc du lieu).
  - pose = H36M-17 root-relative (Pelvis), MET, he camera GOC cua bo du lieu (chua lat, chua xoay aug), tren crop KHONG augmentation.
  - ten bo: Human36M | MuCo | MSCOCO | CrowdPose | 3dpw | 3dpw-oc | 3dpw-pc | 3dpw-crowd.
Mau khong tim thay trong cache -> tra None (noi goi dien pose 0 va dem lai).
"""
import os
import os.path as osp
import pickle

import numpy as np

from core.config import cfg

_CACHE = {}
_STAT = {}


def _tail(img_path):
    p = str(img_path).replace('\\', '/').split('/')
    return '/'.join(p[-2:])


def enabled():
    return bool(cfg.MODEL.get('jotr_pose_cache', ''))


def _load(name):
    if name not in _CACHE:
        path = osp.join(str(cfg.MODEL.jotr_pose_cache), f'jpose_{name}.pkl')
        if not osp.exists(path):
            raise FileNotFoundError(f'Thieu cache pose JOTR: {path} (chay JOTR/cache_pose_fusekin.py truoc)')
        with open(path, 'rb') as f:
            _CACHE[name] = pickle.load(f)
        print(f'[jotr_pose_cache] nap {path}: {len(_CACHE[name])} anh')
    return _CACHE[name]


def lookup(name, img_path, tight_bbox, tol=1.0):
    """Tra pose (17, 3) float32 hoac None neu khong co mau khop (cung anh, tight_bbox lech <= tol px moi canh)."""
    st = _STAT.setdefault(name, [0, 0])
    ent = _load(name).get(_tail(img_path))
    if ent is not None:
        bb = np.asarray(tight_bbox, dtype=np.float32).reshape(1, 4)
        d = np.abs(ent[0] - bb).max(axis=1)
        k = int(d.argmin())
        if d[k] <= tol:
            st[0] += 1
            return ent[1][k].copy()
    st[1] += 1
    if st[1] <= 5:
        print(f'[jotr_pose_cache] CANH BAO {name}: khong co mau {_tail(img_path)} bbox {np.asarray(tight_bbox).reshape(-1)[:4]}')
    return None


def stats():
    return {k: tuple(v) for k, v in _STAT.items()}
