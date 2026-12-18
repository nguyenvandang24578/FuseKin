"""
lib/utils/fusekin_sample.py
Mau train FuseKin (Teacher / Student, CO anh) THONG NHAT cho Human36M / MuCo / MSCOCO / CrowdPose
(cfg.DATASET.fusekin_unified). Tra ve DUNG bo key cua nhanh train 3DPW (data_final/PW3D/dataset.py) de cac bo
tron chung duoc va Teacher_Trainer / Student_Trainer doc nhu 3DPW:

  inputs : img, joints (17, 3) [x, y, conf] khung output_hm_shape (Halpe-26 -> H36M-17), joints_mask (17, 1), cam_bbox (3,)
  targets: orig_joint_img (17, 3) GT 2D (chieu tu mesh), orig_joint_cam = fit_joint_cam (17, 3) met root-relative
           (H36M regressor x mesh SMPL, giong 3DPW / evaluate), pose_param (72,), shape_param (10,), smpl_mesh_cam (6890, 3)
  meta   : img_path, img2bb_trans, orig_joint_valid, orig_joint_trunc, fit_param_valid (72,), fit_joint_trunc,
           is_valid_fit, is_3D

Quy uoc camera: 3D theo camera THAT (H36M / MuCo). MSCOCO / CrowdPose: pseudo-GT NeuralAnnot fit voi camera AO dat
tai tam bbox ("nhin thang") -> use_view_rot xoay 3D + goc root sang camera uoc luong est_cam (giong lifter,
utils/lift_pseudo3d.py) de 5 bo (ke ca 3DPW test) cung quy uoc. GT 2D van chieu bang camera NeuralAnnot (dung pixel).
"""
import cv2
import numpy as np

from core.config import cfg
from utils.transforms import cam2pixel
from utils.cam_bbox import cam_bbox_feat, view_rot
from utils.dense2d import dense_vertex_ids, project_dense, project_points
from utils import jotr_pose_cache

H36M_FLIP_PAIRS = ((1, 4), (2, 5), (3, 6), (14, 11), (15, 12), (16, 13))

NO_PARAM_JOINTS = ('L_Ankle', 'R_Ankle', 'L_Toe', 'R_Toe', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand')   # giong 3DPW
N_SMPL30 = 30   # so khop SMPL cua utils/smpl.py (24 + mui, 2 mat, 2 tai, dinh dau) -- nhu JOTR


def fusekin_train_sample(ds, img, img2bb_trans, rot, do_flip, bbox, img_shape, img_path,
                         xy, mask, mesh_cam, smpl_pose, smpl_shape, proj_cam, feat_cam, use_view_rot=False,
                         xy_clean=None, is_3d=True, hand30=None, hand30_trunc=None,
                         hand17=None, hand17_trunc=None, mocap=None, in30=None, tight_bbox=None):
    """
    ds        : dataset (can h36m_joint_regressor, smpl, joints_name)
    xy, mask  : 2D Halpe (17, 2) khung output_hm_shape (da lat + affine), conf (17, 1)
    mesh_cam  : (6890, 3) MET, he camera proj_cam, DA LAT (get_smpl_coord cua tung dataset)
    smpl_pose : (72,) axis-angle, goc root trong cung he camera (da lat); smpl_shape (10,)
    proj_cam  : camera chieu mesh_cam ra dung pixel anh (da lat) -> GT 2D
    feat_cam  : camera tinh cam_bbox (camera that, hoac est_cam cho MSCOCO / CrowdPose)
    xy_clean  : (17, 2) GT 2D truoc PoseFix, khung output_hm_shape (Refiner 2D, cfg.DATASET.return_clean_2d);
                None -> khong them key (bo key giu nguyen nhu cu)
    is_3d     : (2026-12-01) False cho MSCOCO / CrowdPose (pseudo-GT); chi co hieu luc khi bat
                cfg.TRAIN.sup3d_mocap_only hoac sup2d_hand_label -> meta is_3D = 0. Tat ca 2 key -> is_3D = 1 nhu cu.
    hand30, hand30_trunc : (30, 2), (30, 1) nhan 2D cham tay doi ten sang SMPL-30, khung output_hm_shape
                (cfg.TRAIN.sup2d_hand_label). None -> dien 0 (Human36M / MuCo) de gop batch.
    mesh_cam = None (§92, cfg.DATASET.keep_2d_only): nguoi chi co nhan 2D -> moi nhan 3D / SMPL = 0, is_valid_fit = 0,
                chi con loss 2D (hand30 / hand17). proj_cam khong dung.
    mocap     : (§92, cfg.DATASET.mocap_joint_gt) dict nhan mocap H36M / MuCo, DA LAT, CHUA xoay aug:
                j3d (17, 3) met, valid3d (17, 1), j2d (17, 2) khung hm, trunc2d (17, 1), smpl_valid (0 / 1: fit <= 25 mm)
                -> thay khop 3D / 2D tinh tu mesh; smpl_valid tat loss pose / shape (/ mesh) khi fit lech.
    tight_bbox: (§95, cfg.MODEL.jotr_pose_cache) bbox chat (x, y, w, h) anh goc, de tra pose JOTR trong cache.
    in30      : (§92, cfg.MODEL.heatmap_30) (xy30 (30, 2) khung hm, mask30 (30, 1)) 2D dau vao doi ten SMPL-30 nhu JOTR.
    """
    sup_on = bool(cfg.TRAIN.get('sup3d_mocap_only', False)) or bool(cfg.TRAIN.get('sup2d_hand_label', False))
    no_fit = mesh_cam is None                     # [keep_2d_only] nguoi chi co nhan 2D, khong co SMPL fit
    joint_valid = np.ones((17, 1), dtype=np.float32)
    smpl_valid = 0.0 if no_fit else 1.0
    if no_fit:
        if mocap is not None:
            raise ValueError('mocap_joint_gt can SMPL fit (mesh_cam) de tinh smpl_valid')
        if dense_vertex_ids() is not None or cfg.DATASET.get('debug_mesh2d', False):
            raise ValueError('keep_2d_only chua ho tro nhan 2D day (dense2d_vertex_file / debug_mesh2d)')
        j2d = np.zeros((17, 3), dtype=np.float32)
        trunc = np.zeros((17, 1), dtype=np.float32)
        joint_cam = np.zeros((17, 3), dtype=np.float32)
        mesh = np.zeros((ds.vertex_num, 3), dtype=np.float32)
        pose = np.zeros((72,), dtype=np.float32)
        smpl_shape = np.zeros((10,), dtype=np.float32)
        joint_valid = np.zeros((17, 1), dtype=np.float32)
    else:
        h36m = np.dot(ds.h36m_joint_regressor, mesh_cam).astype(np.float32)           # (17, 3) met
        root = h36m[0:1]                                                               # Pelvis

        # --- GT 2D: chieu khop H36M-17 cua mesh ra anh -> khung crop -> khung output_hm_shape ---
        j2d = cam2pixel(h36m, proj_cam['focal'], proj_cam['princpt'])
        xy1 = np.concatenate((j2d[:, :2], np.ones_like(j2d[:, :1])), 1)
        j2d[:, :2] = np.dot(img2bb_trans, xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
        j2d[:, 0] = j2d[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        j2d[:, 1] = j2d[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
        trunc = ((j2d[:, 0] >= 0) * (j2d[:, 0] < cfg.output_hm_shape[2]) *
                 (j2d[:, 1] >= 0) * (j2d[:, 1] < cfg.output_hm_shape[1])).reshape(-1, 1).astype(np.float32)

        # --- 3D: root-relative -> (xoay camera ao -> camera uoc luong) -> xoay augmentation ---
        a = np.deg2rad(-rot)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=np.float32)
        if use_view_rot:
            dx, dy, _ = cam_bbox_feat(bbox, feat_cam, img_shape, do_flip, 0.0)        # tam bbox (da lat), chua xoay aug
            R = np.dot(R, view_rot(dx, dy))
        joint_cam = np.dot(h36m - root, R.T).astype(np.float32)
        mesh = np.dot(mesh_cam - root, R.T).astype(np.float32)
        pose = np.array(smpl_pose, dtype=np.float32).reshape(-1, 3).copy()
        root_rot, _ = cv2.Rodrigues(pose[0])
        pose[0] = cv2.Rodrigues(np.dot(R, root_rot))[0].reshape(3)

        jpose = None
        if jotr_pose_cache.enabled():
            # [§95] pose JOTR (root-relative, he camera goc, khong aug) -> lat (doi dau x + doi cap khop) -> cung R voi nhan
            assert tight_bbox is not None, 'jotr_pose_cache can tight_bbox'
            p = jotr_pose_cache.lookup(type(ds).__name__, img_path, tight_bbox)
            if p is None:
                jpose = np.zeros((17, 3), dtype=np.float32)
            else:
                p = np.asarray(p, dtype=np.float32).copy()
                if do_flip:
                    p[:, 0] *= -1.0
                    for a_, b_ in H36M_FLIP_PAIRS:
                        p[[a_, b_]] = p[[b_, a_]]
                jpose = np.dot(p - p[0:1], R.T).astype(np.float32)

        if mocap is not None:
            # [mocap_joint_gt] nhan khop = mocap (nhu JOTR): 3D root-relative (Pelvis) roi xoay aug cung R; khop thieu
            # (MuCo: Torso / Neck / Nose) valid = 0 -> toa do 0, khong tinh loss
            joint_valid = np.asarray(mocap['valid3d'], dtype=np.float32).reshape(17, 1)
            j3d = np.asarray(mocap['j3d'], dtype=np.float32).reshape(17, 3)
            j3d = (j3d - j3d[0:1]) * joint_valid
            joint_cam = np.dot(j3d, R.T).astype(np.float32)
            j2d = np.zeros((17, 3), dtype=np.float32)
            j2d[:, :2] = np.asarray(mocap['j2d'], dtype=np.float32).reshape(17, 2)
            trunc = np.asarray(mocap['trunc2d'], dtype=np.float32).reshape(17, 1)
            smpl_valid = float(mocap['smpl_valid'])

    param_valid = np.ones((ds.smpl.orig_joint_num, 3), dtype=np.float32)
    for name in NO_PARAM_JOINTS:
        param_valid[ds.joints_name.index(name)] = 0

    inputs = {'img': img,
              'joints': np.concatenate([xy, mask], axis=1).astype(np.float32),
              'joints_mask': mask.astype(np.float32),
              'cam_bbox': cam_bbox_feat(bbox, feat_cam, img_shape, do_flip, rot)}
    if jotr_pose_cache.enabled():
        if no_fit:
            raise ValueError('jotr_pose_cache chua ho tro keep_2d_only')
        inputs['jpose'] = jpose
    if cfg.MODEL.get('sf_lift_noise_h36m', False) or cfg.MODEL.get('sf_lift_noise_all', False):
        # [§100 / sflean_v2] 1 = mau Human36M, 0 = cac bo khac -> model phan biet xac suat them nhieu do sau lifter
        inputs['lnoise_flag'] = np.float32(1.0 if type(ds).__name__ == 'Human36M' else 0.0)
    if cfg.MODEL.get('jotr_pose_online', False):
        # [§95b] 1 = nhan 3D cua mau nay da xoay view_rot (MSCOCO / CrowdPose) -> model co the xoay pose JOTR theo
        inputs['vrot_flag'] = np.float32(1.0 if use_view_rot else 0.0)
    if cfg.MODEL.get('heatmap_30', False) or cfg.MODEL.get('jotr_pose_online', False):
        # [heatmap_30] 2D dau vao SMPL-30 (khung hm) cho heatmap backbone; wrapper chuan hoa ve [-1, 1]
        if in30 is None:
            raise ValueError('MODEL.heatmap_30 / jotr_pose_online can 2D dau vao SMPL-30 (in30) tu dataset')
        m30 = np.asarray(in30[1], dtype=np.float32).reshape(N_SMPL30, 1)
        inputs['joints30'] = (np.asarray(in30[0], dtype=np.float32).reshape(N_SMPL30, 2) * (m30 > 0)).astype(np.float32)
        inputs['joints30_mask'] = m30
    targets = {'orig_joint_img': j2d.astype(np.float32), 'orig_joint_cam': joint_cam, 'fit_joint_cam': joint_cam.copy(),
               'pose_param': pose.reshape(-1), 'shape_param': np.asarray(smpl_shape, dtype=np.float32),
               'smpl_mesh_cam': mesh}
    if xy_clean is not None:
        targets['joint_img_clean'] = np.asarray(xy_clean, dtype=np.float32).reshape(17, 2)
    dense = None
    if dense_vertex_ids() is not None and not no_fit:
        # Nhan 2D day (cfg.DATASET.dense2d_vertex_file): dinh mesh GT co dinh chieu vao crop, cung camera voi GT 2D
        dense = project_dense(mesh_cam, proj_cam, img2bb_trans)
        targets['dense_img'] = dense[0]
    if cfg.DATASET.get('debug_mesh2d', False) and not no_fit:        # chi de ve kiem tra (vis_dense2d)
        targets['mesh_img'] = project_points(mesh_cam, proj_cam, img2bb_trans)[0]
    meta = {'img_path': img_path, 'img2bb_trans': img2bb_trans.astype(np.float32),
            'orig_joint_valid': joint_valid.copy(), 'orig_joint_trunc': trunc,
            'fit_param_valid': param_valid.reshape(-1), 'fit_joint_trunc': joint_valid.copy(),
            'is_valid_fit': 0.0 if no_fit else 1.0, 'is_3D': 0.0 if (sup_on and not is_3d) else 1.0}
    if cfg.DATASET.get('mocap_joint_gt', False) or cfg.DATASET.get('keep_2d_only', False):
        # [§92] 1 = nhan SMPL (pose / shape / mesh) tin duoc; 0 = fit lech mocap > 25 mm hoac khong co fit
        meta['smpl_valid'] = smpl_valid
    if cfg.TRAIN.get('sup2d_hand_label', False):
        # [sup2d_hand_label] nhan tay SMPL-30; mau mocap (H36M / MuCo) dien 0, trunc 0 -> khong tinh loss
        if hand30 is None:
            if not is_3d:
                raise ValueError('sup2d_hand_label: mau pseudo-GT (MSCOCO / CrowdPose) thieu nhan tay hand30')
            hand30 = np.zeros((N_SMPL30, 2), dtype=np.float32)
            hand30_trunc = np.zeros((N_SMPL30, 1), dtype=np.float32)
        targets['hand30_img'] = np.asarray(hand30, dtype=np.float32).reshape(N_SMPL30, 2)
        meta['hand30_trunc'] = np.asarray(hand30_trunc, dtype=np.float32).reshape(N_SMPL30, 1)
        if cfg.TRAIN.get('sup2d_aux_hand', False):
            # [sup2d_aux_hand] nhan 2D sach H36M-17 cho v9_reproj / JRE-r2D:
            #   - MSCOCO / CrowdPose (not is_3d): nhan cham tay doi sang H36M-17
            #   - Human36M / MuCo (is_3d): dung luon j2d / trunc (nhan mocap)
            if hand17 is None:
                if not is_3d:
                    raise ValueError('sup2d_aux_hand: mau pseudo-GT (MSCOCO / CrowdPose) thieu nhan tay hand17')
                hand17 = j2d[:, :2]
                hand17_trunc = trunc
            targets['hand17_img'] = np.asarray(hand17, dtype=np.float32).reshape(17, 2)
            meta['hand17_trunc'] = np.asarray(hand17_trunc, dtype=np.float32).reshape(17, 1)
    if dense is not None:
        meta['dense_trunc'] = dense[1]
    return inputs, targets, meta


def keep_unified(datalist, name, param_key='smpl_param', require_halpe=True):
    """fusekin_unified: chi giu mau co SMPL (pseudo-)GT (Teacher can GT 3D cho moi mau) va Halpe-26
    (require_halpe=False khi 2D = GT + PoseFix kieu JOTR, khong can Halpe)."""
    out = [d for d in datalist if d.get(param_key) is not None and
           (not require_halpe or d.get('halpe_h36m') is not None)]
    print(f'[{name} fusekin_unified] giu {len(out)} / {len(datalist)} mau (co SMPL' +
          (' + Halpe-26)' if require_halpe else ', 2D = GT + PoseFix)'))
    return out
