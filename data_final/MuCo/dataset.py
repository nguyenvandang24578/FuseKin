import os
import os.path as osp
import numpy as np
import torch
import cv2
import random
import json
import math
import copy
import pickle
import transforms3d
from pycocotools.coco import COCO
from core.config import cfg
import lmdb
from utils.posefix import replace_joint_img
from utils.cam_bbox import cam_bbox_feat
from utils.fusekin_sample import fusekin_train_sample, keep_unified
from utils.smpl import SMPL
from utils.preprocessing import load_img, get_bbox, process_bbox, generate_patch_image, augmentation, compute_iou, load_img_from_lmdb, augmentation_noimg
from utils.transforms import world2cam, cam2pixel, pixel2cam, rigid_align, transform_joint_to_other_db
from utils.h36m_adapter import halpe26_to_human36m
from utils.lift_pseudo3d import gt_mask_halpe
# from utils.vis import vis_keypoints, vis_mesh, save_obj, vis_keypoints_with_skeleton, vis_bbox
import transforms3d


class MuCo(torch.utils.data.Dataset):
    def __init__(self, transform, data_split):
        print('='*20, 'MuCo', '='*20)
        self.transform = transform
        self.data_split = data_split
        self.img_dir = osp.join(cfg.DATASET.jotr_data_root, 'MuCo')
        self.annot_path = osp.join(cfg.DATASET.jotr_data_root, 'MuCo', 'MuCo-3DHP.json')
        self.smpl_param_path = osp.join(cfg.DATASET.jotr_data_root, 'MuCo', 'smpl_param.json')
        self.fitting_thr = 25 # milimeter

        # COCO joint set
        self.coco_joint_num = 17  # original: 17
        self.coco_joints_name = ('Nose', 'L_Eye', 'R_Eye', 'L_Ear', 'R_Ear', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle')

        # MuCo joint set
        self.muco_joint_num = 21
        self.muco_joints_name = ('Head_top', 'Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip', 'L_Knee', 'L_Ankle', 'Pelvis', 'Spine', 'Head', 'R_Hand', 'L_Hand', 'R_Toe', 'L_Toe')
        self.muco_flip_pairs = ( (2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13), (17, 18), (19, 20) )
        self.muco_skeleton = ( (0, 16), (16, 1), (1, 15), (15, 14), (14, 8), (14, 11), (8, 9), (9, 10), (10, 19), (11, 12), (12, 13), (13, 20), (1, 2), (2, 3), (3, 4), (4, 17), (1, 5), (5, 6), (6, 7), (7, 18) )
        self.muco_root_joint_idx = self.muco_joints_name.index('Pelvis')
        self.muco_coco_common_jidx = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)

        # H36M joint set
        self.h36m_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy')) # use h36m joint regrssor (only use subset from original muco joint set)
        self.h36m_flip_pairs = ( (1, 4), (2, 5), (3, 6), (14, 11), (15, 12), (16, 13) )
        self.h36m_joints_name = ('Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip', 'L_Knee', 'L_Ankle', 'Torso', 'Neck', 'Nose', 'Head_top', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'R_Shoulder', 'R_Elbow', 'R_Wrist')
        self.h36m_root_joint_idx = self.h36m_joints_name.index('Pelvis')
        # Ten MuCo doi sang ten H36M-17 tuong ung (dung khi cfg.DATASET.lift_only).
        # Quy uoc MPI-INF-3DHP 17 khop <-> H36M: Thorax ~ Neck, Spine ~ Torso, Head ~ Nose (khop dau H36M).
        _muco2h36m_alias = {'Thorax': 'Neck', 'Spine': 'Torso', 'Head': 'Nose'}
        self.muco_joints_name_h36m_alias = tuple(_muco2h36m_alias.get(n, n) for n in self.muco_joints_name)

        # SMPL joint set
        self.smpl = SMPL()
        self.face = self.smpl.face
        self.joint_regressor = self.smpl.joint_regressor
        self.vertex_num = self.smpl.vertex_num
        self.joint_num = self.smpl.joint_num
        self.joints_name = self.smpl.joints_name
        self.flip_pairs = self.smpl.flip_pairs
        self.skeleton = self.smpl.skeleton
        self.root_joint_idx = self.smpl.root_joint_idx
        self.face_kps_vertex = self.smpl.face_kps_vertex

        # Nguon 2D dau vao (cfg.DATASET.muco_2d_source):
        #   'gt_posefix' (mac dinh, giong JOTR): GT 2D + nhieu PoseFix
        #   'halpe26'   : RTMPose Halpe-26 tu tools/extract_halpe26_muco.py, bo PoseFix
        self.muco_2d_source = cfg.DATASET.get('muco_2d_source', 'gt_posefix')
        if self.muco_2d_source not in ('gt_posefix', 'halpe26'):
            raise ValueError(f"cfg.DATASET.muco_2d_source khong hop le: {self.muco_2d_source}")
        self.halpe26_conf_thr = cfg.DATASET.halpe26_conf_thr
        self.datalist = self.load_data()
        if cfg.DATASET.fusekin_unified and self.data_split == 'train' and not cfg.DATASET.lift_only:
            # halpe26: 2D Halpe (cu); gt_posefix: 2D = GT + PoseFix GIONG JOTR (_jotr_posefix_input)
            self.datalist = keep_unified(self.datalist, 'MuCo', require_halpe=(self.muco_2d_source == 'halpe26'))
        print("muco data len: ", len(self.datalist))

    def load_data(self):
        if self.data_split == 'train':
            db = COCO(self.annot_path)
            with open(self.smpl_param_path) as f:
                smpl_params = json.load(f)
        else:
            print('Unknown data subset')
            assert 0
        
        halpe_index, halpe_kpts, n_halpe_missing = None, None, 0
        if self.muco_2d_source == 'halpe26':
            halpe_dir = cfg.DATASET.get('muco_halpe26_dir', '') or osp.join(cfg.DATASET.jotr_data_root, 'MuCo')
            halpe_path = osp.join(halpe_dir, f'MuCo_{self.data_split}_halpe26.npz')
            if not osp.isfile(halpe_path):
                raise FileNotFoundError(f"{halpe_path} khong ton tai. Chay tools/extract_halpe26_muco.py")
            hz = np.load(halpe_path)
            halpe_kpts = hz['kpts']
            halpe_index = {int(a): i for i, a in enumerate(hz['ann_id'])}
            print(f"Load Halpe-26 input: {halpe_path} ({len(halpe_index)} nguoi)")

        datalist = []
        for iid in db.imgs.keys():
            img = db.imgs[iid]
            img_id = img["id"]
            img_width, img_height = img['width'], img['height']
            imgname = img['file_name']
            img_path = osp.join(self.img_dir, imgname)
            focal = img["f"]
            princpt = img["c"]
            cam_param = {'focal': focal, 'princpt': princpt}

            # crop the closest person to the camera
            ann_ids = db.getAnnIds(img_id)
            anns = db.loadAnns(ann_ids)

            root_depths = [ann['keypoints_cam'][self.muco_root_joint_idx][2] for ann in anns]
            closest_pid = root_depths.index(min(root_depths))
            pid_list = [closest_pid]
            for pid in pid_list:
                joint_cam = np.array(anns[pid]['keypoints_cam'])
                joint_img = np.array(anns[pid]['keypoints_img'])
                joint_img = np.concatenate([joint_img, joint_cam[:,2:]],1)
                joint_valid = np.ones((self.muco_joint_num,1))
                tight_bbox = np.array(anns[pid]['bbox'])

                # for swap
                num_overlap = 0
                near_joints = []
                other_persons = anns[:pid] + anns[pid+1:]
                for other in other_persons:
                    other_tight_bbox = np.array(other['bbox'])
                    iou = compute_iou(tight_bbox[None, :], other_tight_bbox[None, :])
                    if iou < 0.1:
                        continue
                    num_overlap += 1
                    other_joint = np.array(other['keypoints_img'])
                    other_joint = np.concatenate((other_joint, np.ones_like(other_joint[:, :1])), axis=1)
                    other_joint = transform_joint_to_other_db(other_joint, self.muco_joints_name, self.coco_joints_name)
                    near_joints.append(other_joint)
                if num_overlap == 0:
                    near_joints = []

                bbox = process_bbox(tight_bbox, img_width, img_height)
                if bbox is None: continue
                
                # check smpl parameter exist
                try:
                    smpl_param = smpl_params[str(ann_ids[pid])]
                except KeyError:
                    smpl_param = None

                halpe_h36m = None
                if halpe_index is not None:
                    hi = halpe_index.get(int(ann_ids[pid]))
                    if hi is None:
                        n_halpe_missing += 1   # anh khong doc duoc luc trich -> bo mau
                        continue
                    halpe_h36m = halpe26_to_human36m(halpe_kpts[hi])   # (17, 3) pixel anh goc + score

                datalist.append({
                    'img_path': img_path,
                    'img_shape': (img_height, img_width),
                    'bbox': bbox,
                    'tight_bbox': tight_bbox,
                    'joint_img': joint_img,
                    'joint_cam': joint_cam, 
                    'joint_valid': joint_valid,
                    'cam_param': cam_param,
                    'smpl_param': smpl_param,
                    'near_joints': near_joints,
                    'num_overlap': num_overlap,
                    'halpe_h36m': halpe_h36m
                })

        if n_halpe_missing:
            print(f"[MuCo] {n_halpe_missing} mau khong co Halpe-26 trong file npz -> bo qua")
        return datalist

    def _jotr_posefix_input(self, data, do_flip, img_shape, img2bb_trans, return_clean=False):
        """2D dau vao + mask GIONG HET nhanh train JOTR (dataloader/MuCo.py): lat, affine, near_joints (score 1,
        khong lat), trunc 3D tu GT, PoseFix tren 12 khop chung COCO. Doi sang H36M-17 theo ten (jotr_strict: ten goc
        MuCo nhu JOTR; khong: alias Thorax->Neck...). Tra ve xy (17, 2) khung hm, mask (17, 1). Dung cho fusekin_unified.
        return_clean=True (Refiner 2D, cfg.DATASET.return_clean_2d): tra them xy_clean (17, 2) = GT 2D TRUOC PoseFix,
        cung khung hm / cung phep doi ten khop voi xy; khong goi them random -> xy, mask giong het."""
        muco_joint_img = data['joint_img']
        muco_joint_valid = data['joint_valid']
        if do_flip:
            muco_joint_img[:,0] = img_shape[1] - 1 - muco_joint_img[:,0]
            for pair in self.muco_flip_pairs:
                muco_joint_img[pair[0],:], muco_joint_img[pair[1],:] = muco_joint_img[pair[1],:].copy(), muco_joint_img[pair[0],:].copy()
                muco_joint_valid[pair[0],:], muco_joint_valid[pair[1],:] = muco_joint_valid[pair[1],:].copy(), muco_joint_valid[pair[0],:].copy()
        muco_joint_img_xy1 = np.concatenate((muco_joint_img[:,:2], np.ones_like(muco_joint_img[:,:1])),1)
        muco_joint_img[:,:2] = np.dot(img2bb_trans, muco_joint_img_xy1.transpose(1,0)).transpose(1,0)
        if len(data['near_joints']) > 0:
            near_joint_list = []
            for nj in data['near_joints']:
                near_joint = np.ones((self.coco_joint_num, 3), dtype=np.float32)
                nj_xy1 = np.concatenate((nj[:, :2], np.ones_like(nj[:, :1])), axis=1)
                near_joint[:, :2] = np.dot(img2bb_trans, nj_xy1.transpose(1,0)).transpose(1,0)
                near_joint_list.append(near_joint)
            near_joints = np.asarray(near_joint_list, dtype=np.float32)
        else:
            near_joints = np.zeros((1, self.coco_joint_num, 3), dtype=np.float32)
        input_muco_joint_img = muco_joint_img.copy()
        muco_joint_img[:,0] = muco_joint_img[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        muco_joint_img[:,1] = muco_joint_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
        muco_joint_img[:,2] = muco_joint_img[:,2] - muco_joint_img[self.muco_root_joint_idx][2] # root-relative
        muco_joint_img[:,2] = (muco_joint_img[:,2] / (cfg.bbox_3d_size * 1000 / 2) + 1)/2. * cfg.output_hm_shape[0]
        muco_joint_trunc = muco_joint_valid * ((muco_joint_img[:,0] >= 0) * (muco_joint_img[:,0] < cfg.output_hm_shape[2]) * \
                    (muco_joint_img[:,1] >= 0) * (muco_joint_img[:,1] < cfg.output_hm_shape[1]) * \
                    (muco_joint_img[:,2] >= 0) * (muco_joint_img[:,2] < cfg.output_hm_shape[0])).reshape(-1,1).astype(np.float32)
        # apply PoseFix
        input_muco_joint_img[:, 2] = 1 # joint valid
        tmp_joint_img = transform_joint_to_other_db(input_muco_joint_img, self.muco_joints_name, self.coco_joints_name)
        tmp_joint_img = replace_joint_img(tmp_joint_img, data['tight_bbox'], near_joints, data['num_overlap'], img2bb_trans)
        tmp_joint_img = transform_joint_to_other_db(tmp_joint_img, self.coco_joints_name, self.muco_joints_name)
        input_muco_joint_img[self.muco_coco_common_jidx, :2] = tmp_joint_img[self.muco_coco_common_jidx, :2]
        input_muco_joint_img[:, 0] = input_muco_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        input_muco_joint_img[:, 1] = input_muco_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
        names = self.muco_joints_name if cfg.DATASET.get('jotr_strict', False) else self.muco_joints_name_h36m_alias
        xy = transform_joint_to_other_db(input_muco_joint_img, names, self.h36m_joints_name)[:, :2]
        mask = transform_joint_to_other_db(muco_joint_trunc, names, self.h36m_joints_name)
        if cfg.DATASET.get('mocap_joint_gt', False):
            # [§92] 2D mocap sach (khung hm, da lat) doi ten H36M-17 nhu 2D dau vao (jotr_strict: ten goc MuCo nhu JOTR)
            data['_mocap2d'] = (transform_joint_to_other_db(muco_joint_img, names, self.h36m_joints_name)[:, :2].astype(np.float32),
                                mask.astype(np.float32).copy())
            data['_mocap_names'] = names
        if cfg.MODEL.get('heatmap_30', False) or cfg.MODEL.get('jotr_pose_online', False):   # [§95b] JOTR online can 2D SMPL-30
            # [§92] 2D dau vao (sau PoseFix) doi ten SMPL-30 theo ten goc MuCo nhu JOTR dataloader/MuCo.py
            data['_in30'] = (transform_joint_to_other_db(input_muco_joint_img[:, :2], self.muco_joints_name, self.joints_name),
                             transform_joint_to_other_db(muco_joint_trunc, self.muco_joints_name, self.joints_name))
        if return_clean:
            # GT 2D sach (khung hm), cung phep doi ten khop voi xy -> cung dinh nghia khop
            clean = transform_joint_to_other_db(muco_joint_img, names, self.h36m_joints_name)[:, :2]
            return xy.astype(np.float32), mask.astype(np.float32), clean.astype(np.float32)
        return xy.astype(np.float32), mask.astype(np.float32)

    def _mocap_label(self, data, mesh_mm, do_flip):
        """[§92 mocap_joint_gt] Nhan khop mocap MuCo -> H36M-17 nhu JOTR dataloader/MuCo.py: 3D root-relative (met), lat
        nhu anh (CHUA xoay aug), doi ten theo cung bang ten voi 2D dau vao; khop MuCo khong co (Torso / Neck / Nose khi
        jotr_strict) -> valid 0. smpl_valid = fit lech mocap <= fitting_thr (25 mm). mesh_mm: mesh fit (mm, da lat)."""
        if '_mocap2d' not in data:
            raise ValueError('mocap_joint_gt chi ho tro muco_2d_source gt_posefix')
        names = data['_mocap_names']
        j = (data['joint_cam'] - data['joint_cam'][self.muco_root_joint_idx, None, :]).astype(np.float32)
        if do_flip:
            j[:, 0] = -j[:, 0]
            for a, b in self.muco_flip_pairs:
                j[a], j[b] = j[b].copy(), j[a].copy()
        j3d = transform_joint_to_other_db(j, names, self.h36m_joints_name)
        valid = transform_joint_to_other_db(np.asarray(data['joint_valid'], dtype=np.float32).reshape(-1, 1),
                                            names, self.h36m_joints_name)               # da lat trong _jotr_posefix_input
        err = self.get_fitting_error(data['joint_cam'], mesh_mm, do_flip)
        j2d, trunc2d = data['_mocap2d']
        return {'j3d': j3d / 1000., 'valid3d': valid, 'j2d': j2d, 'trunc2d': trunc2d,
                'smpl_valid': float(err <= self.fitting_thr)}

    def _halpe_input(self, data, do_flip, img_shape, img2bb_trans):
        """Halpe-26 (da doi H36M-17, pixel anh goc) -> 2D dau vao khung output_hm_shape (giong Human36M._halpe_input).
        Tra ve xy (17, 2), mask (17, 1): score > halpe26_conf_thr va nam trong khung crop."""
        k = data['halpe_h36m'].copy()
        if do_flip:
            k[:, 0] = img_shape[1] - 1 - k[:, 0]
            for a, b in self.h36m_flip_pairs:
                k[a], k[b] = k[b].copy(), k[a].copy()
        xy1 = np.concatenate((k[:, :2], np.ones_like(k[:, :1])), 1)
        xy = np.dot(img2bb_trans, xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
        xy[:, 0] = xy[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        xy[:, 1] = xy[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
        inside = (xy[:, 0] >= 0) * (xy[:, 0] < cfg.output_hm_shape[2]) * (xy[:, 1] >= 0) * (xy[:, 1] < cfg.output_hm_shape[1])
        mask = ((k[:, 2] > self.halpe26_conf_thr) * inside).reshape(-1, 1).astype(np.float32)
        if cfg.DATASET.lift_soft_conf:
            # giu score lien tuc cho khop hop le (tin hieu che khuat cho lifter)
            mask = mask * np.clip(k[:, 2:3], 0.0, 1.0).astype(np.float32)
        mask = gt_mask_halpe(self, data, xy, mask, do_flip, img_shape, img2bb_trans)
        return xy.astype(np.float32), mask

    def get_smpl_coord(self, smpl_param, cam_param, do_flip, img_shape):
        pose, shape, trans = smpl_param['pose'], smpl_param['shape'], smpl_param['trans']
        smpl_pose = torch.FloatTensor(pose).view(1,-1); smpl_shape = torch.FloatTensor(shape).view(1,-1); # smpl parameters (pose: 72 dimension, shape: 10 dimension)
        smpl_trans = torch.FloatTensor(trans).view(1,3) # translation vector from smpl coordinate to muco world coordinate
       
        # flip smpl pose parameter (axis-angle)
        if do_flip:
            smpl_pose = smpl_pose.view(-1,3)
            for pair in self.flip_pairs:
                if pair[0] < len(smpl_pose) and pair[1] < len(smpl_pose): # face keypoints are already included in self.flip_pairs. However, they are not included in smpl_pose.
                    smpl_pose[pair[0], :], smpl_pose[pair[1], :] = smpl_pose[pair[1], :].clone(), smpl_pose[pair[0], :].clone()
            smpl_pose[:,1:3] *= -1; # multiply -1 to y and z axis of axis-angle
            smpl_pose = smpl_pose.view(1,-1)
        
        # get mesh and joint coordinates
        smpl_mesh_coord, smpl_joint_coord = self.smpl.layer['neutral'](smpl_pose, smpl_shape, smpl_trans)
       
        # incorporate face keypoints
        smpl_mesh_coord = smpl_mesh_coord.numpy().astype(np.float32).reshape(-1,3); 
        # smpl_joint_coord = smpl_joint_coord.numpy().astype(np.float32).reshape(-1,3)
        # smpl_face_kps_coord = smpl_mesh_coord[self.face_kps_vertex,:].reshape(-1,3)
        # smpl_joint_coord = np.concatenate((smpl_joint_coord, smpl_face_kps_coord))
        smpl_joint_coord = np.dot(self.joint_regressor, smpl_mesh_coord)

        # flip translation
        if do_flip: # avg of old and new root joint should be image center.
            focal, princpt = cam_param['focal'], cam_param['princpt']
            flip_trans_x = 2 * (((img_shape[1] - 1)/2. - princpt[0]) / focal[0] * (smpl_joint_coord[self.root_joint_idx,2] * 1000)) / 1000 - 2 * smpl_joint_coord[self.root_joint_idx][0]
            smpl_mesh_coord[:,0] += flip_trans_x
            smpl_joint_coord[:,0] += flip_trans_x

        # change to mean shape if beta is too far from it
        smpl_shape[(smpl_shape.abs() > 3).any(dim=1)] = 0.

        # meter -> milimeter
        smpl_mesh_coord *= 1000; smpl_joint_coord *= 1000;
        return smpl_mesh_coord, smpl_joint_coord, smpl_pose[0].numpy(), smpl_shape[0].numpy()

    def get_fitting_error(self, muco_joint, smpl_mesh, do_flip):
        muco_joint = muco_joint.copy()
        muco_joint = muco_joint - muco_joint[self.muco_root_joint_idx,None,:] # root-relative
        if do_flip:
            muco_joint[:,0] = -muco_joint[:,0]
            for pair in self.muco_flip_pairs:
                muco_joint[pair[0],:] , muco_joint[pair[1],:] = muco_joint[pair[1],:].copy(), muco_joint[pair[0],:].copy()
        muco_joint_valid = np.ones((self.muco_joint_num,3), dtype=np.float32)
      
        # transform to h36m joint set
        h36m_joint = transform_joint_to_other_db(muco_joint, self.muco_joints_name, self.h36m_joints_name)
        h36m_joint_valid = transform_joint_to_other_db(muco_joint_valid, self.muco_joints_name, self.h36m_joints_name)
        h36m_joint = h36m_joint[h36m_joint_valid==1].reshape(-1,3)

        h36m_from_smpl = np.dot(self.h36m_joint_regressor, smpl_mesh)
        h36m_from_smpl = h36m_from_smpl[h36m_joint_valid==1].reshape(-1,3)
        h36m_from_smpl = h36m_from_smpl - np.mean(h36m_from_smpl,0)[None,:] + np.mean(h36m_joint,0)[None,:] # translation alignment
        error = np.sqrt(np.sum((h36m_joint - h36m_from_smpl)**2,1)).mean()
        return error

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        # if not hasattr(self, 'aug_lmdb'):
        #     aug_db_path = osp.join(cfg.root_dir, 'data', 'MuCo', 'data', 'augmented_set_lmdb', 'augmented_set_lmdb.lmdb')
        #     aug_env = lmdb.open(aug_db_path,
        #                     subdir=os.path.isdir(aug_db_path),
        #                     readonly=True, lock=False,
        #                     readahead=False, meminit=False)
        #     self.aug_lmdb = aug_env.begin(write=False)
        #     unaug_db_path = osp.join(cfg.root_dir, 'data', 'MuCo', 'data', 'unaugmented_set_lmdb', 'unaugmented_set_lmdb.lmdb')
        #     unaug_env = lmdb.open(unaug_db_path,
        #                     subdir=os.path.isdir(unaug_db_path),
        #                     readonly=True, lock=False,
        #                     readahead=False, meminit=False)
        #     self.unaug_lmdb = unaug_env.begin(write=False)
        data = copy.deepcopy(self.datalist[idx])
        data['gt2d_px'] = np.asarray(data['joint_img'])[:, :2].copy()   # GT 2D goc cho halpe_gt_mask_thr
        img_path, img_shape, bbox, smpl_param, cam_param = data['img_path'], data['img_shape'], data['bbox'], data['smpl_param'], data['cam_param']
        if cfg.update_bbox:
            height, width = img_shape
            bbox = process_bbox(data['tight_bbox'], width, height)
        # img
        # is_aug = img_path.split('/')[-3] 
        # if is_aug == 'augmented_set':
        #     img = load_img_from_lmdb(img_path, self.aug_lmdb)
        # elif is_aug == 'unaugmented_set':
        #     img = load_img_from_lmdb(img_path, self.unaug_lmdb)
        # else:
        #     raise NotImplementedError('Unknown dataset: {}'.format(is_aug))
        lift_only = cfg.DATASET.lift_only
        if lift_only:
            # Che do lifter: khong doc anh, chi can phep bien doi affine de dua 2D vao khung crop
            img2bb_trans, bb2img_trans, rot, do_flip = augmentation_noimg(bbox, self.data_split, img_shape)
            img = torch.zeros(1)
        else:
            img = load_img(img_path)
            img, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, self.data_split)
            img = self.transform(img.astype(np.float32))/255.
        if cfg.DATASET.fusekin_unified and self.data_split == 'train' and not lift_only:
            # Mau FuseKin thong nhat (giong 3DPW train): 2D Halpe hoac GT + PoseFix (JOTR), GT 3D / mesh tu SMPL
            xy_clean = None   # Refiner 2D: GT 2D truoc PoseFix (cfg.DATASET.return_clean_2d)
            if cfg.DATASET.get('return_clean_2d', False) and not (self.muco_2d_source == 'gt_posefix'):
                raise ValueError('return_clean_2d chi ho tro nguon 2D gt_posefix')
            if self.muco_2d_source == 'gt_posefix':
                if cfg.DATASET.get('return_clean_2d', False):
                    xy, mask, xy_clean = self._jotr_posefix_input(data, do_flip, img_shape, img2bb_trans,
                                                                  return_clean=True)
                else:
                    xy, mask = self._jotr_posefix_input(data, do_flip, img_shape, img2bb_trans)
            else:
                xy, mask = self._halpe_input(data, do_flip, img_shape, img2bb_trans)
            mesh, _, pose, shape = self.get_smpl_coord(smpl_param, cam_param, do_flip, img_shape)
            mocap = None
            if cfg.DATASET.get('mocap_joint_gt', False):
                mocap = self._mocap_label(data, mesh, do_flip)             # [§92] nhan khop mocap + smpl_valid
            return fusekin_train_sample(self, img, img2bb_trans, rot, do_flip, bbox, img_shape, img_path,
                                        xy, mask, mesh / 1000., pose, shape, cam_param, cam_param,
                                        xy_clean=xy_clean, mocap=mocap, in30=data.get('_in30'),
                                        tight_bbox=data['tight_bbox'])

        # muco gt
        muco_joint_img = data['joint_img']
        muco_joint_cam = data['joint_cam']
        muco_joint_cam = muco_joint_cam - muco_joint_cam[self.muco_root_joint_idx,None,:] # root-relative
        muco_joint_valid = data['joint_valid']
        if do_flip:
            muco_joint_img[:,0] = img_shape[1] - 1 - muco_joint_img[:,0]
            muco_joint_cam[:,0] = -muco_joint_cam[:,0]
            for pair in self.muco_flip_pairs:
                muco_joint_img[pair[0],:], muco_joint_img[pair[1],:] = muco_joint_img[pair[1],:].copy(), muco_joint_img[pair[0],:].copy()
                muco_joint_cam[pair[0],:], muco_joint_cam[pair[1],:] = muco_joint_cam[pair[1],:].copy(), muco_joint_cam[pair[0],:].copy()
                muco_joint_valid[pair[0],:], muco_joint_valid[pair[1],:] = muco_joint_valid[pair[1],:].copy(), muco_joint_valid[pair[0],:].copy()

        muco_joint_img_xy1 = np.concatenate((muco_joint_img[:,:2], np.ones_like(muco_joint_img[:,:1])),1)
        muco_joint_img[:,:2] = np.dot(img2bb_trans, muco_joint_img_xy1.transpose(1,0)).transpose(1,0)
        # for swap
        if len(data['near_joints']) > 0:
            near_joint_list = []
            for nj in data['near_joints']:
                near_joint = np.ones((self.coco_joint_num, 3), dtype=np.float32)
                nj_xy1 = np.concatenate((nj[:, :2], np.ones_like(nj[:, :1])), axis=1)
                near_joint[:, :2] = np.dot(img2bb_trans, nj_xy1.transpose(1,0)).transpose(1,0)
                near_joint_list.append(near_joint)
            near_joints = np.asarray(near_joint_list, dtype=np.float32)
        else:
            near_joints = np.zeros((1, self.coco_joint_num, 3), dtype=np.float32)

        input_muco_joint_img = muco_joint_img.copy()
        muco_joint_img[:,0] = muco_joint_img[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        muco_joint_img[:,1] = muco_joint_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
        muco_joint_img[:,2] = muco_joint_img[:,2] - muco_joint_img[self.muco_root_joint_idx][2] # root-relative
        muco_joint_img[:,2] = (muco_joint_img[:,2] / (cfg.bbox_3d_size * 1000 / 2) + 1)/2. * cfg.output_hm_shape[0] # change cfg.bbox_3d_size from meter to milimeter

        # check truncation
        muco_joint_trunc = muco_joint_valid * ((muco_joint_img[:,0] >= 0) * (muco_joint_img[:,0] < cfg.output_hm_shape[2]) * \
                    (muco_joint_img[:,1] >= 0) * (muco_joint_img[:,1] < cfg.output_hm_shape[1]) * \
                    (muco_joint_img[:,2] >= 0) * (muco_joint_img[:,2] < cfg.output_hm_shape[0])).reshape(-1,1).astype(np.float32)

        # transform muco joints to target db joints
        # (lift_only: doi sang H36M-17 o cuoi ham, khong vong qua SMPL 29)
        if not lift_only:
            muco_joint_img = transform_joint_to_other_db(muco_joint_img, self.muco_joints_name, self.joints_name)
            muco_joint_cam = transform_joint_to_other_db(muco_joint_cam, self.muco_joints_name, self.joints_name)
            muco_joint_valid = transform_joint_to_other_db(muco_joint_valid, self.muco_joints_name, self.joints_name)
            muco_joint_trunc = transform_joint_to_other_db(muco_joint_trunc, self.muco_joints_name, self.joints_name)

        halpe_in = None   # (17, 3) H36M-17 khung hm [x, y, mask] khi muco_2d_source = halpe26
        if self.muco_2d_source == 'halpe26':
            # 2D dau vao = Halpe-26 (lat + affine nhu GT), KHONG them PoseFix
            in_xy, in_mask = self._halpe_input(data, do_flip, img_shape, img2bb_trans)
            halpe_in = np.concatenate([in_xy, in_mask], axis=1).astype(np.float32)
        else:
            # apply PoseFix
            input_muco_joint_img[:, 2] = 1 # joint valid
            tmp_joint_img = transform_joint_to_other_db(input_muco_joint_img, self.muco_joints_name, self.coco_joints_name)
            tmp_joint_img = replace_joint_img(tmp_joint_img, data['tight_bbox'], near_joints, data['num_overlap'], img2bb_trans)
            tmp_joint_img = transform_joint_to_other_db(tmp_joint_img, self.coco_joints_name, self.muco_joints_name)
            input_muco_joint_img[self.muco_coco_common_jidx, :2] = tmp_joint_img[self.muco_coco_common_jidx, :2]
            """
            # debug PoseFix result
            newimg = vis_keypoints_with_skeleton(img.numpy().transpose(1, 2, 0), input_muco_joint_img.T, self.muco_skeleton)
            cv2.imshow(f'{img_path}', newimg)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            """
            input_muco_joint_img[:, 0] = input_muco_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            input_muco_joint_img[:, 1] = input_muco_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        if lift_only:
            # Chi tra du lieu lifter can, tat ca o H36M-17. Bo qua SMPL (rat ton thoi gian).
            rot_aug_mat = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0],
            [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0],
            [0, 0, 1]], dtype=np.float32)
            muco_joint_cam = np.dot(rot_aug_mat, muco_joint_cam.transpose(1,0)).transpose(1,0) / 1000 # milimeter to meter
            src_names = self.muco_joints_name_h36m_alias
            if halpe_in is not None:
                h36m_input, h36m_in_mask = halpe_in, halpe_in[:, 2:3]
            elif cfg.DATASET.get('jotr_strict', False):
                # GIONG JOTR: dau vao MuCo -> SMPL-30 -> H36M-17 theo TEN GOC (khong alias) -> Neck / Torso / Nose mask 0
                h36m_input = transform_joint_to_other_db(input_muco_joint_img, self.muco_joints_name, self.h36m_joints_name)
                h36m_in_mask = transform_joint_to_other_db(muco_joint_trunc, self.muco_joints_name, self.h36m_joints_name)
            else:
                h36m_input = transform_joint_to_other_db(input_muco_joint_img, src_names, self.h36m_joints_name)
                h36m_in_mask = None   # = h36m_trunc (GT) ben duoi
            h36m_img = transform_joint_to_other_db(muco_joint_img, src_names, self.h36m_joints_name)
            h36m_cam = transform_joint_to_other_db(muco_joint_cam, src_names, self.h36m_joints_name)
            h36m_valid = transform_joint_to_other_db(muco_joint_valid, src_names, self.h36m_joints_name)
            h36m_trunc = transform_joint_to_other_db(muco_joint_trunc, src_names, self.h36m_joints_name)
            if h36m_in_mask is None:
                h36m_in_mask = h36m_trunc
            inputs = {'img': img, 'joints': h36m_input[:, :2].astype(np.float32), 'joints_mask': h36m_in_mask.astype(np.float32)}
            # vi tri bbox so voi camera (CLIFF) -> lifter biet goc nhin cua camera toi nguoi
            inputs['cam_bbox'] = cam_bbox_feat(bbox, cam_param, img_shape, do_flip, rot)
            targets = {'orig_joint_img': h36m_img.astype(np.float32), 'orig_joint_cam': h36m_cam.astype(np.float32)}
            meta_info = {'orig_joint_valid': h36m_valid.astype(np.float32), 'orig_joint_trunc': h36m_trunc.astype(np.float32), 'is_3D': float(True),
                         'img_path': img_path, 'img2bb_trans': img2bb_trans.astype(np.float32)}  # de ve hinh
            return inputs, targets, meta_info

        if halpe_in is not None:
            input_muco_joint_img = transform_joint_to_other_db(halpe_in, self.h36m_joints_name, self.joints_name)
            input_mask = input_muco_joint_img[:, 2:3].copy()
        else:
            input_muco_joint_img = transform_joint_to_other_db(input_muco_joint_img, self.muco_joints_name, self.joints_name)
            input_mask = muco_joint_trunc

        if smpl_param is not None:
            # smpl coordinates
            smpl_mesh_cam, smpl_joint_cam, smpl_pose, smpl_shape = self.get_smpl_coord(smpl_param, cam_param, do_flip, img_shape)
            smpl_coord_cam = np.concatenate((smpl_mesh_cam, smpl_joint_cam))
            focal, princpt = cam_param['focal'], cam_param['princpt']
            smpl_coord_img = cam2pixel(smpl_coord_cam, focal, princpt)

            # affine transform x,y coordinates. root-relative depth
            smpl_coord_img_xy1 = np.concatenate((smpl_coord_img[:,:2], np.ones_like(smpl_coord_img[:,:1])),1)
            smpl_coord_img[:,:2] = np.dot(img2bb_trans, smpl_coord_img_xy1.transpose(1,0)).transpose(1,0)[:,:2]
            """
            # vis smpl
            newimg = vis_keypoints_with_skeleton(img.numpy().transpose(1, 2, 0), smpl_coord_img[6890:].T, self.skeleton)
            cv2.imshow(f'{img_path}', newimg)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            """
            smpl_coord_img[:,2] = smpl_coord_img[:,2] - smpl_coord_cam[self.vertex_num + self.root_joint_idx][2]
            smpl_coord_img[:,0] = smpl_coord_img[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            smpl_coord_img[:,1] = smpl_coord_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
            smpl_coord_img[:,2] = (smpl_coord_img[:,2] / (cfg.bbox_3d_size * 1000  / 2) + 1)/2. * cfg.output_hm_shape[0] # change cfg.bbox_3d_size from meter to milimeter

            # check truncation
            smpl_trunc = ((smpl_coord_img[:,0] >= 0) * (smpl_coord_img[:,0] < cfg.output_hm_shape[2]) * \
                        (smpl_coord_img[:,1] >= 0) * (smpl_coord_img[:,1] < cfg.output_hm_shape[1]) * \
                        (smpl_coord_img[:,2] >= 0) * (smpl_coord_img[:,2] < cfg.output_hm_shape[0])).reshape(-1,1).astype(np.float32)
            
            # split mesh and joint coordinates
            smpl_mesh_img = smpl_coord_img[:self.vertex_num]; smpl_joint_img = smpl_coord_img[self.vertex_num:];
            smpl_mesh_trunc = smpl_trunc[:self.vertex_num]; smpl_joint_trunc = smpl_trunc[self.vertex_num:];

            # if fitted mesh is too far from muco gt, discard it
            is_valid_fit = True
            error = self.get_fitting_error(data['joint_cam'], smpl_mesh_cam, do_flip)
            if error > self.fitting_thr:
                is_valid_fit = False
            
        else:
            smpl_joint_img = np.zeros((self.joint_num,3), dtype=np.float32) # dummy
            smpl_joint_cam = np.zeros((self.joint_num,3), dtype=np.float32) # dummy
            smpl_mesh_cam = np.zeros((self.vertex_num,3), dtype=np.float32) # dummy
            smpl_mesh_img = np.zeros((self.vertex_num,3), dtype=np.float32) # dummy
            smpl_pose = np.zeros((72), dtype=np.float32) # dummy
            smpl_shape = np.zeros((10), dtype=np.float32) # dummy
            smpl_joint_trunc = np.zeros((self.joint_num,1), dtype=np.float32) # dummy
            smpl_mesh_trunc = np.zeros((self.vertex_num,1), dtype=np.float32) # dummy
            is_valid_fit = False
        
        # 3D data rotation augmentation
        rot_aug_mat = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0], 
        [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0],
        [0, 0, 1]], dtype=np.float32)
        # muco coordinate
        muco_joint_cam = np.dot(rot_aug_mat, muco_joint_cam.transpose(1,0)).transpose(1,0) / 1000 # milimeter to meter
        # parameter
        smpl_pose = smpl_pose.reshape(-1,3)
        root_pose = smpl_pose[self.root_joint_idx,:]
        root_pose, _ = cv2.Rodrigues(root_pose)
        root_pose, _ = cv2.Rodrigues(np.dot(rot_aug_mat,root_pose))
        smpl_pose[self.root_joint_idx] = root_pose.reshape(3)
        smpl_pose = smpl_pose.reshape(-1)
        # smpl coordinate
        smpl_joint_cam = smpl_joint_cam - smpl_joint_cam[self.root_joint_idx,None] # root-relative
        smpl_joint_cam = np.dot(rot_aug_mat, smpl_joint_cam.transpose(1,0)).transpose(1,0) / 1000 # milimeter to meter

        # SMPL pose parameter validity
        smpl_param_valid = np.ones((self.smpl.orig_joint_num, 3), dtype=np.float32)
        for name in ('L_Ankle', 'R_Ankle', 'L_Toe', 'R_Toe', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand'):
            smpl_param_valid[self.joints_name.index(name)] = 0
        smpl_param_valid = smpl_param_valid.reshape(-1)

        inputs = {'img': img, 'joints': input_muco_joint_img[:, :2], 'joints_mask': input_mask}
        targets = {'orig_joint_img': muco_joint_img, 'fit_joint_img': smpl_joint_img, 'orig_joint_cam': muco_joint_cam, 'fit_joint_cam': smpl_joint_cam, 'pose_param': smpl_pose, 'shape_param': smpl_shape}
        meta_info = {'orig_joint_valid': muco_joint_valid, 'orig_joint_trunc': muco_joint_trunc, 'fit_param_valid': smpl_param_valid, 'fit_joint_trunc': smpl_joint_trunc, 'is_valid_fit': float(is_valid_fit), 'is_3D': float(True)}

        return inputs, targets, meta_info

