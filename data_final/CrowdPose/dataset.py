import cv2
import os
import os.path as osp
import numpy as np
from core.config import cfg
import copy
import json
import scipy.io as sio
import random
import math
import torch
import transforms3d
from pycocotools.coco import COCO
import lmdb
from utils.posefix import replace_joint_img
from utils.smpl import SMPL
from utils.preprocessing import load_img, process_bbox, augmentation, compute_iou, load_img_from_lmdb
# from utils.vis import vis_keypoints, vis_mesh, save_obj, vis_keypoints_with_skeleton
from utils.transforms import world2cam, cam2pixel, pixel2cam, transform_joint_to_other_db
from utils.lift_pseudo3d import lift_pseudo3d_sample, load_halpe_into_datalist, halpe_to_crop, gt_mask_halpe, keep_neuralannot
from utils.h36m_adapter import HUMAN36M_JOINTS
from utils.fusekin_sample import fusekin_train_sample
from utils.fit_err_filter import filter_by_fit_err
from utils.cam_bbox import est_cam


class CrowdPose(torch.utils.data.Dataset):
    def __init__(self, transform, data_split):
        print('='*20, 'CrowdPose', '='*20)
        self.transform = transform
        self.data_split = data_split
        self.img_path = osp.join(cfg.DATASET.jotr_data_root, 'CrowdPose', 'images')
        self.annot_path = osp.join(cfg.DATASET.jotr_data_root, 'CrowdPose', 'annotations')
        self.target_data_split = 'val'
        self.fitting_thr = 5.0  # pixel in cfg.output_hm_shape space

        # mscoco skeleton
        self.coco_joint_num = 18  # original: 17, manually added pelvis
        self.coco_joints_name = ('Nose', 'L_Eye', 'R_Eye', 'L_Ear', 'R_Ear', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle', 'Pelvis')
        self.coco_skeleton = ((1, 2), (0, 1), (0, 2), (2, 4), (1, 3), (6, 8), (8, 10), (5, 7), (7, 9), (12, 14), (14, 16), (11, 13), (13, 15), (5, 6), (11, 12))
        self.coco_flip_pairs = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
        self.coco_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO', 'J_regressor_coco_hip_smpl.npy'))
        # Cho lifter (cfg.DATASET.lift_only) + wrapper Human36M17Dataset: GT 3D H36M-17 tu mesh NeuralAnnot
        self.h36m_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy'))
        self.halpe26_conf_thr = cfg.DATASET.halpe26_conf_thr

        # crowdpose skeleton
        self.crowdpose_jonit_num = 14+1  # manually added pelvis
        self.crowdpose_joints_name = ('L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle', 'Head_top', 'Neck', 'Pelvis')
        self.crowdpose_skeleton = ((0,2), (0,13),  (1,3), (1,13), (2,4), (3,5), (6,14), (7,14), (6,8), (7,9), (8,10), (9,11), (12,13), (13,14) )
        if bool(cfg.DATASET.get('fix_crowdpose_flip', False)):
            # [fix_crowdpose_flip] 6 cap trai-phai chuan (sua bug chong chi so 1 va 6 cua JOTR goc)
            self.crowdpose_flip_pairs = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11))
            print('[CrowdPose] fix_crowdpose_flip=True -> dung 6 cap flip chuan ((0,1),(2,3),(4,5),(6,7),(8,9),(10,11))')
        else:
            self.crowdpose_flip_pairs = ((0, 1), (1, 2), (3, 4), (5, 6), (6, 7), (8, 9), (10, 11))
        self.crowdpose_coco_common_jidx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14)  # for posefix, exclude pelvis

        # smpl skeleton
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

        # Nguon 2D cua nhanh lifter: 'halpe26' (cu) | 'gt_posefix' (giong JOTR)
        self.crowdpose_2d_source = cfg.DATASET.get('crowdpose_2d_source', 'halpe26')
        if self.crowdpose_2d_source not in ('halpe26', 'gt_posefix'):
            raise ValueError(f"cfg.DATASET.crowdpose_2d_source khong hop le: {self.crowdpose_2d_source}")
        # gt_posefix dung cho ca lifter (lift_only) va Student / Teacher (fusekin_unified)
        self.jotr_posefix = (self.crowdpose_2d_source == 'gt_posefix' and (cfg.DATASET.lift_only or cfg.DATASET.fusekin_unified)
                             and self.data_split == 'train')

        self.datalist = self.load_data()
        if (cfg.DATASET.lift_only or cfg.DATASET.fusekin_unified) and self.data_split == 'train':
            if self.jotr_posefix:
                if cfg.DATASET.get('keep_2d_only', False) and cfg.DATASET.fusekin_unified and not cfg.DATASET.lift_only:
                    # [§92 keep_2d_only] giu ca nguoi KHONG co SMPL fit (chi loss 2D) nhu JOTR
                    n_fit = sum(d.get('neural_annot_result') is not None for d in self.datalist)
                    print(f'[CrowdPose keep_2d_only] giu {len(self.datalist)} nguoi ({n_fit} co SMPL fit, '
                          f'{len(self.datalist) - n_fit} chi co 2D)')
                else:
                    self.datalist = keep_neuralannot('CrowdPose', self.datalist, 'neural_annot_result')
            else:
                if cfg.DATASET.get('keep_2d_only', False) and cfg.DATASET.fusekin_unified and not cfg.DATASET.lift_only:
                    raise ValueError('keep_2d_only chi ho tro nguon 2D gt_posefix')
                # Lifter / FuseKin thong nhat: chi giu nguoi co NeuralAnnot + Halpe-26 (tools/extract_halpe26_coco.py --dataset crowdpose)
                self.datalist = load_halpe_into_datalist(self, 'CrowdPose', self.datalist, 'neural_annot_result', cfg.DATASET.jotr_data_root)
            # [fit_err_thr] bo nguoi co fit lech nhan 2D tay qua nguong (mac dinh tat)
            self.datalist = filter_by_fit_err('CrowdPose', self.datalist)
        print("crowdpose data len: ", len(self.datalist))

    def _jotr_posefix_input(self, data, do_flip, img_shape, img2bb_trans, return_clean=False, return_hand=False,
                            return_hand17=False):
        """2D dau vao + mask GIONG HET nhanh train cua JOTR (dataloader/CrowdPose.py __getitem__): lat, affine,
        near_joints (dang COCO, score = 1, KHONG lat - giong JOTR), trunc tu GT, PoseFix tren 13 khop chung COCO,
        chuan hoa khung hm. Doi sang H36M-17 theo TEN (= JOTR SMPL-30 -> H36M-17). Tra ve xy (17, 2), mask (17, 1).
        return_clean=True (Refiner 2D, cfg.DATASET.return_clean_2d): tra them xy_clean (17, 2) = GT 2D TRUOC PoseFix,
        cung khung hm / cung phep doi ten khop voi xy; khong goi them random -> xy, mask giong het."""
        crowdpose_joint_img = data['joint_img']
        crowdpose_joint_valid = data['joint_valid']
        if do_flip:
            crowdpose_joint_img[:, 0] = img_shape[1] - 1 - crowdpose_joint_img[:, 0]
            for pair in self.crowdpose_flip_pairs:
                crowdpose_joint_img[pair[0], :], crowdpose_joint_img[pair[1], :] = crowdpose_joint_img[pair[1], :].copy(), crowdpose_joint_img[pair[0], :].copy()
                crowdpose_joint_valid[pair[0], :], crowdpose_joint_valid[pair[1], :] = crowdpose_joint_valid[pair[1], :].copy(), crowdpose_joint_valid[pair[0], :].copy()

        crowdpose_joint_img_xy1 = np.concatenate((crowdpose_joint_img[:, :2], np.ones_like(crowdpose_joint_img[:, :1])), 1)
        crowdpose_joint_img[:, :2] = np.dot(img2bb_trans, crowdpose_joint_img_xy1.transpose(1, 0)).transpose(1, 0)
        # for swap
        if len(data['near_joints']) > 0:
            near_joint_list = []
            for nj in data['near_joints']:
                near_joint = np.ones((self.coco_joint_num, 3), dtype=np.float32)
                nj_xy1 = np.concatenate((nj[:, :2], np.ones_like(nj[:, :1])), axis=1)
                near_joint[:, :2] = np.dot(img2bb_trans, nj_xy1.transpose(1, 0)).transpose(1, 0)
                near_joint_list.append(near_joint)
            near_joints = np.asarray(near_joint_list, dtype=np.float32)
        else:
            near_joints = np.zeros((1, self.coco_joint_num, 3), dtype=np.float32)

        input_crowdpose_joint_img = crowdpose_joint_img.copy()
        crowdpose_joint_img[:, 0] = crowdpose_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        crowdpose_joint_img[:, 1] = crowdpose_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        # check truncation
        crowdpose_joint_trunc = crowdpose_joint_valid * ((crowdpose_joint_img[:, 0] >= 0) * (crowdpose_joint_img[:, 0] < cfg.output_hm_shape[2]) * (crowdpose_joint_img[:, 1] >= 0) * (crowdpose_joint_img[:, 1] < cfg.output_hm_shape[1])).reshape(
            -1, 1).astype(np.float32)

        # apply PoseFix
        tmp_joint_img = transform_joint_to_other_db(input_crowdpose_joint_img, self.crowdpose_joints_name, self.coco_joints_name)
        tmp_joint_img = replace_joint_img(tmp_joint_img, data['tight_bbox'], near_joints, data['num_overlap'], img2bb_trans)
        tmp_joint_img = transform_joint_to_other_db(tmp_joint_img, self.coco_joints_name, self.crowdpose_joints_name)
        input_crowdpose_joint_img[self.crowdpose_coco_common_jidx, :2] = tmp_joint_img[self.crowdpose_coco_common_jidx, :2]
        input_crowdpose_joint_img[:, 0] = input_crowdpose_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        input_crowdpose_joint_img[:, 1] = input_crowdpose_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        if cfg.MODEL.get('heatmap_30', False) or cfg.MODEL.get('jotr_pose_online', False):   # [§95b] JOTR online can 2D SMPL-30
            # [§92] 2D dau vao (sau PoseFix) doi ten SMPL-30 nhu JOTR
            data['_in30'] = (transform_joint_to_other_db(input_crowdpose_joint_img[:, :2], self.crowdpose_joints_name, self.joints_name),
                             transform_joint_to_other_db(crowdpose_joint_trunc, self.crowdpose_joints_name, self.joints_name))
        xy = transform_joint_to_other_db(input_crowdpose_joint_img, self.crowdpose_joints_name, HUMAN36M_JOINTS)[:, :2]
        mask = transform_joint_to_other_db(crowdpose_joint_trunc, self.crowdpose_joints_name, HUMAN36M_JOINTS)
        out = [xy.astype(np.float32), mask.astype(np.float32)]
        if return_clean:
            # GT 2D sach (khung hm), cung phep doi ten khop voi xy
            clean = transform_joint_to_other_db(crowdpose_joint_img, self.crowdpose_joints_name, HUMAN36M_JOINTS)[:, :2]
            out.append(clean.astype(np.float32))
        if return_hand:
            # [sup2d_hand_label] nhan tay (da lat, affine, khung hm, truoc PoseFix) doi ten sang SMPL-30 nhu JOTR
            hand30 = transform_joint_to_other_db(crowdpose_joint_img, self.crowdpose_joints_name, self.joints_name)[:, :2]
            hand30_trunc = transform_joint_to_other_db(crowdpose_joint_trunc, self.crowdpose_joints_name, self.joints_name)
            out += [hand30.astype(np.float32), hand30_trunc.astype(np.float32)]
        if return_hand17:
            # [sup2d_aux_hand] nhan tay (truoc PoseFix) doi ten sang H36M-17 cho v9_reproj / JRE-r2D
            hand17 = transform_joint_to_other_db(crowdpose_joint_img, self.crowdpose_joints_name, HUMAN36M_JOINTS)[:, :2]
            out += [hand17.astype(np.float32), mask.astype(np.float32).copy()]
        return tuple(out)

    def add_pelvis(self, joint_coord):
        lhip_idx = self.crowdpose_joints_name.index('L_Hip')
        rhip_idx = self.crowdpose_joints_name.index('R_Hip')
        pelvis = (joint_coord[lhip_idx, :] + joint_coord[rhip_idx, :]) * 0.5
        pelvis[2] = joint_coord[lhip_idx, 2] * joint_coord[rhip_idx, 2]  # joint_valid
        pelvis = pelvis.reshape(1, 3)
        joint_coord = np.concatenate((joint_coord, pelvis))
        return joint_coord

    def load_data(self):
        datalist = []
        
        if self.data_split == 'train':
            split_list = ['train'] if self.data_split == 'train' else [self.target_data_split]

            datalist = []
            for split in split_list:
                db = COCO(osp.join(self.annot_path, f'crowdpose_{split}.json'))
                # smpl parameter load
                with open(osp.join(self.annot_path, f'CrowdPose_{split}_SMPL_NeuralAnnot.json'), 'r') as f:
                    smpl_params = json.load(f)

                for iid in db.imgs.keys(): # 循环每张图
                    aids = db.getAnnIds([iid]) # 取出当前图的所有person 标注

                    tmplist = []
                    for aid in aids: # 对该图的每个标注循环
                        ann = db.anns[aid] 
                        img = db.loadImgs(ann['image_id'])[0] # 取出 img 的信息
                        img_path = osp.join(self.img_path, img['file_name'])
                        # bbox
                        if split != 'val':  # correct reversed img width,height info
                            width, height = img['height'], img['width']
                        else:
                            width, height = img['width'], img['height']

                        if sum(ann['keypoints']) == 0:
                            continue

                        # bbox
                        tight_bbox = np.array(ann['bbox']) # [x, y, w, h]
                        bbox = process_bbox(tight_bbox, width, height) # 比tight_bbox 大一点 [x, y, w, h]
                        if bbox is None: continue

                        # joint coordinates
                        joint_img = np.array(ann['keypoints'], dtype=np.float32).reshape(-1, 3) # 3D key point
                        joint_img = self.add_pelvis(joint_img)
                        joint_valid = (joint_img[:, 2].copy().reshape(-1, 1) > 0).astype(np.float32)
                        joint_img[:, 2] = joint_valid[:, 0]  # for posefix, only good for 2d datasets

                        # Khong loc theo fit_err (giong MSCOCO). Nguong cu 'fit_err > 5' bo 99.2% nguoi
                        # (fit_err train: p1=5.7, p50=13.9, p90=29.3, p99=54.8 -> don vi khong phai pixel heatmap).
                        # JOTR goc ('< 5 -> bo') cung giu ~99% nguoi.
                        if str(aid) in smpl_params:
                            smpl_param = smpl_params[str(aid)]
                            # jotr_strict: loc GIONG JOTR (dataloader/CrowdPose.py: fit_err < fitting_thr -> bo)
                            # [fit_err_thr > 0] bo qua quy tac nay (chay nguoc: bo fit TOT nhat, experiment.md 61b)
                            if (cfg.DATASET.get('jotr_strict', False) and float(cfg.DATASET.get('fit_err_thr', 0.0)) <= 0
                                    and smpl_param['fit_err'] < self.fitting_thr):
                                smpl_param = None
                        else:
                            smpl_param = None

                        tmplist.append({'ann_id': aid, 'img_path': img_path, 'img_shape': (height, width), 'bbox': bbox, 'tight_bbox': tight_bbox, 'joint_img': joint_img, 'joint_valid': joint_valid, 'neural_annot_result': smpl_param})

                    for i, person in enumerate(tmplist):
                        tight_bbox = person['tight_bbox']

                        # for swap
                        num_overlap = 0
                        near_joints = []
                        other_persons = tmplist[:i] + tmplist[i + 1:]
                        for other in other_persons:
                            other_bbox = other['tight_bbox']
                            iou = compute_iou(tight_bbox[None, :], other_bbox[None, :])
                            if iou < 0.1:
                                continue
                            num_overlap += 1
                            other_joint = transform_joint_to_other_db(other['joint_img'], self.crowdpose_joints_name, self.coco_joints_name)
                            near_joints.append(other_joint)

                        person['num_overlap'] = num_overlap
                        person['near_joints'] = near_joints

                    datalist.extend(tmplist)

        return datalist

    def get_smpl_coord(self, smpl_param, cam_param, do_flip, img_shape):
        pose, shape, trans = smpl_param['pose'], smpl_param['shape'], smpl_param['trans']
        smpl_pose = torch.FloatTensor(pose).view(1, -1);
        smpl_shape = torch.FloatTensor(shape).view(1, -1);  # smpl parameters (pose: 72 dimension, shape: 10 dimension)
        smpl_trans = torch.FloatTensor(trans).view(1, -1)  # translation vector

        # flip smpl pose parameter (axis-angle)
        if do_flip:
            smpl_pose = smpl_pose.view(-1, 3)
            for pair in self.flip_pairs:
                if pair[0] < len(smpl_pose) and pair[1] < len(smpl_pose):  # face keypoints are already included in self.flip_pairs. However, they are not included in smpl_pose.
                    smpl_pose[pair[0], :], smpl_pose[pair[1], :] = smpl_pose[pair[1], :].clone(), smpl_pose[pair[0], :].clone()
            smpl_pose[:, 1:3] *= -1;  # multiply -1 to y and z axis of axis-angle
            smpl_pose = smpl_pose.view(1, -1)

        # get mesh and joint coordinates
        smpl_mesh_coord, smpl_joint_coord = self.smpl.layer['neutral'](smpl_pose, smpl_shape, smpl_trans)

        # incorporate face keypoints
        smpl_mesh_coord = smpl_mesh_coord.numpy().astype(np.float32).reshape(-1, 3);
        # smpl_joint_coord = smpl_joint_coord.numpy().astype(np.float32).reshape(-1,3)
        # smpl_face_kps_coord = smpl_mesh_coord[self.face_kps_vertex,:].reshape(-1,3)
        # smpl_joint_coord = np.concatenate((smpl_joint_coord, smpl_face_kps_coord))
        smpl_joint_coord = np.dot(self.joint_regressor, smpl_mesh_coord)

        # flip translation
        if do_flip:  # avg of old and new root joint should be image center.
            focal, princpt = cam_param['focal'], cam_param['princpt']
            flip_trans_x = 2 * (((img_shape[1] - 1) / 2. - princpt[0]) / focal[0] * (smpl_joint_coord[self.root_joint_idx, 2])) - 2 * smpl_joint_coord[self.root_joint_idx][0]
            smpl_mesh_coord[:, 0] += flip_trans_x
            smpl_joint_coord[:, 0] += flip_trans_x

        # change to mean shape if beta is too far from it
        smpl_shape[(smpl_shape.abs() > 3).any(dim=1)] = 0.

        return smpl_mesh_coord, smpl_joint_coord, smpl_pose[0].numpy(), smpl_shape[0].numpy()

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        # if not hasattr(self, 'lmdb'):
        #     db_path = osp.join(cfg.root_dir, 'data/CrowdPose/CrowdPose_lmdb.lmdb')
        #     env = lmdb.open(db_path,
        #                     subdir=os.path.isdir(db_path),
        #                     readonly=True, lock=False,
        #                     readahead=False, meminit=False)
        #     self.lmdb = env.begin(write=False)
        data = copy.deepcopy(self.datalist[idx])
        data['gt2d_px'] = np.asarray(data['joint_img'])[:, :2].copy()   # GT 2D goc cho halpe_gt_mask_thr
        img_path, img_shape, bbox = data['img_path'], data['img_shape'], data['bbox']
        if cfg.update_bbox:
            height, width = img_shape
            bbox = process_bbox(data['tight_bbox'], width, height)
        if cfg.DATASET.lift_only and self.data_split == 'train':
            # Lifter: 2D Halpe + pseudo-GT 3D NeuralAnnot, khong doc anh
            data['bbox'] = bbox
            na = data['neural_annot_result']
            return lift_pseudo3d_sample(self, data, na['smpl_param'], na['cam_param'])

        # image load and affine transform
        img = load_img(img_path)
        # img = load_img_from_lmdb(img_path, self.lmdb)
        img, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, self.data_split)
        img = self.transform(img.astype(np.float32)) / 255.
        if cfg.DATASET.fusekin_unified and self.data_split == 'train':
            # Mau FuseKin thong nhat: 2D Halpe; pseudo-GT NeuralAnnot xoay tu camera ao sang camera uoc luong
            na = data['neural_annot_result']
            xy_clean = None   # Refiner 2D: GT 2D truoc PoseFix (cfg.DATASET.return_clean_2d)
            if cfg.DATASET.get('return_clean_2d', False) and not (self.jotr_posefix):
                raise ValueError('return_clean_2d chi ho tro nguon 2D gt_posefix')
            hand30 = hand30_trunc = None   # [sup2d_hand_label] nhan tay SMPL-30
            hand17 = hand17_trunc = None   # [sup2d_aux_hand] nhan tay H36M-17
            want_hand = bool(cfg.TRAIN.get('sup2d_hand_label', False))
            want_hand17 = want_hand and bool(cfg.TRAIN.get('sup2d_aux_hand', False))
            if self.jotr_posefix:
                want_clean = bool(cfg.DATASET.get('return_clean_2d', False))
                ret = list(self._jotr_posefix_input(data, do_flip, img_shape, img2bb_trans,
                                                    return_clean=want_clean, return_hand=want_hand,
                                                    return_hand17=want_hand17))   # GT + PoseFix (JOTR)
                xy, mask = ret.pop(0), ret.pop(0)
                if want_clean:
                    xy_clean = ret.pop(0)
                if want_hand:
                    hand30, hand30_trunc = ret.pop(0), ret.pop(0)
                if want_hand17:
                    hand17, hand17_trunc = ret.pop(0), ret.pop(0)
            else:
                if want_hand:
                    raise ValueError('sup2d_hand_label chi ho tro nguon 2D gt_posefix')
                xy, mask = halpe_to_crop(data['halpe_h36m'], do_flip, img_shape, img2bb_trans, self.halpe26_conf_thr)
                mask = gt_mask_halpe(self, data, xy, mask, do_flip, img_shape, img2bb_trans)
            if na is None:
                # [§92 keep_2d_only] nguoi chi co nhan 2D: khong co mesh / pose / shape -> chi loss 2D
                mesh = pose = shape = None
                proj_cam = None
            else:
                mesh, _, pose, shape = self.get_smpl_coord(na['smpl_param'], na['cam_param'], do_flip, img_shape)
                proj_cam = na['cam_param']
            return fusekin_train_sample(self, img, img2bb_trans, rot, do_flip, bbox, img_shape, img_path,
                                        xy, mask, mesh, pose, shape, proj_cam, est_cam(img_shape),
                                        use_view_rot=True,
                                        xy_clean=xy_clean,
                                        is_3d=False, hand30=hand30, hand30_trunc=hand30_trunc,
                                        hand17=hand17, hand17_trunc=hand17_trunc,
                                        in30=data.get('_in30'), tight_bbox=data['tight_bbox'])   # pseudo-GT

        if self.data_split == 'train':
            # coco gt
            crowdpose_joint_img = data['joint_img']
            crowdpose_joint_valid = data['joint_valid']
            if do_flip:
                crowdpose_joint_img[:, 0] = img_shape[1] - 1 - crowdpose_joint_img[:, 0]
                for pair in self.crowdpose_flip_pairs:
                    crowdpose_joint_img[pair[0], :], crowdpose_joint_img[pair[1], :] = crowdpose_joint_img[pair[1], :].copy(), crowdpose_joint_img[pair[0], :].copy()
                    crowdpose_joint_valid[pair[0], :], crowdpose_joint_valid[pair[1], :] = crowdpose_joint_valid[pair[1], :].copy(), crowdpose_joint_valid[pair[0], :].copy()

            crowdpose_joint_img_xy1 = np.concatenate((crowdpose_joint_img[:, :2], np.ones_like(crowdpose_joint_img[:, :1])), 1)
            crowdpose_joint_img[:, :2] = np.dot(img2bb_trans, crowdpose_joint_img_xy1.transpose(1, 0)).transpose(1, 0)
            # for swap
            if len(data['near_joints']) > 0:
                near_joint_list = []
                for nj in data['near_joints']:
                    near_joint = np.ones((self.coco_joint_num, 3), dtype=np.float32)
                    nj_xy1 = np.concatenate((nj[:, :2], np.ones_like(nj[:, :1])), axis=1)
                    near_joint[:, :2] = np.dot(img2bb_trans, nj_xy1.transpose(1, 0)).transpose(1, 0)
                    near_joint_list.append(near_joint)
                near_joints = np.asarray(near_joint_list, dtype=np.float32)
            else:
                near_joints = np.zeros((1, self.coco_joint_num, 3), dtype=np.float32)

            input_crowdpose_joint_img = crowdpose_joint_img.copy()
            crowdpose_joint_img[:, 0] = crowdpose_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            crowdpose_joint_img[:, 1] = crowdpose_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

            # check truncation
            crowdpose_joint_trunc = crowdpose_joint_valid * ((crowdpose_joint_img[:, 0] >= 0) * (crowdpose_joint_img[:, 0] < cfg.output_hm_shape[2]) * (crowdpose_joint_img[:, 1] >= 0) * (crowdpose_joint_img[:, 1] < cfg.output_hm_shape[1])).reshape(
                -1, 1).astype(np.float32)

            # transform coco joints to target db joints
            crowdpose_joint_img = transform_joint_to_other_db(crowdpose_joint_img, self.crowdpose_joints_name, self.joints_name)
            crowdpose_joint_cam = np.zeros((self.joint_num, 3), dtype=np.float32)  # dummy
            crowdpose_joint_valid = transform_joint_to_other_db(crowdpose_joint_valid, self.crowdpose_joints_name, self.joints_name)
            crowdpose_joint_trunc = transform_joint_to_other_db(crowdpose_joint_trunc, self.crowdpose_joints_name, self.joints_name)

            # apply PoseFix
            tmp_joint_img = transform_joint_to_other_db(input_crowdpose_joint_img, self.crowdpose_joints_name, self.coco_joints_name)
            tmp_joint_img = replace_joint_img(tmp_joint_img, data['tight_bbox'], near_joints, data['num_overlap'], img2bb_trans)
            tmp_joint_img = transform_joint_to_other_db(tmp_joint_img, self.coco_joints_name, self.crowdpose_joints_name)
            input_crowdpose_joint_img[self.crowdpose_coco_common_jidx, :2] = tmp_joint_img[self.crowdpose_coco_common_jidx, :2]
            """
            # debug PoseFix result
            newimg = vis_keypoints_with_skeleton(img.numpy().transpose(1, 2, 0), input_crowdpose_joint_img.T, self.crowdpose_skeleton)
            cv2.imshow(f'{img_path}', newimg)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            # import pdb; pdb.set_trace()
            """
            input_crowdpose_joint_img[:, 0] = input_crowdpose_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            input_crowdpose_joint_img[:, 1] = input_crowdpose_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
            input_crowdpose_joint_img = transform_joint_to_other_db(input_crowdpose_joint_img, self.crowdpose_joints_name, self.joints_name)

            neural_annot_result = data['neural_annot_result']
            if neural_annot_result is not None:
                # use fitted mesh
                smpl_param, cam_param = neural_annot_result['smpl_param'], neural_annot_result['cam_param']
                smpl_mesh_cam, smpl_joint_cam, smpl_pose, smpl_shape = self.get_smpl_coord(smpl_param, cam_param, do_flip, img_shape)
                smpl_coord_cam = np.concatenate((smpl_mesh_cam, smpl_joint_cam))
                smpl_coord_img = cam2pixel(smpl_coord_cam, cam_param['focal'], cam_param['princpt'])

                # x,y affine transform, root-relative depth
                smpl_coord_img_xy1 = np.concatenate((smpl_coord_img[:, :2], np.ones_like(smpl_coord_img[:, 0:1])), 1)
                smpl_coord_img[:, :2] = np.dot(img2bb_trans, smpl_coord_img_xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
                """
                # vis smpl
                newimg = vis_keypoints_with_skeleton(img.numpy().transpose(1, 2, 0), smpl_coord_img[6890:].T, self.skeleton)
                cv2.imshow(f'{img_path}', newimg)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                cv2.waitKey(1)
                """
                smpl_coord_img[:, 2] = smpl_coord_img[:, 2] - smpl_coord_cam[self.vertex_num + self.root_joint_idx][2]
                smpl_coord_img[:, 0] = smpl_coord_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
                smpl_coord_img[:, 1] = smpl_coord_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
                smpl_coord_img[:, 2] = (smpl_coord_img[:, 2] / (cfg.bbox_3d_size / 2) + 1) / 2. * cfg.output_hm_shape[0]

                # check truncation
                smpl_trunc = (
                            (smpl_coord_img[:, 0] >= 0) * (smpl_coord_img[:, 0] < cfg.output_hm_shape[2]) * (smpl_coord_img[:, 1] >= 0) * (smpl_coord_img[:, 1] < cfg.output_hm_shape[1]) * (smpl_coord_img[:, 2] >= 0) * (
                                smpl_coord_img[:, 2] < cfg.output_hm_shape[0])).reshape(-1, 1).astype(np.float32)

                # split mesh and joint coordinates
                smpl_mesh_img = smpl_coord_img[:self.vertex_num];
                smpl_joint_img = smpl_coord_img[self.vertex_num:];
                smpl_mesh_trunc = smpl_trunc[:self.vertex_num];
                smpl_joint_trunc = smpl_trunc[self.vertex_num:];

                # already checked in load_data()
                is_valid_fit = True

            else:
                smpl_joint_img = np.zeros((self.joint_num, 3), dtype=np.float32)  # dummy
                smpl_joint_cam = np.zeros((self.joint_num, 3), dtype=np.float32)  # dummy
                smpl_mesh_cam = np.zeros((self.vertex_num, 3), dtype=np.float32)  # dummy
                smpl_mesh_img = np.zeros((self.vertex_num, 3), dtype=np.float32)  # dummy
                smpl_pose = np.zeros((72), dtype=np.float32)  # dummy
                smpl_shape = np.zeros((10), dtype=np.float32)  # dummy
                smpl_joint_trunc = np.zeros((self.joint_num, 1), dtype=np.float32)
                smpl_mesh_trunc = np.zeros((self.vertex_num, 1), dtype=np.float32)
                is_valid_fit = False

            # 3D data rotation augmentation
            rot_aug_mat = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0], [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0], [0, 0, 1]], dtype=np.float32)
            # parameter
            smpl_pose = smpl_pose.reshape(-1, 3)
            root_pose = smpl_pose[self.root_joint_idx, :]
            root_pose, _ = cv2.Rodrigues(root_pose)
            root_pose, _ = cv2.Rodrigues(np.dot(rot_aug_mat, root_pose))
            smpl_pose[self.root_joint_idx] = root_pose.reshape(3)
            smpl_pose = smpl_pose.reshape(-1)
            # smpl coordinate
            smpl_joint_cam = smpl_joint_cam - smpl_joint_cam[self.root_joint_idx, None]  # root-relative
            smpl_joint_cam = np.dot(rot_aug_mat, smpl_joint_cam.transpose(1, 0)).transpose(1, 0)

            # SMPL pose parameter validity
            smpl_param_valid = np.ones((self.smpl.orig_joint_num, 3), dtype=np.float32)
            for name in ('L_Ankle', 'R_Ankle', 'L_Toe', 'R_Toe', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand'):
                smpl_param_valid[self.joints_name.index(name)] = 0
            smpl_param_valid = smpl_param_valid.reshape(-1)

            inputs = {'img': img, 'joints': input_crowdpose_joint_img[:, :2], 'joints_mask': crowdpose_joint_trunc}
            targets = {'orig_joint_img': crowdpose_joint_img, 'fit_joint_img': smpl_joint_img, 'orig_joint_cam': crowdpose_joint_cam, 'fit_joint_cam': smpl_joint_cam, 'pose_param': smpl_pose, 'shape_param': smpl_shape}
            meta_info = {'orig_joint_valid': crowdpose_joint_valid, 'orig_joint_trunc': crowdpose_joint_trunc, 'fit_param_valid': smpl_param_valid, 'fit_joint_trunc': smpl_joint_trunc, 'is_valid_fit': float(is_valid_fit),
                         'is_3D': float(False)}
            return inputs, targets, meta_info
