import os
import os.path as osp
import numpy as np
from core.config import cfg
import copy
import json
import scipy.io as sio
import cv2
import random
import math
import torch
import transforms3d
from pycocotools.coco import COCO
import lmdb
from utils.posefix import replace_joint_img
from utils.smpl import SMPL
from utils.preprocessing import load_img, process_bbox, augmentation, compute_iou, load_img_from_lmdb
# from utils.vis import vis_bbox, render_mesh
from utils.transforms import world2cam, cam2pixel, pixel2cam, transform_joint_to_other_db
from utils.lift_pseudo3d import lift_pseudo3d_sample, load_halpe_into_datalist, halpe_to_crop, gt_mask_halpe, keep_neuralannot
from utils.h36m_adapter import HUMAN36M_JOINTS
from utils.fusekin_sample import fusekin_train_sample
from utils.fit_err_filter import filter_by_fit_err
from utils.cam_bbox import est_cam




class MSCOCO(torch.utils.data.Dataset):
    def __init__(self, transform, data_split):
        print('='*20, 'MSCOCO', '='*20)
        self.transform = transform
        self.data_split = 'train' if data_split == 'train' else 'val'
        self.img_path = osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO', 'images')
        self.annot_path = osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO', 'annotations')
        self.rootnet_output_path = osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO', 'rootnet_output', 'bbox_root_coco_output.json')
        self.fitting_thr = 3.0 # pixel in cfg.output_hm_shape space

        # mscoco skeleton
        self.coco_joint_num = 18 # original: 17, manually added pelvis
        self.coco_joints_name = ('Nose', 'L_Eye', 'R_Eye', 'L_Ear', 'R_Ear', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle', 'Pelvis')
        self.coco_skeleton = ( (1, 2), (0, 1), (0, 2), (2, 4), (1, 3), (6, 8), (8, 10), (5, 7), (7, 9), (12, 14), (14, 16), (11, 13), (13, 15), (5, 6), (11, 12) )
        self.coco_flip_pairs = ( (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16) )
        self.coco_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO', 'J_regressor_coco_hip_smpl.npy'))
        # Cho lifter (cfg.DATASET.lift_only) + wrapper Human36M17Dataset: GT 3D H36M-17 tu mesh NeuralAnnot
        self.h36m_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy'))
        self.halpe26_conf_thr = cfg.DATASET.halpe26_conf_thr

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
        self.coco_2d_source = cfg.DATASET.get('coco_2d_source', 'halpe26')
        if self.coco_2d_source not in ('halpe26', 'gt_posefix'):
            raise ValueError(f"cfg.DATASET.coco_2d_source khong hop le: {self.coco_2d_source}")
        # gt_posefix dung cho ca lifter (lift_only) va Student / Teacher (fusekin_unified)
        self.jotr_posefix = (self.coco_2d_source == 'gt_posefix' and (cfg.DATASET.lift_only or cfg.DATASET.fusekin_unified)
                             and self.data_split == 'train')

        self.datalist = self.load_data()
        if (cfg.DATASET.lift_only or cfg.DATASET.fusekin_unified) and self.data_split == 'train':
            if self.jotr_posefix:
                if cfg.DATASET.get('keep_2d_only', False) and cfg.DATASET.fusekin_unified and not cfg.DATASET.lift_only:
                    # [§92 keep_2d_only] giu ca nguoi KHONG co SMPL fit (chi loss 2D) nhu JOTR
                    n_fit = sum(d.get('smpl_param') is not None for d in self.datalist)
                    print(f'[MSCOCO keep_2d_only] giu {len(self.datalist)} nguoi ({n_fit} co SMPL fit, '
                          f'{len(self.datalist) - n_fit} chi co 2D)')
                else:
                    self.datalist = keep_neuralannot('MSCOCO', self.datalist, 'smpl_param')
            else:
                if cfg.DATASET.get('keep_2d_only', False) and cfg.DATASET.fusekin_unified and not cfg.DATASET.lift_only:
                    raise ValueError('keep_2d_only chi ho tro nguon 2D gt_posefix')
                # Lifter / FuseKin thong nhat: chi giu nguoi co NeuralAnnot + Halpe-26 (tools/extract_halpe26_coco.py --dataset mscoco)
                self.datalist = load_halpe_into_datalist(self, 'MSCOCO', self.datalist, 'smpl_param', cfg.DATASET.jotr_data_root)
            # [fit_err_thr] bo nguoi co fit lech nhan 2D tay qua nguong (mac dinh tat)
            self.datalist = filter_by_fit_err('MSCOCO', self.datalist)
        print("coco data len: ", len(self.datalist))

    def add_pelvis(self, joint_coord):
        lhip_idx = self.coco_joints_name.index('L_Hip')
        rhip_idx = self.coco_joints_name.index('R_Hip')
        pelvis = (joint_coord[lhip_idx, :] + joint_coord[rhip_idx, :]) * 0.5
        pelvis[2] = joint_coord[lhip_idx,2] * joint_coord[rhip_idx,2] # joint_valid
        pelvis = pelvis.reshape(1, 3)
        joint_coord = np.concatenate((joint_coord, pelvis))
        return joint_coord

    def load_data(self):
        db = COCO(osp.join(self.annot_path, 'person_keypoints_' + self.data_split + '2017.json'))
        with open(osp.join(self.annot_path, 'MSCOCO_train_SMPL_NeuralAnnot.json')) as f:
        # with open(osp.join(self.annot_path, 'coco_smplifyx_train.json')) as f:
            smpl_params = json.load(f)
        
        datalist = []
        if self.data_split == 'train':
            for iid in db.imgs.keys():
                aids = db.getAnnIds([iid])

                tmplist = []
                for aid in aids:
                    ann = db.anns[aid]
                    img = db.loadImgs(ann['image_id'])[0]
                    imgname = osp.join('train2017', img['file_name'])
                    img_path = osp.join(self.img_path, imgname)
                    width, height = img['width'], img['height']

                    if ann['iscrowd'] or (ann['num_keypoints'] == 0):
                        continue

                    # bbox
                    tight_bbox = np.array(ann['bbox'])
                    bbox = process_bbox(tight_bbox, width, height)
                    if bbox is None: continue

                    # joint coordinates
                    joint_img = np.array(ann['keypoints'], dtype=np.float32).reshape(-1, 3)
                    joint_img = self.add_pelvis(joint_img)
                    joint_valid = (joint_img[:, 2].copy().reshape(-1, 1) > 0).astype(np.float32)
                    joint_img[:, 2] = joint_valid[:, 0] # for posefix, only good for 2d datasets

                    if str(aid) in smpl_params:
                        smpl_param = smpl_params[str(aid)]
                    else:
                        smpl_param = None

                    tmplist.append({
                        'ann_id': aid,
                        'img_path': img_path,
                        'img_shape': (height, width),
                        'bbox': bbox,
                        'tight_bbox': tight_bbox,
                        'joint_img': joint_img,
                        'joint_valid': joint_valid,
                        'smpl_param': smpl_param
                    })

                for i, person in enumerate(tmplist):
                    tight_bbox = person['tight_bbox']

                    # for swap
                    num_overlap = 0
                    near_joints = []
                    other_persons = tmplist[:i] + tmplist[i + 1:]
                    for other in other_persons:
                        other_tight_bbox = other['tight_bbox']
                        iou = compute_iou(tight_bbox[None, :], other_tight_bbox[None, :])
                        if iou < 0.1:
                            continue
                        num_overlap += 1
                        near_joints.append(other['joint_img'])

                    person['num_overlap'] = num_overlap
                    person['near_joints'] = near_joints

                datalist.extend(tmplist)

        else:
            for aid in db.anns.keys():
                ann = db.anns[aid]
                img = db.loadImgs(ann['image_id'])[0]
                imgname = osp.join('val2017', img['file_name'])
                img_path = osp.join(self.img_path, imgname)
                width, height = img['width'], img['height']

                if ann['iscrowd'] or (ann['num_keypoints'] == 0):
                    continue

                # bbox
                tight_bbox = np.array(ann['bbox'])
                bbox = process_bbox(tight_bbox, width, height)
                if bbox is None: continue

                # joint coordinates
                joint_img = np.array(ann['keypoints'], dtype=np.float32).reshape(-1, 3)
                joint_img = self.add_pelvis(joint_img)
                joint_valid = (joint_img[:, 2].copy().reshape(-1, 1) > 0).astype(np.float32)
                joint_img[:, 2] = joint_valid[:, 0]  # for posefix, only good for 2d datasets

                smpl_param = None

                datalist.append({'img_path': img_path, 'img_shape': (height, width), 'bbox': bbox, 'tight_bbox': tight_bbox, 'joint_img': joint_img, 'joint_valid': joint_valid, 'smpl_param': smpl_param})

                if len(datalist) > 100:
                    break

        return datalist

    def _jotr_posefix_input(self, data, do_flip, img_shape, img2bb_trans, return_clean=False, return_hand=False,
                            return_hand17=False):
        """2D dau vao + mask GIONG HET nhanh train cua JOTR (dataloader/MSCOCO.py __getitem__): lat, affine,
        near_joints (score = 1, KHONG lat - giong JOTR), trunc tu GT, PoseFix (replace_joint_img) tren toa do crop,
        chuan hoa khung hm. Doi sang H36M-17 theo TEN (= JOTR SMPL-30 -> H36M-17). Tra ve xy (17, 2), mask (17, 1).
        return_clean=True (Refiner 2D, cfg.DATASET.return_clean_2d): tra them xy_clean (17, 2) = GT 2D TRUOC PoseFix,
        cung khung hm / cung phep doi ten khop voi xy; khong goi them random -> xy, mask giong het.
        Sua data['joint_img'] / data['joint_valid'] tai cho (data da deepcopy trong __getitem__)."""
        coco_joint_img = data['joint_img']
        coco_joint_valid = data['joint_valid']
        if do_flip:
            coco_joint_img[:,0] = img_shape[1] - 1 - coco_joint_img[:,0]
            for pair in self.coco_flip_pairs:
                coco_joint_img[pair[0],:], coco_joint_img[pair[1],:] = coco_joint_img[pair[1],:].copy(), coco_joint_img[pair[0],:].copy()
                coco_joint_valid[pair[0],:], coco_joint_valid[pair[1],:] = coco_joint_valid[pair[1],:].copy(), coco_joint_valid[pair[0],:].copy()

        coco_joint_img_xy1 = np.concatenate((coco_joint_img[:,:2], np.ones_like(coco_joint_img[:,:1])),1)
        coco_joint_img[:,:2] = np.dot(img2bb_trans, coco_joint_img_xy1.transpose(1,0)).transpose(1,0)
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

        input_coco_joint_img = coco_joint_img.copy()
        coco_joint_img[:,0] = coco_joint_img[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        coco_joint_img[:,1] = coco_joint_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        # check truncation
        coco_joint_trunc = coco_joint_valid * ((coco_joint_img[:,0] >= 0) * (coco_joint_img[:,0] < cfg.output_hm_shape[2]) * \
                    (coco_joint_img[:,1] >= 0) * (coco_joint_img[:,1] < cfg.output_hm_shape[1])).reshape(-1,1).astype(np.float32)

        # apply PoseFix
        input_coco_joint_img = replace_joint_img(input_coco_joint_img, data['tight_bbox'], near_joints, data['num_overlap'], img2bb_trans)
        input_coco_joint_img[:, 0] = input_coco_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        input_coco_joint_img[:,1] = input_coco_joint_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        if cfg.MODEL.get('heatmap_30', False) or cfg.MODEL.get('jotr_pose_online', False):   # [§95b] JOTR online can 2D SMPL-30
            # [§92] 2D dau vao (sau PoseFix) doi ten SMPL-30 nhu JOTR
            data['_in30'] = (transform_joint_to_other_db(input_coco_joint_img[:, :2], self.coco_joints_name, self.joints_name),
                             transform_joint_to_other_db(coco_joint_trunc, self.coco_joints_name, self.joints_name))
        xy = transform_joint_to_other_db(input_coco_joint_img, self.coco_joints_name, HUMAN36M_JOINTS)[:, :2]
        mask = transform_joint_to_other_db(coco_joint_trunc, self.coco_joints_name, HUMAN36M_JOINTS)
        out = [xy.astype(np.float32), mask.astype(np.float32)]
        if return_clean:
            # GT 2D sach (khung hm; replace_joint_img chi sua ban sao input_coco_joint_img)
            clean = transform_joint_to_other_db(coco_joint_img, self.coco_joints_name, HUMAN36M_JOINTS)[:, :2]
            out.append(clean.astype(np.float32))
        if return_hand:
            # [sup2d_hand_label] nhan tay (da lat, affine, khung hm, truoc PoseFix) doi ten sang SMPL-30 nhu JOTR
            hand30 = transform_joint_to_other_db(coco_joint_img, self.coco_joints_name, self.joints_name)[:, :2]
            hand30_trunc = transform_joint_to_other_db(coco_joint_trunc, self.coco_joints_name, self.joints_name)
            out += [hand30.astype(np.float32), hand30_trunc.astype(np.float32)]
        if return_hand17:
            # [sup2d_aux_hand] nhan tay (truoc PoseFix) doi ten sang H36M-17 cho v9_reproj / JRE-r2D
            hand17 = transform_joint_to_other_db(coco_joint_img, self.coco_joints_name, HUMAN36M_JOINTS)[:, :2]
            out += [hand17.astype(np.float32), mask.astype(np.float32).copy()]
        return tuple(out)

    def get_smpl_coord(self, smpl_param, cam_param, do_flip, img_shape):
        pose, shape, trans = smpl_param['pose'], smpl_param['shape'], smpl_param['trans']
        smpl_pose = torch.FloatTensor(pose).view(1,-1); smpl_shape = torch.FloatTensor(shape).view(1,-1); # smpl parameters (pose: 72 dimension, shape: 10 dimension)
        smpl_trans = torch.FloatTensor(trans).view(1,-1) # translation vector
        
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
            flip_trans_x = 2 * (((img_shape[1] - 1)/2. - princpt[0]) / focal[0] * (smpl_joint_coord[self.root_joint_idx,2])) - 2 * smpl_joint_coord[self.root_joint_idx][0]
            smpl_mesh_coord[:,0] += flip_trans_x
            smpl_joint_coord[:,0] += flip_trans_x

        # change to mean shape if beta is too far from it
        smpl_shape[(smpl_shape.abs() > 3).any(dim=1)] = 0.

        return smpl_mesh_coord, smpl_joint_coord, smpl_pose[0].numpy(), smpl_shape[0].numpy()
    
    def get_fitting_error(self, coco_joint, smpl_mesh, cam_param, img2bb_trans, coco_joint_valid):
        # get coco joint from smpl mesh
        coco_from_smpl = np.dot(self.coco_joint_regressor, smpl_mesh)
        coco_from_smpl = self.add_pelvis(coco_from_smpl) # z-axis component will be removed
        coco_from_smpl = cam2pixel(coco_from_smpl, cam_param['focal'], cam_param['princpt'])
        coco_from_smpl_xy1 = np.concatenate((coco_from_smpl[:,:2], np.ones_like(coco_from_smpl[:,0:1])),1)
        coco_from_smpl[:,:2] = np.dot(img2bb_trans, coco_from_smpl_xy1.transpose(1,0)).transpose(1,0)
        coco_from_smpl[:,0] = coco_from_smpl[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        coco_from_smpl[:,1] = coco_from_smpl[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        # mask joint coordinates
        coco_joint = coco_joint[:,:2][np.tile(coco_joint_valid,(1,2))==1].reshape(-1,2)
        coco_from_smpl = coco_from_smpl[:,:2][np.tile(coco_joint_valid,(1,2))==1].reshape(-1,2)

        error = np.sqrt(np.sum((coco_joint - coco_from_smpl)**2,1)).mean()
        return error

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        # if not hasattr(self, 'lmdb'):
        #     db_path = osp.join(cfg.root_dir, 'data', 'MSCOCO', 'images_lmdb', 'images_lmdb.lmdb')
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
            return lift_pseudo3d_sample(self, data, data['smpl_param']['smpl_param'], data['smpl_param']['cam_param'])
        # image load and affine transform
        # import pdb;pdb.set_trace()
        img = load_img(img_path)
        # img = load_img_from_lmdb(img_path, self.lmdb)
        img, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, self.data_split)
        img = self.transform(img.astype(np.float32))/255.
        if cfg.DATASET.fusekin_unified and self.data_split == 'train':
            # Mau FuseKin thong nhat: 2D Halpe; pseudo-GT NeuralAnnot xoay tu camera ao sang camera uoc luong
            sp = data['smpl_param']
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
            if sp is None:
                # [§92 keep_2d_only] nguoi chi co nhan 2D: khong co mesh / pose / shape -> chi loss 2D
                mesh = pose = shape = None
                proj_cam = None
            else:
                mesh, _, pose, shape = self.get_smpl_coord(sp['smpl_param'], sp['cam_param'], do_flip, img_shape)
                proj_cam = sp['cam_param']
            return fusekin_train_sample(self, img, img2bb_trans, rot, do_flip, bbox, img_shape, img_path,
                                        xy, mask, mesh, pose, shape, proj_cam, est_cam(img_shape),
                                        use_view_rot=True,
                                        xy_clean=xy_clean,
                                        is_3d=False, hand30=hand30, hand30_trunc=hand30_trunc,
                                        hand17=hand17, hand17_trunc=hand17_trunc,
                                        in30=data.get('_in30'), tight_bbox=data['tight_bbox'])   # pseudo-GT
        
        if self.data_split == 'train':
            # coco gt
            coco_joint_img = data['joint_img']
            coco_joint_valid = data['joint_valid']
            if do_flip:
                coco_joint_img[:,0] = img_shape[1] - 1 - coco_joint_img[:,0]
                for pair in self.coco_flip_pairs:
                    coco_joint_img[pair[0],:], coco_joint_img[pair[1],:] = coco_joint_img[pair[1],:].copy(), coco_joint_img[pair[0],:].copy()
                    coco_joint_valid[pair[0],:], coco_joint_valid[pair[1],:] = coco_joint_valid[pair[1],:].copy(), coco_joint_valid[pair[0],:].copy()

            coco_joint_img_xy1 = np.concatenate((coco_joint_img[:,:2], np.ones_like(coco_joint_img[:,:1])),1)
            coco_joint_img[:,:2] = np.dot(img2bb_trans, coco_joint_img_xy1.transpose(1,0)).transpose(1,0)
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

            input_coco_joint_img = coco_joint_img.copy()
            coco_joint_img[:,0] = coco_joint_img[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            coco_joint_img[:,1] = coco_joint_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

            # backup for calculating fitting error
            _coco_joint_img = coco_joint_img.copy()
            _coco_joint_valid = coco_joint_valid.copy()
            
            # check truncation
            coco_joint_trunc = coco_joint_valid * ((coco_joint_img[:,0] >= 0) * (coco_joint_img[:,0] < cfg.output_hm_shape[2]) * \
                        (coco_joint_img[:,1] >= 0) * (coco_joint_img[:,1] < cfg.output_hm_shape[1])).reshape(-1,1).astype(np.float32)

            # transform coco joints to target db joints
            coco_joint_img = transform_joint_to_other_db(coco_joint_img, self.coco_joints_name, self.joints_name)
            coco_joint_cam = np.zeros((self.joint_num,3), dtype=np.float32) # dummy
            coco_joint_valid = transform_joint_to_other_db(coco_joint_valid, self.coco_joints_name, self.joints_name)
            coco_joint_trunc = transform_joint_to_other_db(coco_joint_trunc, self.coco_joints_name, self.joints_name)

            # apply PoseFix
            input_coco_joint_img = replace_joint_img(input_coco_joint_img, data['tight_bbox'], near_joints, data['num_overlap'], img2bb_trans)
            """
            # debug PoseFix result
            newimg = vis_keypoints_with_skeleton(img.numpy().transpose(1, 2, 0), input_coco_joint_img.T, self.coco_skeleton)
            cv2.imshow(f'{img_path}', newimg)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            import pdb; pdb.set_trace()
            """
            input_coco_joint_img[:, 0] = input_coco_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            input_coco_joint_img[:,1] = input_coco_joint_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
            input_coco_joint_img = transform_joint_to_other_db(input_coco_joint_img, self.coco_joints_name, self.joints_name)
            joint_mask = coco_joint_trunc

            smpl_param = data['smpl_param']
            if smpl_param is not None:
                # use fitted mesh
                smpl_param, cam_param = smpl_param['smpl_param'], smpl_param['cam_param']
                smpl_mesh_cam, smpl_joint_cam, smpl_pose, smpl_shape = self.get_smpl_coord(smpl_param, cam_param, do_flip, img_shape)
                smpl_coord_cam = np.concatenate((smpl_mesh_cam, smpl_joint_cam))
                smpl_coord_img = cam2pixel(smpl_coord_cam, cam_param['focal'], cam_param['princpt'])

                # x,y affine transform, root-relative depth
                smpl_coord_img_xy1 = np.concatenate((smpl_coord_img[:,:2], np.ones_like(smpl_coord_img[:,0:1])),1)
                smpl_coord_img[:,:2] = np.dot(img2bb_trans, smpl_coord_img_xy1.transpose(1,0)).transpose(1,0)[:,:2]
                smpl_coord_img[:,2] = smpl_coord_img[:,2] - smpl_coord_cam[self.vertex_num + self.root_joint_idx][2]
                smpl_coord_img[:,0] = smpl_coord_img[:,0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
                smpl_coord_img[:,1] = smpl_coord_img[:,1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
                smpl_coord_img[:,2] = (smpl_coord_img[:,2] / (cfg.bbox_3d_size / 2) + 1)/2. * cfg.output_hm_shape[0]

                # check truncation
                smpl_trunc = ((smpl_coord_img[:,0] >= 0) * (smpl_coord_img[:,0] < cfg.output_hm_shape[2]) * \
                            (smpl_coord_img[:,1] >= 0) * (smpl_coord_img[:,1] < cfg.output_hm_shape[1]) * \
                            (smpl_coord_img[:,2] >= 0) * (smpl_coord_img[:,2] < cfg.output_hm_shape[0])).reshape(-1,1).astype(np.float32)

                # split mesh and joint coordinates
                smpl_mesh_img = smpl_coord_img[:self.vertex_num]; smpl_joint_img = smpl_coord_img[self.vertex_num:];
                smpl_mesh_trunc = smpl_trunc[:self.vertex_num]; smpl_joint_trunc = smpl_trunc[self.vertex_num:];

                # if fitted mesh is too far from h36m gt, discard it
                is_valid_fit = True
                # error = self.get_fitting_error(_coco_joint_img, smpl_mesh_cam, cam_param, img2bb_trans, _coco_joint_valid)
                # if error > self.fitting_thr:
                #     is_valid_fit = False

            else:
                smpl_joint_img = np.zeros((self.joint_num,3), dtype=np.float32) # dummy
                smpl_joint_cam = np.zeros((self.joint_num,3), dtype=np.float32) # dummy
                smpl_mesh_cam = np.zeros((self.vertex_num,3), dtype=np.float32) # dummy
                smpl_mesh_img = np.zeros((self.vertex_num,3), dtype=np.float32) # dummy
                smpl_pose = np.zeros((72), dtype=np.float32) # dummy
                smpl_shape = np.zeros((10), dtype=np.float32) # dummy
                smpl_joint_trunc = np.zeros((self.joint_num,1), dtype=np.float32)
                smpl_mesh_trunc = np.zeros((self.vertex_num,1), dtype=np.float32)
                is_valid_fit = False

            # 3D data rotation augmentation
            rot_aug_mat = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0],
            [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0],
            [0, 0, 1]], dtype=np.float32)
            # parameter
            smpl_pose = smpl_pose.reshape(-1,3)
            root_pose = smpl_pose[self.root_joint_idx,:]
            root_pose, _ = cv2.Rodrigues(root_pose)
            root_pose, _ = cv2.Rodrigues(np.dot(rot_aug_mat,root_pose))
            smpl_pose[self.root_joint_idx] = root_pose.reshape(3)
            smpl_pose = smpl_pose.reshape(-1)
            # smpl coordinate
            smpl_joint_cam = smpl_joint_cam - smpl_joint_cam[self.root_joint_idx,None] # root-relative
            smpl_joint_cam = np.dot(rot_aug_mat, smpl_joint_cam.transpose(1,0)).transpose(1,0)

            # SMPL pose parameter validity
            smpl_param_valid = np.ones((self.smpl.orig_joint_num, 3), dtype=np.float32)
            for name in ('L_Ankle', 'R_Ankle', 'L_Toe', 'R_Toe', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand'):
                smpl_param_valid[self.joints_name.index(name)] = 0
            smpl_param_valid = smpl_param_valid.reshape(-1)

            inputs = {'img': img, 'joints': input_coco_joint_img[:, :2], 'joints_mask': joint_mask}
            targets = {
                'orig_joint_img': coco_joint_img, 'fit_joint_img': smpl_joint_img, 
                'orig_joint_cam': coco_joint_cam, 'fit_joint_cam': smpl_joint_cam,
                'pose_param': smpl_pose, 'shape_param': smpl_shape
            }
            meta_info = {
                'orig_joint_valid': coco_joint_valid, 'orig_joint_trunc': coco_joint_trunc,
                'fit_param_valid': smpl_param_valid, 'fit_joint_trunc': smpl_joint_trunc, 
                'is_valid_fit': float(is_valid_fit), 'is_3D': float(False)
            }
            return inputs, targets, meta_info
        else:
            # coco gt
            coco_joint_img = data['joint_img']
            coco_joint_valid = data['joint_valid']

            coco_joint_img_xy1 = np.concatenate((coco_joint_img[:, :2], np.ones_like(coco_joint_img[:, :1])), 1)
            coco_joint_img[:, :2] = np.dot(img2bb_trans, coco_joint_img_xy1.transpose(1, 0)).transpose(1, 0)
            coco_joint_img[:, 0] = coco_joint_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
            coco_joint_img[:, 1] = coco_joint_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

            # check truncation
            coco_joint_trunc = coco_joint_valid * ((coco_joint_img[:, 0] >= 0) * (coco_joint_img[:, 0] < cfg.output_hm_shape[2]) * (coco_joint_img[:, 1] >= 0) * (coco_joint_img[:, 1] < cfg.output_hm_shape[1])).reshape(
                -1, 1).astype(np.float32)

            coco_joint_img = transform_joint_to_other_db(coco_joint_img, self.coco_joints_name, self.joints_name)
            coco_joint_trunc = transform_joint_to_other_db(coco_joint_trunc, self.coco_joints_name, self.joints_name)

            inputs = {'img': img, 'joints': coco_joint_img, 'joints_mask': coco_joint_trunc}
            targets = {}
            meta_info = {'bbox': bbox}
            return inputs, targets, meta_info

    def evaluate(self, outs, cur_sample_idx):

        annots = self.datalist
        sample_num = len(outs)
        eval_result = {}
        for n in range(sample_num):
            annot = annots[cur_sample_idx + n]
            out = outs[n]

            img = cv2.imread(annot['img_path'])
            mesh_cam_render = out['mesh_cam_render']
            bbox = out['bbox']
            princpt = (bbox[0]+bbox[2]/2, bbox[1]+bbox[3]/2)
            img = vis_bbox(img, bbox, alpha=1)

            rendered_img = render_mesh(img, mesh_cam_render, self.face, {'focal': cfg.focal, 'princpt': princpt})

            cv2.imshow(annot['img_path'], rendered_img/255)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            cv2.waitKey(1)

        return eval_result

    def print_eval_result(self, eval_result):
        pass