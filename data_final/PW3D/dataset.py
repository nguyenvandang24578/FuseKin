import os
import os.path as osp
import numpy as np
import torch
import cv2
import json
import copy
from pycocotools.coco import COCO
from core.config import cfg
# from utils.renderer import Renderer
import lmdb
from utils.smpl import SMPL
from utils.preprocessing import load_img, get_bbox, process_bbox, generate_patch_image, augmentation, load_img_from_lmdb, augmentation_noimg
from utils.transforms import cam2pixel, pixel2cam, rigid_align, transform_joint_to_other_db, denorm_joints, convert_crop_cam_to_orig_img
from utils.h36m_adapter import halpe26_to_human36m
from utils.cam_bbox import cam_bbox_feat
from utils.dense2d import dense_vertex_ids, project_dense, project_points
# from utils.vis import save_obj, vis_keypoints_with_skeleton, vis_bbox, render_mesh


class PW3D(torch.utils.data.Dataset):
    def __init__(self, transform, data_name):
        print('='*20, 'PW3D', '='*20)
        self.transform = transform
        assert data_name in ['3dpw', '3dpw-pc', '3dpw-oc', '3dpw-crowd', '3dpw-train', '3dpw-val', '3dpw-train-noaug']
        # '3dpw-train-noaug': du lieu 3DPW-train (tra ve giong train) nhung TAT augmentation -> dung de DO loi tren tap train
        self.no_aug = (data_name == '3dpw-train-noaug')
        if self.no_aug:
            data_name = '3dpw-train'
        self.data_name = data_name
        # Co crowd RIENG cua tung dataset: cfg.crowd la bien TOAN CUC, bi dataset tao sau (vd 3dpw-crowd) ghi de
        # -> __getitem__ cua 3dpw-val doc nham nhanh Higher-HRNet (hhrnetpose None) khi pw3d_2d_source = 'openpose'.
        self.is_crowd = (data_name == '3dpw-crowd')
        if self.data_name in ['3dpw', '3dpw-pc', '3dpw-oc']:
            self.data_split = 'test'
            cfg.crowd = False
        elif self.data_name == '3dpw-crowd':
            self.data_split = 'validation'
            cfg.crowd = True
        elif self.data_name == '3dpw-val':
            # Split validation cua 3DPW voi dau vao OpenPose (khong phai Higher-HRNet nhu 3dpw-crowd).
            # Dung de chon checkpoint, tach roi train va test.
            self.data_split = 'validation'
            cfg.crowd = False
        elif self.data_name == '3dpw-train':
            self.data_split = 'train'
            cfg.crowd = False
        # self.data_split ='validation' if cfg.crowd else 'test'  # data_split
        self.data_path = osp.join(cfg.DATASET.jotr_data_root, 'PW3D')
        self.human_bbox_root_dir = osp.join(cfg.DATASET.jotr_data_root, 'PW3D', 'rootnet_output', 'bbox_root_pw3d_output.json')

        # SMPL joint set
        self.smpl = SMPL()
        
        self.face = self.smpl.face
        self.joint_regressor = self.smpl.joint_regressor
        self.vertex_num = self.smpl.vertex_num
        self.joint_num = self.smpl.joint_num
        self.joints_name = self.smpl.joints_name
        self.skeleton = self.smpl.skeleton
        self.root_joint_idx = self.smpl.root_joint_idx
        self.face_kps_vertex = self.smpl.face_kps_vertex

        # H36M joint set
        self.h36m_joints_name = ('Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip', 'L_Knee', 'L_Ankle', 'Torso', 'Neck', 'Nose', 'Head_top', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'R_Shoulder', 'R_Elbow', 'R_Wrist')
        self.h36m_root_joint_idx = self.h36m_joints_name.index('Pelvis')
        self.h36m_eval_joint = (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)
        self.h36m_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'Human36M', 'J_regressor_h36m_correct.npy'))

        # mscoco skeleton
        self.coco_joint_num = 18+1 # original: 17, manually added pelvis
        self.coco_joints_name = ('Nose', 'L_Eye', 'R_Eye', 'L_Ear', 'R_Ear', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist', 'L_Hip', 'R_Hip', 'L_Knee', 'R_Knee', 'L_Ankle', 'R_Ankle', 'Pelvis', 'Neck')
        self.coco_skeleton = ( (1, 2), (0, 1), (0, 2), (2, 4), (1, 3), (6, 8), (8, 10), (5, 7), (7, 9), (12, 14), (14, 16), (11, 13), (13, 15), (5, 6), (11, 12) )
        self.coco_flip_pairs = ( (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16) )
        self.coco_joint_regressor = np.load(osp.join(cfg.DATASET.jotr_data_root, 'MSCOCO', 'J_regressor_coco_hip_smpl.npy'))

        self.openpose_joints_name = ('Nose', 'Neck', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip',  'L_Knee', 'L_Ankle', 'R_Eye', 'L_Eye', 'R_Ear',  'L_Ear', 'Pelvis')
        self.conf_thr = 0.05

        self.datalist = self.load_data()
        # torch.save({
        #     'anno': self.datalist[0:10]
        # }, 'debug/vis_3dpw_gt.pth')
        # import pdb;pdb.set_trace()
        print("3dpw data len: ", len(self.datalist))

    def add_pelvis(self, joint_coord, joints_name):
        lhip_idx = joints_name.index('L_Hip')
        rhip_idx = joints_name.index('R_Hip')
        pelvis = (joint_coord[lhip_idx, :] + joint_coord[rhip_idx, :]) * 0.5
        pelvis[2] = joint_coord[lhip_idx,2] * joint_coord[rhip_idx,2]  # confidence for openpose
        pelvis = pelvis.reshape(1, 3)

        joint_coord = np.concatenate((joint_coord, pelvis))

        return joint_coord

    def add_neck(self, joint_coord, joints_name):
        lshoulder_idx = joints_name.index('L_Shoulder')
        rshoulder_idx = joints_name.index('R_Shoulder')
        neck = (joint_coord[lshoulder_idx, :] + joint_coord[rshoulder_idx, :]) * 0.5
        neck[2] = joint_coord[lshoulder_idx, 2] * joint_coord[rshoulder_idx, 2]
        neck = neck.reshape(1,3)

        joint_coord = np.concatenate((joint_coord, neck))

        return joint_coord

    def load_data(self):
        if self.data_name == '3dpw':
            db = COCO(osp.join(self.data_path, '3DPW_latest_' + self.data_split + '.json'))
        elif self.data_name == '3dpw-pc':
            db = COCO(osp.join(self.data_path, '3DPW_pc.json'))
        elif self.data_name == '3dpw-oc':
            db = COCO(osp.join(self.data_path, '3DPW_oc.json'))
        elif self.data_name == '3dpw-crowd':
            db = COCO(osp.join(self.data_path, '3DPW_latest_' + self.data_split + '.json'))
        elif self.data_name == '3dpw-train':
            db = COCO(osp.join(self.data_path, '3DPW_latest_train.json'))
        elif self.data_name == '3dpw-val':
            db = COCO(osp.join(self.data_path, '3DPW_latest_validation.json'))

        # db = COCO('/home/ljh375649/data_2/vibe_data/3dpw/3DPW_oc.json')
        # db = COCO('/home/ljh375649/data_2/vibe_data/3dpw/3DPW_pc.json')
        # db = COCO(osp.join(self.data_path, '3DPW_latest_' + self.data_split + '.json'))
        # Nguon Halpe theo YAML ap dung ca Crowd; Crowd dung ann_id cua validation.
        source_2d = cfg.DATASET.pw3d_2d_source
        if source_2d not in ('openpose', 'halpe26'):
            raise ValueError(f"cfg.DATASET.pw3d_2d_source khong hop le: {source_2d}")
        self.use_halpe26 = (source_2d == 'halpe26')
        if self.data_split == 'test' and not cfg.use_gt_info:
            print("Get bounding box and root from " + self.human_bbox_root_dir)
            bbox_root_result = {}
            with open(self.human_bbox_root_dir) as f:
                annot = json.load(f)
            for i in range(len(annot)):
                ann_id = str(annot[i]['ann_id'])
                bbox_root_result[ann_id] = {'bbox': np.array(annot[i]['bbox']), 'root': np.array(annot[i]['root_cam'])}
        elif self.is_crowd and not self.use_halpe26:
            with open(osp.join(self.data_path, f'3DPW_{self.data_split}_crowd_hhrnet_result.json')) as f:
                hhrnet_result = json.load(f)
            print("Load Higher-HRNet input")
        elif not self.use_halpe26:
            print("Load OpenPose input")

        # Crowd doc Halpe validation; OC/PC doc file rieng theo ann_id cua split.
        halpe26 = None
        if self.use_halpe26:
            # oc/pc co id annotation rieng -> dung file Halpe rieng (3DPW_oc_halpe26.json / 3DPW_pc_halpe26.json)
            halpe_tag = {'3dpw-oc': 'oc', '3dpw-pc': 'pc'}.get(self.data_name, self.data_split)
            # split train dung hau to rieng (pw3d_halpe_train_suffix, mac dinh '' = nhu cu)
            sfx = (cfg.DATASET.get('pw3d_halpe_suffix', '') if self.data_split != 'train'
                   else cfg.DATASET.get('pw3d_halpe_train_suffix', ''))
            halpe_path = osp.join(self.data_path, f'3DPW_{halpe_tag}_halpe26{sfx}.json')
            if not osp.isfile(halpe_path):
                raise FileNotFoundError(f"{halpe_path} khong ton tai. Chay tools/extract_halpe26_3dpw.py --splits {halpe_tag}")
            with open(halpe_path) as f:
                halpe26 = json.load(f)
            print(f"Load Halpe-26 input: {halpe_path} ({len(halpe26)} nguoi)")

        # oc/pc gom sequence cua ca train/val/test -> chi giu sequence thuoc test neu bat co (tranh ro ri)
        test_seqs = None
        if cfg.DATASET.pw3d_ocpc_test_only and self.data_name in ['3dpw-oc', '3dpw-pc']:
            with open(osp.join(self.data_path, '3DPW_latest_test.json')) as f:
                test_seqs = {im['sequence'] for im in json.load(f)['images']}
            print(f'[ocpc_test_only] chi giu sequence thuoc test: {sorted(test_seqs)}')

        # 3dpw-train-clean: loai bo moi sequence/frame xuat hien trong 3dpw (test), 3dpw-oc, 3dpw-pc, 3dpw-crowd
        exclude_seqs = None
        exclude_frames = None
        if self.data_name == '3dpw-train' and bool(cfg.DATASET.get('pw3d_train_exclude_eval_seqs', False)):
            exclude_seqs = {'courtyard_hug_00', 'courtyard_dancing_00'}
            exclude_frames = set()
            for fname in ('3DPW_latest_test.json', '3DPW_oc.json', '3DPW_pc.json'):
                fpath = osp.join(self.data_path, fname)
                with open(fpath) as f:
                    imgs = json.load(f)['images']
                for im in imgs:
                    exclude_seqs.add(im['sequence'])
                    exclude_frames.add((im['sequence'], im['file_name']))
            with open(osp.join(self.data_path, '3DPW_latest_validation.json')) as f:
                for im in json.load(f)['images']:
                    if 'courtyard_hug_00' in im['sequence'] or 'courtyard_dancing_00' in im['sequence']:
                        exclude_seqs.add(im['sequence'])
                        exclude_frames.add((im['sequence'], im['file_name']))

        dbs = [('train', db, halpe26)]
        if self.data_name == '3dpw-train' and bool(cfg.DATASET.get('pw3d_train_include_val_clean', False)):
            db_val = COCO(osp.join(self.data_path, '3DPW_latest_validation.json'))
            halpe26_val = None
            if self.use_halpe26:
                sfx_val = cfg.DATASET.get('pw3d_halpe_suffix', '')
                halpe_val_path = osp.join(self.data_path, f'3DPW_validation_halpe26{sfx_val}.json')
                with open(halpe_val_path) as f:
                    halpe26_val = json.load(f)
            dbs.append(('validation', db_val, halpe26_val))

        allowed_seqs = None
        max_seqs = int(cfg.DATASET.get('pw3d_train_max_seqs', 0))
        if self.data_name == '3dpw-train' and max_seqs > 0:
            cand_seqs = set()
            for _, cur_db, _ in dbs:
                for im in cur_db.dataset['images']:
                    s = im['sequence']
                    if exclude_seqs is None or s not in exclude_seqs:
                        cand_seqs.add(s)
            allowed_seqs = set(sorted(cand_seqs)[:max_seqs])

        hhrnet_count = 0
        datalist = []
        all_train_seqs = set()
        kept_train_seqs = set()
        excluded_train_seqs = set()
        n_excluded_samples = 0
        kept_by_split = {'train': 0, 'validation': 0}

        for split_tag, cur_db, cur_halpe26 in dbs:
            for aid in cur_db.anns.keys():
                aid = int(aid)

                ann = cur_db.anns[aid]
                image_id = ann['image_id']
                img = cur_db.loadImgs(image_id)[0]
                img_width, img_height = img['width'], img['height']
                sequence_name = img['sequence']
                img_name = img['file_name']
                all_train_seqs.add(sequence_name)
                if test_seqs is not None and sequence_name not in test_seqs:
                    continue
                if exclude_seqs is not None and (sequence_name in exclude_seqs or (sequence_name, img_name) in exclude_frames):
                    excluded_train_seqs.add(sequence_name)
                    n_excluded_samples += 1
                    continue
                if allowed_seqs is not None and sequence_name not in allowed_seqs:
                    excluded_train_seqs.add(sequence_name)
                    n_excluded_samples += 1
                    continue

                if self.is_crowd and self.data_split=='validation':
                    if 'courtyard_hug_00' not in sequence_name and 'courtyard_dancing_00' not in sequence_name:
                        continue
                kept_train_seqs.add(sequence_name)
                if split_tag in kept_by_split:
                    kept_by_split[split_tag] += 1

                img_path = osp.join(self.data_path, 'imageFiles', sequence_name, img_name)
                cam_param = {k: np.array(v, dtype=np.float32) for k,v in img['cam_param'].items()}
                smpl_param = ann['smpl_param']
                if self.data_split == 'test' and not cfg.use_gt_info: # 永远False
                    bbox = bbox_root_result[str(aid)]['bbox']  # bbox should be aspect ratio preserved-extended. It is done in RootNet.
                    root_joint_depth = bbox_root_result[str(aid)]['root'][2]
                else:
                    ann['bbox'] = np.array(ann['bbox'], dtype=np.float32)

                    bbox = process_bbox(ann['bbox'], img['width'], img['height'])
                    if bbox is None: continue
                    root_joint_depth = None

                openpose = np.array(ann['openpose_result'], dtype=np.float32).reshape(-1, 3)
                openpose = self.add_pelvis(openpose, self.openpose_joints_name)
                pose_score_thr = self.conf_thr

                hhrnetpose = None
                if self.is_crowd and self.data_split=='validation' and not self.use_halpe26:
                    try:
                        hhrnetpose = np.array(hhrnet_result[str(aid)]['coco_joints'])
                        hhrnetpose = self.add_pelvis(hhrnetpose, self.coco_joints_name)
                        hhrnetpose = self.add_neck(hhrnetpose, self.coco_joints_name)
                        hhrnet_count += 1

                    except Exception as e:
                        print(f"HHRNet result missing/invalid for ann {aid}, falling back to OpenPose: {e}")
                        hhrnetpose = openpose
                        hhrnetpose = transform_joint_to_other_db(hhrnetpose, self.openpose_joints_name, self.coco_joints_name)
                
                halpe_h36m = None
                if cur_halpe26 is not None:
                    if str(aid) not in cur_halpe26:
                        raise KeyError(f"ann_id {aid} khong co trong file Halpe-26 cua split {split_tag}")
                    halpe_h36m = halpe26_to_human36m(cur_halpe26[str(aid)])   # (17, 3) pixel anh goc + score

                datalist.append({
                    'halpe_h36m': halpe_h36m,
                    'ann_id': aid,
                    'img_path': img_path,
                    'img_shape': (img_height, img_width),
                    'bbox': bbox,
                    'tight_bbox': ann['bbox'],
                    'smpl_param': smpl_param,
                    'cam_param': cam_param,
                    'root_joint_depth': root_joint_depth,
                    'pose_score_thr': pose_score_thr,
                    'openpose': openpose,
                    'hhrnetpose': hhrnetpose
                })

        print("check hhrnet input: ", hhrnet_count)
        if exclude_seqs is not None:
            print(f"[pw3d_train_exclude_eval_seqs] Giu {len(kept_train_seqs)}/{len(all_train_seqs)} sequences "
                  f"({len(datalist)} mau: train={kept_by_split['train']}, val={kept_by_split['validation']}; "
                  f"loai {n_excluded_samples} mau cua {len(excluded_train_seqs)} sequences trung test/oc/pc/crowd): "
                  f"giu={sorted(kept_train_seqs)} | loai={sorted(excluded_train_seqs)}")
        return datalist

    def get_smpl_coord(self, smpl_param):
        pose, shape, trans, gender = smpl_param['pose'], smpl_param['shape'], smpl_param['trans'], smpl_param['gender']
        smpl_pose = torch.FloatTensor(pose).view(1,-1); smpl_shape = torch.FloatTensor(shape).view(1,-1); # smpl parameters (pose: 72 dimension, shape: 10 dimension)
        smpl_trans = torch.FloatTensor(trans).view(-1,3) # translation vector from smpl coordinate to 3dpw camera coordinate

        # TEMP
        # gender = 'neutral'
        # get mesh and joint coordinates
        smpl_mesh_coord, smpl_joint_coord = self.smpl.layer[gender](smpl_pose, smpl_shape, smpl_trans)

        # incorporate face keypoints
        smpl_mesh_coord = smpl_mesh_coord.numpy().astype(np.float32).reshape(-1,3);
        # smpl_joint_coord = smpl_joint_coord.numpy().astype(np.float32).reshape(-1,3)
        # smpl_face_kps_coord = smpl_mesh_coord[self.face_kps_vertex,:].reshape(-1,3)
        # smpl_joint_coord = np.concatenate((smpl_joint_coord, smpl_face_kps_coord))
        smpl_joint_coord = np.dot(self.joint_regressor, smpl_mesh_coord)

        return smpl_mesh_coord, smpl_joint_coord

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx):
        # if not hasattr(self, 'lmdb'):
        #     db_path = osp.join(cfg.root_dir, 'data/PW3D/data/imageFiles_lmdb/imageFiles_lmdb.lmdb')
        #     env = lmdb.open(db_path,
        #                     subdir=os.path.isdir(db_path),
        #                     readonly=True, lock=False,
        #                     readahead=False, meminit=False)
        #     self.lmdb = env.begin(write=False)
        data = copy.deepcopy(self.datalist[idx])
        aid, img_path, bbox, smpl_param, cam_param = data['ann_id'], data['img_path'], data['bbox'], data['smpl_param'], data['cam_param']
        # import pdb;pdb.set_trace()
        # get gt img joint from smpl coordinates
        smpl_mesh_cam, smpl_joint_cam = self.get_smpl_coord(smpl_param)

        # Keep raw SMPL statistics in metadata so the main training process can
        # print them reliably. Printing from DataLoader workers is unreliable.
        raw_root = smpl_joint_cam[self.root_joint_idx]
        raw_joint_rootrel = smpl_joint_cam - raw_root[None, :]
        raw_bone_lengths = np.linalg.norm(
            raw_joint_rootrel[1:] - raw_joint_rootrel[0:1], axis=1
        )
        raw_smpl_stats = {
            'raw_smpl_joint_std': float(smpl_joint_cam.std()),
            'raw_smpl_joint_mean_abs': float(np.abs(smpl_joint_cam).mean()),
            'raw_smpl_rootrel_std': float(raw_joint_rootrel.std()),
            'raw_smpl_rootrel_mean_abs': float(np.abs(raw_joint_rootrel).mean()),
            'raw_smpl_bone_median': float(np.median(raw_bone_lengths)),
            'raw_smpl_mesh_std': float(smpl_mesh_cam.std()),
            'raw_smpl_trans': np.asarray(smpl_param['trans'], dtype=np.float32),
        }

        smpl_coord_img = cam2pixel(smpl_joint_cam, cam_param['focal'], cam_param['princpt'])
        joint_coord_img = smpl_coord_img
        joint_valid = np.ones_like(joint_coord_img[:, :1], dtype=np.float32)

        if data['halpe_h36m'] is not None:
            # Halpe-26 da doi san sang H36M-17 (17, 3): wrapper Human36M17Dataset de nguyen 17 khop
            joint_coord_img = data['halpe_h36m'].copy()
            joint_valid = np.ones((len(joint_coord_img), 1), dtype=np.float32)
            pose_thr = cfg.DATASET.halpe26_conf_thr
        elif self.is_crowd and self.data_split == 'validation':
            # get input joint img from higher hrnet
            joint_coord_img = data['hhrnetpose']
            joint_coord_img = transform_joint_to_other_db(joint_coord_img, self.coco_joints_name, self.joints_name)
            pose_thr = data['pose_score_thr']
        else:
            # get input joint img from openpose
            joint_coord_img = data['openpose']
            joint_coord_img = transform_joint_to_other_db(joint_coord_img, self.openpose_joints_name, self.joints_name)
            pose_thr = data['pose_score_thr']
        joint_valid[joint_coord_img[:, 2] <= pose_thr] = 0

        # get bbox from joints (it hon 2 khop hop le -> dung bbox annotation, tranh loi min() tren mang rong)
        img_height, img_width = data['img_shape']
        if joint_valid[:, 0].sum() >= 2:
            bbox = get_bbox(joint_coord_img, joint_valid[:, 0])
            bbox = process_bbox(bbox.copy(), img_width, img_height, is_3dpw_test=True)
        else:
            bbox = None
        bbox = data['bbox'] if bbox is None else bbox

        # img
        lift_only = cfg.DATASET.lift_only
        if not lift_only:
            img = load_img(img_path)
        # img = load_img_from_lmdb(img_path, self.lmdb)
        """
        # vis
        from torchvision.utils import save_image, draw_bounding_boxes, draw_keypoints
        import torch.nn.functional as F
        th_img = torch.from_numpy(img).to(torch.uint8).permute(2, 0, 1).contiguous()
        processed_bbox = torch.tensor(bbox).float().view(-1, 4)
        processed_bbox[:, 2:] += processed_bbox[:, :2]
        th_img = draw_bounding_boxes(th_img, processed_bbox, width=5, colors='red')
        data_bbox = torch.tensor(get_bbox(joint_coord_img, joint_valid[:, 0])).float().view(-1, 4)
        data_bbox[:, 2:] += data_bbox[:, :2]
        th_img = draw_bounding_boxes(th_img, data_bbox, width=5, colors='green')
        # tight_bbox = torch.tensor(data['tight_bbox']).float().view(-1, 4)
        # tight_bbox[:, 2:] += tight_bbox[:, :2]
        # th_img = draw_bounding_boxes(th_img, tight_bbox, width=5, colors='blue')
            `
        vis_joints = torch.tensor(joint_coord_img).float().view(1, -1, 3)
        th_img = draw_keypoints(th_img, vis_joints, width=10, colors='yellow')

        th_img = F.interpolate(th_img[None], scale_factor=0.25)[0]
        save_image(th_img.float().div(255), './debug/vis_3dpw_oc/3dpw_oc_{}.jpg'.format(idx))
        """

        aug_split = 'test' if self.no_aug else self.data_split   # 'test' -> khong scale/xoay
        if lift_only:
            # Che do lifter: khong doc anh, chi can phep bien doi affine de dua 2D vao khung crop
            img2bb_trans, bb2img_trans, rot, do_flip = augmentation_noimg(bbox, aug_split, data['img_shape'], exclude_flip=True)
            img = torch.zeros(1)
        else:
            img, img2bb_trans, bb2img_trans, rot, do_flip = augmentation(img, bbox, aug_split, exclude_flip=True)
            img = self.transform(img.astype(np.float32))/255.

        """
        # vis
        joint_coord_img = transform_joint_to_other_db(joint_coord_img, self.joints_name, self.crowdpose_joints_name)
        img = cv2.imread(img_path)
        input_img = vis_keypoints_with_skeleton(img, joint_coord_img.T, self.crowdpose_skeleton, kp_thresh=self.openpose_thr, alpha=1, kps_scores=joint_coord_img[:,2:])
        cv2.imshow('open pose', input_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        import pdb; pdb.set_trace()
        
        # smpl_coord_img[:, 2] = 1
        # input_img = vis_keypoints_with_skeleton(img_copy, smpl_coord_img.T, self.skeleton, kp_thresh=0.4, alpha=1)
        # cv2.imshow('smpl gt', input_img/255)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        # cv2.waitKey(1)
        """

        raw_joint_coord_img = joint_coord_img.copy()  # (17,3) pixel ANH GOC (x, y, conf/depth), chi de ve hinh

        # x,y affine transform, root-relative depth
        joint_coord_img_xy1 = np.concatenate((joint_coord_img[:, :2], np.ones_like(joint_coord_img[:, 0:1])), 1)
        joint_coord_img[:, :2] = np.dot(img2bb_trans, joint_coord_img_xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
        joint_coord_img[:, 0] = joint_coord_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
        joint_coord_img[:, 1] = joint_coord_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]

        # check truncation
        joint_trunc = joint_valid * (
                    (joint_coord_img[:, 0] >= 0) * (joint_coord_img[:, 0] < cfg.output_hm_shape[2]) * \
                    (joint_coord_img[:, 1] >= 0) * (joint_coord_img[:, 1] < cfg.output_hm_shape[1])).reshape(-1, 1).astype(np.float32)
        if cfg.DATASET.lift_soft_conf and data['halpe_h36m'] is not None:
            # giu score Halpe lien tuc cho khop hop le (cot 2 cua joint_coord_img = score)
            joint_trunc = joint_trunc * np.clip(joint_coord_img[:, 2:3], 0.0, 1.0).astype(np.float32)

        """
        print(f'{img_path} trunc:\n', joint_trunc.nonzero())
        tmp_coord = joint_coord_img[:, :2] * np.array([[cfg.input_img_shape[1] / cfg.output_hm_shape[2], cfg.input_img_shape[0]/ cfg.output_hm_shape[1]]])
        newimg = vis_keypoints(img.numpy().transpose(1,2,0), tmp_coord)
        cv2.imshow(f'{img_path}', newimg)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        """

        # from torchvision.utils import save_image
        # print(img_path)
        # save_image(img, 'debug/tmp_image.png')
        # import pdb;pdb.set_trace()

        if self.data_split == 'train':
            # GT 3D joints are regressed from the GT SMPL mesh with the H36M
            # regressor so the training target matches the evaluation protocol
            # (evaluate() also uses h36m_joint_regressor on the mesh). This
            # yields H36M-17 joints directly, in meters, camera-absolute.
            num_h36m = len(self.h36m_joints_name)
            h36m_joint_cam = np.dot(self.h36m_joint_regressor, smpl_mesh_cam).astype(np.float32)  # (17, 3)
            orig_joint_valid = np.ones((num_h36m, 1), dtype=np.float32)

            if smpl_param is not None:
                # 3D data rotation augmentation
                rot_aug_mat = np.array([[np.cos(np.deg2rad(-rot)), -np.sin(np.deg2rad(-rot)), 0],
                [np.sin(np.deg2rad(-rot)), np.cos(np.deg2rad(-rot)), 0],
                [0, 0, 1]], dtype=np.float32)

                # GT 2D projection target (H36M-17), in the network's
                # output_hm_shape space, with its own truncation mask derived
                # from the GT joints (NOT the OpenPose input mask).
                h36m_coord_img = cam2pixel(h36m_joint_cam, cam_param['focal'], cam_param['princpt'])  # (17, 3)
                h36m_img_xy1 = np.concatenate((h36m_coord_img[:, :2], np.ones_like(h36m_coord_img[:, 0:1])), 1)
                h36m_coord_img[:, :2] = np.dot(img2bb_trans, h36m_img_xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
                h36m_coord_img[:, 0] = h36m_coord_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
                h36m_coord_img[:, 1] = h36m_coord_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
                orig_joint_trunc = (
                    (h36m_coord_img[:, 0] >= 0) * (h36m_coord_img[:, 0] < cfg.output_hm_shape[2]) *
                    (h36m_coord_img[:, 1] >= 0) * (h36m_coord_img[:, 1] < cfg.output_hm_shape[1])
                ).reshape(-1, 1).astype(np.float32)
                orig_joint_img = h36m_coord_img.astype(np.float32)

                # 3D joints: root-relative first, then rotation aug (meters), then add root back to get absolute coordinates.
                root_cam = h36m_joint_cam[self.h36m_root_joint_idx, None]
                orig_joint_cam = h36m_joint_cam - root_cam
                orig_joint_cam = np.dot(rot_aug_mat, orig_joint_cam.transpose(1, 0)).transpose(1, 0).astype(np.float32)
                
                smpl_mesh_cam = smpl_mesh_cam - root_cam
                smpl_mesh_cam = np.dot(rot_aug_mat, smpl_mesh_cam.transpose(1, 0)).transpose(1, 0).astype(np.float32)

                # For 3DPW the fitted-SMPL target and the GT target come from the
                # same mesh, so fit reuses the same H36M-17 joints.
                fit_joint_cam = orig_joint_cam.copy()

                smpl_pose = np.array(smpl_param['pose'], dtype=np.float32).reshape(-1,3)
                root_pose = smpl_pose[self.root_joint_idx,:]
                root_pose, _ = cv2.Rodrigues(root_pose)
                root_pose, _ = cv2.Rodrigues(np.dot(rot_aug_mat,root_pose))
                smpl_pose[self.root_joint_idx] = root_pose.reshape(3)
                smpl_pose = smpl_pose.reshape(-1)

                smpl_shape = np.array(smpl_param['shape'], dtype=np.float32)

                # SMPL pose parameter validity
                smpl_param_valid = np.ones((self.smpl.orig_joint_num, 3), dtype=np.float32)
                for name in ('L_Ankle', 'R_Ankle', 'L_Toe', 'R_Toe', 'L_Wrist', 'R_Wrist', 'L_Hand', 'R_Hand'):
                    smpl_param_valid[self.joints_name.index(name)] = 0
                smpl_param_valid = smpl_param_valid.reshape(-1)

                is_valid_fit = True
                fit_joint_trunc = np.ones((num_h36m, 1), dtype=np.float32)
            else:
                orig_joint_img = np.zeros((num_h36m, 3), dtype=np.float32)
                orig_joint_cam = np.zeros((num_h36m, 3), dtype=np.float32)
                fit_joint_cam = np.zeros((num_h36m, 3), dtype=np.float32)
                orig_joint_trunc = np.zeros((num_h36m, 1), dtype=np.float32)
                smpl_pose = np.zeros((72), dtype=np.float32)
                smpl_shape = np.zeros((10), dtype=np.float32)
                fit_joint_trunc = np.zeros((num_h36m, 1), dtype=np.float32)
                smpl_param_valid = np.zeros((self.smpl.orig_joint_num*3), dtype=np.float32)
                is_valid_fit = False

            # Keep the 2D input pose 3-column (x, y, conf) to match the test
            # branch so the model receives the same input format in both phases.
            inputs = {'img': img, 'joints': joint_coord_img, 'joints_mask': joint_trunc}
            # vi tri bbox so voi camera (CLIFF) -> lifter biet goc nhin cua camera toi nguoi
            inputs['cam_bbox'] = cam_bbox_feat(bbox, cam_param, data['img_shape'], do_flip, rot)
            assert not cfg.MODEL.get('jotr_pose_cache', ''), 'jotr_pose_cache chua ho tro 3dpw-train'
            targets = {'orig_joint_img': orig_joint_img, 'orig_joint_cam': orig_joint_cam, 'fit_joint_cam': fit_joint_cam, 'pose_param': smpl_pose, 'shape_param': smpl_shape, 'smpl_mesh_cam': smpl_mesh_cam}
            meta_info = {
                'img_path': img_path, 'img2bb_trans': img2bb_trans.astype(np.float32),  # de ve hinh
                'orig_joint_valid': orig_joint_valid,
                'orig_joint_trunc': orig_joint_trunc,
                'fit_param_valid': smpl_param_valid,
                'fit_joint_trunc': fit_joint_trunc,
                'is_valid_fit': float(is_valid_fit),
                'is_3D': float(True),
                **raw_smpl_stats,
            }
            return inputs, targets, meta_info
        else:
            inputs = {'img': img, 'joints': joint_coord_img, 'joints_mask': joint_trunc}
            # vi tri bbox so voi camera (CLIFF) -> lifter biet goc nhin cua camera toi nguoi
            inputs['cam_bbox'] = cam_bbox_feat(bbox, cam_param, data['img_shape'], do_flip, rot)
            if cfg.MODEL.get('jotr_pose_cache', ''):
                # [§95] pose 3D JOTR tinh san cho tap test nay (camera that, khong lat / xoay) thay Refiner + lifter
                from utils import jotr_pose_cache
                jp = jotr_pose_cache.lookup(self.data_name, img_path, data['tight_bbox'])
                inputs['jpose'] = np.zeros((17, 3), dtype=np.float32) if jp is None else jp.astype(np.float32)
            targets = {'smpl_mesh_cam': smpl_mesh_cam}
            meta_info = {'bb2img_trans': bb2img_trans, 'img2bb_trans': img2bb_trans, 'bbox': bbox, 'tight_bbox': data['tight_bbox'], 'aid': aid, 'idx': idx, 'img_path':img_path,
                         'img_shape': data['img_shape'], 'raw_joint_coord_img': raw_joint_coord_img}
            if cfg.DATASET.get('pw3d_test_gt2d', False):
                # GT 2D (H36M-17) cho tap test: chieu khop H36M regress tu mesh GT len anh, cung cach nhanh train.
                # Cung khung voi inputs['joints'] (output_hm_shape, truoc khi wrapper chuan hoa ve [-1, 1]).
                # Chi de phan tich (vd sai so 2D detector), KHONG dung trong evaluate().
                gt_h36m_cam = np.dot(self.h36m_joint_regressor, smpl_mesh_cam).astype(np.float32)  # (17, 3) met
                gt_h36m_img = cam2pixel(gt_h36m_cam, cam_param['focal'], cam_param['princpt'])  # (17, 3) pixel anh goc
                gt_xy1 = np.concatenate((gt_h36m_img[:, :2], np.ones_like(gt_h36m_img[:, 0:1])), 1)
                gt_h36m_img[:, :2] = np.dot(img2bb_trans, gt_xy1.transpose(1, 0)).transpose(1, 0)[:, :2]
                gt_h36m_img[:, 0] = gt_h36m_img[:, 0] / cfg.input_img_shape[1] * cfg.output_hm_shape[2]
                gt_h36m_img[:, 1] = gt_h36m_img[:, 1] / cfg.input_img_shape[0] * cfg.output_hm_shape[1]
                gt_trunc = (
                    (gt_h36m_img[:, 0] >= 0) * (gt_h36m_img[:, 0] < cfg.output_hm_shape[2]) *
                    (gt_h36m_img[:, 1] >= 0) * (gt_h36m_img[:, 1] < cfg.output_hm_shape[1])
                ).reshape(-1, 1).astype(np.float32)
                targets['orig_joint_img'] = gt_h36m_img.astype(np.float32)  # cot z = do sau tuyet doi (met), giong nhanh train
                meta_info['orig_joint_valid'] = np.ones((len(self.h36m_joints_name), 1), dtype=np.float32)
                meta_info['orig_joint_trunc'] = gt_trunc  # 1 = khop GT nam trong khung crop
                if dense_vertex_ids() is not None:
                    # Nhan 2D day (dinh mesh GT co dinh) cho danh gia Refiner day, cung cach voi mau train
                    targets['dense_img'], meta_info['dense_trunc'] = project_dense(smpl_mesh_cam, cam_param, img2bb_trans)
                if cfg.DATASET.get('debug_mesh2d', False):          # chi de ve kiem tra (vis_dense2d)
                    targets['mesh_img'] = project_points(smpl_mesh_cam, cam_param, img2bb_trans)[0]
            return inputs, targets, meta_info

    def random_idx_eval(self, outs, index):
        annots = self.datalist
        eval_result = {'mpjpe': [], 'pa_mpjpe': [], 'mpvpe': []}
        for out, idx in zip(outs, index):
            annot = annots[idx]
            mesh_gt_cam = out['smpl_mesh_cam_target']
            pose_coord_gt_h36m = np.dot(self.h36m_joint_regressor, mesh_gt_cam)
            # debug
            # root_h36m_gt = pose_coord_gt_h36m[self.h36m_root_joint_idx, :]
            # pose_gt_img = cam2pixel(pose_coord_gt_h36m, annot['cam_param']['focal'], annot['cam_param']['princpt'])
            # pose_gt_img = transform_joint_to_other_db(pose_gt_img, self.h36m_joints_name, self.smpl.graph_joints_name)

            pose_coord_gt_h36m = pose_coord_gt_h36m - pose_coord_gt_h36m[self.h36m_root_joint_idx, None]  # root-relative
            pose_coord_gt_h36m = pose_coord_gt_h36m[self.h36m_eval_joint, :]
            mesh_gt_cam -= np.dot(self.joint_regressor, mesh_gt_cam)[0, None, :]

            mesh_out_cam = out['smpl_mesh_cam']
            pose_coord_out_h36m = np.dot(self.h36m_joint_regressor, mesh_out_cam)
            ### add out['joint_img'] for J3D' evaluation
            mid_j3d = out['joint_img'] # 15, 3
            gt_j3d_30 = np.dot(self.joint_regressor, mesh_gt_cam)
            gt_j3d_15 = gt_j3d_30[self.smpl.idx_list_15]
            gt_j3d_15 = gt_j3d_15 - gt_j3d_15[self.smpl.root_joint_idx, None]  # root-relative
            mid_j3d = mid_j3d - mid_j3d[self.smpl.root_joint_idx, None]  # root-relative
            ### add out['joint_img'] for J3D' evaluation

            ### J3D evaluation
            final_j3d_30 = np.dot(self.joint_regressor, mesh_out_cam)
            final_j3d_15 = final_j3d_30[self.smpl.idx_list_15]
            final_j3d_15 = final_j3d_15 - final_j3d_15[self.smpl.root_joint_idx, None]  # root-relative
            ### J3D evaluation
            pose_coord_out_h36m = pose_coord_out_h36m - pose_coord_out_h36m[self.h36m_root_joint_idx, None]  # root-relative
            pose_coord_out_h36m = pose_coord_out_h36m[self.h36m_eval_joint, :]
            pose_coord_out_h36m_aligned = rigid_align(pose_coord_out_h36m, pose_coord_gt_h36m)

            eval_result['mpjpe'].append(np.sqrt(
                np.sum((pose_coord_out_h36m - pose_coord_gt_h36m) ** 2, 1)).mean() * 1000)  # meter -> milimeter
            eval_result['pa_mpjpe'].append(np.sqrt(np.sum((pose_coord_out_h36m_aligned - pose_coord_gt_h36m) ** 2,
            #                                               1)).mean() * 1000)  # meter -> milimeter
            # eval_result['mpjpe'].append(np.sqrt(
            #     np.sum((mid_j3d - gt_j3d_15) ** 2, 1)).mean() * 1000)  # meter -> milimeter
            # eval_result['pa_mpjpe'].append(np.sqrt(np.sum((final_j3d_15 - gt_j3d_15) ** 2,
                                                          1)).mean() * 1000)  # meter -> milimeter
            mesh_out_cam -= np.dot(self.joint_regressor, mesh_out_cam)[0, None, :]

            mesh_error = np.sqrt(np.sum((mesh_gt_cam - mesh_out_cam) ** 2, 1)).mean() * 1000
            eval_result['mpvpe'].append(mesh_error)

        return eval_result

    def evaluate(self, outs, cur_sample_idx):
        annots = self.datalist
        sample_num = len(outs)
        eval_result = {'mpjpe': [], 'pa_mpjpe': [], 'mpvpe': []}
        pred_list = []
        gt_list = []
        for n in range(sample_num):
            annot = annots[cur_sample_idx + n]
            out = outs[n]

            # h36m joint from gt mesh
            mesh_gt_cam = out['smpl_mesh_cam_target'].copy()
            pose_coord_gt_h36m = np.dot(self.h36m_joint_regressor, mesh_gt_cam)

            pose_coord_gt_h36m = pose_coord_gt_h36m - pose_coord_gt_h36m[self.h36m_root_joint_idx, None]  # root-relative
            pose_coord_gt_h36m = pose_coord_gt_h36m[self.h36m_eval_joint, :]
            mesh_gt_cam -= np.dot(self.joint_regressor, mesh_gt_cam)[0, None, :]

            # TEMP: use PositionNet output
            # pose_out_img = out['joint_img']
            # pose_out_img = denorm_joints(pose_out_img, out['bb2img_trans'])
            # pose_out_img[:, 2] = (pose_out_img[:, 2] / cfg.output_hm_shape[0] * 2. - 1) * (cfg.bbox_3d_size / 2) + root_h36m_gt[None, 2]
            # pose_out_cam = pixel2cam(pose_out_img, annot['cam_param']['focal'], annot['cam_param']['princpt'])
            # pose_coord_out_h36m = transform_joint_to_other_db(pose_out_cam, self.smpl.graph_joints_name, self.h36m_joints_name)

            # h36m joint from output mesh
            mesh_out_cam = out['smpl_mesh_cam'].copy()
            pose_coord_out_h36m = np.dot(self.h36m_joint_regressor, mesh_out_cam)
            # # debug
            # pose_out_img = cam2pixel(pose_coord_out_h36m + root_h36m_gt, annot['cam_param']['focal'], annot['cam_param']['princpt'])
            # pose_out_img = transform_joint_to_other_db(pose_out_img, self.h36m_joints_name, self.smpl.graph_joints_name)
            pose_coord_out_h36m = pose_coord_out_h36m - pose_coord_out_h36m[self.h36m_root_joint_idx, None]  # root-relative
            pose_coord_out_h36m = pose_coord_out_h36m[self.h36m_eval_joint, :]
            pose_coord_out_h36m_aligned = rigid_align(pose_coord_out_h36m, pose_coord_gt_h36m)

            eval_result['mpjpe'].append(np.sqrt(
                np.sum((pose_coord_out_h36m - pose_coord_gt_h36m) ** 2, 1)).mean() * 1000)  # meter -> milimeter
            eval_result['pa_mpjpe'].append(np.sqrt(np.sum((pose_coord_out_h36m_aligned - pose_coord_gt_h36m) ** 2,
                                                          1)).mean() * 1000)  # meter -> milimeter
            mesh_out_cam -= np.dot(self.joint_regressor, mesh_out_cam)[0, None, :]

            # compute MPVPE
            mesh_error = np.sqrt(np.sum((mesh_gt_cam - mesh_out_cam) ** 2, 1)).mean() * 1000
            eval_result['mpvpe'].append(mesh_error)

            if getattr(cfg, 'render', False):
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

            if getattr(cfg, 'vis', False):
                img = cv2.imread(annot['img_path'])
                bbox_to_vis = out['bbox']

                # vis input 2d pose
                # pose_out_img = out['input_joints']
                # pose_out_img = denorm_joints(pose_out_img, out['bb2img_trans'])
                # pose_scores = pose_out_img[:, 2:].round(3)
                # newimg = vis_keypoints_with_skeleton(img.copy(), pose_out_img.T, self.skeleton, kp_thresh=self.openpose_thr, alpha=1, kps_scores=pose_scores)
                # newimg = vis_bbox(newimg, bbox_to_vis, alpha=1)
                # cv2.imwrite(f'./{annot["img_path"].split("_")[-1][:-4]}_{out["aid"]}_input_2dpose.jpg', newimg)

                # vis PositionNet output
                pose_out_img = out['joint_img']
                pose_scores = (out['joint_score']).round(3)
                pose_out_img = denorm_joints(pose_out_img, out['bb2img_trans'])
                pose_out_img = np.concatenate((pose_out_img, pose_out_img[:, :1]), axis=1)
                newimg = vis_keypoints_with_skeleton(img.copy(), pose_out_img.T, self.smpl.graph_skeleton, kp_thresh=0.4, alpha=1, kps_scores=pose_scores)
                newimg = vis_bbox(newimg, bbox_to_vis, alpha=1)
                cv2.imwrite(f'./{annot["img_path"].split("_")[-1][:-4]}_{out["aid"]}_positionnet.jpg', newimg)

                # vis RotationNet output
                pose_out_img = out['joint_proj']

                pose_out_img = denorm_joints(pose_out_img, out['bb2img_trans'])
                pose_out_img = np.concatenate((pose_out_img, pose_out_img[:, :1]), axis=1)
                newimg = vis_keypoints_with_skeleton(img.copy(), pose_out_img.T, self.skeleton,
                                                     kp_thresh=0.4, alpha=1)
                newimg = vis_bbox(newimg, bbox_to_vis, alpha=1)
                cv2.imwrite(f'./{annot["img_path"].split("_")[-1][:-4]}_{out["aid"]}_final.jpg', newimg)

                save_obj(mesh_out_cam, self.face, f'./{annot["img_path"].split("_")[-1][:-4]}_{out["aid"]}_final.obj')

                # vis gt
                pose_gt_img[:, 2] = 1
                newimg = vis_keypoints_with_skeleton(img.copy(), pose_gt_img.T, self.smpl.graph_skeleton,
                                                     kp_thresh=0.4, alpha=1)
                newimg = vis_bbox(newimg, bbox_to_vis, alpha=1)
                cv2.imwrite(f'./{annot["img_path"].split("_")[-1][:-4]}_{out["aid"]}_gt.jpg', newimg)

                save_obj(mesh_gt_cam, self.face, f'./{annot["img_path"].split("_")[-1][:-4]}_{out["aid"]}_gt.obj')

        return eval_result

    def print_eval_result(self, eval_result):
        mpjpe = np.mean(eval_result['mpjpe'])
        pa_mpjpe = np.mean(eval_result['pa_mpjpe'])
        mpvpe = np.mean(eval_result['mpvpe'])
        print('MPJPE from mesh: %.2f mm' % mpjpe)
        print('PA MPJPE from mesh: %.2f mm' % pa_mpjpe)
        print('MPVPE from mesh: %.2f mm' % mpvpe)
        return {
            'mpjpe': mpjpe,
            'pa_mpjpe': pa_mpjpe,
            'mpvpe': mpvpe,
        }



