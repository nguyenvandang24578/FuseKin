import os
import os.path as osp
import sys
import shutil
import yaml
from easydict import EasyDict as edict
import datetime


def init_dirs(dir_list):
    for dir in dir_list:
        if os.path.exists(dir) and os.path.isdir(dir):
            shutil.rmtree(dir)
        os.mkdir(dir)


def _argv_value(flag):
    """Doc gia tri cua --flag tu sys.argv (config.py chay luc import, truoc argparse cua script).
    Ho tro '--flag value' va '--flag=value'."""
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + '='):
            return a.split('=', 1)[1]
    return None


cfg = edict()


""" Directory """
cfg.cur_dir = osp.dirname(os.path.abspath(__file__))
cfg.root_dir = osp.join(cfg.cur_dir, '../../')
cfg.smpl_path = osp.join(cfg.root_dir, 'smplpytorch')
# ---- Ten thu muc thi nghiem ----
# Thu tu uu tien:
#   1) --exp_name <ten>              -> experiment/<ten>
#   2) bien moi truong FUSEKIN_EXP   -> experiment/<ten>
#   3) mac dinh: <ten file cfg>_<MM-DD_HH-MM-SS>  (vd train_teacher_gt_noshape_10-11_00-05-12)
# Script KHONG phai main/train.py (eval, chan doan...) -> experiment/_eval/<ten script>_<thoi gian>
# de khong lam roi thu muc experiment/.
# An toan: neu --exp_name trung voi thu muc DA CO -> bao loi, KHONG xoa (tru khi --resume_training thi dung lai).
VN_TZ = datetime.timezone(datetime.timedelta(hours=7))
_stamp = datetime.datetime.now(tz=VN_TZ).strftime('%m-%d_%H-%M-%S')
_script = osp.splitext(osp.basename(sys.argv[0]))[0] if sys.argv and sys.argv[0] else 'interactive'
_is_train = (_script == 'train')
_exp_name = _argv_value('--exp_name') or os.environ.get('FUSEKIN_EXP', '')
_resume = '--resume_training' in sys.argv
_cfg_arg = _argv_value('--cfg')

if _exp_name:
    save_folder_path = osp.join('experiment', _exp_name)
elif _is_train:
    _stem = osp.splitext(osp.basename(_cfg_arg))[0] if _cfg_arg else 'exp'
    save_folder_path = osp.join('experiment', f'{_stem}_{_stamp}')
else:
    save_folder_path = osp.join('experiment', '_eval', f'{_script}_{_stamp}')

cfg.exp_name = osp.basename(save_folder_path)
cfg.output_dir = osp.join(cfg.root_dir, save_folder_path)
cfg.vis_dir = osp.join(cfg.output_dir, 'vis')
cfg.checkpoint_dir = osp.join(cfg.output_dir, 'checkpoint')

print("Experiment Data on {}".format(cfg.output_dir))
if osp.isdir(cfg.output_dir) and os.listdir(cfg.output_dir):
    if _resume:
        print(f"[config] --resume_training: dung lai thu muc da co, KHONG xoa: {cfg.output_dir}")
        for _d in (cfg.vis_dir, cfg.checkpoint_dir):
            os.makedirs(_d, exist_ok=True)
    elif _exp_name:
        raise SystemExit(f"[config] Thu muc thi nghiem '{cfg.output_dir}' DA TON TAI va khong rong.\n"
                         f"         Doi --exp_name khac, xoa thu muc cu bang tay, hoac them --resume_training.")
    else:
        # Mac dinh co giay -> gan nhu khong trung; neu trung van khong xoa, them hau to.
        cfg.output_dir = cfg.output_dir + '_' + str(os.getpid())
        cfg.exp_name = osp.basename(cfg.output_dir)
        cfg.vis_dir = osp.join(cfg.output_dir, 'vis')
        cfg.checkpoint_dir = osp.join(cfg.output_dir, 'checkpoint')
        print(f"[config] Thu muc trung -> dung {cfg.output_dir}")
        os.makedirs(cfg.output_dir)
        init_dirs([cfg.vis_dir, cfg.checkpoint_dir])
else:
    os.makedirs(osp.dirname(osp.normpath(cfg.output_dir)), exist_ok=True)
    init_dirs([cfg.output_dir, cfg.vis_dir, cfg.checkpoint_dir])

""" Dataset """
cfg.DATASET = edict()
cfg.DATASET.train_list = ['Human36M', 'MuCo', 'MSCOCO', 'CrowdPose']
cfg.DATASET.test_list = ['3dpw', '3dpw-crowd', '3dpw-pc', '3dpw-oc']
cfg.DATASET.workers = 16
# True: che do chi phuc vu train/eval lifter (DiffLifter). Dataset KHONG doc anh (img = tensor rong),
#   KHONG tinh SMPL (H36M, MuCo), tra thang H36M-17 (khong di vong qua SMPL 29 nen khong mat khop).
#   False (mac dinh): hanh vi cu.
cfg.DATASET.lift_only = False
# Nguon 2D dau vao cua 3DPW:
#   'openpose' (mac dinh, hanh vi cu): truong openpose_result trong annotation, thieu Torso/Head_top.
#   'halpe26': file <PW3D>/3DPW_{split}_halpe26.json do tools/extract_halpe26_3dpw.py sinh ra (RTMPose Halpe-26),
#              doi sang H36M-17 du 17 khop (Head_top = dinh dau detector, Torso = trung diem Neck-Hip).
cfg.DATASET.pw3d_2d_source = 'openpose'
# Chi danh gia 3dpw-oc / 3dpw-pc tren cac sequence thuoc TEST (bo sequence trung train/val de tranh ro ri). Mac dinh TAT.
cfg.DATASET.pw3d_ocpc_test_only = False
# Khi train voi 3dpw-train: loai bo TOAN BO sequence (va frame) xuat hien trong 3dpw-test, 3dpw-oc, 3dpw-pc, 3dpw-crowd
# de dam bao 0% giao nhau giua tap train va ca 4 tap danh gia. Mac dinh TAT (hanh vi cu).
cfg.DATASET.pw3d_train_exclude_eval_seqs = False
# Khi train voi 3dpw-train: gop them cac sequence tu 3DPW_latest_validation.json (ket hop voi pw3d_train_exclude_eval_seqs
# de loai bo crowd + oc + pc + test). Mac dinh TAT (hanh vi cu).
cfg.DATASET.pw3d_train_include_val_clean = False
# Gioi han so sequence sach toi da cua 3dpw-train (0 = khong gioi han, giu tat ca; > 0 vd 5 = chi giu 5 sequence dau theo thu tu ten).
cfg.DATASET.pw3d_train_max_seqs = 0
# Nguong score de coi 1 khop Halpe-26 la hop le (mask = 1)
cfg.DATASET.halpe26_conf_thr = 0.3
# joints_mask MEM: khop hop le (score > nguong, nam trong crop) mang gia tri = score Halpe (cat ve [0, 1]) thay vi 1.
# Khop khong hop le van = 0. Ap dung cho Halpe-26 cua H36M / MuCo / 3DPW. Mac dinh TAT (mask nhi phan nhu cu).
cfg.DATASET.lift_soft_conf = False
# Mau train FuseKin (Teacher / Student, co anh) THONG NHAT cho Human36M / MuCo / MSCOCO / CrowdPose
# (lib/utils/fusekin_sample.py): cung bo key voi 3DPW train, 2D Halpe-26, GT 3D / mesh tu SMPL NeuralAnnot,
# MSCOCO / CrowdPose xoay sang camera uoc luong. Can h36m_2d_source / muco_2d_source = 'halpe26'. Mac dinh TAT.
cfg.DATASET.fusekin_unified = False
# 3DPW test: tra them GT 2D (targets['orig_joint_img'] H36M-17, khung output_hm_shape) + meta orig_joint_valid/trunc.
# Chi de phan tich sai so 2D dau vao; evaluate() khong dung. Mac dinh TAT = hanh vi cu.
cfg.DATASET.pw3d_test_gt2d = False
# Refiner 2D (2026-11-03): mau train fusekin_unified (nguon 2D gt_posefix) tra them targets['joint_img_clean']
# (17, 2) = GT 2D TRUOC PoseFix, khung output_hm_shape, cung dinh nghia khop voi 2D dau vao. Khong doi 2D dau vao.
# Mac dinh TAT (bo key giu nguyen nhu cu).
cfg.DATASET.return_clean_2d = False
# Nhan 2D DAY (2026-11-04): file json danh sach dinh SMPL (tools/select_dense_vertices.py, vd config/dense48_fps.json).
# Bat -> mau fusekin_unified va 3DPW test (khi pw3d_test_gt2d) tra them targets['dense_img'] (N, 2) khung
# output_hm_shape + meta['dense_trunc'] (N, 1). '' = TAT (bo key nhu cu).
cfg.DATASET.dense2d_vertex_file = ''
# CHI DE VE KIEM TRA (tools/vis_dense2d.py): mau fusekin_unified / 3DPW test (pw3d_test_gt2d) tra them
# targets['mesh_img'] (6890, 2) = toan bo mesh GT chieu vao crop. Mac dinh TAT (khong dung khi train).
cfg.DATASET.debug_mesh2d = False
# Bo meta 'raw_smpl_*' (chi PW3D train tra) de tron 3dpw-train voi 4 bo fusekin_unified ma collate khong loi
# (2026-11-04, ImgLifter day). Mac dinh TAT.
cfg.DATASET.drop_raw_smpl_stats = False
# Tat augmentation xoay (giu scale/flip). Chi dung cho chan doan lifter.
cfg.DATASET.no_rot_aug = False
# Mask khop Halpe SAI bang GT 2D (chi tap TRAIN Human36M / MuCo / MSCOCO / CrowdPose): khop Halpe hop le lech
# GT 2D > nguong (ty le canh crop, vd 0.1) -> mask = 0 (toa do ve 0). Khop khong co GT tuong ung (vd Torso cua COCO)
# khong kiem tra. Ap dung ca lifter (lift_only) va Student (fusekin_unified). 0 = TAT (hanh vi cu).
cfg.DATASET.halpe_gt_mask_thr = 0.0
# Hau to file Halpe-26 cua 3DPW (test / OC / PC / Crowd): '' = 3DPW_{tag}_halpe26.json (trich bang bbox GT, cu);
# '_opbox' = trich bang bbox tu khop OpenPose cua dung nguoi (tools/extract_halpe26_3dpw.py --bbox_source openpose_best)
cfg.DATASET.pw3d_halpe_suffix = ''
# Hau to file Halpe-26 cho split TRAIN cua 3DPW (2026-11-18, ViT lifter): '' = 3DPW_train_halpe26.json (nhu cu);
# vd '_vitpose' = 2D ViTPose (tools/extract_vitpose_3dpw.py). Chi co tac dung khi pw3d_2d_source = 'halpe26'.
cfg.DATASET.pw3d_halpe_train_suffix = ''
# THU NGHIEM ORACLE (2026-10-29): thay 2D dau vao (Halpe) bang GT 2D (orig_joint_img, khung hm) o MOI bo train / test,
# mask = khop GT trong khung crop (conf 1). Dung cho ca lifter (lift_only) va Student. Tu bat pw3d_test_gt2d.
# GT 2D: H36M / MuCo = khop mocap chieu; MSCOCO / CrowdPose / 3DPW = H36M-17 hoi quy tu mesh SMPL chieu. Crop van tu Halpe.
cfg.DATASET.input_2d_gt = False
# KIEU JOTR (viet lai 2026-10-31 de test lifter gt2dnoise, mac dinh TAT = hanh vi cu):
#   input_2d_gt_split: 'all' (oracle, moi bo) | 'train' (chi bo train dung GT 2D; test giu detector)
#   gt2d_input_joints: [] = du 17 khop; danh sach ten -> khop khac mask 0 (vd bo Head_top)
#   gt2d_jitter_std / gt2d_drop_prob / gt2d_lr_swap_prob: nhieu CHI o bo train (toa do [-1, 1]; bo khop; dao cap trai/phai)
#   input_torso_mid: Torso = trung diem Neck-Pelvis (mask = ca 2) o MOI bo (train + test)
cfg.DATASET.input_2d_gt_split = 'all'
cfg.DATASET.gt2d_input_joints = []
cfg.DATASET.gt2d_jitter_std = 0.0
cfg.DATASET.gt2d_drop_prob = 0.0
cfg.DATASET.gt2d_lr_swap_prob = 0.0
cfg.DATASET.input_torso_mid = False
# Nguon 2D dau vao cua Human36M (train + test):
#   'gt_posefix' (mac dinh, giong JOTR): train = GT 2D + nhieu PoseFix, test = GT 2D sach
#   'halpe26'   : Human36M_{split}_halpe26.npz tu tools/extract_halpe26_h36m.py (nguong = halpe26_conf_thr)
cfg.DATASET.h36m_2d_source = 'gt_posefix'
# Thu muc chua Human36M_{split}_halpe26.npz ('' = <jotr_data_root>/Human36M)
cfg.DATASET.h36m_halpe26_dir = ''
# Nguon 2D dau vao cua MuCo (train): 'gt_posefix' (mac dinh, JOTR) | 'halpe26' (MuCo_train_halpe26.npz
#   tu tools/extract_halpe26_muco.py, nguong = halpe26_conf_thr)
cfg.DATASET.muco_2d_source = 'gt_posefix'
# Thu muc chua MuCo_train_halpe26.npz ('' = <jotr_data_root>/MuCo)
cfg.DATASET.muco_halpe26_dir = ''
# Nguon 2D dau vao cua MSCOCO / CrowdPose o nhanh LIFTER (lift_only, train) (2026-10-31):
#   'halpe26'    (mac dinh, hanh vi cu): Halpe-26 detect san (<name>_train_halpe26.npz)
#   'gt_posefix' (giong JOTR dataloader/MSCOCO.py, CrowdPose.py): keypoint annotation + pelvis -> PoseFix
#                (near_joints IoU >= 0.1), mask = khop GT hop le & trong crop. Chi giu nguoi co NeuralAnnot (nhan 3D).
cfg.DATASET.coco_2d_source = 'halpe26'
cfg.DATASET.crowdpose_2d_source = 'halpe26'
# jotr_strict (mac dinh TAT): dong bo 100% voi JOTR o cac cho FuseKin da doi:
#   - MuCo lifter: dau vao doi sang H36M-17 theo TEN GOC MuCo (khong alias Thorax->Neck, Spine->Torso, Head->Nose),
#     giong JOTR MuCo -> SMPL-30 -> H36M-17 (Neck / Torso / Nose mask 0). Nhan 3D van dung alias.
#   - CrowdPose: loc NeuralAnnot nhu JOTR (fit_err < fitting_thr -> bo).
cfg.DATASET.jotr_strict = False
# [2026-11-25] Loc fit NeuralAnnot MSCOCO / CrowdPose theo sai so so voi nhan 2D tay (kieu ARTS, utils/fit_err_filter.py):
#   > 0: bo nguoi co sai so (px luoi output_hm_shape 64) > nguong, doc tu <fit_err_dir>/fit_err_<bo>.npz
#   (tools/fit_err_stats.py). Khi bat: CrowdPose BO QUA quy tac jotr_strict 'fit_err < 5 -> bo' (chay nguoc, experiment.md 61b).
#   Mac dinh 0.0 = TAT (hanh vi cu).
cfg.DATASET.fit_err_thr = 0.0
cfg.DATASET.fit_err_dir = 'experiment/_fit_err_stats'
# [2026-12-01] Sua bug crowdpose_flip_pairs goc cua JOTR (((0,1),(1,2),(3,4),(5,6),(6,7),(8,9),(10,11)) bi chong chi so
# 1 va 6 -> trao Hong <-> Co tay <-> Khuyu <-> Vai khi do_flip=True; xem tools/check_crowdpose_flip.py).
# Mac dinh False = giu hanh vi cu cho cac YAML truoc. True = dung 6 cap chuan ((0,1),(2,3),(4,5),(6,7),(8,9),(10,11)).
cfg.DATASET.fix_crowdpose_flip = False
# Nhan xac suat 4 loai loi PoseFix (jitter, miss, inversion, swap) cua utils/posefix.synthesize_pose (mac dinh 1.0 = JOTR).
# Vd 0.5: loi nhe hon cho lifter (lifter khong co anh de sua loi). Ap dung cho moi bo dung gt_posefix.
cfg.DATASET.posefix_scale = 1.0
# Ban PoseFix vector hoa (utils/posefix.synthesize_pose_fast): cung thu tu goi random -> giong tung bit ban goc, nhanh hon.
# Chi bat sau khi tools/check_posefix_fast.py bao GIONG TUNG BIT.
cfg.DATASET.posefix_fast = False
# [2026-12-10, §92] Du lieu train Student giong JOTR (chi nhanh fusekin_unified, KHONG anh huong lifter / lift_only):
#   mocap_joint_gt: H36M / MuCo -> khop 3D + 2D giam sat lay tu MOCAP (thay khop hoi quy tu mesh fit);
#     MuCo doi ten khop sang H36M-17 nhu JOTR (khop thieu: valid = 0). Fit lech mocap > fitting_thr (25 mm)
#     -> meta smpl_valid = 0: tat loss pose / shape (/ mesh), giu loss khop.
#   keep_2d_only: MSCOCO / CrowdPose giu nguoi KHONG co SMPL fit (chi loss 2D, nhu JOTR). Chi nguon 2D gt_posefix.
cfg.DATASET.mocap_joint_gt = False
cfg.DATASET.keep_2d_only = False
cfg.DATASET.jotr_data_root = os.environ.get(
    'JOTR_DATA_ROOT',
    osp.abspath(osp.join(cfg.root_dir, 'data_final')),
)
cfg.use_gt_info = True
# Truoc day Human36M/MuCo/MSCOCO/CrowdPose doc cfg.update_bbox nhung key nay chua khai bao -> AttributeError.
# False: dung bbox da xu ly trong load_data (hanh vi cua 3DCrowdNet/JOTR).
cfg.update_bbox = False
cfg.input_img_shape = (256, 256)
cfg.output_hm_shape = (64, 64, 64)
cfg.bbox_3d_size = 2
cfg.focal = (5000, 5000)
cfg.princpt = (cfg.input_img_shape[1] / 2, cfg.input_img_shape[0] / 2)
cfg.camera_3d_size = cfg.bbox_3d_size  # alias for get_camera_trans

# Tham so camera ao dung trong model (get_camera_trans / get_coord) va loss chieu 2D
cfg.DATASET.focal = cfg.focal
cfg.DATASET.princpt = cfg.princpt
cfg.DATASET.camera_3d_size = cfg.camera_3d_size

""" Model """
cfg.MODEL = edict()
cfg.MODEL.name = 'teacher'             # 'teacher' (anh + GT 3D) | 'student' (anh + 2D -> DiffLifter)
cfg.MODEL.resnet_type = 50
# Trong so pretrain cho ResNetBackbone: 'spin' (ResNet-50 cua SPIN/HMR) | 'imagenet' (torchvision)
#   | 'simplebaseline' (ResNet-50 2D pose COCO, Xiao et al. 2018, file o MODEL.pose2d_checkpoint) | '' (ngau nhien)
#   | '3dcrowdnet' (ResNet-50 cua 3DCrowdNet, file o MODEL.crowdnet_checkpoint, KHONG chuan hoa ImageNet)
# Bat cai nay thi backbone cung tu chuan hoa anh kieu ImageNet (mean/std) truoc khi trich dac trung.
cfg.MODEL.backbone_pretrained = ''
cfg.MODEL.spin_checkpoint = 'data_final/base_data/spin_model_checkpoint.pth.tar'
# (2026-11-30) checkpoint SimpleBaseline cho backbone_pretrained='simplebaseline' (chi V11Net / V12Net doc);
# rong = tat. Vd 'experiment/pretrained/pose_resnet_50_256x192.pth.tar'
cfg.MODEL.pose2d_checkpoint = ''
# (2026-12-12, §99) checkpoint 3DCrowdNet cho backbone_pretrained='3dcrowdnet' (chi SFNet doc): nap
# 'module.backbone.*' cua ckpt['network']; anh vao RGB [0, 1] KHONG chuan hoa ImageNet (nhu 3DCrowdNet / JOTR).
# rong = tat. Vd 'experiment/pretrained/demo_checkpoint.pth.tar'
cfg.MODEL.crowdnet_checkpoint = ''
# (2026-12-13, §100) Nhieu "mo ho do sau" cho pose lifter LUC TRAIN, CHI mau Human36M (lifter qua sach tren H36M:
# MPJPE17 ~29 mm so voi test ~74-84 mm, §98). Mau duoc chon (xac suat sf_lift_noise_prob): moi xuong chi (8 xuong)
# lat do sau ca nhanh con quanh khop cha voi xac suat sf_lift_noise_bone_p (z' = 2 z_cha - z: giu hinh chieu 2D
# va do dai xuong), roi xoay quanh truc doc qua Pelvis goc deu trong +-sf_lift_noise_rot_deg. Ap cung phep cho lift
# va K gia thuyet. Khong anh huong luc test. Mac dinh TAT.
cfg.MODEL.sf_lift_noise_h36m = False
cfg.MODEL.sf_lift_noise_prob = 0.7
cfg.MODEL.sf_lift_noise_bone_p = 0.25
cfg.MODEL.sf_lift_noise_rot_deg = 15.0
# [sflean_v2, 2026-12-18] Mo rong nhieu mo ho do sau lifter sang ca 4 bo train (khong chi H36M) + nhieu nghieng do sau
#   lien tuc bao toan do dai xuong (dz + eps * L, chuan hoa ve L) de Student khong y lai vao lift. Mac dinh TAT.
cfg.MODEL.sf_lift_noise_all = False
cfg.MODEL.sf_lift_noise_other_prob = 0.45
cfg.MODEL.sf_lift_noise_tilt_std = 0.20
cfg.MODEL.hpe_dim = 256                # chieu token fusion (embed_dim)
cfg.MODEL.TEACHER = './experiment/teacher/checkpoint'   # checkpoint Teacher (Student KD / khoi tao)

# ---- DiffLifter cua Student (dong bang): nhan [x, y, conf] khung crop [-1, 1] + inputs['cam_bbox'] ----
# Kien truc doc tu difflift_cfg trong checkpoint. DATASET.lift_soft_conf PHAI giong luc train lifter (r25_cam: True).
cfg.MODEL.difflift_checkpoint = ''
cfg.MODEL.difflift_steps = 1   # S buoc DDIM; 1 = du doan 1 buoc (tot nhat cho MPJPE, diag muc F)
cfg.MODEL.difflift_k = 1       # K gia thuyet, gop trung binh
# Student v4 (2026-11-05): thay DiffLifter bang Refiner 2D day + ImgLifter (ca hai dong bang). '' = TAT (DiffLifter cu).
cfg.MODEL.imglift_checkpoint = ''          # vd experiment/img_lifter_dense48_3dpw_markov/checkpoint/last.pth.tar
cfg.MODEL.imglift_refiner_checkpoint = ''  # '' = refiner luu trong checkpoint ImgLifter
# FuseKin v8 (2026-11-13, nhanh git v8-e2e, nguoi dung duyet): mang END-TO-END anh lam chinh (lib/models/fusekin_v8.py).
# True -> ARTS.get_model tra V8Net thay ARTS (KHONG nap Refiner / ImgLifter / Student cu). Mac dinh TAT.
cfg.MODEL.v8_e2e = False
cfg.MODEL.v8_dim = 256          # so kenh token (encoder / decoder)
cfg.MODEL.v8_enc_layers = 3     # lop transformer encoder tren 64 token anh
cfg.MODEL.v8_dec_layers = 3     # lop decoder (moi lop hoi quy phan du SMPL + khop 3D)
cfg.MODEL.v8_joint_drop = 0.1   # che ngau nhien khop 2D dau vao luc train (giong JOTR)
# FuseKin v8 M2 (2026-11-14, nguoi dung duyet "lam M2 lun, bo qua M1"): them phan rieng cua FuseKin vao V8. Mac dinh TAT.
#   v8_lifter    : nap Refiner + ImgLifter (dong bang, imglift_checkpoint / imglift_K / imglift_S); pose lifter cong vao
#                  17 query khop (Linear(3, D)) va lam diem xuat phat cua head khop 3D (lop 0 = lifter + phan du).
#   v8_hyp_tokens: K x 17 gia thuyet lifter -> token (Linear(3, D) + ID khop + ID gia thuyet), noi vao bo nho decoder.
#   v8_ik        : mesh = IK HybrIK tu khop 3D da sua (J29 = M x pose17 + delta 7 diem dau chi, twist, beta_xuong + dbeta)
#                  thay hoi quy 6D. Dung lai v6_m_path, v7_bone_*, v7_j29_loss_w, v7_dbeta_w; dat v7_no_pose_param_loss True.
#   v8_hgcn      : HyperGCN (HGraph.create_layers, 1 khoi) tren 17 token khop sau MOI lop decoder.
cfg.MODEL.v8_lifter = False
cfg.MODEL.v8_hyp_tokens = False
cfg.MODEL.v8_ik = False
cfg.MODEL.v8_hgcn = False
# FuseKin v9 (2026-11-14, nguoi dung duyet, lib/models/fusekin_v9.py): Student HOI QUY mesh tu anh + 2D + 3D, lifter chi
# la nguon bang chung (khong neo). True -> ARTS.get_model tra V9Net (can imglift_checkpoint). Mac dinh TAT.
cfg.MODEL.v9_e2e = False
cfg.MODEL.v9_dim = 256
cfg.MODEL.v9_img_enc = 2          # lop encoder tren 64 token anh F32
cfg.MODEL.v9_fuse_layers = 3      # lop fuse (self-attn khop -> cross-attn anh -> FFN -> HyperGCN)
cfg.MODEL.v9_smpl_dec = 3         # lop decoder query SMPL (24 khop + shape + camera)
cfg.MODEL.v9_hgcn = True          # HyperGCN trong moi lop fuse (chi co tac dung khi v9_e2e)
cfg.MODEL.v9_drop3d_sample = 0.2  # modality dropout: ti le mau bo HET token 3D luc train
cfg.MODEL.v9_drop3d_joint = 0.1   # modality dropout: ti le khop bo token 3D luc train
# Chan doan (2026-11-16): luc TEST bo HET token 3D (moi mau, moi khop -> miss3d), chi con anh + 2D. Mac dinh tat.
# Bat qua main/test_student_3dpw_sets.py --drop3d.
cfg.MODEL.v9_test_drop3d = False
# Chan doan D2 (2026-11-17, GOPY.MD): luc TEST tron khop 3D Student (ctx) voi lifter TRUOC IK:
#   j3d = w * lift + (1 - w) * ctx. v9_test_blend < 0 = tat (mac dinh). Mode 'global': w = v9_test_blend moi khop;
#   'opmask': w = 1 o khop OpenPose sot (op_mask = 0), w = v9_test_blend o khop co. Bat qua test_student_3dpw_sets.py --blend.
cfg.MODEL.v9_test_blend = -1.0
cfg.MODEL.v9_test_blend_mode = 'global'
cfg.MODEL.v9_joint_drop = 0.1     # che ngau nhien khop 2D (heatmap + token 2D) luc train; lifter nhan 2D day du
# v9 reliability (2026-11-14, nguoi dung duyet): head doan log loi THAT [3D lifter, 2D Refiner] tung khop (giam sat bang
# GT tren tap train, base._v9_rel_loss) -> cong nhan vao token 2D / 3D. Mac dinh TAT.
cfg.MODEL.v9_reliability = False
cfg.MODEL.v9_rel_w = 0.1          # trong so loss do tin cay (smooth-L1 tren log loi)
# v9 + IK (2026-11-14 23:26, nguoi dung duyet): mesh = IK HybrIK tu khop Student da fuse (ctx_3d) thay hoi quy 6D;
# query SMPL -> twist, token shape -> dbeta. Can v6_m_path, v7_bone_*, v7_j29_loss_w, v7_dbeta_w, v7_no_pose_param_loss True.
cfg.MODEL.v9_ik = False
# v9 reproj (2026-11-14 23:33, nguoi dung duyet): lay mau lai anh theo phep chieu weak-perspective cua khop 3D tam sau
# moi lop fuse (tru lop cuoi), vi tri giam sat bang GT 2D (base._v9_reproj_loss). Mac dinh TAT.
cfg.MODEL.v9_reproj = False
cfg.MODEL.v9_reproj_w = 1.0       # trong so loss vi tri 2D (smooth-L1, don vi [-1, 1])
# --- H1 + H2 (2026-11-17, nguoi dung duyet, PLAN_H1H2.md muc 6; tat ca mac dinh TAT) ---
# H1b: IK HybrIK kha vi (lib/models/hybrik_ik_grad.py): xuong du doan khong detach, bo big_diff, Pelvis giai tich.
cfg.MODEL.v9_ik_grad = False
# H1a: moi lop decoder SMPL du doan phan du cho 29 diem J29 (cong don, khoi tao 0); 22 diem than gioi han
#   v9_res29_body_max x tanh (met), 7 diem dau chi (V7_LIMB_IDX) tu do. Loss J29 29 diem moi lop (v9_j29_all_w,
#   he so lop v3_refine_gamma) + phat |delta than|^2 (v9_res29_reg_w). Can v9_ik.
cfg.MODEL.v9_ik_res29 = False
cfg.MODEL.v9_res29_body_max = 0.04
cfg.MODEL.v9_res29_reg_w = 0.01
cfg.MODEL.v9_j29_all_w = 1.0
# H2: cong theo khop tron khop Student (j3d_s) voi lifter truoc IK: j3d = g.detach() * lift + (1 - g.detach()) * j3d_s.detach()
#   (j3d_s chi hoc tu loss ctx, g chi hoc tu BCE voi nhan g* chuan hoa theo tung khop, v9_gate_w); mat 3D -> g = 0.
cfg.MODEL.v9_gate = False
cfg.MODEL.v9_gate_w = 0.1
# H2b: luot fuse thu hai (chung trong so) voi token 3D = miss3d cho moi mau -> j3d_vis, loss GT 3D (v9_vis_aux_w).
#   Chi la loss phu, khong dua vao tron.
cfg.MODEL.v9_vis_aux = False
cfg.MODEL.v9_vis_aux_w = 0.5
# --- FuseKin v10 (2026-11-18, nguoi dung duyet, lib/models/fusekin_v10.py): mang END-TO-END CHI NHAN ANH + 2D ---
#   KHONG dung ImgLifter, KHONG dung Refiner2D, KHONG dung IK. Dung Khoi The tich 3D 8x8x8 + Lay mau Dong (V3D + F16)
#   + AdaptiveHyperGCN + VPoser dong bang. Mac dinh TAT.
cfg.MODEL.v10_e2e = False
cfg.MODEL.v10_dim = 256
cfg.MODEL.v10_enc_layers = 3
cfg.MODEL.v10_dec_layers = 4
cfg.MODEL.v10_vol_depth = 8
cfg.MODEL.v10_joint_drop = 0.1
cfg.MODEL.v10_vposer_ckpt = 'data_final/base_data/human_model_files/smpl/VPOSER_CKPT'
cfg.MODEL.v10_j17_all_w = 1.0
# [V10 CLIFF, 2026-11-19] cam_bbox (dx, dy, s) kieu CLIFF -> MLP -> cong vao 17 token khop (khoi tao), root_pose_head, cam_head.
#   Lop cuoi khoi tao 0 -> luc dau giong v10. Mac dinh TAT.
cfg.MODEL.v10_cam_bbox = False
# [V10 proj_grad] loss chieu 2D KHONG detach pose; mesh (he camera that) xoay quanh root bang view_rot(-dx, -dy)
#   ve he camera crop truoc khi chieu (chinh xac voi MSCOCO / CrowdPose da xoay view_rot, xap xi voi H36M / MuCo). Mac dinh TAT.
cfg.MODEL.v10_proj_grad = False
# [V10 + ImgLifter, 2026-11-20] Tich hop Refiner2D + ImgLifter (dong bang) vao V10:
#   - v10_lifter: nap img_lifter (MODEL.imglift_checkpoint, K/S = imglift_K/S) + refiner2d dong bang;
#     dua [lift_mean, std_3d*10, ref_xy, ref_logb] vao 17 token khop (khoi tao 0), neo uvd0 cho khop che
#     quanh ref_xy + tin hieu do sau lift_mean[..., 2], cong readout 3D vao root_pose_head (khoi tao 0).
#   - v10_hyp_mem: noi them K x 17 gia thuyet 3D vao memory cross-attn cua decoder (ablation da gia thuyet).
#   - v10_drop3d_sample / v10_drop3d_joint: modality dropout luc train de V10 khong y lai vao lifter.
#   - v10_test_drop3d: chan doan luc test bo het 3D (bat qua test_student_3dpw_sets.py --drop3d).
cfg.MODEL.v10_lifter = False
cfg.MODEL.v10_hyp_mem = False
cfg.MODEL.v10_drop3d_sample = 0.2
cfg.MODEL.v10_drop3d_joint = 0.1
cfg.MODEL.v10_test_drop3d = False
# [RR-FuseKin tren V10, 2026-11-22] Dinh tuyen theo do tin cay (JRE + Asymmetric Routing + Noi ctx -> SMPL):
#   - v10_no_lift_r      : bo duong tat lift_r (Lifter tho) vao root_pose_head (R1 & R2).
#   - v10_rr             : Module 1 (JRE doan (r3D, r2D) + lam hong chuoi chi tren hyp voi xac suat v10_rr_corrupt_prob)
#                          + Module 2A (cong w3D = r3D * (1 - 0.7 * r2D) bao ve khop nhin ro) (R1 & R2).
#     (sua 2026-11-22: lam hong = xoay CUNG 1-2 chuoi chi quanh vai / hong 15-45 do, giu do dai xuong; tang std
#      chi o 50% mau; JRE nhan them phan du chieu 2D weak-perspective cua lift so voi ref_xy.)
#   - v10_rr_hgcn        : Module 2B: dua R_i = (r3D, r2D) vao conf_gate san co cua AdaptiveHyperGCNLayer (R2).
#   - v10_ctx_to_smpl    : Module 3: noi j3d_rel (17x3) va 16 vector huong xuong cua ctx vao root_pose_head & vposer_head (R2).
cfg.MODEL.v10_no_lift_r = False
cfg.MODEL.v10_rr = False
cfg.MODEL.v10_rr_loss_w = 0.2
cfg.MODEL.v10_rr_corrupt_prob = 0.3
cfg.MODEL.v10_rr_tau3d = 0.08
cfg.MODEL.v10_rr_tau2d = 0.08
cfg.MODEL.v10_rr_hgcn = False
cfg.MODEL.v10_ctx_to_smpl = False
# --- FuseKin v11 (2026-11-25, nguoi dung duyet, lib/models/fusekin_v11.py): Reliability-Routed 3D-Kinematic Mesh ---
#   Luong thang gon sach (BO khoi The tich 3D 8x8x8 & chieu sau uvd khong giam sat):
#     1) JRE doan R_i = (r3D, r2D) voi chi lam hong luc train; tach rieng w3D = keep3d * r3D (khong tu dim 1 - 0.7*r2D)
#        va hop nhat diem lay mau 2D dau giua detector & Refiner theo vis * r2D.
#     2) 4 lop 3D-Anchored HyperGCN Decoder: lay mau F16 + Cross-Attn F8 + AdaptiveHyperGCN, cap nhat khung xuong 3D
#        J^(l) khong co xuong (lop 0: w3D * lift + (1 - w3D) * j3d_vis0 + delta0; lop > 0: cong phan du).
#     3) Kinematics-Grounded VPoser Cascade: dua thang J^(l), 16 huong xuong don vi (co grad) va 16 do dai xuong vao
#        root_pose_head, vposer_head, shape_head (+ CLIFF cam_bbox + view_rot). Mac dinh TAT.
cfg.MODEL.v11_e2e = False
# [sf_e2e] (2026-12-06, nguoi dung duyet) FuseKin Skeleton-First (lib/models/fusekin_sf.py, thiet ke 03_MODEL_ARCHITECTURE_IDEA.md):
#   GD1 khong dung anh (r3D, r2D -> GCN xuong co cong r3D -> j3d_init -> token thuan xuong) -> 4 tang [fusion tach
#   qpos_3d / qpos_2d | HyperGCN sach + 6 cap doi xung] -> head SMPL theo thu tu vat ly chay 1 lan (train: ap phu o
#   tang giua de tinh loss nhu refine_history). Dung lai cac key v11_* (dim, so tang, drop3d, corrupt, bi_attn) va
#   cung bo loss voi v11. Uu tien hon v11_e2e trong models.ARTS.get_model. Mac dinh TAT.
cfg.MODEL.sf_e2e = False
cfg.MODEL.sf_gcn_rounds = 2          # so vong truyen tin cua GCN cay xuong o GD1
# [sf_kinr] (2026-12-07, nguoi dung duyet; experiment.md §80, §76b nang cap 1 + 2). Mac dinh TAT = SF §76.
cfg.MODEL.sf_gcn_mode = 'plain'      # 'kin_attn': GCN GD1 = attention co huong (bias loai canh + log w3d gui) + quet goc -> ngon
cfg.MODEL.sf_layer_rr = False        # True: cham lai r3D moi tang GD2 (sau fusion) -> cong HyperGCN + j3d += (1 - r) * delta
cfg.MODEL.sf_rr_layer_w = 0.0        # he so loss nhan r3D moi tang: exp(-||j3d dau vao tang - GT|| / v10_rr_tau3d), chi mocap
# [sf_dist_bias / sf_no_smpl_fusion] (2026-12-09, nguoi dung duyet; experiment.md §86, tu chan doan §85). Mac dinh TAT.
cfg.MODEL.sf_dist_bias = False       # cross-attn khop <- anh: cong -||xy_khop - vi tri o||^2 / (2 sigma_head^2) (sigma hoc duoc)
cfg.MODEL.sf_no_smpl_fusion = False  # bo 3 smpl_tok khoi fusion (chi khop <-> anh); head dung smpl_tok hang so lam query
# [sf2_e2e / hvf_e2e] (2026-12-08, nguoi dung duyet; experiment.md §81 / §82; lib/models/fusekin_sf2.py). Mac dinh TAT.
#   sf2_e2e: mo hinh 1 = GD1 SkeletonFirst (sf_gcn_mode) + fusion CHI khop <-> anh (bo smpl_tok) + Head G.
#   hvf_e2e: mo hinh 2 = chon gia thuyet theo chuoi chi bang anh + fusion nhu tren + Head G. Uu tien hon sf2 / sf.
cfg.MODEL.sf2_e2e = False
cfg.MODEL.hvf_e2e = False
cfg.MODEL.sf2_fused_cam = False    # (chi mo hinh 1) fused' kieu CAU -> sua nho camera dang dong (khoi tao 0)
cfg.MODEL.sf2_fix_iters = 0        # Head G: so vong sua theo sai lech J_mesh - j3d (moi vong 1 lan SMPL)
# [sf_head_g] (2026-12-14, nguoi dung duyet; experiment.md §109) SF (fusekin_sf.py) dung Head G (GHead, fusekin_sf2.py)
#   thay PhysOrderHead; so vong sua dung lai sf2_fix_iters. Mac dinh TAT (= hanh vi cu, ckpt SF cu nap duoc).
cfg.MODEL.sf_head_g = False
# [sf_ccff] (2026-12-16, nguoi dung duyet; experiment.md §113) tron da muc kieu CCFF (RT-DETR): mem2d sau img_enc (8x8)
#   + layer3 (16x16) + layer2 (32x32) theo 2 chieu -> N8 thay mem2d, N16 thay F16, tang sf_ccff_n32_layer doc N32.
#   Mac dinh TAT (= hanh vi cu, ckpt SF cu nap duoc).
cfg.MODEL.sf_ccff = False
cfg.MODEL.sf_ccff_n32_layer = 2     # tang GD2 lay mau N32 (32x32) thay F16
cfg.MODEL.sf_ccff_csp_n = 2         # so conv 3x3 trong moi khoi CSP
# [sf_head_align_iters] (2026-12-18, nguoi dung duyet) So nhip van bu (root_6d, vposer_z) trong PhysOrderHead o tang
#   cuoi theo sai lech 3D trong he chuan than R_root^T (J_h36m(mesh) - ctx.detach()), giu nguyen shape / cam va giu
#   giam sat nhip 0 luc train de nuoi joint_tok. 0 = TAT (mac dinh, giu nguyen hanh vi va checkpoint sflean).
cfg.MODEL.sf_head_align_iters = 0
# [§127 sf_head_res24] (2026-12-19, nguoi dung duyet) 24 query goc xoay SMPL sua phan du 6D tren nhip 0 cua
#   PhysOrderHead (thay align, khong chay chong). Mac dinh TAT.
cfg.MODEL.sf_head_res24 = False
cfg.MODEL.sf_head_res24_layers = 2
cfg.MODEL.sf_head_res24_vown_gate = False   # chi co tac dung khi sf_front_aux (sflean_v2)
cfg.MODEL.sf_res24_pose_mocap_only = False  # True = chi tinh smpl_pose cuoi tren mocap; False = tinh ca 4 bo
# [sflean_v2, 2026-12-18] FrontSurfHead tren N16 (v_own + d_front + p_part 15 lop) + DeformBoneReader (3 diem linh hoat
#   doc than xuong, cong V_own, bang chung do sau mat truoc + la ban lat dau bao toan do dai xuong) + Bone InfoNCE proj.
#   Tat ca mac dinh TAT (= giu nguyen 100% hanh vi va state_dict cua sflean / sflean_align2).
cfg.MODEL.sf_front_aux = False
cfg.MODEL.sf_deform_bone = False
cfg.MODEL.sf_nce_proj = False
# [§132 sf_head_last_only] (2026-12-23, nguoi dung duyet) Chi chay PhysOrderHead va giai ma VPoser + SMPL 1 lan o tang
#   cuoi L3 luc train (refine_history rong = don 100% SMPL loss vao tang cuoi giong JOTR L=1, cat 3/4 so lan goi SMPL).
#   Mac dinh TAT (= giu nguyen 100% hanh vi va state_dict cua sflean / sflean_v2).
cfg.MODEL.sf_head_last_only = False
# [§133 sflean_v3] (2026-12-24, nguoi dung duyet)
#   - sf_jnce_proj: projector 128 chieu tren N16 cho Joint-Identity & Occluder InfoNCE (chi chay luc train, 0 FLOPs test).
#   - sf_head_v3  : PhysOrderHead ma hoa (j3d_c, bdir) theo 5 chuoi chi giai phau khop 1-1 voi body_tok (B, 5, D)
#                   + 1 lop EncLayer lien chuoi + dua bu tia nhin crop cam_r vao truy van pose_read va vz_h.
cfg.MODEL.sf_jnce_proj = False
cfg.MODEL.sf_head_v3 = False
# [if_e2e] (2026-12-25, nguoi dung duyet) FuseKin IF-Gate (lib/models/fusekin_if.py):
#   Image-First + Occlusion-Gated 3D Skeleton Prior + 4-layer Cascade SMPL Decoder (doc ca N8 va N16/N32, diem chieu
#   vong lap tu chinh mesh SMPL -> triet tieu do roi ctx -> mesh). Mac dinh TAT (= giu nguyen 100% hanh vi cu).
cfg.MODEL.if_e2e = False
cfg.MODEL.if_drop3d_sample = 0.35   # xac suat drop3d toan mau trong IF-Gate (chong luoi bam lift)
cfg.MODEL.if_drop3d_joint = 0.15    # xac suat drop3d tung khop trong IF-Gate
cfg.MODEL.if_surf_evid = False      # True: bom bang chung be mat lo ro V_own * MLP([xy, D_front, P_part]) vao joint_tok
cfg.MODEL.if_n16_enc_layers = 0     # 0 = TAT (giu nguyen hanh vi/ckpt cu); >0 = so EncLayer self-attn tren N16 sau CCFF
cfg.MODEL.if_hgcn_all = False       # False = chi bat HyperGCN o L0 & L3 (cu); True = bat ca L0..L3 (cap nhat body_tok moi tang)
cfg.MODEL.if_internal_j3d = False   # True: IFHead tu du doan J17 + 1D depth bins noi bo (bo ImgLifter 3D roi, giu Refiner2D)
cfg.MODEL.if_lift_geom4 = False     # True: bom hinh hoc xuong (lift_crop, std3, bdir, blen, g) vao h_root/h_pose/h_shape o L0..L3
cfg.MODEL.if_internal_j3d_w = 0.5   # trong so SmoothL1 cho J17 noi bo o L0..L3 (chi is_3D == 1 + sup3d_pseudo_skel_w)
cfg.MODEL.if_internal_zbin_w = 0.2  # trong so CE mem Gauss 1D cho z_logits o L0..L3
cfg.MODEL.if_internal_zbins = 64    # so bin do sau 1D trong [-zrange, +zrange] met
cfg.MODEL.if_internal_zrange = 1.0  # pham vi do sau 1D root-relative (met)
cfg.MODEL.v11_dim = 256
cfg.MODEL.v11_enc_layers = 3
cfg.MODEL.v11_dec_layers = 4
cfg.MODEL.v11_joint_drop = 0.1
cfg.MODEL.v11_drop3d_sample = 0.2
cfg.MODEL.v11_drop3d_joint = 0.1
cfg.MODEL.v11_test_drop3d = False
cfg.MODEL.v11_rr_corrupt_prob = 0.3
cfg.MODEL.v11_bi_attn = False              # True: Cross-Attention 2 chieu Anh <-> Khop trong BiCrossFusionBlock
# [V11.2 Neural-Kinematic Upgrade, 2026-11-27, nguoi dung duyet -- 100% thuan mang no-ron, KHONG IK]:
#   - v11_res6d_head   : PerJointNeuralSMPLHead (VPoser tho + 24 token khop SMPL doc xuong 3D qua HGraphBlockSMPL24
#                        du doan phan du xoay 6D tung khop R_cuoi = R_VPoser @ dR_k).
#   - v11_pose_tok_drop: Xac suat dropout pose_tok luc train tren mau co 3D (vd 0.3) -> buoc head hoc tu khung xuong j3d.
#   - v11_consist_w    : Trong so loss tu nhat quan SmoothL1(J_h36m @ Mesh, ctx_3d.detach()) o moi tang decoder.
#   - v11_learn_gate   : Cong no-ron hoc duoc o lop 0 thay w3d = r3d tho (bias +2.0 -> chong pha loang lift o khop tot).
#   - v11_ref_heatmap  : Ve heatmap stride-4 cho ResNet-50 tu ref_xy cua Refiner2D khi co 3D (tu ve OpenPose khi drop3d).
cfg.MODEL.v11_res6d_head = False
cfg.MODEL.v11_pose_tok_drop = 0.0
cfg.MODEL.v11_consist_w = 0.0
cfg.MODEL.v11_learn_gate = False
cfg.MODEL.v11_ref_heatmap = False
# (2026-12-02) FuseKin v11 + IK lai (nguoi dung duyet), mac dinh TAT:
#   - v11_ik_head      : thay head VPoser bang IK HybrIK tu khung xuong ctx (j3d tang cuoi): J29 = M x j3d,
#                        beta = beta_xuong + dbeta, twist tu cap token cha-con; 7 khop dau chuoi (2 co chan, 2 ban chan,
#                        dau, 2 co tay) = goc IK x phan du 6D doan TRUC TIEP tu token anh (M khong biet huong dau chi).
#                        IK chi o tang cuoi (refine_history rong). Dung lai v6_m_path, v7_bone_gn_iters, v7_bone_beta_reg,
#                        v7_dbeta_w; BAT BUOC v7_no_pose_param_loss: True.
#   - v11_ctx_reproj_w : (G1) trong so loss chieu 2D truc tiep cho ctx_3d (khung xuong) len anh: H36M/MuCo so 2D mocap,
#                        MSCOCO/CrowdPose so nhan tay hand17 (khi sup2d_aux_hand). Bu gradient ma IK chan (IK detach xuong).
cfg.MODEL.v11_ik_head = False
cfg.MODEL.v11_ctx_reproj_w = 0.0
# --- FuseKin v12 (2026-11-29, nguoi dung duyet, lib/models/fusekin_v12.py): CM-PSHT 100% Thuan Mang No-ron ---
#   Cross-Modal Part-Surface Hypergraph Transformer (KHONG IK, KHONG VPoser, KHONG nhanh xuong trung gian ctx_3d):
#     - v12_use_lifter_lat : Cau noi phan bo an Diffusion (h_diff 512 chieu + DeepSets tren K gia thuyet).
#     - v12_use_dense_surf : Lay mau F16 tai du 65 diem (17 khop + 48 dinh be mat Mesh) dieu bien exp(-log_b).
#     - v12_hyper_fusion   : Sieu do thi Bo phan-Be mat M sieu canh (10 Soft-Anatomical + 6 Global) + Gated Fusion.
#     - v12_self_check     : Phan hoi tu kiem chung vong kin (sai lech 3D & chieu 2D cua Mesh tang l -> tang l+1).
#     - v12_rotmat_loss    : Tinh smpl_pose trong AWL bang L1 tren Ma tran xoay 3x3 (thay L1 axis-angle).
#   Tat ca key mac dinh TAT de giu nguyen 100% hanh vi cua cac phien ban truoc.
cfg.MODEL.v12_e2e = False
cfg.MODEL.v12_dim = 512
cfg.MODEL.v12_heads = 8
cfg.MODEL.v12_mlp_ratio = 2.0
cfg.MODEL.v12_dropout = 0.1
cfg.MODEL.v12_enc_layers = 3
cfg.MODEL.v12_dec_layers = 4
cfg.MODEL.v12_num_hyperedges = 16
cfg.MODEL.v12_hyper_fusion = False
cfg.MODEL.v12_use_lifter_lat = False
cfg.MODEL.v12_use_dense_surf = False
cfg.MODEL.v12_self_check = False
cfg.MODEL.v12_drop3d_prob = 0.1
cfg.MODEL.v12_test_drop3d = False
cfg.MODEL.v12_rotmat_loss = False
cfg.MODEL.imglift_K = 5                    # so gia thuyet, gop trung binh
cfg.MODEL.imglift_S = 2                    # so buoc DDIM
# True: 2D cho Student (heatmap [A], PE, [B], feedback [D]) = 17 khop 2D cua Refiner (mask = 1 moi khop) thay 2D detector
cfg.MODEL.student_2d_from_refiner = False
# Student v5 (2026-11-07): giai ma 3D tu ctx (sau HyperGCN) -> vector xuong cha -> con -> MLP cong vao query SMPL.
# v5_ctx_loss_w: trong so loss smooth-L1 ctx_3d vs GT (nhu privileged). Mac dinh TAT.
cfg.MODEL.v5_bone_query = False
cfg.MODEL.v5_ctx_loss_w = 1.0
# Student v6 (2026-11-08): mesh neo vao hinh hoc qua IK giai tich (HybrIK). Mac dinh TAT.
#   pose17 = lift + delta17(ctx) [ctx_3d, loss v5_ctx_loss_w] -> J29 = M x pose17 + delta29(query) -> IK (beta, twist)
#   -> goc SMPL -> get_coord nhu cu. Moi delta / twist khoi tao 0 -> luc dau = baseline "lifter + M + IK" (§19).
#   v6_m_path: anh xa M (29 x 17) tu tools/fit_h36m_to_smpl29.py. v6_j29_loss_w: smooth-L1 J29 vs GT29 (tu mesh GT).
#   v6_delta17 / v6_delta29 / v6_twist: bat / tat tung phan (ablation); False = giu co dinh (delta 0, twist 0).
cfg.MODEL.v6_ik = False
cfg.MODEL.v6_m_path = 'data_final/h36m17_to_smpl29.npy'
cfg.MODEL.v6_delta17 = True
cfg.MODEL.v6_delta29 = True
cfg.MODEL.v6_twist = True
cfg.MODEL.v6_j29_loss_w = 1.0
# Khoa ma tran sieu canh p_adj / b_adj cua HyperGCN (khong sua hypergraph.py). Ly do: §17 (v4 tong cot ve 0 -> BN no).
cfg.MODEL.hgcn_freeze_adj = False
# Student v7 (2026-11-09): mesh NEO theo pose lifter, Student chi doan phan BE MAT. Mac dinh TAT.
#   Pose : J29 = M x pose3d (than giu nguyen) + delta 7 diem dau chi {10,11,22,23,24,27,28} (body_tok) -> IK
#          twist tu part_tok (doan chi chua xuong). v7_delta17: cho Student sua 17 khop (CHI de ablation).
#   Shape: beta = beta_xuong (Gauss-Newton tu do dai 16 xuong H36M cua pose3d, khong tham so) + dbeta (body_tok, anh)
#   Loss : bo loss tham so pose (v7_no_pose_param_loss), bo privileged (v7_no_privileged), J29 chi 7 diem dau chi,
#          + v7_dbeta_w * TB(dbeta^2). Dung chung v6_m_path, hgcn_freeze_adj. v7_no_hgcn: bo qua HyperGCN (ablation).
cfg.MODEL.v7_anchor = False
cfg.MODEL.v7_part_readout = True       # doc token sieu canh (10 doan chi, 5 chi/than) sau HyperGCN
cfg.MODEL.v7_twist = True
cfg.MODEL.v7_delta_limb = True
cfg.MODEL.v7_dbeta = True
cfg.MODEL.v7_delta17 = False
cfg.MODEL.v7_no_hgcn = False
cfg.MODEL.v7_bone_gn_iters = 3          # so buoc Gauss-Newton giai beta tu do dai xuong
cfg.MODEL.v7_bone_beta_reg = 1e-4       # lambda * |beta|^2 trong Gauss-Newton (residual tinh bang met; J^T J ~ 1e-3)
cfg.MODEL.v7_dbeta_w = 0.01
cfg.MODEL.v7_j29_loss_w = 1.0
cfg.MODEL.v7_no_pose_param_loss = False
cfg.MODEL.v7_no_privileged = False
# HyperGCN tren 24 token query SMPL (2026-11-12, lib/models/hypergraph_smpl.py): sau pose_context_attn, truoc head be mat
#   (twist, delta dau chi) -> du doan trong cung chuoi chi nhat quan. Sieu canh 10 part / 5 body bam sat H36M cua
#   HyperDiff. Layer scale 1e-5 -> luc dau = khong co. Ma tran sieu canh khoa theo hgcn_freeze_adj. Mac dinh TAT.
cfg.MODEL.smpl_hgcn = False
cfg.MODEL.smpl_hgcn_layers = 3
# Gate dieu chinh cap nhat tu anh theo tung khop. Mac dinh TAT.
# g=2*sigmoid(MLP([LN(joint),LN(image_update),log1p(std*10)])), khoi tao g=1; std tu K gia thuyet rieng
# (difflift_spread_steps / difflift_spread_k), pose chinh van S1/K1.
cfg.MODEL.difflift_spread_gate = False
cfg.MODEL.difflift_spread_gate_zero = False   # Doi chung: chi thay std dau vao gate bang 0, van sinh K.
cfg.MODEL.difflift_spread_gate_hidden = 64
cfg.MODEL.difflift_spread_steps = 5
cfg.MODEL.difflift_spread_k = 20

# ---- Teacher: ep Teacher phai dung anh ----
# Head tham do: doan joint 3D CHI tu token anh dau vao fusion (do/ep nhanh anh mang thong tin tu the).
cfg.MODEL.img_probe = False
cfg.MODEL.img_probe_w = 0.1
# Che (dat 0) mot phan khop GT luc train (Teacher_Trainer._corrupt_joints), tang dan trong warmup epoch dau.
cfg.MODEL.teacher_joint_corrupt_prob = 0.0
cfg.MODEL.teacher_joint_corrupt_warmup_epochs = 5
# Trong so loss tham so shape (beta). Beta GT cua 3DPW thuoc SMPL theo gioi tinh,
# model dung SMPL neutral -> beta GT co the day sai kich thuoc co the. 1.0 = binh thuong; 0 = tat han.
cfg.MODEL.shape_param_loss_w = 1.0

# ---- Student: KD feature / privileged (Student_Trainer) ----
# loss = kd_hard_w*hard + kd_lambda*KD + privileged. KD o 3 diem noi (trong so 0 = tat diem do).
# False -> Student khong Teacher: khong KD, khong khoi tao tu Teacher (baseline)
cfg.MODEL.student_use_kd = True
cfg.MODEL.init_student_from_teacher = True
cfg.MODEL.kd_w_proj = 1.0
cfg.MODEL.kd_w_joint = 1.0
cfg.MODEL.kd_w_global = 1.0
cfg.MODEL.priv_beta = 0.05
cfg.MODEL.kd_feat_dist = 'mse'       # 'mse': MSE(Linear(LN(s)), LN(t)) qua projector | 'cos': 1 - cos(LN(s), LN(t))
# KD quan he: thay loss joint bang MSE ma tran cosine LN token sau fusion; global giu nguyen.
cfg.MODEL.kd_joint_relation = False
# Chi log norm gradient tren tham so fusion o batch dau moi epoch, khong doi gradient optimizer.
cfg.MODEL.kd_joint_relation_log_grad = False
cfg.MODEL.kd_lambda = 1.0
cfg.MODEL.kd_hard_w = 1.0

# ---- FuseKin-v3 (2026-10-26): moi module mac dinh TAT -> kien truc / hanh vi v2 ----
# [A] Backbone: fine-tune ResNet (lr = TRAIN.lr * v3_bb_lr_scale; BN giu thong ke) va/hoac ghep heatmap 2D Halpe
#     vao feature stride 4 (Conv3x3 khoi tao 0, 3DCrowdNet). Heatmap Gauss sigma tinh theo o 64x64.
cfg.MODEL.v3_bb_finetune = False
cfg.MODEL.v3_bb_lr_scale = 0.1
cfg.MODEL.v3_bb_heatmap = False
cfg.MODEL.v3_heatmap_sigma = 2.0
# [2026-12-10, §92] Heatmap 2D vao backbone Student dung 30 khop SMPL (co mat / tai) nhu JOTR thay vi H36M-17.
#   Dataset tra them inputs['joints30'], ['joints30_mask']; Refiner / lifter van dung 17 khop.
cfg.MODEL.heatmap_30 = False
# [2026-12-11, §95] Pose 3D dau vao Student lay tu cache pose JOTR (JOTR/cache_pose_fusekin.py) thay Refiner + ImgLifter.
#   '' = tat. Co gia tri = thu muc chua jpose_<bo>.pkl. Refiner bo: ref_xy = 2D dau vao, ref_logb = 0 (khop mask 0 -> 4), K = 1.
cfg.MODEL.jotr_pose_cache = ''
# [2026-12-11, §95b] Pose 3D dau vao Student = JOTR chay TRUC TIEP moi batch (dong bang, eval, no_grad) tren dung crop da aug.
#   Can 2D SMPL-30 (joints30, nhu JOTR) -> dataset tra joints30 nhung heatmap Student van 17 khop (tru khi heatmap_30).
#   jotr_online_view_rot: nhan COCO / CrowdPose bi xoay view_rot (camera ao -> camera uoc luong); True = xoay pose JOTR cung
#   view_rot cho cac mau do (chon theo tools/check_jotr_online.py). Refiner / lifter khong chay (nhu jotr_pose_cache).
cfg.MODEL.jotr_pose_online = False
cfg.MODEL.jotr_online_ckpt = 'JOTR/checkpoint/3dpw_best_ckpt.pth.tar'
cfg.MODEL.jotr_online_view_rot = False
# [B] Feature anh F16 (layer3) + F8 (layer4) lay tai khop 2D -> cong vao token khop (Linear khoi tao 0).
cfg.MODEL.v3_joint_feat = False
# [B'] Bias attention theo so hop tren khung xuong trong self-attn giua cac khop (BlockGCN), khoi tao 0.
cfg.MODEL.v3_hop_bias = False
# [C] Head phan bo do sau tung khop (PandaPose): phan loai v3_depth_bins bin trong [-R, R] met (tuong doi pelvis),
#     CE mem (sigma 1 bin) trong so v3_depth_loss_w; do sau ky vong + entropy cong vao token khop (khoi tao 0).
cfg.MODEL.v3_depth_head = False
cfg.MODEL.v3_depth_bins = 64
cfg.MODEL.v3_depth_range = 1.0
cfg.MODEL.v3_depth_loss_w = 0.1
# [D] Tinh chinh lap kieu ReFit: so buoc (0 = tat), GRU tung tham so (24 goc + shape + camera), feedback = feature
#     tai khop da chieu (cua so 3x3 tren F16) + sai lech 2D Halpe x conf + cam_bbox; dropout theo khop; loss moi buoc
#     trong so gamma^(so buoc con lai).
cfg.MODEL.v3_refine_iters = 0
cfg.MODEL.v3_refine_feat_dim = 32
cfg.MODEL.v3_refine_hidden = 32
cfg.MODEL.v3_refine_dropout = 0.25
cfg.MODEL.v3_refine_gamma = 0.85
# [E] Loss khop 3D co do bat dinh hoc duoc tung khop (|e| / sigma + log sigma) va nhieu 2D luc train Student
#     (ti le mau v3_pose2d_noise_prob; 0 = tat): jitter std (toa do [-1,1]) + mat khop.
cfg.MODEL.v3_joint_uncert = False
cfg.MODEL.v3_pose2d_noise_prob = 0.0
cfg.MODEL.v3_pose2d_noise_std = 0.02
cfg.MODEL.v3_pose2d_drop_prob = 0.05

""" Train Detail """
cfg.TRAIN = edict()
cfg.TRAIN.sf_res24_reg_w = 0.01            # [§127] phat ||delta_6d||^2 cua res24
# [SF-lean §123] BCE dau do sau tung xuong (moi tang GD2) + nguong |dz GT| (m) de tinh xuong
cfg.TRAIN.sf_sign_w = 0.0
cfg.TRAIN.sf_sign_min_dz = 0.03
# [sflean_v2, 2026-12-18] pos_weight BCE dau xuong (1.0 = nhu cu), dan che khuat online trong batch (0 = tat),
#   loss phu be mat lop truoc FrontSurfHead (0 = tat), va InfoNCE dau do sau xuong & vat che (0 = tat).
cfg.TRAIN.sf_sign_pos_w = 1.0
cfg.TRAIN.sf_occ_paste_prob = 0.0
cfg.TRAIN.sf_front_w = 0.0
cfg.TRAIN.sf_nce_w = 0.0
cfg.TRAIN.sf_nce_tau = 0.10
# [§133 sflean_v3, 2026-12-24] Joint-Identity & Occluder InfoNCE tren N16 (ca 4 bo train) + EMA trong so cho Student.
cfg.TRAIN.sf_jnce_w = 0.0
cfg.TRAIN.sf_jnce_tau = 0.10
cfg.TRAIN.ema_decay = 0.0
# [sflean_dinov3, 2026-12-20] KD dac trung DINOv3 dong bang vao N16 (chi luc train, 0 chi phi luc test).
cfg.TRAIN.sf_dino_w = 0.0
cfg.TRAIN.sf_dino_ckpt = ''
cfg.TRAIN.sf_dino_repo = 'dinov3'
cfg.TRAIN.sf_dino_dim = 384
cfg.TRAIN.sf_dino_mask_occ = False
# [2026-12-28] Relational / Patch-Affinity KD giua ma tran tuong dong 256x256 cua N16 va DINOv3 (0 FLOPs test).
cfg.TRAIN.sf_dino_rel_w = 0.0
cfg.TRAIN.print_freq = 20
cfg.TRAIN.batch_size = 32
cfg.TRAIN.shuffle = True
# Tron nhieu bo train FuseKin theo ti le (theo thu tu DATASET.train_list), vd [0.25, 0.25, 0.25, 0.25].
# [] = TAT (cach cu: MultipleDatasets keo moi bo bang bo lon nhat). samples_per_epoch: so mau / epoch (0 = tong so mau).
cfg.TRAIN.dataset_ratio = []
cfg.TRAIN.samples_per_epoch = 0
# Cach tron bo train (2026-10-29). 'ratio' = nhu tren (dataset_ratio + samples_per_epoch, lay mau co hoan lai);
# 'full' = moi epoch duyet HET hop 4 bo, moi mau dung 1 lan, xao tron (ti le theo kich thuoc bo; bo qua dataset_ratio);
# 'jotr' = kieu 3DCrowdNet / JOTR: nhom 3D (Human36M, MuCo) va nhom 2D (MSCOCO, CrowdPose) keo bang nhau (50 / 50),
#          trong moi nhom ti le theo kich thuoc bo.
cfg.TRAIN.mix_mode = 'ratio'
cfg.TRAIN.begin_epoch = 1
cfg.TRAIN.end_epoch = 20
cfg.TRAIN.scheduler = 'cosine'
cfg.TRAIN.lr = 1e-4
cfg.TRAIN.lr_step = [5, 10, 15]
cfg.TRAIN.lr_factor = 0.95
cfg.TRAIN.warmup_epochs = 1
cfg.TRAIN.min_lr = 1e-6
cfg.TRAIN.optimizer = 'adam'
# Weight decay cho optimizer 'adamw' (va 'sgd'). Mac dinh 0 = nhu cu. JOTR / DPMesh: AdamW, weight_decay 0.01.
cfg.TRAIN.weight_decay = 0.0
cfg.TRAIN.wandb = False
# (2026-12-01) Giao thuc giam sat kieu JOTR cho Student FuseKin (fusekin_unified, 2D gt_posefix); mac dinh TAT = nhu cu.
#   sup3d_mocap_only : loss 3D (smpl_joint_cam, mesh, ctx_3d, j17_layers, JRE-r3D, privileged) CHI tren Human36M / MuCo;
#                      MSCOCO / CrowdPose co meta is_3D = 0 (giong JOTR is_3D=False). smpl_pose / smpl_shape giu 4 bo.
#   sup2d_hand_label : MSCOCO / CrowdPose: loss chieu 2D so 30 khop SMPL (utils/smpl.py, nhu JOTR) chieu tu mesh pred
#                      voi NHAN 2D CHAM TAY doi ten sang SMPL-30 (giong JOTR body_joint_proj), thay cho 2D chieu tu
#                      mesh NeuralAnnot. Human36M / MuCo giu loss chieu H36M-17 (nhan mocap).
cfg.TRAIN.sup3d_mocap_only = False
cfg.TRAIN.sup2d_hand_label = False
#   sup2d_aux_hand   : (2026-12-01) khi bat cung sup2d_hand_label, loss phu v9_reproj va JRE-r2D tren mau is_3D = 0
#                      (MSCOCO / CrowdPose) cung dung nhan 2D cham tay doi sang H36M-17 (hand17_img, hand17_trunc)
#                      thay vi orig_joint_img chieu tu mesh NeuralAnnot. Mac dinh False = nhu cu.
#   sup_norm_valid   : (2026-12-01) chuan hoa theo so khop hop le trong body_joint_proj (de COCO/CrowdPose SMPL-30
#                      khong bi nhe hon H36M/MuCo H36M-17 do chia 30) va chia ctx_loss / j17_layers theo so mau
#                      is_3D == 1 thay vi B khi bat sup3d_mocap_only. Mac dinh False = nhu cu.
cfg.TRAIN.sup2d_aux_hand = False
cfg.TRAIN.sup_norm_valid = False
# (2026-12-13, §103) Khi bat sup3d_mocap_only: THEM loss 3D khung xuong (ctx_3d + cac tang j17 / j3d_init) tren mau
# MSCOCO / CrowdPose (is_3D = 0) voi nhan 3D gia NeuralAnnot (da xoay view_rot, cung quy uoc camera), trong so nay.
# Loss mocap giu NGUYEN nhu cu (chuan hoa rieng); loss gia chuan hoa theo so mau gia. Khong dung cho mesh / SMPL /
# JRE-r3D. 0 = tat (nhu cu). Ly do: knock-out §102d (tang L1 / nhanh part, sym co ich tren mocap, co hai tren in-the-wild).
cfg.TRAIN.sup3d_pseudo_skel_w = 0.0
# (2026-12-25) Khi bat sup3d_mocap_only: THEM loss khop 3D gia (MSCOCO / CrowdPose, is_3D = 0) cho mesh SMPL
# (smpl_joint_cam, ca tang cuoi lan refine_history), cung trong so voi sup3d_pseudo_skel_w de giam lech ctx vs mesh.
# Khong dung cho mesh_loss / smpl_pose / smpl_shape. 0 = tat (nhu cu).
cfg.TRAIN.sup3d_pseudo_mesh_j3d_w = 0.0
# [2026-12-10, §92] Bo loss dinh mesh (mesh_loss) khoi tong loss / AWL (JOTR khong co loss nay). Van log gia tri.
cfg.TRAIN.no_mesh_loss = False

""" DiffLifter (single-frame diffusion 2D->3D, main/finetune_difflifter.py) """
cfg.DIFFLIFT = edict()
# Chi eval_difflifter_3dpw.py dung: GT/loader/noise nhu Student, mac dinh TAT de giu lenh cu.
cfg.DIFFLIFT.eval_student_input = False
cfg.DIFFLIFT.embed_dim = 256           # chieu an Transformer (D3DP goc = 512)
cfg.DIFFLIFT.depth = 4                 # so Spatial Attention blocks (D3DP goc = 8)
cfg.DIFFLIFT.num_heads = 8
cfg.DIFFLIFT.gcn_attn = False          # GCN skeleton + attention song song; TAT = backbone cu
cfg.DIFFLIFT.timesteps = 1000          # T diffusion timesteps khi train
cfg.DIFFLIFT.sampling_timesteps = 5   # S DDIM steps khi inference
cfg.DIFFLIFT.num_proposals = 5        # K hypotheses khi inference
cfg.DIFFLIFT.scale = 1.0              # he so scale toa do 3D truoc khi them noise
cfg.DIFFLIFT.val_set = '3dpw-val'     # tap chon best checkpoint
cfg.DIFFLIFT.save_dir = 'experiment/finetune_difflifter'
cfg.DIFFLIFT.epochs = 100
cfg.DIFFLIFT.lr = 3e-4
cfg.DIFFLIFT.lr_decay = 0.99          # nhan lr moi epoch
cfg.DIFFLIFT.weight_decay = 0.01
cfg.DIFFLIFT.batch_size = 512
cfg.DIFFLIFT.save_freq = 10           # luu checkpoint moi N epoch
cfg.DIFFLIFT.iters_per_epoch = 0      # 0 = chay het dataloader
cfg.DIFFLIFT.print_freq = 50
cfg.DIFFLIFT.balance_datasets = True  # can bang dataset khi tron nhieu nguon
cfg.DIFFLIFT.resume = ''              # checkpoint de resume tu do
# Occlusion augmentation
cfg.DIFFLIFT.joint_drop_prob = 0.1    # xac suat drop tung khop hop le
cfg.DIFFLIFT.limb_drop_prob = 0.1     # xac suat drop ca chi (tay/chan)
cfg.DIFFLIFT.jitter_std = 0.02        # std nhieu 2D (toa do chuan hoa [-1,1])
# Che khuat GIONG THAT (mac dinh TAT): voi xac suat occ_aug_prob moi chi (cang+ban chan / cang+ban tay),
# 2D bi dat SAI CHO (dich ca doan / lay vi tri chi doi xung / dinh vao khop goc) hoac xoa, score bi ha ve gan nguong.
cfg.DIFFLIFT.occ_aug_prob = 0.0
cfg.DIFFLIFT.occ_shift_std = 0.15     # do lech 2D (toa do [-1,1]) khi dat sai cho
# EMA trong so (mac dinh TAT = 0). Bat (vd 0.999) -> eval/luu bang trong so EMA, on dinh hon cho diffusion.
cfg.DIFFLIFT.ema_decay = 0.0
# Danh gia them trong luc train (khong anh huong chon best, best van theo val_set)
cfg.DIFFLIFT.epoch_eval_sets = []     # danh gia MOI epoch, vd ['3dpw']
cfg.DIFFLIFT.full_eval_sets = []      # danh gia moi full_eval_freq epoch, vd ['Human36M', '3dpw-oc', '3dpw-pc']
cfg.DIFFLIFT.full_eval_freq = 5
# Ti le tron dataset moi epoch (theo thu tu train_list), vd [0.4, 0.4, 0.2]. [] = TAT (dung balance_datasets).
# Bat -> lay mau co hoan lai theo ti le, khong lap 3DPW-train ~14 lan/epoch nhu balance.
cfg.DIFFLIFT.dataset_ratio = []
cfg.DIFFLIFT.samples_per_epoch = 0
# Cach tron cac bo train cua lifter: 'ratio' (mac dinh: dataset_ratio / balance_datasets nhu cu) |
# 'jotr': giong JOTR MultipleDatasets([3D (H36M + MuCo), 2D (COCO + CrowdPose)], make_same_len=True)
#   -> 50% mau tu nhom 3D, 50% nhom 2D, trong nhom ti le theo so mau; lay mau co hoan lai, samples_per_epoch mau / epoch
cfg.DIFFLIFT.mix_mode = 'ratio'    # so mau moi epoch khi dung dataset_ratio (0 = tong so mau cac tap)
cfg.DIFFLIFT.drop_rate = 0.0          # dropout trong attention/MLP cua denoiser (chong overfit)
cfg.DIFFLIFT.drop_path_rate = 0.1     # stochastic depth (truoc day co dinh 0.1)
# Cuoi moi epoch: MPJPE S=1 tren N mau CO DINH cua tung bo train (giu augmentation train, seed co dinh
# -> so duoc giua cac epoch). 0 = TAT.
cfg.DIFFLIFT.train_eval_samples = 0
# Chi so chon best tren val_set: 'mpjpe' (mac dinh, hanh vi cu) | 'pa_mpjpe'
cfg.DIFFLIFT.select_metric = 'mpjpe'

""" Selector: chon gia thuyet DiffLifter theo nhom khop bang anh (main/train_selector.py, eval_selector.py) """
# Chi script Selector doc nhom nay; train.py / Teacher / Student khong dung -> khong anh huong run cu.
cfg.SELECTOR = edict()
cfg.SELECTOR.K = 20                   # so gia thuyet DiffLifter (cong pose mac dinh S1/K1 -> K + 1 ung vien)
cfg.SELECTOR.steps = 5                # so buoc DDIM khi sinh gia thuyet
cfg.SELECTOR.use_flip = True          # moi chi them 4 trang thai lat do sau (doan tren / duoi)
# Checkpoint chua 'diff_lifter.*' (vd best.pth.tar cua Student) de ghi de trong so lifter; '' = dung difflift_checkpoint
cfg.SELECTOR.lifter_from_ckpt = ''
cfg.SELECTOR.dim = 256
cfg.SELECTOR.heads = 8
cfg.SELECTOR.enc_layers = 2
cfg.SELECTOR.dec_layers = 2
cfg.SELECTOR.dropout = 0.1
cfg.SELECTOR.tau = 0.02               # met: muc tieu mem softmax(-loi_nhom / tau)
cfg.SELECTOR.ce_w = 1.0               # trong so CE mem
cfg.SELECTOR.exp_err_w = 0.0          # trong so sai so ky vong sum(softmax * loi) (cm); 0 = tat (ban v1)
# Prior pose mac dinh: danh dau phuong an 0 (S1/K1, khong lat) + bias logit khoi tao = gia tri nay. 0 = tat (ban v1).
cfg.SELECTOR.base_prior_init = 0.0
cfg.SELECTOR.lr = 1e-4
cfg.SELECTOR.weight_decay = 1e-4
cfg.SELECTOR.epochs = 20
cfg.SELECTOR.lr_step = [14, 18]
cfg.SELECTOR.lr_factor = 0.1
# Danh gia nhanh moi epoch (chi log + best tham khao). '' = tat. 3dpw-val chua 2 sequence Crowd -> neu bao Crowd thi
# dung last.pth.tar, khong dung best.
cfg.SELECTOR.val_set = ''
cfg.SELECTOR.val_max_samples = 2000

""" Refiner 2D (2026-11-03): anh + 2D detector -> 2D da sua cua DUNG nguoi + do bat dinh tung khop """
# Chi main/train_refiner2d.py, main/eval_refiner2d.py doc nhom nay; train.py / Teacher / Student khong dung.
# Du lieu, batch, ti le bo, lich lr dung chung cfg.DATASET / cfg.TRAIN (base.get_dataloader); thu muc = --exp_name.
cfg.REFINE2D = edict()
cfg.REFINE2D.backbone_pretrained = 'spin'   # 'spin' | 'imagenet'
# Muc tieu 2D: 'clean' = GT annotation truoc PoseFix (can DATASET.return_clean_2d) | 'mesh' = H36M-17 tinh tu mesh GT
# chieu vao crop (targets orig_joint_img, mask orig_joint_trunc) -> cung dinh nghia khop voi GT 3D benchmark
cfg.REFINE2D.target = 'clean'
# Refiner day: so diem 2D day du doan them sau 17 khop (can DATASET.dense2d_vertex_file, target 'mesh'). 0 = TAT.
cfg.REFINE2D.num_dense = 0
# Khoi tao tu checkpoint Refiner khac (vd ban 17 khop): nap moi tensor cung shape; lop 'final' chep 17 kenh dau,
# kenh diem day khoi tao moi. '' = khong.
cfg.REFINE2D.init_ckpt = ''
cfg.REFINE2D.bb_lr_scale = 0.1             # lr backbone = TRAIN.lr * bb_lr_scale (head dung TRAIN.lr)
cfg.REFINE2D.bb_bn_eval = True             # backbone giu thong ke BN pretrain (giong [A]); head BN train binh thuong
cfg.REFINE2D.heat_sigma = 2.0              # sigma Gauss (o luoi 64) cho heatmap dau vao va phan bo muc tieu
cfg.REFINE2D.deconv_ch = 256               # so kenh 3 lop deconv (8x8 -> 64x64)
cfg.REFINE2D.w_coord = 1.0                 # L1 toa do soft-argmax (don vi o luoi 64)
cfg.REFINE2D.w_heat = 0.1                  # CE phan bo softmax heatmap vs Gauss muc tieu (chuan hoa)
cfg.REFINE2D.w_nll = 0.1                   # Laplace NLL cho log_b (loi detach, dac trung vao head detach)
cfg.REFINE2D.input_drop_prob = 0.1         # bo ngau nhien khop dau vao (mask 0) luc train -> hoc dien khop thieu
# [input_corrupt_prob] (2026-12-06, nguoi dung duyet) xac suat 1 mau bi lam hong 2D DAU VAO luc train (nhan dich giu nguyen),
#   mo phong loi OpenPose khi che khuat / dong nguoi; moi mau chon ngau nhien 1 trong 4 kieu: dao trai-phai 1 chi,
#   xoay vong nhan trong 1 chi (kieu bug flip CrowdPose cu), nhay 1-3 khop sang vi tri khop khac, dich ca chi sang
#   nguoi ben canh. 0 = TAT (hanh vi cu).
cfg.REFINE2D.input_corrupt_prob = 0.0
# [save_epoch_ckpt / save_best_set] (2026-12-06) luu checkpoint Refiner: save_epoch_ckpt False -> bo epoch_XX.pth.tar
#   (van luu last.pth.tar); save_best_set = ten tap trong eval_sets (vd '3dpw') -> them best.pth.tar theo Ref px (refine_det)
#   cua danh gia nhanh tap do. Mac dinh giu hanh vi cu (luu moi epoch, khong best). Bao cao van dung last.
cfg.REFINE2D.save_epoch_ckpt = True
cfg.REFINE2D.save_best_set = ''
cfg.REFINE2D.weight_decay = 1e-4
cfg.REFINE2D.eval_sets = ['3dpw', '3dpw-pc', '3dpw-crowd']   # danh gia nhanh moi epoch (chi log, KHONG chon ckpt)
cfg.REFINE2D.eval_max_samples = 3000       # so mau dau moi tap khi danh gia nhanh (0 = toan bo)
cfg.REFINE2D.far_ratio = 0.2               # khop "xa": loi > far_ratio x kich thuoc nguoi (giong compare_2d_sources)

""" ImgLifter (2026-11-04): diffusion 2D -> 3D CO ANH, dung Refiner 2D dong bang (lib/models/img_lifter.py) """
# Chi main/train_img_lifter.py, main/eval_img_lifter.py doc nhom nay; train.py / Teacher / Student / DiffLifter cu khong dung.
# Du lieu, batch, lich lr dung chung cfg.DATASET / cfg.TRAIN (base.get_dataloader); thu muc = --exp_name.
cfg.IMGLIFT = edict()
cfg.IMGLIFT.refiner_ckpt = ''          # checkpoint Refiner 2D (target mesh), vd experiment/refiner2d_jotr_mesh/checkpoint/last.pth.tar
cfg.IMGLIFT.embed_dim = 512
cfg.IMGLIFT.depth = 8
cfg.IMGLIFT.num_heads = 8
cfg.IMGLIFT.mlp_ratio = 2.0
cfg.IMGLIFT.drop_path = 0.1
cfg.IMGLIFT.timesteps = 1000
cfg.IMGLIFT.scale = 3.0                # nhan pose 3D (met) truoc khi them nhieu, giong DiffLifter cu
cfg.IMGLIFT.train_xy_noise = 0.5       # nhieu Gauss std = he so x b cong vao xy Refiner luc train (0 = tat)
cfg.IMGLIFT.input_drop_prob = 0.1      # bo ngau nhien khop dau vao Refiner (det = 0) luc train
cfg.IMGLIFT.weight_decay = 0.01
cfg.IMGLIFT.ema_decay = 0.999
cfg.IMGLIFT.eval_sets = ['3dpw', '3dpw-pc', '3dpw-crowd']   # danh gia nhanh moi epoch (chi log)
cfg.IMGLIFT.eval_max_samples = 3000
# Luu checkpoint lifter (2026-12-04): save_epoch_ckpt=False -> bo epoch_XX.pth.tar (van luu last.pth.tar);
# save_best_set = ten 1 tap trong eval_sets (vd '3dpw') -> luu best.pth.tar theo mpjpe17 (gop mean) cua danh gia nhanh.
# '' = tat. Luu y: danh gia nhanh la tap TEST (eval_max_samples mau dau) -> best la chon theo test.
cfg.IMGLIFT.save_epoch_ckpt = True
cfg.IMGLIFT.save_best_set = ''
# [pseudo_z_w] (2026-12-05) he so truc z (do sau) cua loss lifter tren mau 3D GIA (is_3D == 0: MSCOCO / CrowdPose, mesh NeuralAnnot).
#   1.0 = nhu cu (phat day du x, y, z). 0.0 = KHONG phat z tren mau 3D gia (chi phat x, y); loss goc tren mau do cung nhan he so nay.
#   Mau mocap (Human36M / MuCo, is_3D == 1) luon phat day du. Bat buoc kem TRAIN.sup3d_mocap_only: True (de is_3D = 0 o COCO / CrowdPose).
cfg.IMGLIFT.pseudo_z_w = 1.0
cfg.IMGLIFT.eval_K = 5                 # so gia thuyet / buoc DDIM khi danh gia nhanh
cfg.IMGLIFT.eval_S = 2
cfg.IMGLIFT.eta = 1.0                  # DDIM eta
cfg.IMGLIFT.jpma_max_b = 3.0           # gop jpma: chi chon theo 2D o khop co b <= nguong (o luoi 64)
# ImgLifter day (2026-11-04): so token NGU CANH 2D lay tu diem day cua Refiner day (sau 17 khop), vd 48.
# Can IMGLIFT.refiner_ckpt la Refiner co num_dense >= num_ctx. Token ngu canh chi mang dieu kien, khong co dau ra 3D.
# 0 = TAT (ImgLifter 17 khop nhu cu).
cfg.IMGLIFT.num_ctx = 0
# Lop Markov (2026-11-05, y tuong DiffusionPose AAAI-26): moi block truyen tin giua 17 token khop theo 16 xuong
# H36M (sau self-attn). markov_gate_b: nhan cong sigmoid(a (log_b - c)) -> khop mo ho nhan nhieu tu khop ke.
# Loss giai phau tren x0: w_bone x L1 do dai xuong (met) + w_angle x (cos goc 2 xuong noi tiep)^2. Tat ca TAT mac dinh.
cfg.IMGLIFT.markov_layer = False
cfg.IMGLIFT.markov_gate_b = False
cfg.IMGLIFT.w_bone = 0.0
cfg.IMGLIFT.w_angle = 0.0
# Ban sua theo DiffusionPose; mac dinh TAT de giu ket qua cua YAML/checkpoint cu.
cfg.IMGLIFT.markov_iters = 0             # 0: duong cu; >0: so vong thong diep co huong, khoi tao bang 1
cfg.IMGLIFT.markov_gate_positive = False # True: a = softplus(a_raw) + 1e-6, cong luon tang theo log_b
cfg.IMGLIFT.markov_msg_norm = False     # True: chuan hoa RMS tin nhan moi vong (can markov_iters > 0)
cfg.IMGLIFT.bone_paper = False           # True: cong thuc (4), var GT tren 16 xuong tung pose; khong don vi
# Fine-tune Refiner (backbone ResNet + head) CUNG LUC khi train ImgLifter (2026-11-12, nguoi dung duyet). Mac dinh TAT.
# Loss 3D cua lifter chay vao backbone CHI qua f8 (xy / log_b detach; feat_j von detach trong Refiner) + giu loss 2D
# cua Refiner (target mesh, 17 khop + diem day, giong train_refiner2d.py) x refiner_loss_w.
# lr head Refiner = TRAIN.lr x refiner_lr_scale; lr backbone = lr head x REFINE2D.bb_lr_scale.
# Moi epoch luu Refiner (EMA) canh checkpoint lifter va ghi duong dan vao ck['refiner_ckpt'] -> eval / Student nap tu dong.
cfg.IMGLIFT.refiner_finetune = False
cfg.IMGLIFT.refiner_lr_scale = 0.5      # TRAIN.lr 2e-4 -> head 1e-4, backbone 1e-5 (bb_lr_scale 0.1)
cfg.IMGLIFT.refiner_loss_w = 1.0
# KD o lifter (2026-11-12, nguoi dung duyet). Mac dinh TAT (kd_teacher_ckpt = '').
# Teacher = checkpoint train_img_lifter train bang GT 2D (Refiner cua no lay tu ck['refiner_ckpt']), DONG BANG.
# Moi batch: teacher nhan GT 2D (targets orig_joint_img, mask orig_joint_trunc x orig_joint_valid), student nhan 2D
# nhieu nhu cu, CUNG buoc t va CUNG nhieu. Loss KD = MSE giua token an 17 khop (lop cuoi, truoc head), ca hai qua
# layer_norm khong tham so, trung binh theo khop va kenh, chi mau is_valid_fit, x kd_w, cong vao loss lifter.
cfg.IMGLIFT.kd_teacher_ckpt = ''
cfg.IMGLIFT.kd_w = 0.05
# InfoNCE trong KD (2026-11-12). kd_nce_w 0 = TAT. Chi mau is_valid_fit. kd_nce_mode:
#   'sample' (GIONG lop SimCLR trong DPMesh/common/nets/loss.py): moi MAU 1 vector = 17 token an noi lai (flatten),
#            NT-Xent DOI XUNG: duong = (student_b, teacher_b); am = 2(n - 1) vector con lai cua ca student lan teacher.
#   'joint'  (ban dau cua Claude): anchor = token student (b, j), duong = teacher (b, j), am = moi token teacher khac.
# kd_nce_tau: lop SimCLR cua DPMesh mac dinh 1.0 nhung cho goi khong co trong code phat hanh -> khong biet gia tri ho dung.
cfg.IMGLIFT.kd_nce_w = 0.0
cfg.IMGLIFT.kd_nce_tau = 0.07
cfg.IMGLIFT.kd_nce_mode = 'sample'
# KD tren f8 cua Refiner (2026-11-12, nguoi dung duyet 23:01) = cho 2D duoc tiem vao backbone (tuong ung NKR cua DPMesh):
# f8 student (2D nhieu) phai giong f8 teacher (GT 2D). KHONG phu thuoc buoc nhieu t; gradient vao backbone Refiner
# -> can refiner_finetune. kd_f8_w x TB theo o 8x8 cua ||chuan hoa L2 theo kenh (f8_s) - (f8_t)||^2 (= 2 - 2 cos, trong [0, 4]).
# kd_nce_feat: InfoNCE tinh tren 'hidden' (token an lifter, co duong tat qua t) | 'f8' (1 vector / mau = f8 flatten,
# NT-Xent doi xung nhu SimCLR cua DPMesh; kd_nce_mode khong ap dung).
cfg.IMGLIFT.kd_f8_w = 0.0
cfg.IMGLIFT.kd_nce_feat = 'hidden'
# Khoi tao lifter (+ Refiner neu refiner_finetune) tu last.pth.tar cua run khac (raw + EMA), KHONG nap optimizer.
# '' = train tu dau (nhu cu). Bo qua khi --resume_training.
cfg.IMGLIFT.init_ckpt = ''
# --- SD lifter (2026-11-15, nguoi dung duyet, experiment.md muc 44): thay f8 ResNet-50 cua Refiner bang dac trung
# Stable Diffusion 1.5 + ControlNet theo DPMesh (lib/models/sd_feature.py). Decoder ImgLifter, Refiner (dong bang),
# xy / log_b / feat_j giu nguyen. Mac dinh TAT. Khong dung chung voi refiner_finetune / KD.
cfg.IMGLIFT.sd_enable = False
cfg.IMGLIFT.sd_ckpt = ''                 # control_sd15_openpose.pth (ControlNet 1.0 day du: SD 1.5 + ControlNet, ~5.7 GB)
cfg.IMGLIFT.sd_lora_rank = 64            # LoRA tren U-Net (DPMesh r = 64)
cfg.IMGLIFT.sd_train_control = 'none'    # 'none' = A0 (ControlNet dong bang, giong DPMesh) | 'in_zero' = A | 'full' = B
cfg.IMGLIFT.sd_ctrl_in_init = 'copy_latent'   # conv dau ControlNet (4 + 17 kenh): chep 4 kenh latent | 'random' (DPMesh)
cfg.IMGLIFT.sd_hm_size = 32              # heatmap = luoi latent (256 / 8), DPMesh input_hm_shape 32
cfg.IMGLIFT.sd_hm_sigma = 2.5            # DPMesh sigma
cfg.IMGLIFT.sd_hm_mask_det = True        # khop det = 0 (detector sot / input_drop) -> heatmap 0 (prompt van co toa do)
cfg.IMGLIFT.sd_latent_scale = 1.0        # DPMesh khong nhan 0.18215 (VPDEncoder: encode(x).mode())
cfg.IMGLIFT.sd_img_pm1 = False           # False = anh [0,1] vao VAE (giong DPMesh) | True = [-1,1]
cfg.IMGLIFT.sd_bf16 = True               # autocast bf16 + trong so dong bang luu bf16 (tham so train fp32)
cfg.IMGLIFT.sd_grad_ckpt = False         # gradient checkpointing ResBlock (chi khi thieu bo nho)
cfg.IMGLIFT.sd_lr_scale = 1.0            # lr tham so SD = TRAIN.lr x he so (DPMesh lr_backbone = lr)
cfg.IMGLIFT.sd_eval_ablate = False       # moi epoch: them danh gia nhanh f8 = 0 tren tap eval dau tien
# --- ViT lifter (2026-11-18, nguoi dung duyet; lib/models/vit_lifter.py, main/train_vit_lifter.py) ---
# KHONG Refiner: dieu kien 2D = ViTPose (xy, det, log_b = -log(conf)), anh = ResNet-50 DONG BANG (f8 cho cross-attn,
# feat_j lay mau tu f16 tai khop). Dung chung cac key IMGLIFT (embed_dim, depth, markov_*, w_bone ...). Mac dinh TAT.
cfg.IMGLIFT.vit_glob_img = False         # True: cong vector anh toan cuc (TB f8) vao moi token (kieu GraphormerNet)
cfg.IMGLIFT.vit_enc_pretrained = 'spin'  # trong so ResNet-50 dong bang
cfg.IMGLIFT.vit_logb_eps = 0.01          # log_b = -log(max(conf, eps)); khop thieu -> -log(eps)
# ImgLifter v2 (2026-11-19, nguoi dung duyet): lay mau them f16 (1024 kenh, layer3 ResNet-50 cua Refiner) tai toa do
# xy da sua cua Refiner, noi voi feat_j deconv (256 kenh) -> 1280 kenh. Mac dinh TAT.
cfg.IMGLIFT.use_f16_feat = False
# Direct 3D Lifter (2026-12-31, nguoi dung duyet): hoi quy 1 buoc (J17, sigma_3d) thay diffusion T=1000.
# Tat ca mac dinh TAT de giu nguyen 100% hanh vi / checkpoint ImgLifter cu.
cfg.IMGLIFT.direct_mode = False
cfg.IMGLIFT.direct_nll_w = 0.05
cfg.IMGLIFT.direct_ray_zbin = False
cfg.IMGLIFT.direct_zbins = 64
cfg.IMGLIFT.direct_zrange = 1.0
cfg.IMGLIFT.direct_zbin_w = 0.2
cfg.IMGLIFT.occ_paste_prob = 0.0
cfg.IMGLIFT.refiner_bb_bn_train = False
# Tich luy gradient (chung, 2026-11-15): optimizer.step() sau moi grad_accum batch. 1 = nhu cu.
cfg.IMGLIFT.grad_accum = 1

""" Test Detail """
cfg.TEST = edict()
cfg.TEST.batch_size = 64
cfg.TEST.shuffle = False
# Dataset dung de chon checkpoint best. '' = trung binh moi DATASET.test_list (nhu cu).
# Vd '3dpw-val' voi test_list ['3dpw-val', '3dpw']: chon tren val, test van chay va in ra moi epoch.
cfg.TEST.select_dataset = ''
# Test 1 LAN sau khi train xong (main/train.py nap best.pth.tar roi danh gia tren cac tap nay). [] = khong test cuoi.
# Vd test_list ['3dpw-val'] (moi epoch chi val) + final_test_list ['3dpw'].
cfg.TEST.final_test_list = []
# Luu them checkpoint/best_<tap>.pth.tar cho MOI tap trong DATASET.test_list (theo MPJPE tap do), ngoai best.pth.tar.
# Giong cach JOTR / DPMesh phat hanh 1 checkpoint / tap. Mac dinh tat.
cfg.TEST.save_best_per_set = False


def _update_dict(cfg_sub, v, prefix=''):
    """Recursively update *cfg_sub* (an edict) with values from dict *v*.

    Supports nested edicts: if a value in *v* is a dict AND the corresponding
    key in *cfg_sub* is also an edict, recurse.  Otherwise overwrite directly.
    """
    for vk, vv in v.items():
        if vk not in cfg_sub:
            raise ValueError("{}{} not exist in config.py".format(prefix, vk))
        if isinstance(vv, dict) and isinstance(cfg_sub[vk], edict):
            _update_dict(cfg_sub[vk], vv, prefix='{}{}.'.format(prefix, vk))
        else:
            cfg_sub[vk] = vv


def update_config(config_file):
    exp_config = None
    # Luu ban sao file yml vao thu muc thi nghiem de biet run nay dung config nao.
    try:
        shutil.copyfile(config_file, osp.join(cfg.output_dir, osp.basename(config_file)))
    except Exception as e:
        print(f"[config] Khong sao chep duoc {config_file} vao {cfg.output_dir}: {e}")
    with open(config_file) as f:
        exp_config = edict(yaml.safe_load(f))
        for k, v in exp_config.items():
            if k in cfg:
                if isinstance(v, dict):
                    _update_dict(cfg[k], v, prefix='{}.'.format(k))
                else:
                    if k == 'SCALES':
                        cfg[k][0] = (tuple(v))
                    else:
                        cfg[k] = v
            else:
                raise ValueError("{} not exist in config.py".format(k))

