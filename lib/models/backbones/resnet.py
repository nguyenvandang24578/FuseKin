import os
import pickle

import torch
import torch.nn as nn
from torchvision.models.resnet import BasicBlock, Bottleneck


# Chuan hoa anh kieu ImageNet (ca ImageNet ResNet lan SPIN deu train voi anh RGB da chuan hoa nhu vay)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BACKBONE_PREFIXES = ('conv1.', 'bn1.', 'layer1.', 'layer2.', 'layer3.', 'layer4.')


class _NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith('numpy._core'):
            module = module.replace('numpy._core', 'numpy.core', 1)
        return super().find_class(module, name)


class _PickleShim:
    Unpickler = _NumpyCompatUnpickler
    load = pickle.load
    Pickler = pickle.Pickler
    dump = pickle.dump


class ResNetBackbone(nn.Module):
    """Image backbone that exposes both spatial features and ARTS tokens.

    Anh dau vao: RGB trong [0, 1]. Buoc chuan hoa (img - input_mean) / input_std nam NGAY TRONG backbone:
      - mac dinh input_mean = 0, input_std = 1 (khong chuan hoa) -> giong het hanh vi cu;
      - load_pretrained() dat ve gia tri ImageNet.
    input_mean / input_std la buffer luu trong checkpoint (backbone.input_mean / backbone.input_std), nen checkpoint
    train voi backbone pretrain tu dung dung chuan hoa khi nap lai, bat ke config luc test.
    """

    def __init__(self, resnet_type=50, frozen_bn=False):
        super().__init__()
        specs = {
            18: (BasicBlock, [2, 2, 2, 2], 512),
            34: (BasicBlock, [3, 4, 6, 3], 512),
            50: (Bottleneck, [3, 4, 6, 3], 2048),
            101: (Bottleneck, [3, 4, 23, 3], 2048),
            152: (Bottleneck, [3, 8, 36, 3], 2048),
        }
        if resnet_type not in specs:
            raise ValueError(f'Unsupported ResNet type: {resnet_type}')

        self.resnet_type = resnet_type
        block, layers, self.out_channels = specs[resnet_type]
        norm_layer = FrozenBatchNorm2d if frozen_bn else nn.BatchNorm2d
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0], norm_layer=norm_layer)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, norm_layer=norm_layer)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, norm_layer=norm_layer)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, norm_layer=norm_layer)

        # Chuan hoa dau vao (mac dinh = khong chuan hoa, giu hanh vi cu)
        self.register_buffer('input_mean', torch.zeros(1, 3, 1, 1))
        self.register_buffer('input_std', torch.ones(1, 3, 1, 1))
        self.heat_fuse = None   # FuseKin-v3 [A]: ghep heatmap 2D vao feature stride 4 (enable_heatmap_fusion)

    def enable_heatmap_fusion(self, num_joints=17):
        """[A] (3DCrowdNet): x = x + Conv3x3([x, heatmap]) sau maxpool (64 kenh, stride 4). Conv khoi tao 0
        -> luc dau backbone y het ban pretrain."""
        self.heat_fuse = nn.Conv2d(64 + num_joints, 64, kernel_size=3, padding=1)
        nn.init.zeros_(self.heat_fuse.weight)
        nn.init.zeros_(self.heat_fuse.bias)

    def _make_layer(self, block, planes, blocks, stride=1, norm_layer=nn.BatchNorm2d):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                norm_layer(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        layers.extend(block(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    def set_input_normalization(self, imagenet=True):
        mean = IMAGENET_MEAN if imagenet else (0.0, 0.0, 0.0)
        std = IMAGENET_STD if imagenet else (1.0, 1.0, 1.0)
        self.input_mean.copy_(torch.tensor(mean, dtype=self.input_mean.dtype).view(1, 3, 1, 1))
        self.input_std.copy_(torch.tensor(std, dtype=self.input_std.dtype).view(1, 3, 1, 1))

    def load_pretrained(self, source, spin_checkpoint='data_final/base_data/spin_model_checkpoint.pth.tar',
                        pose2d_checkpoint='', crowdnet_checkpoint=''):
        """Nap trong so pretrain cho backbone va bat chuan hoa ImageNet.

        source: 'spin'     -> ResNet-50 cua SPIN/HMR (train cho bai toan dung mesh nguoi), lay tu spin_checkpoint
                'imagenet' -> ResNet ImageNet cua torchvision (can mang hoac file da cache)
                'simplebaseline' -> ResNet-50 cua SimpleBaseline (Xiao et al. 2018, 2D pose COCO),
                              lay tu pose2d_checkpoint (vd pose_resnet_50_256x192.pth.tar); bo deconv/final_layer
                '3dcrowdnet' -> ResNet-50 cua 3DCrowdNet (khoi tao cua JOTR), lay 'module.backbone.*' trong
                              crowdnet_checkpoint['network']; anh RGB [0, 1] KHONG chuan hoa ImageNet (§99)
        Bao loi neu khong nap du moi tensor cua backbone.
        """
        source = (source or '').lower()
        if source == 'spin':
            if self.resnet_type != 50:
                raise ValueError(f"backbone_pretrained='spin' chi dung voi ResNet-50 (dang la {self.resnet_type})")
            if not os.path.isfile(spin_checkpoint):
                raise FileNotFoundError(f'Khong thay checkpoint SPIN: {spin_checkpoint}')
            ckpt = torch.load(spin_checkpoint, map_location='cpu', pickle_module=_PickleShim, weights_only=False)
            src = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
            src = {(k[7:] if k.startswith('module.') else k): v for k, v in src.items()}
        elif source == 'imagenet':
            import torchvision.models as tvm
            fn = getattr(tvm, f'resnet{self.resnet_type}')
            try:
                net = fn(weights='IMAGENET1K_V1')
            except TypeError:          # torchvision cu chua co tham so weights
                net = fn(pretrained=True)
            src = net.state_dict()
        elif source == 'simplebaseline':
            # SimpleBaseline (2026-11-30): ResNet-50 train 2D pose COCO, dung chuan hoa ImageNet nhu SPIN
            if self.resnet_type != 50:
                raise ValueError(f"backbone_pretrained='simplebaseline' chi dung voi ResNet-50 (dang la {self.resnet_type})")
            if not pose2d_checkpoint or not os.path.isfile(pose2d_checkpoint):
                raise FileNotFoundError(f'Khong thay checkpoint SimpleBaseline (MODEL.pose2d_checkpoint): {pose2d_checkpoint!r}')
            ckpt = torch.load(pose2d_checkpoint, map_location='cpu', pickle_module=_PickleShim, weights_only=False)
            src = ckpt
            if isinstance(ckpt, dict):
                for key in ('state_dict', 'model'):          # file goc la OrderedDict; phong khi duoc boc lai
                    if key in ckpt and isinstance(ckpt[key], dict):
                        src = ckpt[key]
                        break

            def _strip(k):
                # bo prefix 'module.' (DataParallel) / 'backbone.' (bo boc) neu co
                for pre in ('module.', 'backbone.'):
                    if k.startswith(pre):
                        k = k[len(pre):]
                return k
            src = {_strip(k): v for k, v in src.items()}
            # deconv_layers.* / final_layer.* tu bi loc boi BACKBONE_PREFIXES ben duoi
        elif source == '3dcrowdnet':
            # [§99] 3DCrowdNet / JOTR: dataset chi ToTensor -> anh [0, 1], khong tru mean / chia std
            if self.resnet_type != 50:
                raise ValueError(f"backbone_pretrained='3dcrowdnet' chi dung voi ResNet-50 (dang la {self.resnet_type})")
            if not crowdnet_checkpoint or not os.path.isfile(crowdnet_checkpoint):
                raise FileNotFoundError(f'Khong thay checkpoint 3DCrowdNet (MODEL.crowdnet_checkpoint): {crowdnet_checkpoint!r}')
            ckpt = torch.load(crowdnet_checkpoint, map_location='cpu', pickle_module=_PickleShim, weights_only=False)
            src = ckpt['network'] if isinstance(ckpt, dict) and 'network' in ckpt else ckpt
            pre = 'module.backbone.'
            src = {k[len(pre):]: v for k, v in src.items() if k.startswith(pre)}
            if not src:
                raise RuntimeError(f"Checkpoint 3DCrowdNet khong co key '{pre}*': {crowdnet_checkpoint}")
        else:
            raise ValueError(f"backbone_pretrained khong hop le: '{source}' "
                             f"(chon 'spin' | 'imagenet' | 'simplebaseline' | '3dcrowdnet')")

        src = {k: v for k, v in src.items() if k.startswith(BACKBONE_PREFIXES)}
        own = self.state_dict()
        want = [k for k in own if k.startswith(BACKBONE_PREFIXES)]
        loaded, missing, shape_bad = {}, [], []
        for k in want:
            if k not in src:
                missing.append(k)
            elif src[k].shape != own[k].shape:
                shape_bad.append((k, tuple(src[k].shape), tuple(own[k].shape)))
            else:
                loaded[k] = src[k]
        # num_batches_tracked co the vang trong checkpoint cu: khong anh huong ket qua (BN chay eval)
        missing = [k for k in missing if not k.endswith('num_batches_tracked')]
        if missing or shape_bad:
            raise RuntimeError(f'Nap backbone {source} KHONG du: thieu {len(missing)} {missing[:5]}, '
                               f'lech shape {len(shape_bad)} {shape_bad[:3]}')

        self.load_state_dict(loaded, strict=False)
        use_imagenet = source != '3dcrowdnet'                 # [§99] 3DCrowdNet hoc voi anh [0, 1]
        self.set_input_normalization(imagenet=use_imagenet)
        print(f'===> Backbone ResNet-{self.resnet_type}: nap pretrain {source} '
              f'({len(loaded)}/{len(want)} tensor), '
              f'{"bat chuan hoa ImageNet" if use_imagenet else "TAT chuan hoa ImageNet (anh [0, 1])"}')
        print(f'     bn1.running_mean[:3] = {self.bn1.running_mean[:3].tolist()}')

    # ------------------------------------------------------------------
    def forward(self, image, heatmap=None, return_f16=False, return_f32=False):
        """heatmap (B, J, h, w) cung kich thuoc feature sau maxpool (chi dung khi da enable_heatmap_fusion).
        return_f16: tra them feature layer3 (stride 16)."""
        image = (image - self.input_mean) / self.input_std
        x = self.relu(self.bn1(self.conv1(image)))
        x = self.maxpool(x)
        if self.heat_fuse is not None and heatmap is not None:
            x = x + self.heat_fuse(torch.cat([x, heatmap.to(x.dtype)], 1))
        x = self.layer1(x)
        x = self.layer2(x)
        f32 = x                                                                     # [§113 sf_ccff] layer2 (B, 512, 32, 32)
        f16 = self.layer3(x)
        feature_map = self.layer4(f16)
        feature_token = feature_map.mean(dim=(-2, -1)).unsqueeze(1)
        if return_f32:                                                              # [§113 sf_ccff]
            return feature_map, feature_token, f16, f32
        if return_f16:
            return feature_map, feature_token, f16
        return feature_map, feature_token


class FrozenBatchNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.register_buffer('weight', torch.ones(channels))
        self.register_buffer('bias', torch.zeros(channels))
        self.register_buffer('running_mean', torch.zeros(channels))
        self.register_buffer('running_var', torch.ones(channels))
        self.eps = eps

    def forward(self, x):
        weight = self.weight.reshape(1, -1, 1, 1)
        bias = self.bias.reshape(1, -1, 1, 1)
        mean = self.running_mean.reshape(1, -1, 1, 1)
        var = self.running_var.reshape(1, -1, 1, 1)
        scale = weight * (var + self.eps).rsqrt()
        return x * scale + bias - mean * scale
