"""Source-derived single-frame BEVDet-LSS with reconstructed occupancy output.

Reference: HuangJunJie2017/BEVDet at 26144be7c11c2972a8930d6ddd6471b8ea900d13.
ResNet-50, CustomFPN, LSSViewTransformer, CustomResNet3D and LSSFPN3D
follow the published BEVDet-Occ component layout. This self-contained
PyTorch adaptation replaces the project's custom CUDA BEVPoolv2 operation
with differentiable index_add and changes the view grid to InfraOcc.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from repro.pointpillars.data import GRID, LOWER, NUM_CLASSES, UPPER


VIEW_XY = 160
VIEW_Z = 8
VIEW_VOXEL = 0.8
CONTEXT = 32
DEPTH_START, DEPTH_END, DEPTH_STEP = 1.0, 60.0, 1.0


def conv_bn_relu_3d(in_channels, out_channels, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, kernel, stride,
                  padding=kernel // 2, bias=False),
        nn.BatchNorm3d(out_channels, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))


class BasicBlock3D(nn.Module):
    """Matches the two-convolution BEVDet CustomResNet3D block structure."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv_bn_relu_3d(in_channels, out_channels, stride)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels, eps=1e-3, momentum=0.01))
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels
                         else nn.Sequential(
                             nn.Conv3d(in_channels, out_channels, 3, stride,
                                       padding=1, bias=False),
                             nn.BatchNorm3d(out_channels, eps=1e-3, momentum=0.01)))

    def forward(self, x):
        return F.relu(self.conv2(self.conv1(x)) + self.shortcut(x), inplace=True)


class BEVEncoder3D(nn.Module):
    """BEVDet-Occ's [1,2,4] stage 3D backbone and multiscale neck."""

    def __init__(self):
        super().__init__()
        self.stage0 = nn.Sequential(BasicBlock3D(CONTEXT, 32, 1))
        self.stage1 = nn.Sequential(BasicBlock3D(32, 64, 2), BasicBlock3D(64, 64))
        self.stage2 = nn.Sequential(BasicBlock3D(64, 128, 2),
                                    BasicBlock3D(128, 128),
                                    BasicBlock3D(128, 128),
                                    BasicBlock3D(128, 128))
        self.fpn = conv_bn_relu_3d(32 + 64 + 128, CONTEXT, kernel=1)

    def forward(self, x):
        a = self.stage0(x)
        b = self.stage1(a)
        c = self.stage2(b)
        b = F.interpolate(b, size=a.shape[2:], mode='trilinear', align_corners=True)
        c = F.interpolate(c, size=a.shape[2:], mode='trilinear', align_corners=True)
        return self.fpn(torch.cat((a, b, c), dim=1))


class LSSViewTransformer(nn.Module):
    """BEVDet depth distribution and camera-to-reference splat in PyTorch."""

    def __init__(self, in_channels=256):
        super().__init__()
        depths = torch.arange(DEPTH_START, DEPTH_END, DEPTH_STEP)
        self.register_buffer('depths', depths, persistent=True)
        self.depth_net = nn.Conv2d(in_channels, len(depths) + CONTEXT, 1)
        # The BEVDet source samples image coordinates with linspace rather
        # than feature-cell centers. Fixed input is 256x704, feature 16x44.
        u = torch.linspace(0, 703, 44)
        v = torch.linspace(0, 255, 16)
        yy, xx = torch.meshgrid(v, u, indexing='ij')
        pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
        self.register_buffer('pixels', pixels, persistent=False)

    @torch.no_grad()
    def _ranks(self, intrinsic, camera_to_ref):
        rays = torch.linalg.solve(intrinsic.float(), self.pixels.reshape(-1, 3).T).T
        cam = rays.unsqueeze(0) * self.depths[:, None, None]
        ref = cam @ camera_to_ref[:3, :3].float().T + camera_to_ref[:3, 3].float()
        coord = torch.floor((ref - torch.as_tensor(LOWER, device=ref.device)) /
                            VIEW_VOXEL).long()
        valid = ((coord >= 0) &
                 (coord < torch.tensor((VIEW_XY, VIEW_XY, VIEW_Z), device=ref.device))).all(-1)
        rank = (coord[..., 2] * VIEW_XY * VIEW_XY +
                coord[..., 1] * VIEW_XY + coord[..., 0])
        feature_index = torch.arange(self.pixels.shape[0] * self.pixels.shape[1],
                                     device=ref.device).repeat(len(self.depths))
        return rank[valid], feature_index[valid.reshape(-1)], valid

    def forward(self, features, intrinsics, cam_to_ref):
        cameras, _, height, width = features.shape
        if (height, width) != (16, 44):
            raise ValueError('Expected BEVDet ResNet/FPN stride-16 features 16x44')
        distribution = self.depth_net(features)
        depth = distribution[:, :len(self.depths)].softmax(dim=1)
        context = distribution[:, len(self.depths):]
        canvas = context.new_zeros((VIEW_Z * VIEW_XY * VIEW_XY, CONTEXT))
        for camera in range(cameras):
            ranks, feat_indices, valid = self._ranks(intrinsics[camera], cam_to_ref[camera])
            if ranks.numel() == 0:
                continue
            weights = depth[camera].reshape(-1)[valid.reshape(-1)]
            image_features = context[camera].flatten(1).T[feat_indices]
            canvas.index_add_(0, ranks, image_features * weights[:, None])
        return canvas.T.reshape(1, CONTEXT, VIEW_Z, VIEW_XY, VIEW_XY)


class BEVDetOcc(nn.Module):
    """Camera-only, one-frame BEVDet-style semantic occupancy network."""

    def __init__(self):
        super().__init__()
        self.image_backbone = resnet50(weights=None)
        self.lateral3 = nn.Conv2d(1024, 256, 1)
        self.lateral4 = nn.Conv2d(2048, 256, 1)
        self.fpn_conv = nn.Conv2d(256, 256, 3, padding=1)
        self.view_transformer = LSSViewTransformer()
        self.bev_encoder = BEVEncoder3D()
        self.final_conv = conv_bn_relu_3d(CONTEXT, CONTEXT)
        self.predictor = nn.Sequential(nn.Conv3d(CONTEXT, CONTEXT * 2, 1),
                                       nn.Softplus(),
                                       nn.Conv3d(CONTEXT * 2, NUM_CLASSES, 1))

    def image_encoder(self, images):
        backbone = self.image_backbone
        x = backbone.relu(backbone.bn1(backbone.conv1(images)))
        x = backbone.maxpool(x)
        x = backbone.layer1(x)
        x = backbone.layer2(x)
        feature3 = backbone.layer3(x)
        feature4 = backbone.layer4(feature3)
        fused = self.lateral3(feature3) + F.interpolate(
            self.lateral4(feature4), size=feature3.shape[2:], mode='nearest')
        return self.fpn_conv(fused)

    def forward_one(self, sample):
        device = next(self.parameters()).device
        images = sample['images'].to(device, non_blocking=True)
        intrinsics = sample['intrinsics'].to(device, non_blocking=True)
        cam_to_ref = sample['cam_to_ref'].to(device, non_blocking=True)
        features = self.image_encoder(images)
        voxel_features = self.view_transformer(features, intrinsics, cam_to_ref)
        voxel_features = self.bev_encoder(voxel_features)
        logits = self.predictor(self.final_conv(voxel_features))
        return F.interpolate(logits.float(), size=(GRID[2], GRID[1], GRID[0]),
                             mode='trilinear', align_corners=False)

    def forward(self, samples):
        return torch.cat([self.forward_one(sample) for sample in samples], dim=0)
