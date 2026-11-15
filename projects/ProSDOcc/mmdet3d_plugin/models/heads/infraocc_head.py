import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import BaseModule

from mmdet3d.models.backbones.resnet import BasicBlock3D
from mmdet3d.models.builder import HEADS


def _build_hidden_trunk(in_channels, hidden_channels):
    return nn.Sequential(
        nn.Linear(in_channels, hidden_channels),
        nn.Softplus(),
    )


@HEADS.register_module()
class InfraOccHead(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_classes=17,
                 conv_before_predictor=True,
                 class_weights=None,
                 up_sample=True,
                 last_occ_unsample=True,
                 empty_idx=16,
                 use_group_refine=False,
                 group_list=None,
                 foreground_idx=None,
                 background_idx=None,
                 class_frequency=None,
                 bev_w_=200,
                 bev_h_=200,
                 bev_z_=16,
                 class_names=None,
                 static_class_names=None,
                 static_class_indices=None,
                 dynamic_class_names=None,
                 dynamic_class_indices=None):
        super().__init__()
        if conv_before_predictor:
            self.voxel_conv = BasicBlock3D(
                channels_in=in_channels,
                channels_out=out_channels,
                stride=1,
            )

        hidden_channels = int(out_channels * 1)
        self.shared_hidden = _build_hidden_trunk(out_channels, hidden_channels)
        self.group_predictor = nn.Linear(hidden_channels, 3)
        self.static_predictor = None
        self.dynamic_predictor = None

        self.conv_before_predictor = conv_before_predictor
        self.last_occ_unsample = last_occ_unsample
        self.up_sample = up_sample
        self.empty_idx = int(empty_idx)
        self.num_classes = int(num_classes)
        self.class_names = list(class_names or [])

        self.static_class_indices, self.dynamic_class_indices = self._build_group_indices(
            class_names=self.class_names,
            static_class_names=static_class_names,
            static_class_indices=static_class_indices,
            dynamic_class_names=dynamic_class_names,
            dynamic_class_indices=dynamic_class_indices)

        if self.static_class_indices:
            self.static_predictor = nn.Linear(
                hidden_channels, len(self.static_class_indices))
        if self.dynamic_class_indices:
            self.dynamic_predictor = nn.Linear(
                hidden_channels, len(self.dynamic_class_indices))

    def _resolve_class_indices(self, class_names=None, class_indices=None):
        resolved = set()
        for class_index in class_indices or []:
            class_index = int(class_index)
            if not 0 <= class_index < self.num_classes:
                raise ValueError(f'Class index {class_index} is out of range for {self.num_classes} classes.')
            if class_index == self.empty_idx:
                raise ValueError('The free/empty class cannot be assigned to a semantic branch.')
            resolved.add(class_index)

        for class_name in class_names or []:
            if class_name not in self.class_names:
                raise ValueError(
                    f'Unknown class name {class_name!r}. Available classes: {self.class_names}')
            class_index = self.class_names.index(class_name)
            if class_index == self.empty_idx:
                raise ValueError('The free/empty class cannot be assigned to a semantic branch.')
            resolved.add(class_index)
        return resolved

    def _build_group_indices(self,
                             class_names,
                             static_class_names,
                             static_class_indices,
                             dynamic_class_names,
                             dynamic_class_indices):
        dynamic_indices = self._resolve_class_indices(
            class_names=dynamic_class_names,
            class_indices=dynamic_class_indices)
        static_indices = self._resolve_class_indices(
            class_names=static_class_names,
            class_indices=static_class_indices)

        if dynamic_indices & static_indices:
            overlap = sorted(dynamic_indices & static_indices)
            raise ValueError(f'Static and dynamic class groups overlap: {overlap}')

        all_nonfree_indices = set(range(self.num_classes))
        all_nonfree_indices.discard(self.empty_idx)

        if not dynamic_indices and not static_indices:
            raise ValueError('InfraOccHead requires at least one static or dynamic class assignment.')

        unassigned = all_nonfree_indices - dynamic_indices - static_indices
        static_indices |= unassigned

        if dynamic_indices | static_indices != all_nonfree_indices:
            raise ValueError('Static and dynamic groups must cover all non-free classes.')

        return tuple(sorted(static_indices)), tuple(sorted(dynamic_indices))

    def _assemble_full_logits(self, group_logits, static_logits, dynamic_logits):
        full_logits = group_logits.new_full(
            group_logits.shape[:-1] + (self.num_classes,),
            -1e6,
        )
        if self.static_class_indices:
            full_logits[..., self.static_class_indices] = (
                static_logits + group_logits[..., 0:1])
        if self.dynamic_class_indices:
            full_logits[..., self.dynamic_class_indices] = (
                dynamic_logits + group_logits[..., 1:2])
        full_logits[..., self.empty_idx] = group_logits[..., 2]
        return full_logits

    def forward(self, voxel_feats, last_occ_pred=None):
        if self.conv_before_predictor:
            pred_voxel_feats = self.voxel_conv(voxel_feats)
        else:
            pred_voxel_feats = voxel_feats

        if self.up_sample:
            pred_voxel_feats = F.interpolate(
                pred_voxel_feats,
                scale_factor=2,
                mode='trilinear',
                align_corners=False)

        pred_voxel_feats = pred_voxel_feats.permute(0, 4, 3, 2, 1)
        hidden_feats = self.shared_hidden(pred_voxel_feats)
        group_logits = self.group_predictor(hidden_feats)
        static_logits = None
        if self.static_predictor is not None:
            static_logits = self.static_predictor(hidden_feats)
        dynamic_logits = None
        if self.dynamic_predictor is not None:
            dynamic_logits = self.dynamic_predictor(hidden_feats)

        pred_voxel_semantic = self._assemble_full_logits(
            group_logits,
            static_logits,
            dynamic_logits)

        if last_occ_pred is not None:
            if self.last_occ_unsample:
                last_occ_pred = last_occ_pred.permute(0, 4, 3, 1, 2)
                last_occ_pred = F.interpolate(
                    last_occ_pred,
                    scale_factor=2,
                    mode='trilinear',
                    align_corners=False)
                last_occ_pred = last_occ_pred.permute(0, 3, 4, 2, 1)
            pred_voxel_semantic = pred_voxel_semantic + 0.5 * last_occ_pred

        return pred_voxel_semantic, pred_voxel_feats
