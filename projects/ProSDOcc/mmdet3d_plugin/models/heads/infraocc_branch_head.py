import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import BaseModule

from mmdet3d.models.backbones.resnet import BasicBlock3D
from mmdet3d.models.builder import HEADS


def _build_mlp(in_channels, hidden_channels, num_layers):
    if num_layers <= 0:
        return nn.Identity()

    layers = []
    current_channels = in_channels
    for _ in range(num_layers):
        layers.append(nn.Linear(current_channels, hidden_channels))
        layers.append(nn.Softplus())
        current_channels = hidden_channels
    return nn.Sequential(*layers)


def _normalize_positive_weights(weight_tensor):
    if weight_tensor is None:
        return None
    positive_mask = weight_tensor > 0
    if not torch.any(positive_mask):
        return weight_tensor
    normalized = weight_tensor.clone()
    normalized[positive_mask] = (
        normalized[positive_mask] / normalized[positive_mask].mean())
    return normalized


@HEADS.register_module()
class InfraOccBranchHead(BaseModule):
    """Decoupled occupancy head with coarse-to-fine group supervision.

    The head keeps the original static/dynamic/free hierarchical logit assembly,
    but replaces the light linear predictors with small branches and adds
    auxiliary supervision on:
    1. static / dynamic / free grouping
    2. static fine-grained classes
    3. dynamic fine-grained classes
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_classes=17,
                 conv_before_predictor=True,
                 class_weights=None,
                 up_sample=True,
                 last_occ_unsample=True,
                 empty_idx=16,
                 bev_w_=200,
                 bev_h_=200,
                 bev_z_=16,
                 class_names=None,
                 static_class_names=None,
                 static_class_indices=None,
                 dynamic_class_names=None,
                 dynamic_class_indices=None,
                 hidden_channels=None,
                 shared_depth=1,
                 group_branch_depth=1,
                 static_branch_depth=2,
                 dynamic_branch_depth=3,
                 use_group_gating=True,
                 aux_loss_cfg=None,
                 ignore_index=255):
        super().__init__()
        if conv_before_predictor:
            self.voxel_conv = BasicBlock3D(
                channels_in=in_channels,
                channels_out=out_channels,
                stride=1,
            )

        hidden_channels = int(0.5*int(hidden_channels or out_channels))
        self.shared_hidden = _build_mlp(out_channels, hidden_channels, shared_depth)
        self.group_branch = _build_mlp(hidden_channels, hidden_channels, group_branch_depth)
        self.static_branch = None
        self.dynamic_branch = None
        self.group_predictor = nn.Linear(hidden_channels, 3)
        self.static_predictor = None
        self.dynamic_predictor = None
        self.static_gate = None
        self.dynamic_gate = None

        self.conv_before_predictor = conv_before_predictor
        self.last_occ_unsample = last_occ_unsample
        self.up_sample = up_sample
        self.empty_idx = int(empty_idx)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = list(class_names or [])
        self.use_group_gating = bool(use_group_gating)
        self.supports_aux_loss = True

        self.static_class_indices, self.dynamic_class_indices = self._build_group_indices(
            class_names=self.class_names,
            static_class_names=static_class_names,
            static_class_indices=static_class_indices,
            dynamic_class_names=dynamic_class_names,
            dynamic_class_indices=dynamic_class_indices)

        if self.static_class_indices:
            self.static_branch = _build_mlp(
                hidden_channels, hidden_channels, static_branch_depth)
            self.static_predictor = nn.Linear(
                hidden_channels, len(self.static_class_indices))
            if self.use_group_gating:
                self.static_gate = nn.Linear(hidden_channels, hidden_channels)
        if self.dynamic_class_indices:
            self.dynamic_branch = _build_mlp(
                hidden_channels, hidden_channels, dynamic_branch_depth)
            self.dynamic_predictor = nn.Linear(
                hidden_channels, len(self.dynamic_class_indices))
            if self.use_group_gating:
                self.dynamic_gate = nn.Linear(hidden_channels, hidden_channels)

        self._init_loss_metadata(class_weights, aux_loss_cfg)

    def _init_loss_metadata(self, class_weights, aux_loss_cfg):
        aux_loss_cfg = dict(aux_loss_cfg or {})
        self.group_loss_weight = float(aux_loss_cfg.get('group_loss_weight', 0.5))
        self.static_loss_weight = float(aux_loss_cfg.get('static_loss_weight', 1.0))
        self.dynamic_loss_weight = float(aux_loss_cfg.get('dynamic_loss_weight', 2.0))
        self.enable_group_loss = bool(aux_loss_cfg.get('enable_group_loss', True))
        self.enable_static_loss = bool(aux_loss_cfg.get('enable_static_loss', True))
        self.enable_dynamic_loss = bool(aux_loss_cfg.get('enable_dynamic_loss', True))

        weight_tensor = None
        if class_weights is not None:
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32)

        self.group_class_weights = None
        self.static_class_weights = None
        self.dynamic_class_weights = None
        if weight_tensor is not None:
            group_weights = torch.tensor([
                self._reduce_group_weight(weight_tensor, self.static_class_indices),
                self._reduce_group_weight(weight_tensor, self.dynamic_class_indices),
                self._safe_positive_weight(weight_tensor[self.empty_idx]),
            ], dtype=torch.float32)
            self.group_class_weights = _normalize_positive_weights(group_weights)

            if self.static_class_indices:
                self.static_class_weights = _normalize_positive_weights(
                    weight_tensor[list(self.static_class_indices)].clone())
            if self.dynamic_class_indices:
                self.dynamic_class_weights = _normalize_positive_weights(
                    weight_tensor[list(self.dynamic_class_indices)].clone())

        if self.group_class_weights is not None:
            self.register_buffer(
                'group_class_weights_buffer',
                self.group_class_weights,
                persistent=False)
            self.group_class_weights = self.group_class_weights_buffer
        if self.static_class_weights is not None:
            self.register_buffer(
                'static_class_weights_buffer',
                self.static_class_weights,
                persistent=False)
            self.static_class_weights = self.static_class_weights_buffer
        if self.dynamic_class_weights is not None:
            self.register_buffer(
                'dynamic_class_weights_buffer',
                self.dynamic_class_weights,
                persistent=False)
            self.dynamic_class_weights = self.dynamic_class_weights_buffer

        group_mapping = torch.full((self.num_classes,), self.ignore_index, dtype=torch.long)
        group_mapping[list(self.static_class_indices)] = 0
        group_mapping[list(self.dynamic_class_indices)] = 1
        group_mapping[self.empty_idx] = 2
        self.register_buffer('group_label_mapping', group_mapping, persistent=False)

        static_mapping = torch.full((self.num_classes,), self.ignore_index, dtype=torch.long)
        if self.static_class_indices:
            static_mapping[list(self.static_class_indices)] = torch.arange(
                len(self.static_class_indices), dtype=torch.long)
        self.register_buffer('static_label_mapping', static_mapping, persistent=False)

        dynamic_mapping = torch.full((self.num_classes,), self.ignore_index, dtype=torch.long)
        if self.dynamic_class_indices:
            dynamic_mapping[list(self.dynamic_class_indices)] = torch.arange(
                len(self.dynamic_class_indices), dtype=torch.long)
        self.register_buffer('dynamic_label_mapping', dynamic_mapping, persistent=False)

    @staticmethod
    def _safe_positive_weight(value):
        return float(value) if float(value) > 0 else 1.0

    def _reduce_group_weight(self, class_weights, class_indices):
        if not class_indices:
            return 1.0
        branch_weights = class_weights[list(class_indices)]
        positive_mask = branch_weights > 0
        if torch.any(positive_mask):
            return float(branch_weights[positive_mask].mean())
        return 1.0

    def _resolve_class_indices(self, class_names=None, class_indices=None):
        resolved = set()
        for class_index in class_indices or []:
            class_index = int(class_index)
            if not 0 <= class_index < self.num_classes:
                raise ValueError(
                    f'Class index {class_index} is out of range for {self.num_classes} classes.')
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
            raise ValueError('InfraOccBranchHead requires at least one static or dynamic class assignment.')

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
        if self.static_class_indices and static_logits is not None:
            full_logits[..., self.static_class_indices] = (
                static_logits + group_logits[..., 0:1])
        if self.dynamic_class_indices and dynamic_logits is not None:
            full_logits[..., self.dynamic_class_indices] = (
                dynamic_logits + group_logits[..., 1:2])
        full_logits[..., self.empty_idx] = group_logits[..., 2]
        return full_logits

    def _build_branch_targets(self, target_voxel_semantic, mapping):
        target_voxel_semantic = target_voxel_semantic.long()
        branch_target = torch.full_like(
            target_voxel_semantic, self.ignore_index, dtype=torch.long)
        flat_target = target_voxel_semantic.reshape(-1)
        flat_branch_target = branch_target.reshape(-1)
        valid_mask = (
            (flat_target != self.ignore_index)
            & (flat_target >= 0)
            & (flat_target < self.num_classes))
        if torch.any(valid_mask):
            mapping = mapping.to(device=flat_target.device)
            flat_branch_target[valid_mask] = mapping[flat_target[valid_mask]]
        return branch_target

    def _compute_branch_loss(self, logits, target, class_weights):
        if logits is None:
            return None
        if not torch.any(target != self.ignore_index):
            return logits.sum() * 0
        logits = logits.permute(0, 4, 1, 2, 3).contiguous()
        weights = None if class_weights is None else class_weights.to(
            device=logits.device, dtype=logits.dtype)
        return F.cross_entropy(
            logits,
            target,
            weight=weights,
            ignore_index=self.ignore_index)

    def build_aux_losses(self,
                         aux_outputs,
                         target_voxel_semantic,
                         loss_weight=1.0,
                         tag='c_1_1'):
        if aux_outputs is None:
            return {}

        losses = {}
        group_target = self._build_branch_targets(
            target_voxel_semantic, self.group_label_mapping)
        static_target = self._build_branch_targets(
            target_voxel_semantic, self.static_label_mapping)
        dynamic_target = self._build_branch_targets(
            target_voxel_semantic, self.dynamic_label_mapping)

        if self.enable_group_loss:
            group_loss = self._compute_branch_loss(
                aux_outputs.get('group_logits'),
                group_target,
                self.group_class_weights)
            if group_loss is not None:
                losses[f'loss_group_ce_{tag}'] = (
                    loss_weight * self.group_loss_weight * group_loss)

        if self.enable_static_loss:
            static_loss = self._compute_branch_loss(
                aux_outputs.get('static_logits'),
                static_target,
                self.static_class_weights)
            if static_loss is not None:
                losses[f'loss_static_ce_{tag}'] = (
                    loss_weight * self.static_loss_weight * static_loss)

        if self.enable_dynamic_loss:
            dynamic_loss = self._compute_branch_loss(
                aux_outputs.get('dynamic_logits'),
                dynamic_target,
                self.dynamic_class_weights)
            if dynamic_loss is not None:
                losses[f'loss_dynamic_ce_{tag}'] = (
                    loss_weight * self.dynamic_loss_weight * dynamic_loss)

        return losses

    def forward(self, voxel_feats, last_occ_pred=None, return_aux=False):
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
        shared_hidden = self.shared_hidden(pred_voxel_feats)

        group_hidden = self.group_branch(shared_hidden)
        group_logits = self.group_predictor(group_hidden)

        static_logits = None
        if self.static_predictor is not None:
            static_hidden = self.static_branch(shared_hidden)
            if self.static_gate is not None:
                static_hidden = static_hidden * (
                    1.0 + torch.sigmoid(self.static_gate(group_hidden)))
            static_logits = self.static_predictor(static_hidden)

        dynamic_logits = None
        if self.dynamic_predictor is not None:
            dynamic_hidden = self.dynamic_branch(shared_hidden)
            if self.dynamic_gate is not None:
                dynamic_hidden = dynamic_hidden * (
                    1.0 + torch.sigmoid(self.dynamic_gate(group_hidden)))
            dynamic_logits = self.dynamic_predictor(dynamic_hidden)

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

        if not return_aux:
            return pred_voxel_semantic, pred_voxel_feats

        return pred_voxel_semantic, pred_voxel_feats, dict(
            group_logits=group_logits,
            static_logits=static_logits,
            dynamic_logits=dynamic_logits,
        )
