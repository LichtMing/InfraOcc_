from __future__ import annotations

import inspect
from typing import Dict, Iterable

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from mmcv.cnn.bricks.conv_module import ConvModule

from mmdet3d.models.backbones.resnet import BasicBlock3D

from .progressive_static_dynamic_utils import build_linear_predictor


_CHECKPOINT_SUPPORTS_USE_REENTRANT = (
    'use_reentrant' in inspect.signature(checkpoint.checkpoint).parameters
)


def _inverse_sigmoid(value: float) -> float:
    value = min(max(float(value), 1e-4), 1.0 - 1e-4)
    return torch.logit(torch.tensor(value, dtype=torch.float32)).item()


def _build_basic_block3d(channels_in: int, channels_out: int) -> BasicBlock3D:
    downsample = None
    if channels_in != channels_out:
        downsample = ConvModule(
            channels_in,
            channels_out,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
            conv_cfg=dict(type='Conv3d'),
            norm_cfg=dict(type='BN3d'),
            act_cfg=None)
    return BasicBlock3D(
        channels_in=channels_in,
        channels_out=channels_out,
        stride=1,
        downsample=downsample)


def _checkpoint(module: nn.Module, *args: torch.Tensor) -> torch.Tensor:
    if _CHECKPOINT_SUPPORTS_USE_REENTRANT:
        return checkpoint.checkpoint(module, *args, use_reentrant=False)
    return checkpoint.checkpoint(module, *args)


class StaticAwareOccupancyExtractor(nn.Module):
    def __init__(
            self,
            in_channels: int,
            hidden_channels: int,
            out_channels: int,
            num_convs: int = 2,
            with_cp: bool = False) -> None:
        super().__init__()
        self.with_cp = bool(with_cp)
        layers = []
        current_channels = in_channels
        for _ in range(max(int(num_convs), 1)):
            layers.append(_build_basic_block3d(current_channels, hidden_channels))
            current_channels = hidden_channels
        self.feature_tower = nn.Sequential(*layers)
        self.predictor = build_linear_predictor(
            hidden_channels,
            hidden_channels * 2,
            out_channels)

    def forward(self, voxel_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        if voxel_feats.dim() != 5:
            raise ValueError(
                f'StaticAwareOccupancyExtractor expects [B, C, Z, H, W], got {tuple(voxel_feats.shape)}')
        if self.with_cp and voxel_feats.requires_grad:
            static_feat = _checkpoint(self.feature_tower, voxel_feats)
        else:
            static_feat = self.feature_tower(voxel_feats)
        static_logits = self.predictor(static_feat.permute(0, 4, 3, 2, 1))
        return {
            'static_feat_cf': static_feat,
            'static_logits': static_logits,
        }


class StaticSuppressionLayer(nn.Module):
    def __init__(
            self,
            alpha_init: float = 0.5,
            learnable_alpha: bool = True,
            detach_static_conf: bool = True) -> None:
        super().__init__()
        self.detach_static_conf = bool(detach_static_conf)
        alpha_init = min(max(float(alpha_init), 0.0), 1.0)
        if learnable_alpha:
            self.raw_alpha = nn.Parameter(
                torch.tensor(_inverse_sigmoid(alpha_init), dtype=torch.float32))
        else:
            self.register_buffer(
                'fixed_alpha',
                torch.tensor(alpha_init, dtype=torch.float32),
                persistent=False)

    def get_alpha(self) -> torch.Tensor:
        if hasattr(self, 'raw_alpha'):
            return torch.sigmoid(self.raw_alpha)
        return self.fixed_alpha

    def forward(
            self,
            voxel_feats: torch.Tensor,
            static_conf: torch.Tensor) -> Dict[str, torch.Tensor]:
        if voxel_feats.dim() != 5:
            raise ValueError(
                f'StaticSuppressionLayer expects voxel_feats [B, C, Z, H, W], got {tuple(voxel_feats.shape)}')
        if static_conf.dim() != 5 or static_conf.shape[-1] != 1:
            raise ValueError(
                f'StaticSuppressionLayer expects static_conf [B, W, H, Z, 1], got {tuple(static_conf.shape)}')
        static_conf_cf = static_conf
        if self.detach_static_conf:
            static_conf_cf = static_conf_cf.detach()
        static_conf_cf = static_conf_cf.permute(0, 4, 3, 2, 1)
        alpha = self.get_alpha().type_as(voxel_feats)
        suppression_gate = 1.0 - alpha * static_conf_cf
        suppression_gate = suppression_gate.clamp(min=0.0)
        suppressed_feats = voxel_feats * suppression_gate
        suppression_gate_cl = suppression_gate.permute(0, 4, 3, 2, 1)
        return {
            'suppressed_feats_cf': suppressed_feats,
            'static_conf': static_conf,
            'suppression_gate': suppression_gate_cl,
            'suppression_mask': suppression_gate_cl,
        }


class DynamicAwareOccupancyPredictor(nn.Module):
    def __init__(
            self,
            in_channels: int,
            hidden_channels: int,
            out_channels: int,
            num_convs: int = 2,
            use_raw_feature_bypass: bool = True,
            raw_bypass_scale_init: float = 0.0,
            raw_bypass_scale_learnable: bool = True,
            with_cp: bool = False) -> None:
        super().__init__()
        self.with_cp = bool(with_cp)
        self.use_raw_feature_bypass = bool(use_raw_feature_bypass)
        self.raw_bypass_scale_learnable = bool(raw_bypass_scale_learnable)
        self.raw_bypass_proj = None
        self.raw_bypass_norm = None
        raw_bypass_scale_init = min(max(float(raw_bypass_scale_init), 0.0), 1.0)

        layers = []
        current_channels = in_channels
        for _ in range(max(int(num_convs), 1)):
            layers.append(_build_basic_block3d(current_channels, hidden_channels))
            current_channels = hidden_channels
        self.feature_tower = nn.Sequential(*layers)
        self.predictor = build_linear_predictor(
            hidden_channels,
            hidden_channels * 2,
            out_channels)
        if self.use_raw_feature_bypass:
            self.raw_bypass_proj = nn.Conv3d(
                in_channels,
                in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False)
            self.raw_bypass_norm = nn.BatchNorm3d(in_channels)
            if self.raw_bypass_scale_learnable:
                self.raw_bypass_scale_raw = nn.Parameter(
                    torch.tensor(_inverse_sigmoid(raw_bypass_scale_init), dtype=torch.float32))
            else:
                self.register_buffer(
                    'raw_bypass_scale_fixed',
                    torch.tensor(raw_bypass_scale_init, dtype=torch.float32),
                    persistent=False)
                if raw_bypass_scale_init == 0.0:
                    self.raw_bypass_proj.requires_grad_(False)
                    self.raw_bypass_norm.requires_grad_(False)
        else:
            self.register_buffer(
                'raw_bypass_scale_fixed',
                torch.tensor(0.0, dtype=torch.float32),
                persistent=False)

    def get_raw_bypass_scale(self) -> torch.Tensor:
        if hasattr(self, 'raw_bypass_scale_raw'):
            return torch.sigmoid(self.raw_bypass_scale_raw)
        return self.raw_bypass_scale_fixed

    def forward(
            self,
            suppressed_feats: torch.Tensor,
            raw_voxel_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        if suppressed_feats.dim() != 5 or raw_voxel_feats.dim() != 5:
            raise ValueError(
                'DynamicAwareOccupancyPredictor expects channel-first 5D tensors '
                f'for both inputs, got {tuple(suppressed_feats.shape)} and {tuple(raw_voxel_feats.shape)}')
        if suppressed_feats.shape != raw_voxel_feats.shape:
            raise ValueError(
                'DynamicAwareOccupancyPredictor expects matched input shapes, '
                f'got {tuple(suppressed_feats.shape)} and {tuple(raw_voxel_feats.shape)}')
        dynamic_input = suppressed_feats
        raw_bypass_scale = self.get_raw_bypass_scale().type_as(dynamic_input)
        if self.use_raw_feature_bypass and (
                self.raw_bypass_scale_learnable or
                bool(raw_bypass_scale.detach().abs().max().item() > 0.0)):
            raw_bypass = self.raw_bypass_proj(raw_voxel_feats)
            raw_bypass = self.raw_bypass_norm(raw_bypass)
            dynamic_input = dynamic_input + (
                raw_bypass_scale * raw_bypass)
        if self.with_cp and dynamic_input.requires_grad:
            dynamic_feat = _checkpoint(self.feature_tower, dynamic_input)
        else:
            dynamic_feat = self.feature_tower(dynamic_input)
        dynamic_logits = self.predictor(dynamic_feat.permute(0, 4, 3, 2, 1))
        return {
            'dynamic_input_cf': dynamic_input,
            'dynamic_feat_cf': dynamic_feat,
            'dynamic_logits': dynamic_logits,
            'raw_bypass_scale': raw_bypass_scale,
        }


class AdaptiveFusionHead(nn.Module):
    def __init__(
            self,
            num_classes: int,
            static_class_indices: Iterable[int],
            dynamic_class_indices: Iterable[int],
            empty_idx: int,
            static_branch_out_channels: int,
            dynamic_branch_out_channels: int,
            gate_hidden_channels: int = 64,
            gate_mode: str = 'group_wise',
            use_branch_probs: bool = True,
            use_branch_conf: bool = True) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.empty_idx = int(empty_idx)
        self.static_class_indices = tuple(sorted(int(index) for index in static_class_indices))
        self.dynamic_class_indices = tuple(sorted(int(index) for index in dynamic_class_indices))
        self.gate_mode = gate_mode
        self.use_branch_probs = bool(use_branch_probs)
        self.use_branch_conf = bool(use_branch_conf)
        self.is_deterministic_average = gate_mode == 'deterministic_average'
        self.is_deterministic_group_wise = gate_mode == 'deterministic_group_wise'

        uncovered = set(range(self.num_classes))
        uncovered.discard(self.empty_idx)
        uncovered -= set(self.static_class_indices)
        uncovered -= set(self.dynamic_class_indices)
        if uncovered:
            raise ValueError(
                f'AdaptiveFusionHead found uncovered non-free classes: {sorted(uncovered)}')

        if self.is_deterministic_average or self.is_deterministic_group_wise:
            self.gate_predictor = None
        else:
            gate_in_channels = 0
            if self.use_branch_probs:
                gate_in_channels += static_branch_out_channels + dynamic_branch_out_channels
            if self.use_branch_conf:
                gate_in_channels += 2
            if gate_in_channels <= 0:
                raise ValueError('AdaptiveFusionHead requires at least one gate input.')

            gate_out_channels = 3 if gate_mode == 'group_wise' else self.num_classes
            self.gate_predictor = nn.Sequential(
                nn.Linear(gate_in_channels, gate_hidden_channels),
                nn.Softplus(),
                nn.Linear(gate_hidden_channels, gate_out_channels),
            )

    def _expand_static_logits(self, static_logits: torch.Tensor) -> torch.Tensor:
        expanded = static_logits.new_zeros(
            static_logits.shape[:-1] + (self.num_classes,))
        other_logits = static_logits[..., -1:]
        expanded[..., self.dynamic_class_indices] = other_logits
        expanded[..., self.empty_idx:self.empty_idx + 1] = other_logits
        expanded[..., self.static_class_indices] = static_logits[..., :-1]
        return expanded

    def _expand_dynamic_logits(self, dynamic_logits: torch.Tensor) -> torch.Tensor:
        expanded = dynamic_logits.new_zeros(
            dynamic_logits.shape[:-1] + (self.num_classes,))
        other_logits = dynamic_logits[..., -1:]
        expanded[..., self.static_class_indices] = other_logits
        expanded[..., self.empty_idx:self.empty_idx + 1] = other_logits
        expanded[..., self.dynamic_class_indices] = dynamic_logits[..., :-1]
        return expanded

    def _build_gate_input(
            self,
            static_logits: torch.Tensor,
            dynamic_logits: torch.Tensor,
            static_conf: torch.Tensor,
            dynamic_conf: torch.Tensor) -> torch.Tensor:
        gate_inputs = []
        if self.use_branch_probs:
            gate_inputs.append(torch.softmax(static_logits, dim=-1))
            gate_inputs.append(torch.softmax(dynamic_logits, dim=-1))
        if self.use_branch_conf:
            gate_inputs.append(static_conf)
            gate_inputs.append(dynamic_conf)
        return torch.cat(gate_inputs, dim=-1)

    def _expand_group_weights(self, group_weights: torch.Tensor) -> torch.Tensor:
        full_weights = group_weights.new_zeros(
            group_weights.shape[:-1] + (self.num_classes,))
        full_weights[..., self.static_class_indices] = group_weights[..., 0:1]
        full_weights[..., self.dynamic_class_indices] = group_weights[..., 1:2]
        full_weights[..., self.empty_idx:self.empty_idx + 1] = group_weights[..., 2:3]
        return full_weights

    def forward(
            self,
            static_logits: torch.Tensor,
            dynamic_logits: torch.Tensor,
            static_conf: torch.Tensor,
            dynamic_conf: torch.Tensor) -> Dict[str, torch.Tensor]:
        if static_logits.dim() != 5 or dynamic_logits.dim() != 5:
            raise ValueError(
                'AdaptiveFusionHead expects branch logits with shape [B, W, H, Z, C].')
        if static_logits.shape[:-1] != dynamic_logits.shape[:-1]:
            raise ValueError(
                'AdaptiveFusionHead expects static/dynamic logits to share spatial shape, '
                f'got {tuple(static_logits.shape)} and {tuple(dynamic_logits.shape)}')
        if static_conf.shape != dynamic_conf.shape or static_conf.shape[:-1] != static_logits.shape[:-1]:
            raise ValueError(
                'AdaptiveFusionHead expects confidence tensors aligned with branch logits, '
                f'got {tuple(static_conf.shape)} and {tuple(dynamic_conf.shape)}')
        expanded_static = self._expand_static_logits(static_logits)
        expanded_dynamic = self._expand_dynamic_logits(dynamic_logits)

        if self.is_deterministic_average:
            fusion_weights = static_logits.new_full(
                static_logits.shape[:-1] + (self.num_classes,),
                0.5)
            final_logits = 0.5 * expanded_static + 0.5 * expanded_dynamic
            return {
                'final_logits': final_logits,
                'fusion_weights': fusion_weights,
            }

        if self.is_deterministic_group_wise:
            fusion_weights = static_logits.new_full(
                static_logits.shape[:-1] + (3,),
                0.5)
        else:
            gate_input = self._build_gate_input(
                static_logits,
                dynamic_logits,
                static_conf,
                dynamic_conf)
            fusion_weights = torch.sigmoid(self.gate_predictor(gate_input))
        fusion_weights = fusion_weights.type_as(static_logits)

        if self.gate_mode in ('group_wise', 'deterministic_group_wise'):
            static_weight = fusion_weights[..., 0:1]
            dynamic_weight = fusion_weights[..., 1:2]
            empty_weight = fusion_weights[..., 2:3]
            static_other = static_logits[..., -1:]
            dynamic_other = dynamic_logits[..., -1:]
            final_logits = static_logits.new_empty(
                static_logits.shape[:-1] + (self.num_classes,))
            final_logits[..., self.static_class_indices] = (
                static_weight * static_logits[..., :-1]
                + (1.0 - static_weight) * dynamic_other)
            final_logits[..., self.dynamic_class_indices] = (
                dynamic_weight * static_other
                + (1.0 - dynamic_weight) * dynamic_logits[..., :-1])
            final_logits[..., self.empty_idx:self.empty_idx + 1] = (
                empty_weight * static_other
                + (1.0 - empty_weight) * dynamic_other)
        else:
            expanded_static = self._expand_static_logits(static_logits)
            expanded_dynamic = self._expand_dynamic_logits(dynamic_logits)
            full_weights = fusion_weights
            final_logits = (
                full_weights * expanded_static
                + (1.0 - full_weights) * expanded_dynamic)
        return {
            'final_logits': final_logits,
            'fusion_weights': fusion_weights,
        }
