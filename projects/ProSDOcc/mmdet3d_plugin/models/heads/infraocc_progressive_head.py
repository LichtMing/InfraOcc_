from __future__ import annotations

from typing import Dict, Iterable, Optional

import torch
import torch.nn.functional as F

from mmcv.runner import BaseModule, auto_fp16

from mmdet3d.models.backbones.resnet import BasicBlock3D
from mmdet3d.models.builder import HEADS
from mmdet3d.models.losses.lovasz_softmax import lovasz_softmax
from mmdet3d.models.losses.semkitti import sem_scal_loss

from .progressive_static_dynamic_modules import (
    AdaptiveFusionHead,
    DynamicAwareOccupancyPredictor,
    StaticAwareOccupancyExtractor,
    StaticSuppressionLayer,
)
from .progressive_static_dynamic_utils import align_batch_to_canonical

@HEADS.register_module()
class InfraOccProgressiveHead(BaseModule):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            num_classes: int = 18,
            conv_before_predictor: bool = True,
            class_weights: Optional[Iterable[float]] = None,
            up_sample: bool = True,
            last_occ_unsample: bool = True,
            empty_idx: int = 17,
            class_names: Optional[Iterable[str]] = None,
            static_class_names: Optional[Iterable[str]] = None,
            static_class_indices: Optional[Iterable[int]] = None,
            dynamic_class_names: Optional[Iterable[str]] = None,
            dynamic_class_indices: Optional[Iterable[int]] = None,
            static_branch_cfg: Optional[Dict[str, object]] = None,
            suppression_cfg: Optional[Dict[str, object]] = None,
            dynamic_branch_cfg: Optional[Dict[str, object]] = None,
            fusion_cfg: Optional[Dict[str, object]] = None,
            loss_cfg: Optional[Dict[str, object]] = None,
            ignore_index: int = 255,
            **kwargs) -> None:
        super().__init__()
        del kwargs
        self.fp16_enabled = False
        self.conv_before_predictor = bool(conv_before_predictor)
        self.up_sample = bool(up_sample)
        self.last_occ_unsample = bool(last_occ_unsample)
        self.empty_idx = int(empty_idx)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = list(class_names or [])
        self.supports_aux_loss = False
        self.supports_progressive_losses = True

        if self.conv_before_predictor:
            self.voxel_conv = BasicBlock3D(
                channels_in=in_channels,
                channels_out=out_channels,
                stride=1)

        self.static_class_indices = self._build_group_indices(
            class_names=self.class_names,
            class_indices=static_class_indices,
            class_group_names=static_class_names)
        self.dynamic_class_indices = self._build_group_indices(
            class_names=self.class_names,
            class_indices=dynamic_class_indices,
            class_group_names=dynamic_class_names)
        overlap = set(self.static_class_indices) & set(self.dynamic_class_indices)
        if overlap:
            raise ValueError(f'Static/Dynamic class overlap: {sorted(overlap)}')

        uncovered = set(range(self.num_classes))
        uncovered.discard(self.empty_idx)
        uncovered -= set(self.static_class_indices)
        uncovered -= set(self.dynamic_class_indices)
        if uncovered:
            raise ValueError(
                'Progressive head requires static+dynamic groups to cover non-free classes, '
                f'got uncovered={sorted(uncovered)}')

        self.static_other_index = len(self.static_class_indices)
        self.dynamic_other_index = len(self.dynamic_class_indices)

        static_branch_cfg = dict(static_branch_cfg or {})
        dynamic_branch_cfg = dict(dynamic_branch_cfg or {})
        suppression_cfg = dict(suppression_cfg or {})
        fusion_cfg = dict(fusion_cfg or {})
        self.loss_cfg = dict(loss_cfg or {})
        self.guidance_mode = str(suppression_cfg.get('guidance_mode', 'predicted'))
        self.noisy_guidance_flip_prob = float(
            suppression_cfg.get('noisy_guidance_flip_prob', 0.15))
        self.noisy_guidance_scale = float(
            suppression_cfg.get('noisy_guidance_scale', 1.0))

        branch_hidden_channels = int(static_branch_cfg.get('hidden_channels', out_channels))
        self.static_extractor = StaticAwareOccupancyExtractor(
            in_channels=out_channels,
            hidden_channels=branch_hidden_channels,
            out_channels=len(self.static_class_indices) + 1,
            num_convs=int(static_branch_cfg.get('num_convs', 2)),
            with_cp=bool(static_branch_cfg.get('with_cp', False)))
        self.static_suppression = StaticSuppressionLayer(
            alpha_init=float(suppression_cfg.get('alpha_init', 0.5)),
            learnable_alpha=bool(suppression_cfg.get('learnable_alpha', True)),
            detach_static_conf=bool(suppression_cfg.get('detach_static_conf', True)))
        dynamic_hidden_channels = int(dynamic_branch_cfg.get('hidden_channels', out_channels))
        self.dynamic_predictor = DynamicAwareOccupancyPredictor(
            in_channels=out_channels,
            hidden_channels=dynamic_hidden_channels,
            out_channels=len(self.dynamic_class_indices) + 1,
            num_convs=int(dynamic_branch_cfg.get('num_convs', 2)),
            use_raw_feature_bypass=bool(
                dynamic_branch_cfg.get('use_raw_feature_bypass', True)),
            raw_bypass_scale_init=float(
                dynamic_branch_cfg.get('raw_bypass_scale_init', 0.0)),
            raw_bypass_scale_learnable=bool(
                dynamic_branch_cfg.get('raw_bypass_scale_learnable', True)),
            with_cp=bool(dynamic_branch_cfg.get('with_cp', False)))
        self.fusion_head = AdaptiveFusionHead(
            num_classes=self.num_classes,
            static_class_indices=self.static_class_indices,
            dynamic_class_indices=self.dynamic_class_indices,
            empty_idx=self.empty_idx,
            static_branch_out_channels=len(self.static_class_indices) + 1,
            dynamic_branch_out_channels=len(self.dynamic_class_indices) + 1,
            gate_hidden_channels=int(fusion_cfg.get('gate_hidden_channels', 64)),
            gate_mode=str(fusion_cfg.get('gate_mode', 'group_wise')),
            use_branch_probs=bool(fusion_cfg.get('use_branch_probs', True)),
            use_branch_conf=bool(fusion_cfg.get('use_branch_conf', True)))

        self._init_label_mappings()
        self._init_class_weights(class_weights)
    def _build_group_indices(
            self,
            class_names: Iterable[str],
            class_indices: Optional[Iterable[int]],
            class_group_names: Optional[Iterable[str]]) -> tuple[int, ...]:
        resolved = set()
        for class_index in class_indices or []:
            class_index = int(class_index)
            if class_index == self.empty_idx:
                raise ValueError('The free/empty class cannot belong to a semantic branch.')
            if not 0 <= class_index < self.num_classes:
                raise ValueError(f'Class index out of range: {class_index}')
            resolved.add(class_index)
        class_names = list(class_names)
        for class_name in class_group_names or []:
            if class_name not in class_names:
                raise ValueError(f'Unknown class name {class_name!r}.')
            class_index = class_names.index(class_name)
            if class_index == self.empty_idx:
                raise ValueError('The free/empty class cannot belong to a semantic branch.')
            resolved.add(class_index)
        return tuple(sorted(resolved))
    def _init_label_mappings(self) -> None:
        static_mapping = torch.full(
            (self.num_classes,),
            fill_value=self.static_other_index,
            dtype=torch.long)
        dynamic_mapping = torch.full(
            (self.num_classes,),
            fill_value=self.dynamic_other_index,
            dtype=torch.long)
        for local_index, class_index in enumerate(self.static_class_indices):
            static_mapping[class_index] = local_index
        for local_index, class_index in enumerate(self.dynamic_class_indices):
            dynamic_mapping[class_index] = local_index
        self.register_buffer('static_label_mapping', static_mapping, persistent=False)
        self.register_buffer('dynamic_label_mapping', dynamic_mapping, persistent=False)
    def _build_branch_class_weights(
            self,
            class_weight_values: Optional[Iterable[float]],
            branch_indices: tuple[int, ...],
            other_indices: tuple[int, ...]) -> Optional[torch.Tensor]:
        if class_weight_values is None:
            return None
        weight_tensor = torch.tensor(list(class_weight_values), dtype=torch.float32)
        branch_weights = [weight_tensor[index] for index in branch_indices]
        positive_other = weight_tensor[list(other_indices)]
        positive_other = positive_other[positive_other > 0]
        other_weight = positive_other.mean() if positive_other.numel() > 0 else weight_tensor.new_tensor(1.0)
        return torch.stack(branch_weights + [other_weight])

    def _init_class_weights(self, class_weight_values: Optional[Iterable[float]]) -> None:
        static_other_indices = tuple(sorted(set(self.dynamic_class_indices) | {self.empty_idx}))
        dynamic_other_indices = tuple(sorted(set(self.static_class_indices) | {self.empty_idx}))
        static_branch_weights = self._build_branch_class_weights(
            class_weight_values,
            self.static_class_indices,
            static_other_indices)
        dynamic_branch_weights = self._build_branch_class_weights(
            class_weight_values,
            self.dynamic_class_indices,
            dynamic_other_indices)
        if static_branch_weights is not None:
            self.register_buffer(
                'static_branch_class_weights',
                static_branch_weights,
                persistent=False)
        else:
            self.static_branch_class_weights = None
        if dynamic_branch_weights is not None:
            self.register_buffer(
                'dynamic_branch_class_weights',
                dynamic_branch_weights,
                persistent=False)
        else:
            self.dynamic_branch_class_weights = None

    def _preprocess_voxel_feats(self, voxel_feats: torch.Tensor) -> torch.Tensor:
        if voxel_feats.dim() != 5:
            raise ValueError(
                f'InfraOccProgressiveHead expects [B, C, Z, H, W], got {tuple(voxel_feats.shape)}')
        pred_voxel_feats = voxel_feats
        if self.conv_before_predictor:
            pred_voxel_feats = self.voxel_conv(pred_voxel_feats)
        if self.up_sample:
            pred_voxel_feats = F.interpolate(
                pred_voxel_feats,
                scale_factor=2,
                mode='trilinear',
                align_corners=False)
        return pred_voxel_feats

    def _compute_branch_conf(
            self,
            branch_logits: torch.Tensor,
            other_index: int) -> torch.Tensor:
        branch_probs = torch.softmax(branch_logits, dim=-1)
        return 1.0 - branch_probs[..., other_index:other_index + 1]

    def _build_oracle_static_conf(
            self,
            target_voxel_semantic: torch.Tensor,
            reference_conf: torch.Tensor) -> torch.Tensor:
        if target_voxel_semantic is None:
            raise ValueError(
                f'guidance_mode={self.guidance_mode!r} requires target_voxel_semantic.')
        if target_voxel_semantic.shape != reference_conf.shape[:-1]:
            raise ValueError(
                'Oracle static guidance expects target_voxel_semantic to match '
                f'spatial shape {tuple(reference_conf.shape[:-1])}, got {tuple(target_voxel_semantic.shape)}')
        oracle_conf = torch.zeros_like(reference_conf)
        static_index_tensor = torch.as_tensor(
            self.static_class_indices,
            device=target_voxel_semantic.device,
            dtype=target_voxel_semantic.dtype)
        if static_index_tensor.numel() > 0:
            static_mask = (
                (target_voxel_semantic != self.ignore_index)
                & torch.isin(target_voxel_semantic, static_index_tensor))
            oracle_conf[..., 0] = static_mask.type_as(reference_conf)
        return oracle_conf

    def _select_suppression_guidance(
            self,
            predicted_static_conf: torch.Tensor,
            target_voxel_semantic: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.guidance_mode == 'predicted':
            return predicted_static_conf
        if self.guidance_mode == 'oracle_static':
            return self._build_oracle_static_conf(
                target_voxel_semantic,
                predicted_static_conf)
        if self.guidance_mode == 'noisy_oracle_static':
            oracle_conf = self._build_oracle_static_conf(
                target_voxel_semantic,
                predicted_static_conf)
            flip_prob = min(max(self.noisy_guidance_flip_prob, 0.0), 1.0)
            if flip_prob <= 0:
                noisy_conf = oracle_conf
            else:
                flip_mask = (torch.rand_like(oracle_conf) < flip_prob).type_as(oracle_conf)
                noisy_conf = torch.where(flip_mask > 0, 1.0 - oracle_conf, oracle_conf)
            if self.noisy_guidance_scale != 1.0:
                noisy_conf = noisy_conf * self.noisy_guidance_scale
            return noisy_conf
        raise ValueError(
            f'Unsupported guidance_mode={self.guidance_mode!r}. '
            'Expected one of {"predicted", "oracle_static", "noisy_oracle_static"}.')

    def _upsample_last_occ_pred(self, last_occ_pred: torch.Tensor) -> torch.Tensor:
        if not self.last_occ_unsample:
            return last_occ_pred
        last_occ_pred = last_occ_pred.permute(0, 4, 3, 1, 2)
        last_occ_pred = F.interpolate(
            last_occ_pred,
            scale_factor=2,
            mode='trilinear',
            align_corners=False)
        return last_occ_pred.permute(0, 3, 4, 2, 1)

    def _build_branch_target(
            self,
            target_voxel_semantic: torch.Tensor,
            mapping: torch.Tensor) -> torch.Tensor:
        branch_target = torch.full_like(
            target_voxel_semantic,
            fill_value=self.ignore_index,
            dtype=torch.long)
        valid_mask = (
            (target_voxel_semantic != self.ignore_index)
            & (target_voxel_semantic >= 0)
            & (target_voxel_semantic < self.num_classes))
        if torch.any(valid_mask):
            branch_target[valid_mask] = mapping[
                target_voxel_semantic[valid_mask].long()]
        branch_target[target_voxel_semantic == self.ignore_index] = self.ignore_index
        return branch_target

    def build_static_target(self, target_voxel_semantic: torch.Tensor) -> torch.Tensor:
        return self._build_branch_target(target_voxel_semantic, self.static_label_mapping)

    def build_dynamic_target(self, target_voxel_semantic: torch.Tensor) -> torch.Tensor:
        return self._build_branch_target(target_voxel_semantic, self.dynamic_label_mapping)

    def _compute_branch_loss(
            self,
            logits: torch.Tensor,
            target: torch.Tensor,
            class_weights: Optional[torch.Tensor]) -> torch.Tensor:
        if logits.dim() != 5:
            raise ValueError(f'Expected logits [B, W, H, Z, C], got {tuple(logits.shape)}')
        if target.shape != logits.shape[:4]:
            raise ValueError(
                f'Target/logit shape mismatch: target {tuple(target.shape)} vs logits {tuple(logits.shape)}')
        logits_cf = logits.permute(0, 4, 1, 2, 3).contiguous()
        weights = None
        if class_weights is not None:
            weights = class_weights.to(device=logits_cf.device, dtype=logits_cf.dtype)
        return F.cross_entropy(
            logits_cf,
            target,
            weight=weights,
            ignore_index=self.ignore_index)

    def _compute_branch_sem_scal_loss(
            self,
            logits: torch.Tensor,
            target: torch.Tensor) -> torch.Tensor:
        logits_cf = logits.permute(0, 4, 1, 2, 3).contiguous()
        return sem_scal_loss(
            logits_cf,
            target,
            ignore_index=self.ignore_index)

    def _compute_branch_lovasz_loss(
            self,
            logits: torch.Tensor,
            target: torch.Tensor) -> torch.Tensor:
        logits_cf = logits.permute(0, 4, 1, 2, 3).contiguous()
        return lovasz_softmax(
            torch.softmax(logits_cf, dim=1),
            target,
            ignore=self.ignore_index)

    def _build_static_consistency_loss(
            self,
            static_conf: torch.Tensor,
            bda_mat: Optional[torch.Tensor],
            img_metas: Optional[Iterable[dict]]) -> Optional[torch.Tensor]:
        consistency_weight = float(self.loss_cfg.get('static_consistency_loss_weight', 0.0))
        del img_metas
        if consistency_weight <= 0 or static_conf.shape[0] <= 1:
            return None

        canonical_conf = align_batch_to_canonical(
            static_conf,
            bda_mat,
            channel_last=True)
        if canonical_conf is None:
            return None

        consistency_mode = str(self.loss_cfg.get('consistency_mode', 'batch_mean'))
        conf_thresh = float(self.loss_cfg.get('consistency_conf_thresh', 0.7))
        high_conf_mask = canonical_conf > conf_thresh

        if consistency_mode == 'batch_mean':
            valid_counts = high_conf_mask.sum(dim=0)
            consensus_mask = valid_counts > 1
            if not torch.any(consensus_mask):
                return static_conf.sum() * 0.0

            masked_conf = canonical_conf * high_conf_mask.type_as(canonical_conf)
            mean_conf = masked_conf.sum(dim=0) / valid_counts.clamp(min=1).type_as(canonical_conf)
            per_sample_loss = (canonical_conf - mean_conf.unsqueeze(0)) ** 2
            loss_mask = high_conf_mask & consensus_mask.unsqueeze(0)
            if not torch.any(loss_mask):
                return static_conf.sum() * 0.0
            return per_sample_loss[loss_mask].mean()

        if consistency_mode == 'all_pairs':
            losses = []
            batch_size = canonical_conf.shape[0]
            for base_index in range(batch_size - 1):
                base_conf = canonical_conf[base_index]
                for compare_index in range(base_index + 1, batch_size):
                    compare_conf = canonical_conf[compare_index]
                    valid_mask = (
                        (base_conf > conf_thresh)
                        & (compare_conf > conf_thresh))
                    if not torch.any(valid_mask):
                        continue
                    losses.append(
                        F.mse_loss(
                            base_conf[valid_mask],
                            compare_conf[valid_mask],
                            reduction='mean'))
            if not losses:
                return static_conf.sum() * 0.0
            return torch.stack(losses).mean()

        raise ValueError(
            f'Unsupported consistency_mode={consistency_mode!r}. '
            'Expected one of {"batch_mean", "all_pairs"}.')

    def build_losses(
            self,
            head_outputs: Dict[str, torch.Tensor],
            target_voxel_semantic: torch.Tensor,
            bda_mat: Optional[torch.Tensor] = None,
            img_metas: Optional[Iterable[dict]] = None,
            loss_weight: float = 1.0,
            tag: str = 'c_1_1') -> Dict[str, torch.Tensor]:
        static_target = self.build_static_target(target_voxel_semantic)
        dynamic_target = self.build_dynamic_target(target_voxel_semantic)
        static_branch_weight = float(self.loss_cfg.get('static_loss_weight', 1.0))
        dynamic_branch_weight = float(self.loss_cfg.get('dynamic_loss_weight', 1.0))

        losses = {
            f'loss_static_ce_{tag}': loss_weight * static_branch_weight * float(
                self.loss_cfg.get('static_ce_loss_weight', 1.0)) * self._compute_branch_loss(
                    head_outputs['static_logits'],
                    static_target,
                    getattr(self, 'static_branch_class_weights', None)),
            f'loss_static_semscal_{tag}': loss_weight * static_branch_weight * float(
                self.loss_cfg.get('static_semscal_loss_weight', 1.0)) * self._compute_branch_sem_scal_loss(
                    head_outputs['static_logits'],
                    static_target),
            f'loss_static_lovasz_{tag}': loss_weight * static_branch_weight * float(
                self.loss_cfg.get('static_lovasz_loss_weight', 1.0)) * self._compute_branch_lovasz_loss(
                    head_outputs['static_logits'],
                    static_target),
            f'loss_dynamic_ce_{tag}': loss_weight * dynamic_branch_weight * float(
                self.loss_cfg.get('dynamic_ce_loss_weight', 1.0)) * self._compute_branch_loss(
                    head_outputs['dynamic_logits'],
                    dynamic_target,
                    getattr(self, 'dynamic_branch_class_weights', None)),
            f'loss_dynamic_semscal_{tag}': loss_weight * dynamic_branch_weight * float(
                self.loss_cfg.get('dynamic_semscal_loss_weight', 1.0)) * self._compute_branch_sem_scal_loss(
                    head_outputs['dynamic_logits'],
                    dynamic_target),
            f'loss_dynamic_lovasz_{tag}': loss_weight * dynamic_branch_weight * float(
                self.loss_cfg.get('dynamic_lovasz_loss_weight', 1.0)) * self._compute_branch_lovasz_loss(
                    head_outputs['dynamic_logits'],
                    dynamic_target),
        }

        consistency_loss = self._build_static_consistency_loss(
            head_outputs['static_conf'],
            bda_mat=bda_mat,
            img_metas=img_metas)
        if consistency_loss is not None:
            losses[f'loss_static_consistency_{tag}'] = (
                loss_weight
                * float(self.loss_cfg.get('static_consistency_loss_weight', 0.1))
                * consistency_loss)
        return losses

    @auto_fp16(apply_to=('voxel_feats', 'last_occ_pred'))
    def forward(
            self,
            voxel_feats: torch.Tensor,
            last_occ_pred: Optional[torch.Tensor] = None,
            target_voxel_semantic: Optional[torch.Tensor] = None,
            return_aux: bool = False,
            return_debug: bool = False,
            v9_context=None) -> Dict[str, torch.Tensor]:
        del return_aux
        processed_voxel_feats = self._preprocess_voxel_feats(voxel_feats)

        static_outputs = self.static_extractor(processed_voxel_feats)
        static_logits = static_outputs['static_logits']
        static_conf = self._compute_branch_conf(
            static_logits,
            self.static_other_index)
        if static_logits.shape[:-1] != static_conf.shape[:-1]:
            raise ValueError(
                f'Static branch output mismatch: logits {tuple(static_logits.shape)} '
                f'vs conf {tuple(static_conf.shape)}')
        suppression_guidance = self._select_suppression_guidance(
            static_conf,
            target_voxel_semantic=target_voxel_semantic)

        suppression_outputs = self.static_suppression(
            processed_voxel_feats,
            suppression_guidance)

        dynamic_input = suppression_outputs['suppressed_feats_cf']
        if v9_context is not None:
            dynamic_input = v9_context(
                self, dynamic_input, processed_voxel_feats,
                static_logits, static_conf, last_occ_pred)
        dynamic_outputs = self.dynamic_predictor(dynamic_input, processed_voxel_feats)
        dynamic_logits = dynamic_outputs['dynamic_logits']
        dynamic_conf = self._compute_branch_conf(
            dynamic_logits,
            self.dynamic_other_index)
        if dynamic_logits.shape[:-1] != dynamic_conf.shape[:-1]:
            raise ValueError(
                f'Dynamic branch output mismatch: logits {tuple(dynamic_logits.shape)} '
                f'vs conf {tuple(dynamic_conf.shape)}')

        fusion_outputs = self.fusion_head(
            static_logits,
            dynamic_logits,
            static_conf,
            dynamic_conf)
        final_logits = fusion_outputs['final_logits']
        if last_occ_pred is not None:
            final_logits = final_logits + 0.5 * self._upsample_last_occ_pred(
                last_occ_pred).type_as(final_logits)

        outputs = {
            'final_logits': final_logits,
            'static_logits': static_logits,
            'dynamic_logits': dynamic_logits,
            'static_conf': static_conf,
            'suppression_guidance': suppression_guidance,
            'aux_outputs': {},
        }
        if not return_debug:
            return outputs

        outputs.update({
            'final_feats': dynamic_outputs['dynamic_feat_cf'].permute(0, 4, 3, 2, 1),
            'dynamic_input_energy': dynamic_outputs['dynamic_input_cf'].float().pow(2).mean(
                dim=1).sqrt().permute(0, 3, 2, 1).type_as(dynamic_conf),
            'dynamic_conf': dynamic_conf,
            'suppression_gate': suppression_outputs['suppression_gate'],
            'suppression_mask': suppression_outputs['suppression_mask'],
            'suppression_alpha': self.static_suppression.get_alpha().detach(),
            'suppression_guidance': suppression_guidance,
            'fusion_weights': fusion_outputs['fusion_weights'],
            'raw_bypass_scale': dynamic_outputs['raw_bypass_scale'],
        })
        return outputs
