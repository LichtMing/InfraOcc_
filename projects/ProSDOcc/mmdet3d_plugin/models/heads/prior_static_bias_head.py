import torch
import torch.nn as nn
import torch.nn.functional as F


def _flip_sample_by_bda(sample, aug, channel_last=False):
    if channel_last:
        x_dim = -2
        y_dim = -3
    else:
        x_dim = -1
        y_dim = -2
    if float(aug[0, 0]) < 0:
        sample = torch.flip(sample, dims=(x_dim,))
    if float(aug[1, 1]) < 0:
        sample = torch.flip(sample, dims=(y_dim,))
    return sample


def _align_batch_to_canonical(tensor, bda_mat, channel_last=False):
    if tensor is None or bda_mat is None:
        return tensor
    if bda_mat.dim() == 2:
        bda_mat = bda_mat.unsqueeze(0)
    if tensor.shape[0] != bda_mat.shape[0]:
        return tensor
    aligned_tensor = tensor.clone()
    for batch_index, aug in enumerate(bda_mat):
        aligned_tensor[batch_index] = _flip_sample_by_bda(
            aligned_tensor[batch_index],
            aug,
            channel_last=channel_last)
    return aligned_tensor


class PriorStaticBiasHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden_channels = in_channels
        prior_channels = max(in_channels // 2, 16)
        self.feature_encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
        )
        self.prior_encoder = nn.Sequential(
            nn.Conv3d(1, prior_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(prior_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(prior_channels, hidden_channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.context_refine = nn.Sequential(
            nn.Conv3d(hidden_channels * 2, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        predictor_hidden_channels = in_channels * 2
        self.predictor = nn.Sequential(
            nn.Linear(hidden_channels, predictor_hidden_channels),
            nn.Softplus(),
            nn.Linear(predictor_hidden_channels, out_channels),
        )

    def forward(self, voxel_feat, static_prior):
        prior_feat = static_prior.unsqueeze(1).type_as(voxel_feat)
        feature_context = self.feature_encoder(voxel_feat)
        prior_context = self.prior_encoder(prior_feat)
        refined_context = self.context_refine(
            torch.cat([feature_context, prior_context], dim=1))
        refined_context = feature_context + refined_context
        refined_context = refined_context.permute(0, 4, 3, 2, 1)
        return self.predictor(refined_context)


class PriorStaticBiasBranch(nn.Module):
    def __init__(self,
                 enabled,
                 in_channels,
                 num_stage,
                 class_names,
                 static_class_indices,
                 loss_weight=0.1,
                 alpha_init=0.1,
                 consistency_loss_weight=0.05,
                 consistency_temperature=1.0):
        super().__init__()
        self.enabled = bool(enabled)
        self.loss_weight = float(loss_weight)
        self.consistency_loss_weight = float(consistency_loss_weight)
        self.consistency_temperature = float(consistency_temperature)

        self.bias_heads = None
        self.alpha = None
        self.static_class_indices = tuple()
        self.nonstatic_index = None

        if not self.enabled:
            self.register_buffer(
                'target_map',
                torch.empty(0, dtype=torch.long),
                persistent=False)
            return

        if in_channels is None:
            raise ValueError('Prior static bias requires occupancy_head in_channels.')
        if not static_class_indices:
            raise ValueError(
                'use_static_prior=True requires occupancy_head to expose static_class_indices.')

        self.static_class_indices = tuple(int(index) for index in static_class_indices)
        self.nonstatic_index = len(self.static_class_indices)
        target_map = torch.full(
            (len(class_names),),
            fill_value=self.nonstatic_index,
            dtype=torch.long)
        for prior_index, class_index in enumerate(self.static_class_indices):
            target_map[class_index] = prior_index
        self.register_buffer('target_map', target_map, persistent=False)

        self.bias_heads = nn.ModuleList([
            PriorStaticBiasHead(
                in_channels=in_channels,
                out_channels=self.nonstatic_index + 1)
            for _ in range(num_stage)
        ])
        self.alpha = nn.Parameter(
            torch.full((num_stage,), alpha_init, dtype=torch.float32))

    def build_bias(self, voxel_feat, static_prior, stage_index):
        if (not self.enabled
                or static_prior is None
                or self.bias_heads is None
                or stage_index >= len(self.bias_heads)):
            return None
        return self.bias_heads[stage_index](voxel_feat, static_prior)

    def apply_bias(self, occ_pred, prior_static_logits, stage_index):
        if prior_static_logits is None:
            return occ_pred
        biased_occ_pred = occ_pred.clone()
        alpha = self.alpha[stage_index].type_as(occ_pred)
        biased_occ_pred[..., self.static_class_indices] = (
            biased_occ_pred[..., self.static_class_indices]
            + alpha * prior_static_logits[..., :self.nonstatic_index])
        return biased_occ_pred

    def build_loss(self,
                   prior_static_logits,
                   target_voxel_semantic,
                   stage_loss_weight,
                   tag,
                   static_prior=None,
                   bda_mat=None):
        if prior_static_logits is None:
            return {}
        target_voxel_semantic = self.build_target(target_voxel_semantic)
        prior_static_logits = prior_static_logits.permute(0, 4, 1, 2, 3)
        loss = F.cross_entropy(
            prior_static_logits,
            target_voxel_semantic,
            ignore_index=255)
        losses = {
            f'loss_prior_static_{tag}': stage_loss_weight * self.loss_weight * loss
        }
        consistency_loss = self.build_consistency_loss(
            prior_static_logits=prior_static_logits.permute(0, 2, 3, 4, 1),
            static_prior=static_prior,
            bda_mat=bda_mat)
        if consistency_loss is not None:
            losses[f'loss_prior_static_consistency_{tag}'] = (
                stage_loss_weight * self.consistency_loss_weight * consistency_loss)
        return losses

    def build_consistency_loss(self, prior_static_logits, static_prior=None, bda_mat=None):
        if (prior_static_logits is None
                or static_prior is None
                or prior_static_logits.shape[0] <= 1):
            return None
        if isinstance(static_prior, (list, tuple)):
            static_prior = torch.stack([
                prior.to(
                    device=prior_static_logits.device,
                    dtype=prior_static_logits.dtype)
                for prior in static_prior
            ], dim=0)
        else:
            static_prior = static_prior.to(
                device=prior_static_logits.device,
                dtype=prior_static_logits.dtype)
        if static_prior.dim() == 3:
            static_prior = static_prior.unsqueeze(0)
        if bda_mat is not None:
            bda_mat = bda_mat.to(device=prior_static_logits.device, dtype=prior_static_logits.dtype)

        canonical_logits = _align_batch_to_canonical(
            prior_static_logits,
            bda_mat,
            channel_last=True)
        canonical_prior = _align_batch_to_canonical(
            static_prior,
            bda_mat,
            channel_last=False)
        if canonical_prior.dim() != 4:
            raise ValueError(
                f'Expected canonical_prior to have shape [B, Z, H, W], got {canonical_prior.shape}.')
        canonical_prior = canonical_prior.permute(0, 3, 2, 1).contiguous()

        prior_mask = canonical_prior > 0.5
        if not torch.any(prior_mask):
            return prior_static_logits.sum() * 0

        probs = torch.softmax(
            canonical_logits / self.consistency_temperature,
            dim=-1)
        mask_weight = prior_mask.to(dtype=probs.dtype)
        teacher_weight = mask_weight.sum(dim=0, keepdim=True)
        valid_positions = teacher_weight > 0
        if not torch.any(valid_positions):
            return prior_static_logits.sum() * 0

        teacher = (probs * mask_weight.unsqueeze(-1)).sum(dim=0, keepdim=True)
        teacher = teacher / teacher_weight.unsqueeze(-1).clamp_min(1.0)
        teacher = teacher.detach()

        log_probs = torch.log(probs.clamp_min(1e-6))
        kl = F.kl_div(log_probs, teacher.expand_as(probs), reduction='none').sum(dim=-1)
        valid_mask = prior_mask & valid_positions.squeeze(0)
        return (kl * valid_mask.to(dtype=kl.dtype)).sum() / valid_mask.to(
            dtype=kl.dtype).sum().clamp_min(1.0)

    def build_target(self, target_voxel_semantic):
        ignore_mask = target_voxel_semantic == 255
        clipped_target = target_voxel_semantic.clamp(
            min=0, max=len(self.target_map) - 1).long()
        mapped_target = self.target_map[clipped_target].long()
        mapped_target[ignore_mask] = 255
        return mapped_target

    def record_feature_payload(self, feature_payload, scale_name, prior_static_logits, stage_index):
        if prior_static_logits is None:
            return
        feature_payload.setdefault('prior_static_logits', {})[scale_name] = prior_static_logits.detach()
        if self.enabled and self.alpha is not None:
            feature_payload.setdefault('prior_static_alpha', {})[scale_name] = float(
                self.alpha[stage_index].detach().cpu().item())

    def export_meta(self):
        return dict(
            static_class_indices=self.static_class_indices,
            nonstatic_occ_index=0,
        )
