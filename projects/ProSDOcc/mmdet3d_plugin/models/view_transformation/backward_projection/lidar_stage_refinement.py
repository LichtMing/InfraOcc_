import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import BaseModule, auto_fp16

from mmdet.models import HEADS
from mmdet.models.backbones.resnet import BasicBlock

from .bevformer_utils import OA_TemporalAttention
from ....utils import warp_bev_tensor_by_bda


class LidarOccPredictor(nn.Module):
    def __init__(self,
                 embed_dims,
                 num_classes,
                 bev_z_,
                 use_recurrence_alpha=True):
        super().__init__()
        self.embed_dims = embed_dims
        self.bev_z_ = bev_z_
        self.predicter = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 2),
            nn.Softplus(),
            nn.Linear(embed_dims * 2, num_classes * bev_z_),
        )
        self.recurrence_alpha = None
        if use_recurrence_alpha:
            self.recurrence_alpha = nn.Parameter(
                torch.tensor(0.5, dtype=torch.float32))

    def forward(self, bev_feat, recurrent_occ=None):
        occ_feat = bev_feat.permute(0, 3, 2, 1)
        occ_pred = self.predicter(occ_feat).view(
            bev_feat.shape[0], bev_feat.shape[-1], bev_feat.shape[-2], self.bev_z_, -1)
        if recurrent_occ is not None and self.recurrence_alpha is not None:
            occ_pred = occ_pred + self.recurrence_alpha * recurrent_occ
        elif self.recurrence_alpha is not None:
            occ_pred = occ_pred + self.recurrence_alpha.type_as(occ_pred) * 0.0
        return occ_pred


class LidarBEVEncoderLayer(nn.Module):
    def __init__(self,
                 embed_dims,
                 num_classes,
                 bev_z_,
                 num_heads=8,
                 ffn_channels=None,
                 dropout=0.0,
                 use_recurrence_alpha=True):
        super().__init__()
        self.bev_z_ = bev_z_
        self.self_attn = OA_TemporalAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_levels=1,
            num_points=bev_z_,
            num_bev_queue=2,
            dropout=dropout,
            batch_first=True)
        ffn_channels = ffn_channels or embed_dims * 2
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels, embed_dims),
            nn.Dropout(dropout),
        )
        self.predictor = LidarOccPredictor(
            embed_dims=embed_dims,
            num_classes=num_classes,
            bev_z_=bev_z_,
            use_recurrence_alpha=use_recurrence_alpha)

    @staticmethod
    def _build_nonempty_logits(occ_pred):
        # Match the camera branch behavior: use detached non-free occupancy
        # confidence as a routing signal for the next feature update.
        nonempty_prob = 1 - occ_pred.softmax(-1).detach()[..., -1]
        return nonempty_prob.permute(0, 2, 1, 3).contiguous().view(
            occ_pred.shape[0], -1, occ_pred.shape[3])

    @staticmethod
    def _build_update_gate(nonempty_logits):
        bev_gate = nonempty_logits.amax(dim=-1, keepdim=True)
        return bev_gate.view(bev_gate.shape[0], -1, 1)

    def forward(self,
                query,
                pos_embed,
                ref_2d,
                spatial_shapes,
                level_start_index,
                bev_h,
                bev_w,
                recurrent_occ=None):
        bev_feat = query.transpose(1, 2).reshape(
            query.shape[0], query.shape[-1], bev_h, bev_w).contiguous()
        occ_pred = self.predictor(bev_feat, recurrent_occ=recurrent_occ)
        nonempty_logits = self._build_nonempty_logits(occ_pred)
        update_gate = self._build_update_gate(nonempty_logits)

        attn_out = self.self_attn(
            query,
            identity=torch.zeros_like(query),
            query_pos=pos_embed,
            reference_points=ref_2d,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            nonempty_voxel_logits=nonempty_logits)
        attn_out = attn_out * update_gate
        query = self.norm1(query + attn_out)

        ffn_out = self.ffn(query) * update_gate
        query = self.norm2(query + ffn_out)
        return query, occ_pred


@HEADS.register_module()
class LidarStageRefinement(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels,
                 bev_h_,
                 bev_w_,
                 bev_z_,
                 num_classes,
                 num_layers=2,
                 num_heads=8,
                 ffn_channels=None,
                 attn_dropout=0.0,
                 first_stage=False,
                 use_recurrence=True,
                 point_cloud_range=None,
                 align_pos_embed_to_aug=False,
                 **kwargs):
        super().__init__()
        self.fp16_enabled = False
        self.bev_h_ = bev_h_
        self.bev_w_ = bev_w_
        self.bev_z_ = bev_z_
        self.out_channels = out_channels
        self.first_stage = first_stage
        self.use_recurrence = use_recurrence
        self.num_layers = num_layers
        self.point_cloud_range = (
            tuple(float(value) for value in point_cloud_range)
            if point_cloud_range is not None else None)
        self.align_pos_embed_to_aug = bool(align_pos_embed_to_aug)
        self.bev_conv = BasicBlock(
            inplanes=in_channels,
            planes=out_channels,
            stride=1,
            downsample=nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_channels)),
            norm_cfg=dict(type='BN'))
        pos_dim = out_channels // 2
        self.row_embed = nn.Parameter(torch.randn(bev_h_, pos_dim))
        self.col_embed = nn.Parameter(torch.randn(bev_w_, out_channels - pos_dim))
        self.bev_refinement_layers = nn.ModuleList([
            LidarBEVEncoderLayer(
                embed_dims=out_channels,
                num_classes=num_classes,
                bev_z_=bev_z_,
                num_heads=num_heads,
                ffn_channels=ffn_channels,
                dropout=attn_dropout,
                use_recurrence_alpha=not (first_stage and layer_index == 0))
            for layer_index in range(num_layers)
        ])
        if num_layers == 0:
            self.predicter = LidarOccPredictor(
                embed_dims=out_channels,
                num_classes=num_classes,
                bev_z_=bev_z_,
                use_recurrence_alpha=not first_stage)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _extract_bda_mat(self, cam_params, batch_size, device, dtype):
        if cam_params is None or len(cam_params) == 0:
            return None
        bda_mat = cam_params[-1]
        if bda_mat is None:
            return None
        if bda_mat.dim() == 2:
            bda_mat = bda_mat.unsqueeze(0)
        return bda_mat.to(device=device, dtype=dtype)

    @staticmethod
    def _is_identity_transform(transform, atol=1e-6):
        if transform is None:
            return True
        if transform.dim() == 2:
            transform = transform.unsqueeze(0)
        eye = torch.eye(
            transform.shape[-1],
            dtype=transform.dtype,
            device=transform.device).view(1, transform.shape[-1], transform.shape[-1])
        return bool(torch.allclose(transform, eye.expand_as(transform), atol=atol))

    @staticmethod
    def _extract_reanchor_mats(img_metas, batch_size, device, dtype):
        if not img_metas:
            return None
        reanchor_mats = []
        has_reanchor = False
        for meta in img_metas:
            reanchor = meta.get('ego_frame_reanchoring')
            if reanchor is None or reanchor.get('matrix') is None:
                reanchor_mats.append(torch.eye(4, dtype=dtype, device=device))
                continue
            has_reanchor = True
            reanchor_mats.append(torch.as_tensor(
                reanchor['matrix'], dtype=dtype, device=device))
        if not has_reanchor:
            return None
        return torch.stack(reanchor_mats, dim=0).view(batch_size, 4, 4)

    def _warp_pos_embed_by_reanchor(self, pos_embed, reanchor_mats):
        if (reanchor_mats is None
                or self.point_cloud_range is None
                or pos_embed is None):
            return pos_embed
        if self._is_identity_transform(reanchor_mats):
            return pos_embed

        batch_size, channels, height, width = pos_embed.shape
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
        voxel_x = (x_max - x_min) / float(width)
        voxel_y = (y_max - y_min) / float(height)
        x_centers = x_min + (torch.arange(
            width, device=pos_embed.device, dtype=pos_embed.dtype) + 0.5) * voxel_x
        y_centers = y_min + (torch.arange(
            height, device=pos_embed.device, dtype=pos_embed.dtype) + 0.5) * voxel_y
        target_y, target_x = torch.meshgrid(y_centers, x_centers, indexing='ij')
        target_xy1 = torch.stack([
            target_x,
            target_y,
            torch.ones_like(target_x),
        ], dim=-1).view(1, height * width, 3).expand(batch_size, -1, -1)

        reanchor_xy = reanchor_mats[:, [0, 1, 3], :][:, :, [0, 1, 3]]
        source_xy1 = torch.bmm(target_xy1, reanchor_xy.transpose(1, 2))
        source_x = source_xy1[..., 0].view(batch_size, height, width)
        source_y = source_xy1[..., 1].view(batch_size, height, width)

        center_x = (float(width) - 1.0) * 0.5
        center_y = (float(height) - 1.0) * 0.5
        source_x = (source_x - x_min) / voxel_x - 0.5
        source_y = (source_y - y_min) / voxel_y - 0.5
        norm_x = (source_x / max(center_x, 1.0)) - 1.0
        norm_y = (source_y / max(center_y, 1.0)) - 1.0
        sampling_grid = torch.stack([norm_x, norm_y], dim=-1)
        return F.grid_sample(
            pos_embed,
            sampling_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True)

    def _build_bev_pos_embed(self, batch_size, device, dtype, img_metas=None, cam_params=None):
        row_embed = self.row_embed.to(device=device, dtype=dtype)
        col_embed = self.col_embed.to(device=device, dtype=dtype)
        pos_embed = torch.cat([
            col_embed.unsqueeze(0).expand(self.bev_h_, -1, -1),
            row_embed.unsqueeze(1).expand(-1, self.bev_w_, -1),
        ], dim=-1)
        pos_embed = pos_embed.permute(2, 0, 1).unsqueeze(0).expand(
            batch_size, -1, -1, -1).contiguous()
        if self.align_pos_embed_to_aug:
            reanchor_mats = self._extract_reanchor_mats(
                img_metas or [], batch_size, device, dtype)
            pos_embed = self._warp_pos_embed_by_reanchor(pos_embed, reanchor_mats)
            bda_mat = self._extract_bda_mat(cam_params, batch_size, device, dtype)
            if bda_mat is not None and not self._is_identity_transform(bda_mat):
                pos_embed = warp_bev_tensor_by_bda(pos_embed, bda_mat, fill_value=0)
        pos_embed = pos_embed.flatten(2).transpose(1, 2)
        return pos_embed.expand(batch_size, -1, -1)

    def _upsample_occ_pred(self, occ_pred):
        occ_pred = occ_pred.permute(0, 4, 3, 1, 2)
        occ_pred = F.interpolate(
            occ_pred, scale_factor=2, mode='trilinear', align_corners=False)
        occ_pred = occ_pred.permute(0, 3, 4, 2, 1)
        return occ_pred

    @staticmethod
    def _build_ref_2d(batch_size, bev_h, bev_w, device, dtype):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, bev_h - 0.5, bev_h, dtype=dtype, device=device),
            torch.linspace(0.5, bev_w - 0.5, bev_w, dtype=dtype, device=device))
        ref_y = ref_y.reshape(-1)[None] / bev_h
        ref_x = ref_x.reshape(-1)[None] / bev_w
        ref_2d = torch.stack((ref_x, ref_y), -1)
        ref_2d = ref_2d.repeat(batch_size, 1, 1).unsqueeze(2)
        return torch.stack([ref_2d, ref_2d], 1).reshape(batch_size * 2, -1, 1, 2)

    @auto_fp16(apply_to=('voxel_feats', 'last_occ_pred'))
    def forward(self,
                mlvl_feats=None,
                img_metas=None,
                voxel_feats=None,
                cam_params=None,
                pred_img_depth=None,
                bev_mask=None,
                last_occ_pred=None,
                prev_bev=None,
                prev_bev_aug=None,
                history_fusion_params=None,
                **kwargs):
        bev_feat = voxel_feats.mean(2) if voxel_feats.dim() == 5 else voxel_feats
        bev_feat = self.bev_conv(bev_feat)
        batch_size, _, bev_h, bev_w = bev_feat.shape
        bev_tokens = bev_feat.flatten(2).transpose(1, 2)
        pos_embed = self._build_bev_pos_embed(
            batch_size,
            bev_tokens.device,
            bev_tokens.dtype,
            img_metas=img_metas,
            cam_params=cam_params)
        ref_2d = self._build_ref_2d(
            batch_size, bev_h, bev_w, bev_tokens.device, bev_tokens.dtype)
        spatial_shapes = torch.tensor([[bev_h, bev_w]], device=bev_tokens.device)
        level_start_index = torch.tensor([0], device=bev_tokens.device)
        upsampled_last_occ_pred = None
        if self.use_recurrence and last_occ_pred is not None:
            upsampled_last_occ_pred = self._upsample_occ_pred(last_occ_pred)

        occ_pred = None
        recurrent_occ = upsampled_last_occ_pred if self.use_recurrence else None
        for layer in self.bev_refinement_layers:
            bev_tokens, occ_pred = layer(
                bev_tokens,
                pos_embed,
                ref_2d,
                spatial_shapes,
                level_start_index,
                bev_h,
                bev_w,
                recurrent_occ=recurrent_occ)
            if self.use_recurrence:
                recurrent_occ = occ_pred
        bev_feat = bev_tokens.transpose(1, 2).reshape(
            batch_size, self.out_channels, bev_h, bev_w).contiguous()
        if occ_pred is None:
            occ_pred = self.predicter(
                bev_feat,
                recurrent_occ=upsampled_last_occ_pred if self.use_recurrence else None)

        return bev_feat, occ_pred
