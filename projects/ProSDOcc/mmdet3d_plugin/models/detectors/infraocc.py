import copy
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import auto_fp16
from mmdet.models import DETECTORS
from mmdet3d.core.visualizer import (build_occ_visualization_dirs,
                                     infer_epoch_from_checkpoint_path,
                                     load_occ_gt_from_meta,
                                     make_occ_color_map,
                                     save_occ_visualizations)
from mmdet3d.models import builder
from mmdet3d.models.detectors.centerpoint import CenterPoint
from mmdet3d.models.losses.lovasz_softmax import lovasz_softmax
from mmdet3d.models.losses.semkitti import geo_scal_loss, sem_scal_loss

from ..heads import PriorStaticBiasBranch
from ...utils import (build_lidar_only_cam_params, build_simple_test_kwargs,
                      detach_feature_collection, extract_bda_mat,
                      get_static_prior, infer_device, refine_voxel_feat,
                      warp_static_prior_by_reanchor)


@DETECTORS.register_module()
class InfraOcc(CenterPoint):
    def __init__(self,
                 forward_projection=None,
                 backward_projection=None,
                 pts_stage_refinement=None,
                 occupancy_head=None,
                 final_occ_loss_cfg=None,
                 temporal_fusion=None,
                 pts_voxel_backbone=None,
                 cross_modality_fusion=None,
                 modality_config=None,
                 spatials_config=None,
                 mulstage_config=None,
                 semantic_config=None,
                 prior_config=None,
                 recursive_config=None,
                 SAVED_INTERVALS=0,
                 meta_info=None,
                 v9_cfg=None,
                 **kwargs):
        super().__init__(**kwargs)

        self.fp16_enabled = False
        self.use_camera, self.use_lidar, self.with_depth_loss = self._parse_modality_config(modality_config)
        self.eval_reanchor_in_canonical_frame = bool(
            (modality_config or {}).get(
                'eval_reanchor_in_canonical_frame', False))
        self.point_cloud_range, self.grid_config, self.bev_w_, self.bev_h_, self.bev_z_ = \
            self._parse_spatials_config(spatials_config)
        self.num_stage, self.backward_num_layer, self.occ_loss_weight = \
            self._parse_mulstage_config(mulstage_config)
        self.class_names, class_weights, self.empty_idx, self.static_class_indices = \
            self._parse_semantic_config(semantic_config)
        self.use_recursive = self._parse_recursive_config(recursive_config)
        self.SAVED_INTERVALS = SAVED_INTERVALS
        self.meta_info = meta_info or {}
        self._init_visualization()

        self.register_buffer(
            'class_weights',
            torch.tensor(np.array(class_weights), dtype=torch.float32),
            persistent=False,
        )

        if temporal_fusion is not None:
            warnings.warn('InfraOcc ignores temporal_fusion and keeps the model non-temporal.')
        if not self.use_camera and not self.use_lidar:
            raise ValueError('InfraOcc requires at least one modality.')
        if len(self.occ_loss_weight) != self.num_stage + 1:
            raise ValueError('occ_loss_weight length must equal num_stage + 1.')
        if len(self.backward_num_layer) != self.num_stage:
            raise ValueError('backward_num_layer length must equal num_stage.')

        self.focal_loss_dict = self._build_focal_loss(
            dict(type='CustomFocalLoss', bev_h_=self.bev_h_ * 2, bev_w_=self.bev_w_ * 2),
            self.num_stage)
        self.final_occ_loss_cfg = dict(
            ce_loss_weight=1.0,
            semscal_loss_weight=1.0,
            geoscal_loss_weight=1.0,
            lovasz_loss_weight=1.0,
        )
        if final_occ_loss_cfg is not None:
            self.final_occ_loss_cfg.update(final_occ_loss_cfg)
        self.forward_projection = None
        if self.use_camera:
            if forward_projection is None or backward_projection is None:
                raise ValueError(
                    'Camera mode requires forward_projection and backward_projection.')
            self.forward_projection = builder.build_neck(forward_projection)
            self._build_camera_backward_projection(backward_projection, self.num_stage)
        else:
            self.camera_stage_decoder_list = None

        self.pts_voxel_backbone = None
        if self.use_lidar:
            if pts_voxel_backbone is None:
                raise ValueError('pts_voxel_backbone is required when use_lidar=True.')
            self.pts_voxel_backbone = builder.build_backbone(pts_voxel_backbone)
            if not self.use_camera:
                if pts_stage_refinement is None:
                    raise ValueError('Lidar-only InfraOcc requires pts_stage_refinement.')
                self._build_points_stage_refinement(pts_stage_refinement, self.num_stage)
            else:
                self.points_stage_refinement_list = None
        else:
            self.points_stage_refinement_list = None

        if self.use_camera and self.use_lidar:
            if cross_modality_fusion is None:
                raise ValueError('Multimodal mode requires cross_modality_fusion.')
            self._build_cross_modality_fusion(cross_modality_fusion, self.num_stage)

        self.stage_num_channels = (
            occupancy_head.get('in_channels')
            if occupancy_head is not None else None)
        self.occupancy_head = builder.build_head(occupancy_head)
        self.use_static_prior = (
            prior_config is not None
            and prior_config.get('use_static_prior', False))
        prior_config = prior_config or {}
        self.prior_static_bias = PriorStaticBiasBranch(
            enabled=self.use_static_prior,
            in_channels=self.stage_num_channels,
            num_stage=self.num_stage,
            class_names=self.class_names,
            static_class_indices=(
                getattr(self.occupancy_head, 'static_class_indices', ())
                or self.static_class_indices),
            loss_weight=prior_config.get('bias_loss_weight', 0.1),
            alpha_init=prior_config.get('bias_alpha_init', 0.1),
            consistency_loss_weight=prior_config.get('bias_consistency_loss_weight', 0.05),
            consistency_temperature=prior_config.get('bias_consistency_temperature', 1.0))
        self._build_prior_fusion_layers()
        self.v9 = None
        if v9_cfg is not None:
            from ..v9.runtime import V9
            if (not self.use_lidar or not self.use_camera or self.use_static_prior
                    or temporal_fusion is not None or self.eval_reanchor_in_canonical_frame
                    or occupancy_head.get('type') != 'InfraOccProgressiveHead'
                    or self.occupancy_head.guidance_mode != 'predicted'
                    or self.occupancy_head.dynamic_predictor.use_raw_feature_bypass
                    or not self.occupancy_head.up_sample or self.empty_idx != 17):
                raise ValueError('V9 requires the original M progressive configuration')
            self.v9 = V9(self.stage_num_channels, self.num_stage, self.grid_config, **v9_cfg)

    def reset_v9(self):
        if self.v9 is not None:
            self.v9.reset()

    def _v9_context(self, result, points, img_metas, batch=None):
        if self.v9 is None or not self.v9.flags.completion:
            return None
        from ..v9.timeline import causal_inputs
        records = causal_inputs(img_metas, self.training, batch)
        return self.v9.context(self, points, records, result['bda_mat'], result['v9_support'])

    @staticmethod
    def _parse_modality_config(modality_config):
        if modality_config is None:
            raise ValueError('InfraOcc requires modality_config.')
        use_camera = modality_config.get('use_camera', False)
        use_lidar = modality_config.get('use_lidar', False)
        with_depth_loss = modality_config.get('with_depth_loss', use_camera)
        return use_camera, use_lidar, with_depth_loss and use_camera

    @staticmethod
    def _is_identity_matrix(matrix, atol=1e-6):
        if matrix is None:
            return True
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.shape != (4, 4):
            return True
        return bool(np.allclose(matrix, np.eye(4, dtype=np.float32), atol=atol))

    def _should_eval_in_canonical_frame(self, img_metas):
        if (not self.eval_reanchor_in_canonical_frame
                or self.training
                or not self.use_lidar):
            return False
        if not img_metas:
            return False
        for img_meta in img_metas:
            reanchor = img_meta.get('ego_frame_reanchoring')
            if reanchor is None:
                continue
            if not self._is_identity_matrix(reanchor.get('matrix')):
                return True
        return False

    def _canonical_eval_img_metas(self, img_metas):
        canonical_metas = []
        for img_meta in img_metas:
            canonical_meta = copy.deepcopy(img_meta)
            reanchor = canonical_meta.get('ego_frame_reanchoring')
            if isinstance(reanchor, dict):
                reanchor = dict(reanchor)
                reanchor.update(
                    translation=(0.0, 0.0, 0.0),
                    roll_deg=0.0,
                    pitch_deg=0.0,
                    yaw_deg=0.0,
                    matrix=np.eye(4, dtype=np.float32))
                canonical_meta['ego_frame_reanchoring'] = reanchor
            canonical_metas.append(canonical_meta)
        return canonical_metas

    def _canonicalize_eval_img_inputs(self, img_inputs, img_metas):
        if (img_inputs is None or not isinstance(img_inputs, (list, tuple))
                or len(img_inputs) < 3):
            return img_inputs
        sensor2egos = img_inputs[1]
        ego2globals = img_inputs[2]
        if not (torch.is_tensor(sensor2egos) and torch.is_tensor(ego2globals)):
            return img_inputs
        batch_size = len(img_metas)
        if (batch_size == 0 or sensor2egos.shape[0] != batch_size
                or ego2globals.shape[0] != batch_size
                or sensor2egos.shape[-2:] != (4, 4)
                or ego2globals.shape[-2:] != (4, 4)):
            return img_inputs

        sensor_flat = sensor2egos.clone().reshape(batch_size, -1, 4, 4)
        ego_flat = ego2globals.clone().reshape(batch_size, -1, 4, 4)
        for batch_index, img_meta in enumerate(img_metas):
            reanchor = img_meta.get('ego_frame_reanchoring')
            reanchor_mat = None if reanchor is None else reanchor.get('matrix')
            if reanchor_mat is None or self._is_identity_matrix(reanchor_mat):
                continue
            sensor_reanchor = torch.as_tensor(
                reanchor_mat,
                dtype=sensor_flat.dtype,
                device=sensor_flat.device)
            ego_reanchor = torch.as_tensor(
                reanchor_mat,
                dtype=ego_flat.dtype,
                device=ego_flat.device)
            sensor_flat[batch_index] = torch.matmul(
                sensor_reanchor, sensor_flat[batch_index])
            ego_flat[batch_index] = torch.matmul(
                ego_flat[batch_index], torch.inverse(ego_reanchor))

        canonical_inputs = list(img_inputs)
        canonical_inputs[1] = sensor_flat.reshape_as(sensor2egos)
        canonical_inputs[2] = ego_flat.reshape_as(ego2globals)
        if isinstance(img_inputs, tuple):
            return tuple(canonical_inputs)
        return canonical_inputs

    def _canonicalize_eval_points(self, points, img_metas):
        canonical_points = []
        for point, img_meta in zip(points, img_metas):
            point_tensor = point.tensor if hasattr(point, 'tensor') else point
            canonical_tensor = point_tensor.clone()
            reanchor = img_meta.get('ego_frame_reanchoring')
            reanchor_mat = None if reanchor is None else reanchor.get('matrix')
            if reanchor_mat is not None and not self._is_identity_matrix(reanchor_mat):
                transform = torch.as_tensor(
                    reanchor_mat,
                    dtype=canonical_tensor.dtype,
                    device=canonical_tensor.device)
                xyz1 = torch.cat([
                    canonical_tensor[:, :3],
                    torch.ones_like(canonical_tensor[:, :1])
                ], dim=1)
                canonical_tensor[:, :3] = torch.matmul(xyz1, transform.t())[:, :3]
            if hasattr(point, 'new_point'):
                canonical_points.append(point.new_point(canonical_tensor))
            else:
                canonical_points.append(canonical_tensor)
        return canonical_points

    def _canonicalize_eval_static_priors(self, kwargs, img_metas):
        if not self.point_cloud_range:
            return kwargs
        canonical_kwargs = dict(kwargs)
        reanchor_mats = []
        has_reanchor = False
        for img_meta in img_metas:
            reanchor = img_meta.get('ego_frame_reanchoring')
            reanchor_mat = None if reanchor is None else reanchor.get('matrix')
            if reanchor_mat is None or self._is_identity_matrix(reanchor_mat):
                reanchor_mats.append(None)
                continue
            reanchor_mats.append(np.linalg.inv(np.asarray(reanchor_mat, dtype=np.float32)))
            has_reanchor = True
        if not has_reanchor:
            return kwargs

        for key, value in kwargs.items():
            if not key.startswith('static_prior_') or not torch.is_tensor(value):
                continue
            prior = value
            squeeze_batch = False
            if prior.dim() == 3:
                prior = prior.unsqueeze(0)
                squeeze_batch = True
            if prior.dim() != 4 or prior.shape[0] != len(img_metas):
                continue
            canonical_prior = []
            for batch_index, inverse_reanchor in enumerate(reanchor_mats):
                sample_prior = prior[batch_index]
                if inverse_reanchor is None:
                    canonical_prior.append(sample_prior)
                    continue
                canonical_prior.append(warp_static_prior_by_reanchor(
                    sample_prior,
                    point_cloud_range=self.point_cloud_range,
                    reanchor_mat=inverse_reanchor).to(
                        device=sample_prior.device,
                        dtype=sample_prior.dtype))
            canonical_prior = torch.stack(canonical_prior, dim=0)
            canonical_kwargs[key] = canonical_prior[0] if squeeze_batch else canonical_prior
        return canonical_kwargs

    def _warp_eval_occ_to_reanchor(self, occ_results, img_metas):
        if not self.point_cloud_range:
            return occ_results
        warped_results = []
        for occ_result, img_meta in zip(occ_results, img_metas):
            reanchor = img_meta.get('ego_frame_reanchoring')
            reanchor_mat = None if reanchor is None else reanchor.get('matrix')
            if reanchor_mat is None or self._is_identity_matrix(reanchor_mat):
                warped_results.append(occ_result)
                continue
            warped_results.append(self._warp_occ_semantics_by_reanchor(
                occ_result,
                point_cloud_range=self.point_cloud_range,
                reanchor_mat=reanchor_mat,
                empty_idx=self.empty_idx).astype(occ_result.dtype, copy=False))
        return np.stack(warped_results, axis=0)

    @staticmethod
    def _warp_occ_semantics_by_reanchor(label, point_cloud_range, reanchor_mat,
                                        empty_idx):
        label = np.asarray(label)
        if label.ndim != 3:
            raise ValueError(
                f'Expected a 3D occupancy grid, got shape {label.shape}.')

        x_min, y_min, _, x_max, y_max, _ = [
            float(value) for value in point_cloud_range
        ]
        size_x, size_y, size_z = [int(dim) for dim in label.shape]
        if min(size_x, size_y, size_z) <= 0:
            return label.copy()

        voxel_x = (x_max - x_min) / float(size_x)
        voxel_y = (y_max - y_min) / float(size_y)
        x_centers = x_min + (np.arange(size_x, dtype=np.float32) + 0.5) * voxel_x
        y_centers = y_min + (np.arange(size_y, dtype=np.float32) + 0.5) * voxel_y
        target_x, target_y = np.meshgrid(x_centers, y_centers, indexing='ij')
        target_xyz1 = np.stack([
            target_x,
            target_y,
            np.zeros_like(target_x, dtype=np.float32),
            np.ones_like(target_x, dtype=np.float32),
        ], axis=-1)
        source_xyz1 = target_xyz1 @ np.asarray(reanchor_mat, dtype=np.float32).T
        source_x = (source_xyz1[..., 0] - x_min) / voxel_x - 0.5
        source_y = (source_xyz1[..., 1] - y_min) / voxel_y - 0.5
        valid_mask = (
            (source_x >= 0.0) & (source_x <= max(size_x - 1, 0))
            & (source_y >= 0.0) & (source_y <= max(size_y - 1, 0)))

        source_x = np.rint(source_x).astype(np.int64)
        source_y = np.rint(source_y).astype(np.int64)
        source_x = np.clip(source_x, 0, max(size_x - 1, 0))
        source_y = np.clip(source_y, 0, max(size_y - 1, 0))

        warped = np.full_like(label, fill_value=int(empty_idx))
        for z_index in range(size_z):
            sampled = label[source_x, source_y, z_index]
            warped[:, :, z_index] = np.where(
                valid_mask, sampled.astype(label.dtype, copy=False), warped[:, :, z_index])
        return warped

    @staticmethod
    def _parse_spatials_config(spatials_config):
        if spatials_config is None:
            raise ValueError('InfraOcc requires spatials_config.')
        point_cloud_range = spatials_config.get('point_cloud_range')
        grid_config = spatials_config.get('grid_config')
        bev = spatials_config.get('bev')
        if point_cloud_range is None or grid_config is None or bev is None:
            raise ValueError(
                'spatials_config must contain point_cloud_range, grid_config and bev.')
        return point_cloud_range, grid_config, bev['w'], bev['h'], bev['z']

    @staticmethod
    def _parse_mulstage_config(mulstage_config):
        if mulstage_config is None:
            raise ValueError('InfraOcc requires mulstage_config.')
        num_stage = mulstage_config.get('num_stage', 3)
        backward_num_layer = mulstage_config.get('backward_num_layer') or [2] * num_stage
        return num_stage, backward_num_layer, mulstage_config['occ_loss_weight']

    @staticmethod
    def _parse_recursive_config(recursive_config):
        if recursive_config is None:
            return True
        return bool(recursive_config.get('use_recursive', True))

    @staticmethod
    def _parse_semantic_config(semantic_config):
        if semantic_config is None:
            raise ValueError('InfraOcc requires semantic_config.')
        class_names = semantic_config.get('class_names', [])
        class_weights = semantic_config.get('class_weights')
        empty_idx = semantic_config.get('empty_idx')
        static_class_names = semantic_config.get('static_class_names', [])
        if empty_idx is None:
            if class_names and 'free' in class_names:
                empty_idx = class_names.index('free')
            elif class_weights is not None:
                empty_idx = len(class_weights) - 1
            else:
                raise ValueError('InfraOcc requires class_names containing "free" or an explicit empty_idx.')
        static_class_indices = []
        for class_name in static_class_names:
            if class_name not in class_names:
                raise ValueError(
                    f'Unknown static class name {class_name!r}. Available classes: {class_names}')
            class_index = class_names.index(class_name)
            if class_index == empty_idx:
                raise ValueError('The free/empty class cannot be assigned to static_class_names.')
            if class_index not in static_class_indices:
                static_class_indices.append(class_index)
        return class_names, class_weights, empty_idx, tuple(static_class_indices)

    @staticmethod
    def _tensor_to_numpy(tensor, dtype=None):
        if tensor is None:
            return None
        array = tensor.detach().cpu().numpy()
        if dtype is not None:
            array = array.astype(dtype, copy=False)
        return array

    def _build_prior_consistency_summary(self, feature_payload, kwargs, bda_mat):
        if not self.prior_static_bias.enabled:
            return {}
        prior_static_logits = feature_payload.get('prior_static_logits', {})
        if not prior_static_logits:
            return {}

        consistency_summary = {}
        for scale_name, scale_logits in prior_static_logits.items():
            static_prior = kwargs.get(f'static_prior_{scale_name}')
            consistency_loss = self.prior_static_bias.build_consistency_loss(
                prior_static_logits=scale_logits,
                static_prior=static_prior,
                bda_mat=bda_mat)
            if consistency_loss is None:
                continue
            consistency_summary[scale_name] = float(
                consistency_loss.detach().cpu().item())
        return consistency_summary

    def _build_analysis_payloads(self, head_outputs, feature_payload, prior_consistency_summary):
        if 'suppression_gate' not in head_outputs:
            return None

        batch_size = int(head_outputs['final_logits'].shape[0])
        static_pred = head_outputs['static_logits'].argmax(dim=-1)
        dynamic_pred = head_outputs['dynamic_logits'].argmax(dim=-1)
        static_conf = head_outputs['static_conf'][..., 0]
        dynamic_conf = head_outputs['dynamic_conf'][..., 0]
        suppression_gate = head_outputs['suppression_gate'][..., 0]
        dynamic_input_energy = head_outputs.get('dynamic_input_energy')
        fusion_weights = head_outputs['fusion_weights']

        suppression_alpha = float(
            head_outputs['suppression_alpha'].detach().cpu().item())
        raw_bypass_scale = float(
            head_outputs['raw_bypass_scale'].detach().cpu().item())

        prior_static_logits = feature_payload.get('prior_static_logits', {})
        prior_static_alpha = feature_payload.get('prior_static_alpha', {})
        payloads = []
        for batch_index in range(batch_size):
            payload = dict(
                static_pred=self._tensor_to_numpy(
                    static_pred[batch_index], np.uint8),
                dynamic_pred=self._tensor_to_numpy(
                    dynamic_pred[batch_index], np.uint8),
                static_conf=self._tensor_to_numpy(
                    static_conf[batch_index], np.float16),
                dynamic_conf=self._tensor_to_numpy(
                    dynamic_conf[batch_index], np.float16),
                suppression_gate=self._tensor_to_numpy(
                    suppression_gate[batch_index], np.float16),
                dynamic_input_energy=self._tensor_to_numpy(
                    dynamic_input_energy[batch_index], np.float16)
                if dynamic_input_energy is not None else None,
                fusion_weights=self._tensor_to_numpy(
                    fusion_weights[batch_index], np.float16),
                suppression_alpha=suppression_alpha,
                raw_bypass_scale=raw_bypass_scale,
            )
            if prior_static_logits:
                payload['prior_static_logits'] = {
                    scale_name: self._tensor_to_numpy(
                        scale_logits[batch_index], np.float16)
                    for scale_name, scale_logits in prior_static_logits.items()
                }
            if prior_static_alpha:
                payload['prior_static_alpha'] = dict(prior_static_alpha)
            if prior_consistency_summary:
                payload['prior_static_consistency'] = dict(prior_consistency_summary)
            payloads.append(payload)
        return payloads

    # visualization

    def _init_visualization(self):
        self.figures_path = self.meta_info.get(
            'figures_path',
            os.path.join('projects', 'ProSDOcc', 'results'))
        self.project_name = self.meta_info.get('project_name', 'ProSDOcc')
        self.current_visualization_epoch = infer_epoch_from_checkpoint_path(
            self.meta_info.get('checkpoint_path'))
        enabled_types = [
            type_name for type_name in (
                'camera_grid',
                'depth_grid',
                'lidar_bev',
                'bev_feat',
                'occ_pred_bev',
                'occ_gt_bev',
                'occ_fg_bg_prior_bev',
                'occ_pred_3d',
                'occ_gt_3d',
                'modality_feat_grid',
                'recursive_occ_bev',
                'prior_static_bias_bev',
            )
        ]
        self.visualization_dirs = build_occ_visualization_dirs(
            self.figures_path, enabled_types=enabled_types)
        self.view_json_path = os.path.join(self.figures_path, 'occ_view.json')
        self.vis_call_count = {'train': 0, 'test': 0}
        self.vis_saved_count = {'train': 0, 'test': 0}
        self.occ_color_map = make_occ_color_map(self.class_names)

    def _consume_visualization_ids(self, split, batch_size):
        self.vis_call_count[split] += 1
        if self.SAVED_INTERVALS <= 0:
            return []
        if self.vis_call_count[split] % self.SAVED_INTERVALS != 0:
            return []
        start = self.vis_saved_count[split]
        vis_ids = list(range(start, start + batch_size))
        self.vis_saved_count[split] += batch_size
        return vis_ids

    def _save_occ_visualizations_batch(self,
                                       split,
                                       vis_ids,
                                       img_metas,
                                       img_inputs,
                                       points,
                                       static_prior,
                                       voxel_feats,
                                       pred_occ,
                                       pred_depth=None,
                                       gt_occ_batch=None,
                                       gt_depth_batch=None,
                                       feature_payload=None):
        if not vis_ids:
            return

        camera_num_frame = 1
        if self.forward_projection is not None:
            camera_num_frame = getattr(self.forward_projection, 'num_frame', 1)
        gt_depth_mode = 'raw'
        gt_depth_downsample = 1
        gt_depth_sid = False
        if self.forward_projection is not None and hasattr(self.forward_projection, 'img_view_transformer'):
            gt_depth_mode = 'both'
            gt_depth_downsample = getattr(
                self.forward_projection.img_view_transformer, 'downsample', 1)
            gt_depth_sid = getattr(
                self.forward_projection.img_view_transformer, 'sid', False)
        vis_points = points

        for sample_index, vis_index in enumerate(vis_ids):
            gt_occ = gt_occ_batch
            if gt_occ is None:
                gt_occ = load_occ_gt_from_meta(img_metas[sample_index])
            save_occ_visualizations(
                output_dirs=self.visualization_dirs,
                split=split,
                epoch=self.current_visualization_epoch,
                vis_index=vis_index,
                sample_meta=img_metas[sample_index],
                img_inputs=img_inputs,
                points=vis_points,
                voxel_feat=voxel_feats,
                pred_occ=pred_occ,
                gt_occ=gt_occ,
                pred_depth=pred_depth,
                gt_depth=gt_depth_batch,
                point_cloud_range=self.point_cloud_range,
                empty_idx=self.empty_idx,
                color_map=self.occ_color_map,
                sample_index=sample_index,
                camera_num_frame=camera_num_frame,
                view_json_path=self.view_json_path,
                static_prior=static_prior,
                depth_bin_config=self.grid_config.get('depth'),
                gt_depth_mode=gt_depth_mode,
                gt_depth_downsample=gt_depth_downsample,
                gt_depth_sid=gt_depth_sid,
                feature_payload=feature_payload,
                save_history_bev=False,
            )

    # build model

    def _build_prior_fusion_layers(self):
        self.prior_fusion_list = None
        if (not self.use_static_prior
                or self.stage_num_channels is None):
            return
        self.prior_fusion_list = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(self.stage_num_channels + 1, self.stage_num_channels, kernel_size=1, bias=False),
                nn.BatchNorm3d(self.stage_num_channels),
                nn.ReLU(inplace=True),
            ) for _ in range(self.num_stage)
        ])

    def _build_focal_loss(self, focal_loss_config, num_stage):
        loss_dict = {}
        focal_loss = builder.build_loss(focal_loss_config)
        loss_dict['num_stage_1_1'] = focal_loss
        for stage_index in range(num_stage):
            focal_loss_config = copy.deepcopy(focal_loss_config)
            focal_loss_config['bev_h_'] = int(focal_loss_config['bev_h_'] / 2)
            focal_loss_config['bev_w_'] = int(focal_loss_config['bev_w_'] / 2)
            focal_loss = builder.build_loss(focal_loss_config)
            loss_dict[f'num_stage_1_{2 ** (stage_index + 1)}'] = focal_loss
        return loss_dict

    def _build_voxel_loss(self,
                          pred_voxel_semantic,
                          target_voxel_semantic,
                          loss_weight,
                          focal_loss=None,
                          tag='c_0'):
        pred_voxel_semantic = pred_voxel_semantic.permute(0, 4, 1, 2, 3)
        if pred_voxel_semantic.shape[0] != target_voxel_semantic.shape[0] or (
                pred_voxel_semantic.shape[2:] != target_voxel_semantic.shape[1:]):
            raise ValueError(
                f'Voxel loss shape mismatch for {tag}: pred logits '
                f'{tuple(pred_voxel_semantic.shape)} vs target '
                f'{tuple(target_voxel_semantic.shape)}. Expected pred as '
                '[B, C, W, H, Z] and target as [B, W, H, Z].')
        losses = {}
        if float(self.final_occ_loss_cfg.get('ce_loss_weight', 1.0)) > 0:
            losses[f'loss_ce_{tag}'] = (
                loss_weight
                * float(self.final_occ_loss_cfg.get('ce_loss_weight', 1.0))
                * focal_loss(
                pred_voxel_semantic,
                target_voxel_semantic,
                self.class_weights.type_as(pred_voxel_semantic),
                ignore_index=255))
        if float(self.final_occ_loss_cfg.get('semscal_loss_weight', 1.0)) > 0:
            losses[f'loss_semscal_{tag}'] = (
                loss_weight
                * float(self.final_occ_loss_cfg.get('semscal_loss_weight', 1.0))
                * sem_scal_loss(
                pred_voxel_semantic,
                target_voxel_semantic,
                ignore_index=255))
        if float(self.final_occ_loss_cfg.get('geoscal_loss_weight', 1.0)) > 0:
            losses[f'loss_geoscal_{tag}'] = (
                loss_weight
                * float(self.final_occ_loss_cfg.get('geoscal_loss_weight', 1.0))
                * geo_scal_loss(
                pred_voxel_semantic,
                target_voxel_semantic,
                ignore_index=255,
                empty_idx=self.empty_idx))
        if float(self.final_occ_loss_cfg.get('lovasz_loss_weight', 1.0)) > 0:
            losses[f'loss_lovasz_{tag}'] = (
                loss_weight
                * float(self.final_occ_loss_cfg.get('lovasz_loss_weight', 1.0))
                * lovasz_softmax(
                torch.softmax(pred_voxel_semantic, dim=1),
                target_voxel_semantic,
                ignore=255))
        return losses

    def _forward_occupancy_head(
            self,
            voxel_feats,
            last_occ_pred=None,
            return_debug=False,
            target_voxel_semantic=None,
            v9_context=None):
        if getattr(self.occupancy_head, 'supports_progressive_losses', False):
            return self.occupancy_head(
                voxel_feats,
                last_occ_pred=last_occ_pred,
                target_voxel_semantic=target_voxel_semantic,
                **({'v9_context': v9_context} if v9_context is not None else {}),
                return_debug=return_debug)

        if getattr(self.occupancy_head, 'supports_aux_loss', False):
            pred_voxel_semantic, pred_voxel_feats, aux_outputs = self.occupancy_head(
                voxel_feats,
                last_occ_pred=last_occ_pred,
                return_aux=True)
            return dict(
                final_logits=pred_voxel_semantic,
                final_feats=pred_voxel_feats,
                aux_outputs=aux_outputs,
            )

        pred_voxel_semantic, pred_voxel_feats = self.occupancy_head(
            voxel_feats,
            last_occ_pred=last_occ_pred)
        return dict(
            final_logits=pred_voxel_semantic,
            final_feats=pred_voxel_feats,
            aux_outputs=None,
        )

    def _build_occupancy_head_aux_losses(self,
                                         aux_outputs,
                                         target_voxel_semantic,
                                         loss_weight,
                                         tag='c_1_1'):
        if aux_outputs is None or not hasattr(self.occupancy_head, 'build_aux_losses'):
            return {}
        return self.occupancy_head.build_aux_losses(
            aux_outputs=aux_outputs,
            target_voxel_semantic=target_voxel_semantic,
            loss_weight=loss_weight,
            tag=tag)

    def _build_camera_backward_projection(self, backward_projection, num_stage):
        self.camera_stage_decoder_list = nn.ModuleList()
        config_dict = {}
        backward_projection = copy.deepcopy(backward_projection)
        backward_projection['transformer']['encoder']['num_layers'] = self.backward_num_layer[-1]
        backward_projection['transformer']['encoder']['use_recurrence'] = self.use_recursive
        config_dict['num_stage_0'] = backward_projection
        for index in range(num_stage):
            if index == num_stage - 1:
                config_dict[f'num_stage_{index}']['transformer']['encoder']['first_stage'] = True
            self.camera_stage_decoder_list.append(builder.build_neck(config_dict[f'num_stage_{index}']))
            if index == num_stage - 1:
                continue
            next_cfg = copy.deepcopy(config_dict[f'num_stage_{index}'])
            next_cfg['transformer']['encoder']['num_layers'] = self.backward_num_layer[num_stage - index - 2]
            next_cfg['bev_h_'] = int(next_cfg['bev_h_'] / 2)
            next_cfg['bev_w_'] = int(next_cfg['bev_w_'] / 2)
            if 'bev_z_' in next_cfg:
                next_cfg['bev_z_'] = int(next_cfg['bev_z_'] / 2)
            next_cfg['transformer']['encoder']['grid_config']['x'][2] *= 2
            next_cfg['transformer']['encoder']['grid_config']['y'][2] *= 2
            next_cfg['transformer']['encoder']['grid_config']['z'][2] *= 2
            attn_cfgs = next_cfg['transformer']['encoder']['transformerlayers']['attn_cfgs']
            for attn_cfg in attn_cfgs:
                if 'deformable_attention' in attn_cfg:
                    num_points = attn_cfg['deformable_attention'].get('num_points')
                    if num_points is not None:
                        attn_cfg['deformable_attention']['num_points'] = max(
                            1, int(num_points / 2))
                elif 'num_points' in attn_cfg:
                    attn_cfg['num_points'] = max(1, int(attn_cfg['num_points'] / 2))
            next_cfg['positional_encoding']['row_num_embed'] = int(next_cfg['positional_encoding']['row_num_embed'] / 2)
            next_cfg['positional_encoding']['col_num_embed'] = int(next_cfg['positional_encoding']['col_num_embed'] / 2)
            config_dict[f'num_stage_{index + 1}'] = next_cfg

    def _build_points_stage_refinement(self, pts_stage_refinement, num_stage):
        self.points_stage_refinement_list = nn.ModuleList()
        config_dict = {'num_stage_0': copy.deepcopy(pts_stage_refinement)}
        for index in range(num_stage):
            stage_cfg = copy.deepcopy(config_dict[f'num_stage_{index}'])
            stage_cfg['use_recurrence'] = self.use_recursive
            stage_cfg['first_stage'] = index == num_stage - 1
            self.points_stage_refinement_list.append(
                builder.build_head(stage_cfg))
            if index == num_stage - 1:
                continue
            next_cfg = copy.deepcopy(config_dict[f'num_stage_{index}'])
            next_cfg['bev_h_'] = int(next_cfg['bev_h_'] / 2)
            next_cfg['bev_w_'] = int(next_cfg['bev_w_'] / 2)
            next_cfg['bev_z_'] = int(next_cfg['bev_z_'] / 2)
            config_dict[f'num_stage_{index + 1}'] = next_cfg

    def _build_cross_modality_fusion(self, cross_modality_fusion, num_stage):
        self.cross_modality_fusion_list = nn.ModuleList()
        for _ in range(num_stage):
            self.cross_modality_fusion_list.append(
                builder.build_fusion_layer(copy.deepcopy(cross_modality_fusion)))

    # module forward

    def fuse_static_prior(self, voxel_feat, static_prior, stage_index):
        if static_prior is None or self.prior_fusion_list is None:
            return voxel_feat
        prior_feat = static_prior.unsqueeze(1)
        return self.prior_fusion_list[stage_index](torch.cat([voxel_feat, prior_feat], dim=1))

    def encode_points_feats(self, points, bda_mat, img_metas):
        voxels, num_points, coors = self.voxelize(points)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors)
        batch_size = int(coors[-1, 0].item()) + 1
        lidar_dense = self.pts_middle_encoder(voxel_features, coors, batch_size)
        if isinstance(lidar_dense, dict):
            lidar_dense = lidar_dense['x']
        lidar_dense = lidar_dense.permute(0, 1, 4, 3, 2).contiguous()
        return self.pts_voxel_backbone(lidar_dense)

    def fuse_modalities(self, camera_voxel_feats, lidar_voxel_feats):
        if camera_voxel_feats is None:
            return lidar_voxel_feats
        if lidar_voxel_feats is None:
            return camera_voxel_feats
        return [
            self.cross_modality_fusion_list[index](camera_voxel_feats[index], lidar_voxel_feats[index])
            for index in range(len(camera_voxel_feats))
        ]

    def run_stage_decoder(self,
                           voxel_feats,
                           stage_decoder_list,
                           img_metas,
                           cam_params,
                           mlvl_feats=None,
                           pred_img_depth=None,
                           static_prior_dict=None):
        last_voxel_feat = None
        last_occ_pred = None
        voxel_feat_index = len(voxel_feats) - 1
        intermediate_occ_pred_dict = {}
        prior_static_logits_dict = {}
        stage_feature_payload = dict(
            stage_input_features={},
            stage_decoder_features={},
            stage_refined_features={},
        )

        for stage_index in range(len(stage_decoder_list) - 1, -1, -1):
            voxel_feat = voxel_feats[voxel_feat_index]
            if last_voxel_feat is not None:
                voxel_feat = voxel_feat + last_voxel_feat

            scale_name = f'1_{2 ** (stage_index + 1)}'
            static_prior = get_static_prior(
                scale_name,
                voxel_feat.shape[0],
                voxel_feat.device,
                voxel_feat.dtype,
                use_static_prior=self.use_static_prior,
                kwargs=static_prior_dict)
            prior_static_logits = self.prior_static_bias.build_bias(
                voxel_feat, static_prior, stage_index)
            voxel_feat = self.fuse_static_prior(
                voxel_feat, static_prior, stage_index)
            stage_feature_payload['stage_input_features'][scale_name] = voxel_feat.detach()

            bev_feat, occ_pred = stage_decoder_list[stage_index](
                mlvl_feats=mlvl_feats,
                img_metas=img_metas,
                voxel_feats=voxel_feat,
                cam_params=cam_params,
                pred_img_depth=pred_img_depth,
                last_occ_pred=last_occ_pred if self.use_recursive else None,
                prev_bev=None,
                prev_bev_aug=None,
                history_fusion_params=None,
            )
            occ_pred = self.prior_static_bias.apply_bias(
                occ_pred, prior_static_logits, stage_index)
            stage_feature_payload['stage_decoder_features'][scale_name] = bev_feat.detach()
            intermediate_occ_pred_dict[f'pred_voxel_semantic_{scale_name}'] = occ_pred
            if prior_static_logits is not None:
                prior_static_logits_dict[f'prior_static_logits_{scale_name}'] = prior_static_logits
                self.prior_static_bias.record_feature_payload(
                    stage_feature_payload, scale_name, prior_static_logits, stage_index)
            if self.use_recursive:
                last_occ_pred = occ_pred.detach()
                refine_occ = last_occ_pred
            else:
                last_occ_pred = None
                refine_occ = None

            last_voxel_feat, _ = refine_voxel_feat(
                voxel_feat,
                bev_feat,
                refine_occ)
            stage_feature_payload['stage_refined_features'][scale_name] = last_voxel_feat.detach()

            if stage_index != 0:
                last_voxel_feat = F.interpolate(
                    last_voxel_feat, scale_factor=2, align_corners=False, mode='trilinear')
            voxel_feat_index -= 1

        return (
            last_voxel_feat,
            last_occ_pred,
            intermediate_occ_pred_dict,
            prior_static_logits_dict,
            stage_feature_payload,
        )

    def obtain_voxel_feats(self, points, img_inputs, img_metas, **kwargs):
        device = infer_device(self.class_weights, points=points, img_inputs=img_inputs, kwargs=kwargs)
        bda_mat = extract_bda_mat(img_inputs=img_inputs, kwargs=kwargs, batch_size=len(img_metas), device=device)
        points_inputs = points if (points is not None and self.use_lidar) else None
        static_prior_dict = {
            f'static_prior_1_{2 ** index}': kwargs[f'static_prior_1_{2 ** index}']
            for index in range(self.num_stage + 1)
            if f'static_prior_1_{2 ** index}' in kwargs
        }

        depth, tran_feats = None, None
        cam_params = build_lidar_only_cam_params(bda_mat)
        stage_decoder_list = None
        stage_decoder_depth = None
        stage_decoder_mlvl_feats = None
        feature_payload = dict(
            modality_features={},
            stage_input_features={},
            stage_decoder_features={},
            stage_refined_features={},
            stage_occ_predictions={},
            prior_static_meta=self.prior_static_bias.export_meta(),
        )

        v9_support = None
        if self.use_camera:
            camera_voxel_feats, depth, tran_feats, _, cam_params = self.forward_projection.extract_feat(
                points, img=img_inputs, img_metas=img_metas, **kwargs)
            feature_payload['modality_features']['camera'] = detach_feature_collection(camera_voxel_feats)

            points_voxel_feats = None
            if self.use_lidar:
                points_voxel_feats = self.encode_points_feats(points_inputs, None, img_metas)
                feature_payload['modality_features']['points'] = detach_feature_collection(points_voxel_feats)
            if self.v9 is not None:
                camera_voxel_feats, points_voxel_feats, v9_support = self.v9.fuse(
                    camera_voxel_feats, points_voxel_feats, points_inputs, depth,
                    cam_params, tuple(img_inputs[0].shape[-2:]))
            voxel_feats = self.fuse_modalities(camera_voxel_feats, points_voxel_feats)
            feature_payload['modality_features']['fused'] = detach_feature_collection(voxel_feats)
            stage_decoder_list = self.camera_stage_decoder_list
            stage_decoder_depth = depth
            stage_decoder_mlvl_feats = [tran_feats] if tran_feats is not None else None
        else:
            voxel_feats = self.encode_points_feats(points_inputs, None, img_metas)
            feature_payload['modality_features']['points'] = detach_feature_collection(voxel_feats)
            stage_decoder_list = self.points_stage_refinement_list

        voxel_feats, last_occ_pred, intermediate_occ_pred_dict, prior_static_logits_dict, stage_feature_payload = self.run_stage_decoder(
            voxel_feats=voxel_feats,
            stage_decoder_list=stage_decoder_list,
            img_metas=img_metas,
            cam_params=cam_params,
            mlvl_feats=stage_decoder_mlvl_feats,
            pred_img_depth=stage_decoder_depth,
            static_prior_dict=static_prior_dict)

        feature_payload.update(stage_feature_payload)
        feature_payload['stage_refined_features']['final'] = voxel_feats.detach()
        feature_payload['stage_occ_predictions'] = intermediate_occ_pred_dict

        return dict(
            voxel_feats=voxel_feats,
            last_occ_pred=last_occ_pred,
            depth=depth,
            cam_params=cam_params,
            bda_mat=bda_mat,
            intermediate_occ_pred_dict=intermediate_occ_pred_dict,
            prior_static_logits_dict=prior_static_logits_dict,
            **({'v9_support': v9_support} if self.v9 is not None else {}),
            feature_payload=feature_payload)

    @auto_fp16(apply_to=())
    def forward(self, return_loss=True, **kwargs):
        if return_loss:
            return self.forward_train(**kwargs)
        return self.forward_test(**kwargs)

    @auto_fp16(apply_to=())
    def simple_test(self, points, img_metas, img=None, img_inputs=None, **kwargs):
        if self.v9 is not None and (self.training or 'v9_batch' in kwargs):
            raise ValueError('V9 evaluation requires eval mode without training windows')
        img_inputs = img if img_inputs is None else img_inputs
        export_analysis = bool(
            kwargs.pop('export_analysis', self.meta_info.get('export_analysis', False)))
        canonical_eval = self._should_eval_in_canonical_frame(img_metas)
        original_img_metas = img_metas
        if canonical_eval:
            points = self._canonicalize_eval_points(points, img_metas)
            if self.use_camera:
                img_inputs = self._canonicalize_eval_img_inputs(
                    img_inputs, img_metas)
            kwargs = self._canonicalize_eval_static_priors(kwargs, img_metas)
            img_metas = self._canonical_eval_img_metas(img_metas)
        return_dict = self.obtain_voxel_feats(points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        voxel_feat = return_dict['voxel_feats']
        last_occ_pred = return_dict['last_occ_pred']
        depth = return_dict['depth']
        feature_payload = return_dict['feature_payload']
        context = self._v9_context(return_dict, points, img_metas)
        head_outputs = self._forward_occupancy_head(
            voxel_feat, v9_context=context,
            last_occ_pred=last_occ_pred,
            return_debug=export_analysis,
            target_voxel_semantic=kwargs.get('voxel_semantic'))
        pred_voxel_semantic = head_outputs['final_logits']
        pred_voxel_semantic_cls = pred_voxel_semantic.softmax(-1).argmax(-1)

        output = dict()
        output['occ_results'] = pred_voxel_semantic_cls.cpu().numpy().astype(np.uint8)
        if canonical_eval:
            output['occ_results'] = self._warp_eval_occ_to_reanchor(
                output['occ_results'], original_img_metas)
        output['index'] = [img_meta['index'] for img_meta in original_img_metas]
        if export_analysis:
            prior_consistency_summary = self._build_prior_consistency_summary(
                feature_payload=feature_payload,
                kwargs=kwargs,
                bda_mat=return_dict['bda_mat'])
            analysis_payloads = self._build_analysis_payloads(
                head_outputs=head_outputs,
                feature_payload=feature_payload,
                prior_consistency_summary=prior_consistency_summary)
            if analysis_payloads is not None:
                output['analysis_payload'] = analysis_payloads
        vis_ids = self._consume_visualization_ids('test', len(img_metas))
        if vis_ids:
            self._save_occ_visualizations_batch(
                split='test',
                vis_ids=vis_ids,
                img_metas=img_metas,
                img_inputs=img_inputs,
                points=points,
                static_prior=kwargs.get('static_prior_1_1'),
                voxel_feats=voxel_feat,
                pred_occ=output['occ_results'],
                pred_depth=depth,
                gt_occ_batch=None,
                feature_payload=feature_payload,
            )
        if context is not None:
            output['v9_actions'] = np.packbits(context.action_masks(), axis=-1, bitorder='little')
            context.commit()
        return [output]

    @auto_fp16(apply_to=())
    def forward_test(self, points=None, img_metas=None, img_inputs=None, **kwargs):
        for var, name in [(points, 'points'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError(f'{name} must be a list, but got {type(var)}')

        num_augs = len(points)
        if self.v9 is not None and (num_augs != 1 or img_inputs is None
                                    or isinstance(img_inputs[0][0], list)):
            raise ValueError('V9 requires a single unaugmented M evaluation')
        if num_augs != len(img_metas):
            raise ValueError(
                f'num of augmentations ({num_augs}) != num of image meta ({len(img_metas)})')

        simple_test_kwargs = build_simple_test_kwargs(kwargs, num_augs)

        if img_inputs is None:
            return self.simple_test(points[0], img_metas[0], **simple_test_kwargs)

        if not isinstance(img_inputs, list):
            raise TypeError(f'img_inputs must be a list, but got {type(img_inputs)}')
        if len(img_inputs) != len(img_metas):
            raise ValueError(
                f'num of augmentations ({len(img_inputs)}) != num of image meta ({len(img_metas)})')

        if not isinstance(img_inputs[0][0], list):
            return self.simple_test(points[0], img_metas[0], img_inputs=img_inputs[0], **simple_test_kwargs)
        return self.aug_test(points, img_metas, img_inputs, **kwargs)

    @auto_fp16(apply_to=())
    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img_inputs=None,
                      proposals=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        batch = kwargs.pop('v9_batch', None)
        if batch is not None and (self.v9 is None or not self.v9.flags.completion):
            raise ValueError('training windows require a completion branch')
        return_dict = self.obtain_voxel_feats(points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        voxel_feats = return_dict['voxel_feats']
        last_occ_pred = return_dict['last_occ_pred']
        depth = return_dict['depth']
        bda_mat = return_dict['bda_mat']
        intermediate_occ_pred_dict = return_dict['intermediate_occ_pred_dict']
        prior_static_logits_dict = return_dict['prior_static_logits_dict']
        feature_payload = return_dict['feature_payload']

        context = self._v9_context(return_dict, points, img_metas, batch)
        head_outputs = self._forward_occupancy_head(
            voxel_feats, v9_context=context,
            last_occ_pred=last_occ_pred,
            return_debug=False,
            target_voxel_semantic=kwargs.get('voxel_semantic'))
        pred_voxel_semantic = head_outputs['final_logits']
        occupancy_aux_outputs = head_outputs.get('aux_outputs')
        intermediate_occ_pred_dict['pred_voxel_semantic_1_1'] = pred_voxel_semantic

        losses = {}
        if context is not None:
            losses.update(context.losses(batch))
        gt_semantic_voxel_dict = {'gt_semantic_voxel_1_1': kwargs['voxel_semantic']}
        for index in range(self.num_stage):
            scale_name = f'1_{2 ** (index + 1)}'
            gt_semantic_voxel_dict[f'gt_semantic_voxel_{scale_name}'] = kwargs[f'voxel_semantic_{scale_name}']

        if self.with_depth_loss and depth is not None:
            losses['loss_depth'] = self.forward_projection.img_view_transformer.get_depth_loss(
                kwargs['gt_depth'], depth)

        for index in range(self.num_stage + 1):
            scale_name = f'1_{2 ** index}'
            losses.update(self._build_voxel_loss(
                intermediate_occ_pred_dict[f'pred_voxel_semantic_{scale_name}'],
                gt_semantic_voxel_dict[f'gt_semantic_voxel_{scale_name}'],
                self.occ_loss_weight[index],
                focal_loss=self.focal_loss_dict[f'num_stage_{scale_name}'],
                tag=f'c_{scale_name}',
            ))

        losses.update(self._build_occupancy_head_aux_losses(
            aux_outputs=occupancy_aux_outputs,
            target_voxel_semantic=gt_semantic_voxel_dict['gt_semantic_voxel_1_1'],
            loss_weight=self.occ_loss_weight[0],
            tag='c_1_1'))

        if hasattr(self.occupancy_head, 'build_losses'):
            losses.update(self.occupancy_head.build_losses(
                head_outputs=head_outputs,
                target_voxel_semantic=gt_semantic_voxel_dict['gt_semantic_voxel_1_1'],
                bda_mat=bda_mat,
                img_metas=img_metas,
                loss_weight=self.occ_loss_weight[0],
                tag='c_1_1'))

        if self.prior_static_bias.enabled:
            for index in range(1, self.num_stage + 1):
                scale_name = f'1_{2 ** index}'
                prior_key = f'prior_static_logits_{scale_name}'
                if prior_key not in prior_static_logits_dict:
                    continue
                losses.update(self.prior_static_bias.build_loss(
                    prior_static_logits_dict[prior_key],
                    gt_semantic_voxel_dict[f'gt_semantic_voxel_{scale_name}'],
                    self.occ_loss_weight[index],
                    tag=scale_name,
                    static_prior=kwargs.get(f'static_prior_{scale_name}'),
                    bda_mat=bda_mat,
                ))

        vis_ids = self._consume_visualization_ids('train', len(img_metas))
        if vis_ids:
            pred_voxel_semantic_cls = pred_voxel_semantic.softmax(-1).argmax(-1)
            self._save_occ_visualizations_batch(
                split='train',
                vis_ids=vis_ids,
                img_metas=img_metas,
                img_inputs=img_inputs,
                points=points,
                static_prior=kwargs.get('static_prior_1_1'),
                voxel_feats=voxel_feats,
                pred_occ=pred_voxel_semantic_cls,
                pred_depth=depth,
                gt_occ_batch=kwargs['voxel_semantic'],
                gt_depth_batch=kwargs.get('gt_depth'),
                feature_payload=feature_payload,
            )

        return losses
