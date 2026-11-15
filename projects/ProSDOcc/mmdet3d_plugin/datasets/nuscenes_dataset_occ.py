# Copyright (c) OpenMMLab. All rights reserved.
import os

import numpy as np
import torch
import torch.nn.functional as F
from mmcv.utils import print_log
from pyquaternion import Quaternion
from tqdm import tqdm

from nuscenes.eval.common.utils import quaternion_yaw

from mmdet3d.datasets.builder import DATASETS
from mmdet3d.datasets.nuscenes_dataset import NuScenesDataset
from mmdet3d.datasets.occ_metrics import Metric_mIoU
from mmdet3d.datasets.utils import nuscenes_get_rt_matrix
from tools.infraocc.common import (build_ego_frame_reanchor_matrix,
                                   warp_semantics_by_reanchor)


@DATASETS.register_module()
class NuScenesDatasetOccupancy(NuScenesDataset):
    def __init__(self,
                 lidar_sweeps_num=1,
                 miou_ignore_class_names=None,
                 miou_ignore_class_indices=None,
                 **kwargs):
        self.lidar_sweeps_num = max(int(lidar_sweeps_num), 1)
        self.miou_ignore_class_names = list(miou_ignore_class_names or [])
        self.miou_ignore_class_indices = list(miou_ignore_class_indices or [])
        super().__init__(**kwargs)
        self._token_to_index = {
            info['token']: index for index, info in enumerate(self.data_infos)
        }
        self._cached_eval_reanchor = None
        self._cached_eval_point_cloud_range = None

    @staticmethod
    def _iter_pipeline_transforms(pipeline):
        if pipeline is None:
            return
        transforms = getattr(pipeline, 'transforms', pipeline)
        if transforms is None:
            return
        for transform in transforms:
            if transform is None:
                continue
            yield transform
            nested = getattr(transform, 'transforms', None)
            if nested is not None:
                for nested_transform in NuScenesDatasetOccupancy._iter_pipeline_transforms(
                        nested):
                    yield nested_transform

    def _get_eval_reanchor_mat(self):
        if self._cached_eval_reanchor is not None:
            return self._cached_eval_reanchor

        reanchor_mat = None
        for transform in self._iter_pipeline_transforms(self.pipeline):
            if transform.__class__.__name__ != 'InfraOccEgoFrameReanchoring':
                continue
            reanchor_mat = build_ego_frame_reanchor_matrix(
                translation=getattr(transform, 'translation', (0.0, 0.0, 0.0)),
                roll_deg=getattr(transform, 'roll_deg', 0.0),
                pitch_deg=getattr(transform, 'pitch_deg', 0.0),
                yaw_deg=getattr(transform, 'yaw_deg', 0.0))
            break
        self._cached_eval_reanchor = reanchor_mat
        return reanchor_mat

    def _get_eval_point_cloud_range(self):
        if self._cached_eval_point_cloud_range is not None:
            return self._cached_eval_point_cloud_range

        point_cloud_range = getattr(self, 'point_cloud_range', None)
        if point_cloud_range is None:
            for transform in self._iter_pipeline_transforms(self.pipeline):
                point_cloud_range = getattr(transform, 'point_cloud_range', None)
                if point_cloud_range is not None:
                    break

        if point_cloud_range is not None:
            point_cloud_range = tuple(float(value) for value in point_cloud_range)
        self._cached_eval_point_cloud_range = point_cloud_range
        return point_cloud_range

    def _build_lidar_sweeps(self, index):
        info = self.data_infos[index]
        required_history = max(self.lidar_sweeps_num - 1, 0)
        if required_history == 0:
            return []

        raw_sweeps = list(info.get('sweeps', []))
        if raw_sweeps:
            return raw_sweeps[:required_history]

        sweeps = []
        cursor = index - 1
        while cursor >= 0 and len(sweeps) < required_history:
            candidate = self.data_infos[cursor]
            if candidate['scene_token'] != info['scene_token']:
                break
            sweeps.append(candidate)
            cursor -= 1
        return sweeps

    def _clone_info_with_lidar_sweeps(self, index):
        info = dict(self.data_infos[index])
        info['sweeps'] = self._build_lidar_sweeps(index)
        return info

    def get_data_info(self, index):
        info = self._clone_info_with_lidar_sweeps(index)
        input_dict = dict(
            index=index,
            sample_idx=info['token'],
            pts_filename=info['lidar_path'],
            sweeps=info['sweeps'],
            timestamp=info['timestamp'] / 1e6,
            can_bus=info['can_bus'],
            scene_name=info['occ_path'].split('/')[-2],
            curr=info,
        )

        if 'ann_infos' in info:
            input_dict['ann_infos'] = info['ann_infos']

        if self.modality['use_camera']:
            if self.img_info_prototype == 'mmcv':
                image_paths = []
                lidar2img_rts = []
                for _, cam_info in info['cams'].items():
                    image_paths.append(cam_info['data_path'])
                    lidar2cam_r = np.linalg.inv(cam_info['sensor2lidar_rotation'])
                    lidar2cam_t = cam_info['sensor2lidar_translation'] @ lidar2cam_r.T
                    lidar2cam_rt = np.eye(4)
                    lidar2cam_rt[:3, :3] = lidar2cam_r.T
                    lidar2cam_rt[3, :3] = -lidar2cam_t
                    intrinsic = cam_info['cam_intrinsic']
                    viewpad = np.eye(4)
                    viewpad[:intrinsic.shape[0], :intrinsic.shape[1]] = intrinsic
                    lidar2img_rts.append(viewpad @ lidar2cam_rt.T)
                input_dict.update(dict(img_filename=image_paths, lidar2img=lidar2img_rts))
                if not self.test_mode:
                    input_dict['ann_info'] = self.get_ann_info(index)
            else:
                assert 'bevdet' in self.img_info_prototype
                if '4d' in self.img_info_prototype:
                    input_dict['adjacent'] = [
                        self._clone_info_with_lidar_sweeps(
                            self._token_to_index[adj_info['token']])
                        for adj_info in self.get_adj_info(self.data_infos[index], index)
                    ]

        # Keep lidar/camera sample packaging compatible with BEVDet4D-style
        # configs even when the actual adjacent-frame count is zero.
        if 'adjacent' not in input_dict and self.multi_adj_frame_id_cfg is not None:
            assert self.img_info_prototype is not None and '4d' in self.img_info_prototype
            input_dict['adjacent'] = [
                self._clone_info_with_lidar_sweeps(
                    self._token_to_index[adj_info['token']])
                for adj_info in self.get_adj_info(self.data_infos[index], index)
            ]

        if self.use_sequence_group_flag:
            input_dict['sample_index'] = index
            input_dict['sequence_group_idx'] = self.flag[index]
            input_dict['start_of_sequence'] = index == 0 or self.flag[index - 1] != self.flag[index]
            if not self.test_mode and self.bda_aug_conf is not None and input_dict['start_of_sequence']:
                flip_dx = np.random.uniform() < self.bda_aug_conf['flip_dx_ratio']
                flip_dy = np.random.uniform() < self.bda_aug_conf['flip_dy_ratio']
                input_dict['bda_aug'] = dict(flip_dx=flip_dx, flip_dy=flip_dy)
            input_dict['nuscenes_get_rt_matrix'] = dict(
                lidar2ego_rotation=self.data_infos[index]['lidar2ego_rotation'],
                lidar2ego_translation=self.data_infos[index]['lidar2ego_translation'],
                ego2global_rotation=self.data_infos[index]['ego2global_rotation'],
                ego2global_translation=self.data_infos[index]['ego2global_translation'],
            )
            if not input_dict['start_of_sequence']:
                input_dict['curr_to_prev_lidar_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index - 1], 'lidar', 'lidar'))
                input_dict['prev_lidar_to_global_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index - 1], self.data_infos[index], 'lidar', 'global'))
                input_dict['curr_to_prev_ego_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index - 1], 'ego', 'ego'))
            else:
                input_dict['curr_to_prev_lidar_rt'] = torch.eye(4).float()
                input_dict['prev_lidar_to_global_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index], 'lidar', 'global'))
                input_dict['curr_to_prev_ego_rt'] = torch.FloatTensor(
                    nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index], 'ego', 'ego'))
            input_dict['global_to_curr_lidar_rt'] = torch.FloatTensor(
                nuscenes_get_rt_matrix(self.data_infos[index], self.data_infos[index], 'global', 'lidar'))

        rotation = Quaternion(input_dict['curr']['ego2global_rotation'])
        translation = input_dict['curr']['ego2global_translation']
        can_bus = input_dict['can_bus']
        can_bus[:3] = translation
        can_bus[3:7] = rotation
        patch_angle = quaternion_yaw(rotation) / np.pi * 180
        if patch_angle < 0:
            patch_angle += 360
        can_bus[-2] = patch_angle / 180 * np.pi
        can_bus[-1] = patch_angle
        input_dict['can_bus'] = can_bus

        input_dict['occ_gt_path'] = self.data_infos[index]['occ_path']
        if 'pts_semantic_mask_path' in self.data_infos[index]:
            input_dict['pts_semantic_mask_path'] = self.data_infos[index]['pts_semantic_mask_path']
        input_dict['seg_label_mapping'] = self.SegLabelMapping
        return input_dict

    def evaluate_miou(self, results, logger=None, dataset_name='openocc'):
        pred_sems = []
        data_index = []
        num_classes = 17 if dataset_name == 'openocc' else 18
        empty_idx = num_classes - 1
        reanchor_mat = self._get_eval_reanchor_mat()
        point_cloud_range = self._get_eval_point_cloud_range()

        miou_metric = Metric_mIoU(
            num_classes=num_classes,
            use_lidar_mask=False,
            use_image_mask=False,
            logger=logger,
            ignore_class_names=self.miou_ignore_class_names,
            ignore_class_indices=self.miou_ignore_class_indices,
        )
        geom_tp = 0
        geom_fp = 0
        geom_fn = 0

        print('\nStarting Evaluation...')
        processed_set = set()
        for result in results:
            result_indices = result['index']
            for sample_id, pred_sem in zip(result_indices, result['occ_results']):
                if sample_id in processed_set:
                    continue
                processed_set.add(sample_id)
                data_index.append(sample_id)
                pred_sems.append(pred_sem)

        for index in tqdm(data_index):
            if index >= len(self.data_infos):
                continue
            info = self.data_infos[index]
            occ_path = info['occ_path']
            if dataset_name == 'openocc':
                occ_path = occ_path.replace('gts', 'openocc_v2')
            occ_gt = np.load(os.path.join(occ_path, 'labels.npz'), allow_pickle=True)
            gt_semantics = occ_gt['semantics']
            pred_semantics = np.asarray(pred_sems[data_index.index(index)])

            if reanchor_mat is not None and point_cloud_range is not None:
                gt_semantics = warp_semantics_by_reanchor(
                    gt_semantics,
                    point_cloud_range=point_cloud_range,
                    reanchor_mat=reanchor_mat,
                    empty_idx=empty_idx)

            if pred_semantics.shape != gt_semantics.shape:
                pred_t = torch.from_numpy(pred_semantics).float()[None, None]
                pred_t = F.interpolate(pred_t, size=gt_semantics.shape, mode='nearest')
                pred_semantics = pred_t[0, 0].cpu().numpy().astype(np.uint8)

            mask_camera = occ_gt['mask_camera'].astype(bool) if dataset_name == 'occ3d' else None
            miou_metric.add_batch(pred_semantics, gt_semantics, None, mask_camera)

            valid_mask = (gt_semantics >= 0) & (gt_semantics < num_classes)
            if mask_camera is not None:
                valid_mask &= mask_camera
            gt_occ = (gt_semantics != empty_idx) & valid_mask
            pred_occ = (pred_semantics != empty_idx) & valid_mask
            geom_tp += np.logical_and(gt_occ, pred_occ).sum()
            geom_fp += np.logical_and(~gt_occ, pred_occ).sum()
            geom_fn += np.logical_and(gt_occ, ~pred_occ).sum()

        _, miou, _, _, _ = miou_metric.count_miou()
        geom_iou = round(geom_tp / max(geom_tp + geom_fp + geom_fn, 1) * 100, 2)
        print_log(f'===> geometric IoU of {len(data_index)} samples: {geom_iou}', logger=logger)
        return {'miou': miou, 'geom_iou': geom_iou}

    def evaluate(self, occ_results, logger=None, runner=None, show_dir=None, **eval_kwargs):
        if self.eval_metric == 'miou':
            return self.evaluate_miou(occ_results, logger, dataset_name=self.dataset_name)
        raise NotImplementedError(
            'InfraOcc dataset currently supports only eval_metric="miou". '
            f'Got {self.eval_metric!r}.')
