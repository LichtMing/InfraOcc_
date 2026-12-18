import os

import numpy as np
import torch
import torch.nn.functional as F


def infer_device(class_weights, points=None, img_inputs=None, kwargs=None):
    kwargs = kwargs or {}
    if img_inputs is not None:
        for item in img_inputs:
            if torch.is_tensor(item):
                return item.device
    if points is not None and len(points) > 0:
        point_tensor = points[0].tensor if hasattr(points[0], 'tensor') else points[0]
        return point_tensor.device
    if 'bda_mat' in kwargs and torch.is_tensor(kwargs['bda_mat']):
        return kwargs['bda_mat'].device
    return class_weights.device


def detach_feature_collection(value):
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, list):
        return [detach_feature_collection(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_feature_collection(item) for item in value)
    if isinstance(value, dict):
        return {
            key: detach_feature_collection(item)
            for key, item in value.items()
        }
    return value


def extract_bda_mat(img_inputs=None, kwargs=None, batch_size=1, device=None):
    kwargs = kwargs or {}
    if img_inputs is not None and len(img_inputs) > 0 and torch.is_tensor(img_inputs[-1]):
        bda_mat = img_inputs[-1]
    else:
        bda_mat = kwargs.get('bda_mat', None)
    if bda_mat is None:
        bda_mat = torch.eye(4, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    if bda_mat.dim() == 2:
        bda_mat = bda_mat.unsqueeze(0)
    return bda_mat.to(device)


def points_to_tensor_list(points):
    tensor_list = []
    for point in points:
        tensor_list.append(point.tensor if hasattr(point, 'tensor') else point)
    return tensor_list


def apply_bda_to_points(points, bda_mat):
    augmented_points = []
    for point, aug in zip(points_to_tensor_list(points), bda_mat):
        point_aug = point.clone()
        xyz1 = torch.cat([point_aug[:, :3], torch.ones_like(point_aug[:, :1])], dim=1)
        point_aug[:, :3] = torch.matmul(xyz1, aug.t())[:, :3]
        augmented_points.append(point_aug)
    return augmented_points


def transform_points_to_ego(points, img_metas):
    if points is None:
        return None
    transformed_points = []
    for point, img_meta in zip(points_to_tensor_list(points), img_metas):
        point_ego = point.clone()
        ego2lidar = img_meta.get('ego2lidar')
        if ego2lidar is None:
            transformed_points.append(point_ego)
            continue
        ego2lidar = torch.as_tensor(
            ego2lidar, dtype=point_ego.dtype, device=point_ego.device)
        if ego2lidar.dim() == 3:
            ego2lidar = ego2lidar[0]
        lidar2ego = torch.inverse(ego2lidar)
        xyz1 = torch.cat([point_ego[:, :3], torch.ones_like(point_ego[:, :1])], dim=1)
        point_ego[:, :3] = torch.matmul(xyz1, lidar2ego.t())[:, :3]
        transformed_points.append(point_ego)
    return transformed_points


def _warp_bev_feature_map(feature_map, aug_xy, fill_value):
    if feature_map.dim() != 4:
        raise ValueError(
            f'Expected feature map with shape [B, C, H, W], got {feature_map.shape}.')

    batch_size, _, height, width = feature_map.shape
    device = feature_map.device
    dtype = feature_map.dtype

    center_x = (float(width) - 1.0) * 0.5
    center_y = (float(height) - 1.0) * 0.5
    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing='ij')
    target_xy = torch.stack([
        grid_x - center_x,
        grid_y - center_y,
    ], dim=-1).reshape(1, height * width, 2).expand(batch_size, -1, -1)

    inverse_aug = torch.inverse(aug_xy.to(device=device, dtype=dtype))
    source_xy = torch.bmm(target_xy, inverse_aug.transpose(1, 2))
    source_xy[..., 0] += center_x
    source_xy[..., 1] += center_y

    norm_x = (source_xy[..., 0] / max(center_x, 1.0)) - 1.0
    norm_y = (source_xy[..., 1] / max(center_y, 1.0)) - 1.0
    sampling_grid = torch.stack([norm_x, norm_y], dim=-1).view(
        batch_size, height, width, 2)

    return F.grid_sample(
        feature_map,
        sampling_grid,
        mode='nearest',
        padding_mode='zeros' if float(fill_value) == 0.0 else 'border',
        align_corners=True)


def warp_bev_tensor_by_bda(tensor, bda_mat, fill_value=0):
    if tensor is None or bda_mat is None:
        return tensor

    squeeze_batch = False
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
        squeeze_batch = True
    if tensor.dim() != 4:
        raise ValueError(
            f'Expected tensor with shape [B, Z, H, W] or [Z, H, W], got {tensor.shape}.')

    if bda_mat.dim() == 2:
        bda_mat = bda_mat.unsqueeze(0)
    if tensor.shape[0] != bda_mat.shape[0]:
        raise ValueError(
            f'BDA batch mismatch: tensor batch={tensor.shape[0]}, '
            f'bda batch={bda_mat.shape[0]}')

    aug_xy = bda_mat[:, :2, :2]
    warped = _warp_bev_feature_map(
        tensor.to(dtype=torch.float32),
        aug_xy=aug_xy,
        fill_value=fill_value)
    warped = warped.to(dtype=tensor.dtype)
    if squeeze_batch:
        return warped[0]
    return warped


def align_static_prior_to_bda(static_prior, bda_mat):
    if static_prior is None or bda_mat is None:
        return static_prior

    if static_prior.dim() == 3:
        static_prior = static_prior.unsqueeze(0)
    if bda_mat.dim() == 2:
        bda_mat = bda_mat.unsqueeze(0)
    if static_prior.shape[0] != bda_mat.shape[0]:
        return static_prior

    return warp_bev_tensor_by_bda(static_prior, bda_mat, fill_value=0)


def warp_static_prior_by_reanchor(static_prior, point_cloud_range, reanchor_mat):
    if static_prior is None or reanchor_mat is None:
        return static_prior

    if torch.is_tensor(static_prior):
        prior = static_prior.detach().cpu().numpy()
        output_device = static_prior.device
        output_dtype = static_prior.dtype
    else:
        prior = np.asarray(static_prior)
        output_device = None
        output_dtype = None

    if prior.ndim != 3:
        raise ValueError(
            f'Expected static prior with shape [Z, H, W], got {prior.shape}.')

    z_size, y_size, x_size = [int(dim) for dim in prior.shape]
    if min(z_size, y_size, x_size) <= 0:
        warped = prior.copy()
    else:
        x_min, y_min, _, x_max, y_max, _ = [
            float(value) for value in point_cloud_range
        ]
        voxel_x = (x_max - x_min) / float(x_size)
        voxel_y = (y_max - y_min) / float(y_size)
        x_centers = x_min + (np.arange(x_size, dtype=np.float32) + 0.5) * voxel_x
        y_centers = y_min + (np.arange(y_size, dtype=np.float32) + 0.5) * voxel_y
        target_y, target_x = np.meshgrid(y_centers, x_centers, indexing='ij')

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
            (source_x >= 0.0) & (source_x <= max(x_size - 1, 0))
            & (source_y >= 0.0) & (source_y <= max(y_size - 1, 0)))

        source_x = np.rint(source_x).astype(np.int64)
        source_y = np.rint(source_y).astype(np.int64)
        source_x = np.clip(source_x, 0, max(x_size - 1, 0))
        source_y = np.clip(source_y, 0, max(y_size - 1, 0))

        warped = np.zeros_like(prior)
        for z_index in range(z_size):
            sampled = prior[z_index, source_y, source_x]
            warped[z_index] = np.where(valid_mask, sampled, 0)

    if output_device is None:
        return warped
    return torch.as_tensor(warped, device=output_device, dtype=output_dtype)


def split_points_by_frame(points, img_metas):
    point_tensor_list = points_to_tensor_list(points)
    if 'points_frame_splits' not in img_metas[0]:
        return [point_tensor_list]

    num_frames = len(img_metas[0]['points_frame_splits'])
    frame_points = [[] for _ in range(num_frames)]
    for point_tensor, img_meta in zip(point_tensor_list, img_metas):
        splits = [int(split) for split in img_meta['points_frame_splits']]
        start = 0
        for frame_index, count in enumerate(splits):
            frame_points[frame_index].append(point_tensor[start:start + count])
            start += count
    return frame_points


def build_lidar_only_cam_params(bda_mat):
    return [None, None, None, None, bda_mat]


def load_static_prior(prior_path, bev_shape, num_stage):
    if prior_path is None:
        return {}
    if not os.path.exists(prior_path):
        raise FileNotFoundError(f'Static prior file not found: {prior_path}')

    prior_data = np.load(prior_path)
    if 'background_mask' not in prior_data:
        raise KeyError(f'background_mask is missing from prior file: {prior_path}')

    bev_w_, bev_h_, bev_z_ = bev_shape
    static_mask = torch.from_numpy(
        prior_data['background_mask'].astype(np.float32)).permute(2, 1, 0)
    static_mask = static_mask.unsqueeze(0).unsqueeze(0)
    static_mask = F.interpolate(
        static_mask,
        size=(bev_z_, bev_h_, bev_w_),
        mode='nearest')

    prior_dict = {'1_1': static_mask.squeeze(0).squeeze(0)}
    current_prior = static_mask
    for stage_index in range(1, num_stage + 1):
        current_prior = F.max_pool3d(current_prior, kernel_size=2, stride=2)
        prior_dict[f'1_{2 ** stage_index}'] = current_prior.squeeze(0).squeeze(0)
    return prior_dict


def expand_static_prior(static_prior, batch_size, device, dtype):
    if static_prior is None:
        return None
    return static_prior.to(device=device, dtype=dtype).unsqueeze(0).expand(
        batch_size, -1, -1, -1)


def get_static_prior(scale_name, batch_size, device, dtype, use_static_prior=True, kwargs=None):
    if not use_static_prior:
        return None
    kwargs = kwargs or {}
    key = f'static_prior_{scale_name}'
    if key not in kwargs:
        return None
    static_prior = kwargs[key]
    if isinstance(static_prior, (list, tuple)):
        static_prior = torch.stack([
            prior.to(device=device, dtype=dtype) for prior in static_prior
        ], dim=0)
    else:
        static_prior = static_prior.to(device=device, dtype=dtype)
    if static_prior.dim() == 3:
        static_prior = static_prior.unsqueeze(0)
    if static_prior.shape[0] != batch_size:
        raise ValueError(
            f'static prior batch mismatch for {scale_name}: '
            f'expected {batch_size}, got {static_prior.shape[0]}')
    return static_prior


def refine_voxel_feat(voxel_feat, stage_feat, occ_pred=None):
    if stage_feat.dim() == 4:
        stage_feat = stage_feat.unsqueeze(2).repeat(1, 1, voxel_feat.shape[2], 1, 1)
    stage_feat = stage_feat.type_as(voxel_feat)
    if occ_pred is None:
        return voxel_feat + stage_feat, None
    nonempty_prob = 1 - occ_pred.softmax(-1)[..., -1].permute(0, 3, 2, 1)
    nonempty_prob = nonempty_prob.type_as(stage_feat)
    refined_voxel_feat = voxel_feat + stage_feat * nonempty_prob.unsqueeze(1)
    return refined_voxel_feat, nonempty_prob


def build_simple_test_kwargs(kwargs, num_augs):
    simple_test_kwargs = {}
    for key, value in kwargs.items():
        if isinstance(value, list) and len(value) == num_augs:
            simple_test_kwargs[key] = value[0]
        else:
            simple_test_kwargs[key] = value
    return simple_test_kwargs
