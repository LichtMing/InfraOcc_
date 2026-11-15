import torch

from mmdet3d.datasets.builder import PIPELINES
from ...utils import (align_static_prior_to_bda, load_static_prior,
                      warp_static_prior_by_reanchor)


def _get_bda_mat_from_results(results, device, dtype):
    bda_mat = results.get('bda_mat')
    if bda_mat is None:
        img_inputs = results.get('img_inputs')
        if isinstance(img_inputs, (list, tuple)) and len(img_inputs) > 0 and torch.is_tensor(img_inputs[-1]):
            bda_mat = img_inputs[-1]
    if bda_mat is None:
        return torch.eye(4, device=device, dtype=dtype)
    bda_mat = bda_mat.to(device=device, dtype=dtype)
    if bda_mat.dim() == 3:
        bda_mat = bda_mat[0]
    return bda_mat


def _get_ego2lidar_from_results(results, device, dtype):
    ego2lidar = results.get('ego2lidar')
    if ego2lidar is None:
        return None
    ego2lidar = ego2lidar.to(device=device, dtype=dtype)
    if ego2lidar.dim() == 3:
        ego2lidar = ego2lidar[0]
    return ego2lidar


@PIPELINES.register_module(force=True)
class PreparePointsForOcc(object):
    def __call__(self, results):
        points = results.get('points')
        if points is None:
            return results

        points_tensor = points.tensor
        if 'points_for_depth' not in results:
            results['points_for_depth'] = points.new_point(points_tensor.clone())
        ego2lidar = _get_ego2lidar_from_results(results, points_tensor.device, points_tensor.dtype)
        if ego2lidar is None:
            return results

        lidar2ego = torch.inverse(ego2lidar)
        bda_mat = _get_bda_mat_from_results(results, points_tensor.device, points_tensor.dtype)

        xyz1 = torch.cat([points_tensor[:, :3], torch.ones_like(points_tensor[:, :1])], dim=1)
        points_occ = points_tensor.clone()
        points_occ[:, :3] = (xyz1 @ lidar2ego.t())[:, :3]

        xyz1_occ = torch.cat([points_occ[:, :3], torch.ones_like(points_occ[:, :1])], dim=1)
        points_occ[:, :3] = (xyz1_occ @ bda_mat.t())[:, :3]
        results['points'] = points.new_point(points_occ)
        return results


@PIPELINES.register_module()
class LoadStaticPrior(object):
    def __init__(self,
                 prior_path,
                 bev_shape,
                 num_stage,
                 use_static_prior=True,
                 point_cloud_range=None):
        self.use_static_prior = use_static_prior
        self.bev_shape = tuple(bev_shape)
        self.num_stage = int(num_stage)
        self.point_cloud_range = (
            tuple(float(value) for value in point_cloud_range)
            if point_cloud_range is not None else None)
        self.prior_dict = {}
        if self.use_static_prior:
            self.prior_dict = load_static_prior(prior_path, bev_shape, num_stage)
        else:
            bev_w, bev_h, bev_z = self.bev_shape
            current_shape = (bev_z, bev_h, bev_w)
            for stage_index in range(self.num_stage + 1):
                scale_name = f'1_{2 ** stage_index}'
                self.prior_dict[scale_name] = torch.zeros(
                    current_shape, dtype=torch.float32)
                current_shape = tuple(max(1, dim // 2) for dim in current_shape)

    def __call__(self, results):
        bda_mat = _get_bda_mat_from_results(results, torch.device('cpu'), torch.float32)
        reanchor = results.get('ego_frame_reanchoring')
        reanchor_mat = None if reanchor is None else reanchor.get('matrix')
        for scale_name, prior in self.prior_dict.items():
            aligned_prior = prior
            if reanchor_mat is not None and self.point_cloud_range is not None:
                scale = int(scale_name.split('_')[1])
                scaled_range = list(self.point_cloud_range)
                scaled_range[0] = self.point_cloud_range[0]
                scaled_range[1] = self.point_cloud_range[1]
                scaled_range[3] = self.point_cloud_range[3]
                scaled_range[4] = self.point_cloud_range[4]
                aligned_prior = warp_static_prior_by_reanchor(
                    aligned_prior,
                    point_cloud_range=scaled_range,
                    reanchor_mat=reanchor_mat)
            aligned_prior = align_static_prior_to_bda(
                aligned_prior.unsqueeze(0), bda_mat.unsqueeze(0)).squeeze(0)
            results[f'static_prior_{scale_name}'] = aligned_prior
        return results
