import numpy as np
import torch
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion

from mmdet3d.core.points import get_points_type
from mmdet3d.datasets.builder import PIPELINES
from mmdet3d.datasets.pipelines.loading import LoadPointsFromFile
from mmdet3d.datasets.utils import nuscenes_get_rt_matrix


@PIPELINES.register_module()
class LoadMultiFramePointsFromFiles(LoadPointsFromFile):
    """Load current and adjacent lidar frames, align them to the key frame,
    aggregate sweeps for each frame, append a scalar time lag, and then
    concatenate the per-frame point clouds for the lidar branch.
    """

    def __init__(self,
                 num_adj_frames=None,
                 sweeps_num=1,
                 filter_zero_points=True,
                 normalize_fourth_channel=True,
                 fourth_channel_log_max=8192.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.num_adj_frames = num_adj_frames
        self.sweeps_num = max(int(sweeps_num), 1)
        self.filter_zero_points = filter_zero_points
        self.normalize_fourth_channel = normalize_fourth_channel
        self.fourth_channel_log_max = float(fourth_channel_log_max)

    def _build_points(self, points):
        attribute_dims = None

        if self.shift_height:
            floor_height = np.percentile(points[:, 2], 0.99)
            height = points[:, 2] - floor_height
            points = np.concatenate(
                [points[:, :3], np.expand_dims(height, 1), points[:, 3:]], 1)
            attribute_dims = dict(height=3)

        if self.use_color:
            assert len(self.use_dim) >= 6
            if attribute_dims is None:
                attribute_dims = dict()
            attribute_dims.update(
                dict(color=[
                    points.shape[1] - 3,
                    points.shape[1] - 2,
                    points.shape[1] - 1,
                ]))

        points_class = get_points_type(self.coord_type)
        return points_class(points, points_dim=points.shape[-1], attribute_dims=attribute_dims)

    def _load_single_frame_points(self, pts_filename):
        points = self._load_points(pts_filename)
        points = points.reshape(-1, self.load_dim)
        points = points[:, self.use_dim]

        # InfraOcc LiDAR files are fixed-length range-image dumps with padded
        # zero rows. Remove those padded points before voxelization.
        if self.filter_zero_points and points.shape[1] >= 3:
            valid_mask = np.any(points[:, :3] != 0, axis=1)
            points = points[valid_mask]

        # The fourth channel has a long-tailed integer-like distribution.
        # Log compression with a fixed denominator keeps the feature bounded
        # without introducing frame-dependent scaling.
        if self.normalize_fourth_channel and points.shape[1] >= 4:
            points = points.copy()
            denom = np.log1p(self.fourth_channel_log_max)
            if denom > 0:
                points[:, 3] = np.log1p(np.clip(points[:, 3], a_min=0, a_max=None)) / denom

        return points

    def _transform_to_current_lidar(self, points, src_info, dst_info):
        if self._is_same_frame(src_info, dst_info):
            return points

        point_aug = points.copy()
        lidar_to_lidar = nuscenes_get_rt_matrix(src_info, dst_info, 'lidar', 'lidar')
        xyz1 = np.concatenate(
            [point_aug[:, :3], np.ones((point_aug.shape[0], 1), dtype=point_aug.dtype)],
            axis=1)
        point_aug[:, :3] = (xyz1 @ lidar_to_lidar.T)[:, :3]
        return point_aug

    def _append_time_lag(self, points, time_lag):
        time_column = np.full((points.shape[0], 1), time_lag, dtype=points.dtype)
        return np.concatenate([points, time_column], axis=1)

    def _is_same_frame(self, src_info, dst_info):
        if src_info is dst_info:
            return True
        src_token = src_info.get('token') if src_info is not None else None
        dst_token = dst_info.get('token') if dst_info is not None else None
        if src_token and dst_token:
            return src_token == dst_token
        return src_info.get('lidar_path') == dst_info.get('lidar_path')

    def _get_lidar_path(self, info, default_path=None):
        if info is None:
            return default_path
        return info.get('lidar_path', info.get('data_path', default_path))

    def _get_timestamp_seconds(self, info, default_timestamp=None):
        if info is None or 'timestamp' not in info:
            return float(default_timestamp)
        return float(info['timestamp']) / 1e6

    def _build_current_ego2lidar(self, current_info):
        ego2lidar = transform_matrix(
            translation=current_info['lidar2ego_translation'],
            rotation=Quaternion(current_info['lidar2ego_rotation']),
            inverse=True)
        return torch.from_numpy(ego2lidar).to(torch.float32).unsqueeze(0)

    def _extract_bda_mat(self, results):
        bda_mat = results.get('bda_mat')
        if bda_mat is None:
            img_inputs = results.get('img_inputs')
            if isinstance(img_inputs, (list, tuple)) and len(img_inputs) > 0 and torch.is_tensor(img_inputs[-1]):
                bda_mat = img_inputs[-1]
        if bda_mat is None:
            return None
        if bda_mat.dim() == 3:
            bda_mat = bda_mat[0]
        return bda_mat.to(torch.float32)

    def _transform_points_to_occ(self, points, ego2lidar, bda_mat):
        if ego2lidar is None:
            return points
        lidar2ego = torch.inverse(ego2lidar).cpu().numpy()
        point_aug = points.copy()
        xyz1 = np.concatenate(
            [point_aug[:, :3], np.ones((point_aug.shape[0], 1), dtype=point_aug.dtype)],
            axis=1)
        point_aug[:, :3] = (xyz1 @ lidar2ego.T)[:, :3]

        if bda_mat is not None:
            bda_np = bda_mat.cpu().numpy()
            xyz1_occ = np.concatenate(
                [point_aug[:, :3], np.ones((point_aug.shape[0], 1), dtype=point_aug.dtype)],
                axis=1)
            point_aug[:, :3] = (xyz1_occ @ bda_np.T)[:, :3]
        return point_aug

    def _transform_sweep_to_frame(self, points, sweep_info, frame_info):
        if 'sensor2lidar_rotation' in sweep_info and 'sensor2lidar_translation' in sweep_info:
            point_aug = points.copy()
            point_aug[:, :3] = point_aug[:, :3] @ np.asarray(
                sweep_info['sensor2lidar_rotation']).T
            point_aug[:, :3] += np.asarray(sweep_info['sensor2lidar_translation'])
            return point_aug
        return self._transform_to_current_lidar(points, sweep_info, frame_info)

    def _collect_sweep_infos(self, frame_info, fallback_infos):
        required_history = max(self.sweeps_num - 1, 0)
        if required_history == 0:
            return []

        sweep_infos = list(frame_info.get('sweeps', []))[:required_history]
        if len(sweep_infos) < required_history:
            sweep_infos.extend(fallback_infos[:required_history - len(sweep_infos)])
        return sweep_infos

    def _build_frame_points(self,
                            base_points,
                            frame_info,
                            current_info,
                            current_timestamp,
                            fallback_infos):
        frame_timestamp = self._get_timestamp_seconds(
            frame_info, default_timestamp=current_timestamp)
        frame_points = [
            self._append_time_lag(base_points, current_timestamp - frame_timestamp)
        ]

        for sweep_info in self._collect_sweep_infos(frame_info, fallback_infos):
            sweep_path = self._get_lidar_path(sweep_info)
            if sweep_path is None:
                continue
            sweep_points = self._load_single_frame_points(sweep_path)
            sweep_points = self._transform_sweep_to_frame(
                sweep_points, sweep_info, frame_info)
            sweep_timestamp = self._get_timestamp_seconds(
                sweep_info, default_timestamp=frame_timestamp)
            frame_points.append(
                self._append_time_lag(sweep_points, current_timestamp - sweep_timestamp))

        merged_frame_points = np.concatenate(frame_points, axis=0)
        if not self._is_same_frame(frame_info, current_info):
            merged_frame_points = self._transform_to_current_lidar(
                merged_frame_points, frame_info, current_info)
        return merged_frame_points

    def __call__(self, results):
        current_info = results['curr']
        current_points = self._load_single_frame_points(results['pts_filename'])
        current_timestamp = float(results['timestamp'])

        adjacent_infos = results.get('adjacent', [])
        output_adjacent_infos = adjacent_infos
        if self.num_adj_frames is not None:
            output_adjacent_infos = adjacent_infos[:self.num_adj_frames]

        frame_infos = [current_info] + output_adjacent_infos
        frame_points = []
        for frame_index, frame_info in enumerate(frame_infos):
            if frame_index == 0:
                base_points = current_points
            else:
                base_points = self._load_single_frame_points(
                    self._get_lidar_path(frame_info))
            fallback_infos = adjacent_infos[frame_index:]
            frame_points.append(
                self._build_frame_points(
                    base_points,
                    frame_info,
                    current_info,
                    current_timestamp,
                    fallback_infos))

        ego2lidar = self._build_current_ego2lidar(current_info)
        bda_mat = self._extract_bda_mat(results)
        merged_points = np.concatenate(frame_points, axis=0)
        merged_points = self._transform_points_to_occ(
            merged_points,
            ego2lidar[0],
            bda_mat)

        results['points_for_depth'] = self._build_points(current_points)
        results['points_frame_splits'] = [int(points.shape[0]) for points in frame_points]
        results['points'] = self._build_points(merged_points)
        results['ego2lidar'] = ego2lidar
        return results
