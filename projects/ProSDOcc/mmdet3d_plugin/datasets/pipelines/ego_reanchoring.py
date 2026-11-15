from copy import deepcopy

import numpy as np
import torch
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.eval.common.utils import quaternion_yaw
from pyquaternion import Quaternion

from mmdet3d.datasets.builder import PIPELINES
from mmdet3d.datasets.utils import nuscenes_get_rt_matrix


def _build_reanchor_matrix(translation, roll_deg, pitch_deg, yaw_deg):
    translation = tuple(float(value) for value in translation)
    if len(translation) != 3:
        raise ValueError('translation must contain three values.')

    roll = np.deg2rad(float(roll_deg))
    pitch = np.deg2rad(float(pitch_deg))
    yaw = np.deg2rad(float(yaw_deg))

    cos_r, sin_r = np.cos(roll), np.sin(roll)
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)

    rot_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cos_r, -sin_r],
        [0.0, sin_r, cos_r],
    ], dtype=np.float32)
    rot_y = np.array([
        [cos_p, 0.0, sin_p],
        [0.0, 1.0, 0.0],
        [-sin_p, 0.0, cos_p],
    ], dtype=np.float32)
    rot_z = np.array([
        [cos_y, -sin_y, 0.0],
        [sin_y, cos_y, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    rotation = rot_z @ rot_y @ rot_x

    reanchor = np.eye(4, dtype=np.float32)
    reanchor[:3, :3] = rotation
    reanchor[:3, 3] = np.asarray(translation, dtype=np.float32)
    return reanchor


def _matrix_to_pose(matrix):
    rotation = Quaternion(matrix=matrix[:3, :3])
    return matrix[:3, 3].tolist(), rotation.elements.tolist()


def _pose_to_matrix(translation, rotation):
    return transform_matrix(
        translation=translation,
        rotation=Quaternion(rotation))


def _build_current_ego2lidar(info):
    if info is None:
        return None
    ego2lidar = transform_matrix(
        translation=info['lidar2ego_translation'],
        rotation=Quaternion(info['lidar2ego_rotation']),
        inverse=True)
    return torch.from_numpy(ego2lidar).to(torch.float32).unsqueeze(0)


def _clone_info(info):
    cloned = deepcopy(info)
    if 'cams' in cloned and isinstance(cloned['cams'], dict):
        cloned['cams'] = deepcopy(cloned['cams'])
    if 'sweeps' in cloned and isinstance(cloned['sweeps'], list):
        cloned['sweeps'] = deepcopy(cloned['sweeps'])
    return cloned


def _update_sample_info(info, reanchor_mat):
    if info is None:
        return None
    updated = _clone_info(info)
    inv_reanchor = np.linalg.inv(reanchor_mat)

    lidar2ego = _pose_to_matrix(
        updated['lidar2ego_translation'],
        updated['lidar2ego_rotation'])
    ego2global = _pose_to_matrix(
        updated['ego2global_translation'],
        updated['ego2global_rotation'])

    new_lidar2ego = inv_reanchor @ lidar2ego
    new_ego2global = ego2global @ reanchor_mat
    lidar_translation, lidar_rotation = _matrix_to_pose(new_lidar2ego)
    ego_translation, ego_rotation = _matrix_to_pose(new_ego2global)
    updated['lidar2ego_translation'] = lidar_translation
    updated['lidar2ego_rotation'] = lidar_rotation
    updated['ego2global_translation'] = ego_translation
    updated['ego2global_rotation'] = ego_rotation

    if 'can_bus' in updated:
        can_bus = np.asarray(updated['can_bus']).copy()
        can_bus[:3] = ego_translation
        can_bus[3:7] = np.asarray(ego_rotation)
        patch_angle = quaternion_yaw(Quaternion(matrix=new_ego2global[:3, :3])) / np.pi * 180.0
        if patch_angle < 0:
            patch_angle += 360.0
        can_bus[-2] = patch_angle / 180.0 * np.pi
        can_bus[-1] = patch_angle
        updated['can_bus'] = can_bus

    if 'cams' in updated and isinstance(updated['cams'], dict):
        for cam_name, cam_info in updated['cams'].items():
            cam_lidar2ego = _pose_to_matrix(
                cam_info['sensor2ego_translation'],
                cam_info['sensor2ego_rotation'])
            cam_ego2global = _pose_to_matrix(
                cam_info['ego2global_translation'],
                cam_info['ego2global_rotation'])
            new_cam_sensor2ego = inv_reanchor @ cam_lidar2ego
            new_cam_ego2global = cam_ego2global @ reanchor_mat
            cam_translation, cam_rotation = _matrix_to_pose(new_cam_sensor2ego)
            ego_translation, ego_rotation = _matrix_to_pose(new_cam_ego2global)
            cam_info['sensor2ego_translation'] = cam_translation
            cam_info['sensor2ego_rotation'] = cam_rotation
            cam_info['ego2global_translation'] = ego_translation
            cam_info['ego2global_rotation'] = ego_rotation
            updated['cams'][cam_name] = cam_info

    return updated


@PIPELINES.register_module()
class InfraOccEgoFrameReanchoring(object):
    """Apply a deterministic ego-frame re-anchoring transform to sample metadata.

    The transform changes the coordinate frame consistently for camera and LiDAR
    inputs by composing a single rigid transform into all ego-relative poses.
    """

    def __init__(self,
                 translation=(0.0, 0.0, 0.0),
                 roll_deg=0.0,
                 pitch_deg=0.0,
                 yaw_deg=0.0):
        self.translation = tuple(float(value) for value in translation)
        self.roll_deg = float(roll_deg)
        self.pitch_deg = float(pitch_deg)
        self.yaw_deg = float(yaw_deg)
        self.reanchor_mat = _build_reanchor_matrix(
            self.translation, self.roll_deg, self.pitch_deg, self.yaw_deg)

    def _reanchor_sequence(self, results, key):
        if key not in results:
            return
        value = results[key]
        if isinstance(value, dict):
            results[key] = _update_sample_info(value, self.reanchor_mat)
        elif isinstance(value, list):
            results[key] = [
                _update_sample_info(item, self.reanchor_mat)
                for item in value
            ]

    def _update_relative_transforms(self, results):
        curr = results.get('curr')
        adjacent = results.get('adjacent', [])
        if curr is None:
            return

        if adjacent:
            prev = adjacent[0]
            results['curr_to_prev_lidar_rt'] = torch.FloatTensor(
                nuscenes_get_rt_matrix(curr, prev, 'lidar', 'lidar'))
            results['prev_lidar_to_global_rt'] = torch.FloatTensor(
                nuscenes_get_rt_matrix(prev, curr, 'lidar', 'global'))
            results['curr_to_prev_ego_rt'] = torch.FloatTensor(
                nuscenes_get_rt_matrix(curr, prev, 'ego', 'ego'))
        else:
            results['curr_to_prev_lidar_rt'] = torch.eye(4).float()
            results['prev_lidar_to_global_rt'] = torch.FloatTensor(
                nuscenes_get_rt_matrix(curr, curr, 'lidar', 'global'))
            results['curr_to_prev_ego_rt'] = torch.FloatTensor(
                nuscenes_get_rt_matrix(curr, curr, 'ego', 'ego'))

        results['global_to_curr_lidar_rt'] = torch.FloatTensor(
            nuscenes_get_rt_matrix(curr, curr, 'global', 'lidar'))
        results['nuscenes_get_rt_matrix'] = dict(
            lidar2ego_rotation=curr['lidar2ego_rotation'],
            lidar2ego_translation=curr['lidar2ego_translation'],
            ego2global_rotation=curr['ego2global_rotation'],
            ego2global_translation=curr['ego2global_translation'],
        )

    def _update_top_level_runtime_meta(self, results):
        curr = results.get('curr')
        if curr is None:
            return

        if 'can_bus' in curr:
            results['can_bus'] = np.asarray(curr['can_bus']).copy()

        ego2lidar = _build_current_ego2lidar(curr)
        if ego2lidar is not None:
            results['ego2lidar'] = ego2lidar

    def __call__(self, results):
        results['curr'] = _update_sample_info(results.get('curr'), self.reanchor_mat)
        self._reanchor_sequence(results, 'adjacent')
        self._update_relative_transforms(results)
        self._update_top_level_runtime_meta(results)
        results['ego_frame_reanchoring'] = dict(
            translation=self.translation,
            roll_deg=self.roll_deg,
            pitch_deg=self.pitch_deg,
            yaw_deg=self.yaw_deg,
            matrix=self.reanchor_mat.copy())
        return results


@PIPELINES.register_module()
class InfraOccRandomEgoFrameReanchoring(object):
    """Randomized ego-frame re-anchoring for robustness-aligned training.

    This samples a rigid frame change following the static-background
    re-anchoring protocol, so input poses and labels remain synchronized.
    """

    def __init__(self,
                 translation_std=(0.0, 0.0, 0.0),
                 translation_lim=None,
                 roll_lim=(0.0, 0.0),
                 pitch_lim=(0.0, 0.0),
                 yaw_lim=(0.0, 0.0),
                 prob=1.0):
        self.translation_std = tuple(float(value) for value in translation_std)
        if len(self.translation_std) != 3:
            raise ValueError('translation_std must contain three values.')
        self.translation_lim = None
        if translation_lim is not None:
            self.translation_lim = tuple(float(value) for value in translation_lim)
            if len(self.translation_lim) != 3:
                raise ValueError('translation_lim must contain three values.')
        self.roll_lim = tuple(float(value) for value in roll_lim)
        self.pitch_lim = tuple(float(value) for value in pitch_lim)
        self.yaw_lim = tuple(float(value) for value in yaw_lim)
        self.prob = float(prob)
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError('prob must be within [0, 1].')

    @staticmethod
    def _sample_uniform(bounds):
        if len(bounds) != 2:
            raise ValueError('Rotation bounds must contain two values.')
        low, high = float(bounds[0]), float(bounds[1])
        if high < low:
            raise ValueError(f'Invalid bounds: {bounds}')
        return float(np.random.uniform(low, high))

    def _sample_translation(self):
        translation = []
        for axis_index, std in enumerate(self.translation_std):
            if std <= 0:
                value = 0.0
            else:
                value = float(np.random.normal(loc=0.0, scale=std))
            if self.translation_lim is not None:
                limit = abs(float(self.translation_lim[axis_index]))
                value = float(np.clip(value, -limit, limit))
            translation.append(value)
        return tuple(translation)

    def __call__(self, results):
        if self.prob < 1.0 and np.random.rand() >= self.prob:
            identity = np.eye(4, dtype=np.float32)
            results['ego_frame_reanchoring'] = dict(
                translation=(0.0, 0.0, 0.0),
                roll_deg=0.0,
                pitch_deg=0.0,
                yaw_deg=0.0,
                matrix=identity,
                sampled=False)
            return results

        translation = self._sample_translation()
        roll_deg = self._sample_uniform(self.roll_lim)
        pitch_deg = self._sample_uniform(self.pitch_lim)
        yaw_deg = self._sample_uniform(self.yaw_lim)
        reanchor = InfraOccEgoFrameReanchoring(
            translation=translation,
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg)
        results = reanchor(results)
        results['ego_frame_reanchoring']['sampled'] = True
        return results
