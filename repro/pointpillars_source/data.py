"""InfraOcc-only pillar input for the original PointPillars PFN.

The released labels are in the reference frame; point clouds are transformed
using the released calibrated_sensor records before pillarization.
"""

import numpy as np
import torch

from repro.pointpillars.data import (GRID, LOWER, NUM_CLASSES, UPPER, VOXEL,
                                     InfraOccManifestIndex, quaternion_matrix)


def pillarize_source(points, max_points=100, max_pillars=20000):
    xyz = points[:, :3]
    valid = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0, axis=1)
    valid &= ((xyz >= LOWER) & (xyz < UPPER)).all(axis=1)
    xyz = xyz[valid]
    intensity = points[valid, 3]
    xy = np.floor((xyz[:, :2] - LOWER[:2]) / VOXEL).astype(np.int32)
    ids = xy[:, 0] + GRID[0] * xy[:, 1]
    order = np.argsort(ids, kind='stable')
    ids = ids[order]
    xyz, intensity = xyz[order], intensity[order]
    unique, first, count = np.unique(ids, return_index=True, return_counts=True)
    if not len(unique):
        raise ValueError('No valid LiDAR points inside the occupancy volume')
    if len(unique) > max_pillars:
        keep = np.argsort(-count, kind='stable')[:max_pillars]
        keep.sort()
        unique, first, count = unique[keep], first[keep], count[keep]
    rank = np.arange(max_points)[None, :]
    gather = np.minimum(first[:, None] + rank, len(xyz) - 1)
    active = rank < count[:, None]
    # The PFN source constructs its own cluster and pillar-center offsets.
    # Normalize the released intensity to a roughly unit range, as expected
    # by the original KITTI preprocessing; this is an InfraOcc adaptation.
    scaled_intensity = (np.log1p(np.maximum(intensity[gather], 0.0)) /
                        np.log1p(6401.0))
    features = np.concatenate((xyz[gather], scaled_intensity[..., None]), axis=-1)
    features[~active] = 0.0
    coords = np.zeros((len(unique), 4), dtype=np.int32)
    coords[:, 2] = unique // GRID[0]
    coords[:, 3] = unique % GRID[0]
    counts = np.minimum(count, max_points).astype(np.int32)
    return (torch.from_numpy(np.ascontiguousarray(features.astype(np.float32))),
            torch.from_numpy(counts), torch.from_numpy(coords))


class InfraOccSourcePillars(InfraOccManifestIndex):
    def __init__(self, data_root, split, max_points=100, max_pillars=20000,
                 augment=False):
        super().__init__(data_root, split, max_points, max_pillars, augment)

    def __getitem__(self, index):
        row = self.rows[index]
        points = np.fromfile(self.root / row['point'], dtype=np.float32)
        if points.size % 5:
            raise ValueError('Point file is not five-float records: ' + row['point'])
        points = points.reshape(-1, 5)
        points[:, :3] = (points[:, :3] @ quaternion_matrix(row['rotation']).T +
                         np.asarray(row['translation'], dtype=np.float32))
        flip_x = self.augment and np.random.rand() < 0.5
        flip_y = self.augment and np.random.rand() < 0.5
        if flip_x:
            points[:, 0] *= -1
        if flip_y:
            points[:, 1] *= -1
        pillars, counts, coords = pillarize_source(points, self.max_points, self.max_pillars)
        with np.load(self.root / row['label']) as item:
            label = item['semantics']
        if label.shape != GRID or label.max() >= NUM_CLASSES:
            raise ValueError('Invalid label: ' + row['label'])
        if flip_x:
            label = np.flip(label, axis=0)
        if flip_y:
            label = np.flip(label, axis=1)
        label = np.ascontiguousarray(label.transpose(2, 1, 0).astype(np.int64))
        return {'pillars': pillars, 'counts': counts, 'coords': coords,
                'label': torch.from_numpy(label), 'token': row['token']}
