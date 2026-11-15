"""Coordinate reanchoring for semantic grids in fixed infrastructure space.

The released plugin imports these helpers, but the supplied source tree omitted
them. Reanchoring is inactive in the main-table configurations. The transform
maps coordinates in the new reference frame into the original reference frame,
matching ``ego_reanchoring._update_sample_info`` (old ego2global @ reanchor).
"""
import numpy as np


def build_ego_frame_reanchor_matrix(translation=(0., 0., 0.), roll_deg=0.,
                                   pitch_deg=0., yaw_deg=0.):
    translation = np.asarray(translation, dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError('translation must contain three finite coordinates')
    angles = np.deg2rad([roll_deg, pitch_deg, yaw_deg])
    if not np.isfinite(angles).all():
        raise ValueError('rotation angles must be finite')
    r, p, y = angles
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    result = np.eye(4, dtype=np.float32)
    result[:3, :3] = rz @ ry @ rx
    result[:3, 3] = translation
    return result


def warp_semantics_by_reanchor(semantics, point_cloud_range, reanchor_mat,
                               empty_idx=17):
    """Nearest-neighbor pullback of an [X,Y,Z] label grid, with free fill.

    Each output voxel center is mapped by ``reanchor_mat`` to the source grid.
    No interpolation of integer class identifiers is performed.
    """
    source = np.asarray(semantics)
    bounds = np.asarray(point_cloud_range, dtype=np.float64)
    transform = np.asarray(reanchor_mat, dtype=np.float64)
    if source.ndim != 3 or min(source.shape) <= 0:
        raise ValueError('semantics must be a nonempty [X,Y,Z] grid')
    if bounds.shape != (6,) or not np.isfinite(bounds).all() or np.any(bounds[3:] <= bounds[:3]):
        raise ValueError('point_cloud_range must contain ordered finite bounds')
    if transform.shape != (4, 4) or not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError('reanchor_mat must be a finite affine 4x4 matrix')
    if np.allclose(transform, np.eye(4), atol=1e-8):
        return source.copy()
    shape = np.asarray(source.shape)
    step = (bounds[3:] - bounds[:3]) / shape
    result = np.full(source.shape, empty_idx, dtype=source.dtype)
    # Slice in X to bound the temporary arrays for a full 320x320x16 grid.
    yz = np.stack(np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing='ij'), axis=-1).reshape(-1, 2)
    for x in range(source.shape[0]):
        indices = np.column_stack([np.full(len(yz), x), yz])
        centers = bounds[:3] + (indices + .5) * step
        mapped = centers @ transform[:3, :3].T + transform[:3, 3]
        src_index = np.floor((mapped - bounds[:3]) / step + 1e-7).astype(np.int64)
        valid = ((src_index >= 0) & (src_index < shape)).all(axis=1)
        selected = src_index[valid]
        row = result[x].reshape(-1)
        row[valid] = source[selected[:, 0], selected[:, 1], selected[:, 2]]
    return result
