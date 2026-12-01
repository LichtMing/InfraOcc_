"""Coordinate reanchoring for semantic grids in fixed infrastructure space.

The released plugin imports these helpers, but the supplied source tree omitted
them. Both functions now delegate the arithmetic to the authors' own existing
implementations so that re-anchoring evaluation (paper Table 12) does not depend
on a re-implementation:

* matrix: ``ego_reanchoring._build_reanchor_matrix`` -- the exact matrix the
  author pipeline transform ``InfraOccEgoFrameReanchoring`` composes into poses;
* label warp: ``mmdet3d.datasets.pipelines.loading._warp_semantics_by_reanchor``
  -- the authors' BEV nearest-neighbour pullback used for occupancy labels
  (same arithmetic as ``InfraOcc._warp_occ_semantics_by_reanchor``).

The transform maps coordinates in the new reference frame into the original
reference frame (old ego2global @ reanchor). Input validation is kept here.
"""
import numpy as np


def build_ego_frame_reanchor_matrix(translation=(0., 0., 0.), roll_deg=0.,
                                   pitch_deg=0., yaw_deg=0.):
    translation = np.asarray(translation, dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError('translation must contain three finite coordinates')
    if not np.isfinite([roll_deg, pitch_deg, yaw_deg]).all():
        raise ValueError('rotation angles must be finite')
    from projects.ProSDOcc.mmdet3d_plugin.datasets.pipelines.ego_reanchoring import \
        _build_reanchor_matrix
    return _build_reanchor_matrix(tuple(translation), roll_deg, pitch_deg, yaw_deg)


def warp_semantics_by_reanchor(semantics, point_cloud_range, reanchor_mat,
                               empty_idx=17):
    """Authors' nearest-neighbor BEV pullback of an [X,Y,Z] label grid."""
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
    from mmdet3d.datasets.pipelines.loading import _warp_semantics_by_reanchor
    return _warp_semantics_by_reanchor(
        source, point_cloud_range=tuple(bounds), reanchor_mat=transform,
        empty_idx=empty_idx)
