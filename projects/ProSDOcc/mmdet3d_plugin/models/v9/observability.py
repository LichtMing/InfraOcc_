"""Current-frame V9 evidence on the augmented roadside grid (B,C,Z,Y,X)."""
import math
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

import torch
from torch import nn

from ...datasets.temporal import Frame
from ..temporal import Grid


@dataclass(frozen=True, eq=False)
class Beams:
    """Optional sensor-certified returns, in original point order after BDA.

    The producer must establish physical provenance. This class only checks
    the binding to the filtered, augmented cloud, frame and grid.
    """
    frame: Frame
    grid: Grid
    endpoints: torch.Tensor
    origins: torch.Tensor
    first_returns: torch.Tensor


def frame_rays(frame, grid, points, beams=None):
    if beams is None:
        return ray_state([points], grid)[0]
    if (type(beams) is not Beams or beams.frame != frame or beams.grid != grid
            or not torch.equal(beams.endpoints.to(points.device), points[:, :3])):
        raise ValueError("unverified point order, grid or frame for ray metadata")
    return ray_state([points], grid, origins=[beams.origins.to(points.device)],
                     first_returns=[beams.first_returns.to(points.device)])[0]


def _check_float(value, name):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.device.type == "meta" or value.dtype not in
            (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
        raise ValueError(f"{name} must be a dense floating tensor")
    # Avoid a feature-volume-sized temporary for the finiteness check.
    if value.numel() and not torch.isfinite(torch.stack(torch.aminmax(value.detach()))).all():
        raise ValueError(f"{name} contains nonfinite values")


@lru_cache(maxsize=32)
def _axis_edges(origin, step, count):
    # Construct decimal metric boundaries once. Even in double precision,
    # (0 - (-4.8)) / 0.4 rounds below 12 and loses the z=0 boundary.
    low, spacing = Decimal(str(origin)), Decimal(str(step))
    return tuple(float(low + i * spacing) for i in range(count + 1))


def _planes(grid, device):
    return tuple(torch.tensor(_axis_edges(*axis), device=device, dtype=torch.float64)
                 for axis in zip(grid.origin_xyz, grid.spacing_xyz, grid.shape_xyz))


def metric_cells(xyz, planes):
    """Bucket the actual stored coordinates into [lower, upper) metric cells."""
    return torch.stack([torch.bucketize(xyz[..., i].double().contiguous(), axis,
                                        right=True) - 1
                        for i, axis in enumerate(planes)], dim=-1)


def _indices(coords, grid):
    """Half-open cells. Reject negative fractions before integer conversion."""
    valid = ((coords >= 0) & (coords < coords.new_tensor(grid.shape_xyz))).all(dim=-1)
    x, y, z = coords[valid].long().unbind(dim=-1)
    nx, ny, _ = grid.shape_xyz
    return valid, x + nx * (y + ny * z)


def _mark_crossings(flat, starts, ends, grid, planes, eps):
    """Split each finite beam at grid planes, including entry and exit.

    Only positive-length intervals have a midpoint to classify. Duplicate
    plane intersections at corners must never mark the adjacent cells free.
    Bound the number of plane intersections held at once for dense scans.
    """
    chunk = max(1, 262144 // (sum(grid.shape_xyz) + 5))
    span = starts.new_tensor(grid.spacing_xyz) * starts.new_tensor(grid.shape_xyz)
    origin = starts.new_tensor(grid.origin_xyz)
    step_xyz = starts.new_tensor(grid.spacing_xyz)
    for i in range(0, len(starts), chunk):
        start = starts[i:i + chunk]
        direction = ends[i:i + chunk] - start
        cuts = [start.new_zeros(len(start), 1), start.new_ones(len(start), 1)]
        for axis, plane in enumerate(planes):
            step = direction[:, axis:axis + 1]
            t = (plane - start[:, axis:axis + 1]) / step.masked_fill(step == 0, 1)
            cuts.append(t.masked_fill_(step == 0, 0).clamp_(0, 1))
        times = torch.cat(cuts, dim=1).sort(dim=1).values
        left, right = times[:, :-1], times[:, 1:]
        ray, segment = torch.where(right - left > 4 * torch.finfo(times.dtype).eps)
        midpoint = (left[ray, segment] + right[ray, segment]) * 0.5
        coords = start[ray] + direction[ray] * midpoint[:, None]
        # A corner can yield two different t values even in float64. Reject
        # intervals indistinguishable from contact at either crossing plane,
        # accounting for the scale of the grid and the input precision.
        scale = torch.maximum(start.abs(), ends[i:i + chunk].abs())
        tol = 8 * eps * torch.maximum(scale, span)
        normalized = (coords - origin) / step_xyz
        near = (normalized - normalized.round()).abs() * step_xyz <= tol[ray]
        reliable = ~(near & (direction[ray] != 0)).any(dim=-1)
        _, index = _indices(metric_cells(coords[reliable], planes), grid)
        flat.index_fill_(0, index, 2)


@torch.no_grad()
def ray_state(points, grid: Grid, *, origins=None, first_returns=None):
    """Return uint8 O (0 unknown, 1 hit, 2 free) and float32 hit counts.

    Each sample has N augmented XYZ points, optionally N augmented origins
    and N verified first-return flags. Only beams with both can carve free
    space. A hit wins any crossing conflict, protecting measured surfaces.
    No single sensor origin is inferred from a merged scan.
    """
    if not isinstance(grid, Grid) or not isinstance(points, (list, tuple)):
        raise ValueError("expected a Grid and a sequence of point tensors")
    for batch in (origins, first_returns):
        if batch is not None and (not isinstance(batch, (list, tuple))
                                  or len(batch) != len(points)):
            raise ValueError("ray metadata must match the point batch")
    for cloud in points:
        _check_float(cloud, "points")
    shape = (len(points), 1, *grid.shape_xyz[::-1])
    device = points[0].device if points else torch.device("cpu")
    rays = torch.zeros(shape, device=device, dtype=torch.uint8)
    density = torch.zeros(shape, device=device, dtype=torch.float32)
    planes = _planes(grid, device)
    for b, cloud in enumerate(points):
        if cloud.ndim != 2 or cloud.shape[1] < 3 or cloud.device != device:
            raise ValueError("points must be [N,>=3] on a common device")
        if origins is not None:
            source = origins[b]
            _check_float(source, "origins")
            if source.shape != (len(cloud), 3) or source.device != device:
                raise ValueError("expected one XYZ origin per point on its device")
        if first_returns is not None:
            first = first_returns[b]
            if (not isinstance(first, torch.Tensor) or first.dtype != torch.bool
                    or first.shape != (len(cloud),) or first.device != device
                    or first.layout != torch.strided):
                raise ValueError("expected one bool first-return flag per point")

        ends = cloud[:, :3]
        if origins is not None and first_returns is not None:
            eps = max(torch.finfo(source.dtype).eps, torch.finfo(cloud.dtype).eps)
            _mark_crossings(rays[b].view(-1), source[first].double(), ends[first].double(),
                            grid, planes, eps)
        _, hits = _indices(metric_cells(ends, planes), grid)
        density[b].view(-1).scatter_add_(0, hits, density.new_ones(hits.shape))
        rays[b].view(-1).index_fill_(0, hits, 1)
    return rays, density


@torch.no_grad()
def _frustum_indices(depth, cam_params, grid, bins, image_hw):
    """Use M's linear-depth LSS convention on the key frame only."""
    if not isinstance(cam_params, (list, tuple)) or len(cam_params) != 5:
        raise ValueError("expected the five BEVDet key-frame camera parameters")
    for param in cam_params:
        _check_float(param, "camera calibration")
        if param.device != depth.device:
            raise ValueError("calibration and depth must share a device")
    if cam_params[0].ndim != 4:
        raise ValueError("expected sensor2keyego [B,N,4,4]")
    b, n = cam_params[0].shape[:2]
    bn, d, h, w = depth.shape
    if (b * n != bn or any(t.shape != (b, n, 4, 4) for t in cam_params[:4])
            or cam_params[4].shape != (b, 4, 4)):
        raise ValueError("expected four [B,N,4,4] tensors and BDA [B,4,4]")
    # sensor2keyego already accounts for ego2global. BDA is per sample,
    # so the Grid's stored augmentation must not be applied a second time.
    sensor, ego, intrinsic, post, bda = (t.to(depth.dtype) for t in cam_params)
    matrices = torch.cat([t.reshape(-1, 4, 4) for t in (sensor, ego, intrinsic, post, bda)])
    if (not torch.allclose(matrices[:, 3], matrices.new_tensor([0, 0, 0, 1]))
            or not torch.allclose(post[..., 2, :3], post.new_tensor([0, 0, 1]))
            or (post[..., :3, 3] != 0).any() or (intrinsic[..., :3, 3] != 0).any()
            or (torch.linalg.det(matrices[:, :3, :3]) == 0).any()):
        raise ValueError("invalid or singular camera calibration")

    ih, iw = image_hw
    u = torch.linspace(0, iw - 1, w, device=depth.device, dtype=depth.dtype)
    v = torch.linspace(0, ih - 1, h, device=depth.device, dtype=depth.dtype)
    pixels = torch.stack((u.repeat(h), v.repeat_interleave(w), depth.new_ones(h * w)))
    # Image translation is in post[:2,2], operating on homogeneous (u,v,1).
    pixels = torch.linalg.solve(post[..., :3, :3], pixels.expand(b, n, -1, -1))
    rays = torch.linalg.solve(intrinsic[..., :3, :3], pixels)
    transform = bda[:, None] @ sensor
    rays = (transform[..., :3, :3] @ rays).transpose(-1, -2)
    xyz = rays[:, :, None] * bins.view(1, 1, d, 1, 1)
    xyz += transform[:, :, None, None, :3, 3]
    _check_float(xyz, "projected coordinates")
    valid, cells = _indices(metric_cells(xyz, _planes(grid, xyz.device)), grid)
    samples = torch.arange(b, device=depth.device).view(b, 1, 1, 1).expand_as(valid)
    return b, valid.reshape(depth.shape), cells + samples[valid] * math.prod(grid.shape_xyz)


def depth_support(depth, cam_params, grid: Grid, depth_config, image_hw):
    """Pool entropy-discounted current depth probability into [B,1,Z,Y,X].

    Geometry selects discrete cells. Probability mass retains its gradient.
    Saturating sums combine overlapping camera rays without a camera-count
    denominator. This is an evidence score, not a calibrated probability.
    """
    _check_float(depth, "depth")
    if not isinstance(grid, Grid) or depth.ndim != 4 or min(depth.shape) < 1:
        raise ValueError("expected a Grid and depth [B*N,D,H,W]")
    if (not isinstance(image_hw, (list, tuple)) or len(image_hw) != 2
            or any(type(v) is not int or v <= 0 for v in image_hw)):
        raise ValueError("expected positive image height and width")
    if (not isinstance(depth_config, (list, tuple)) or len(depth_config) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v)
                   for v in depth_config)):
        raise ValueError("expected finite (min, max, step) depth configuration")
    low, high, step = depth_config
    d = depth.shape[1]
    if not (0 < low < high and step > 0 and math.ceil((high - low) / step) == d):
        raise ValueError("linear depth bins do not match the depth axis")
    dtype = torch.float64 if depth.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=depth.device.type, enabled=False):
        p = depth.to(dtype)
        tolerance = max(1e-5, torch.finfo(depth.dtype).eps * 2)
        if ((p < 0).any() or (p > 1).any()
                or ((p.sum(dim=1) - 1).abs() > tolerance).any()):
            raise ValueError("expected normalized depth probabilities")
        bins = torch.arange(low, high, step, device=p.device, dtype=dtype)
        b, valid, indices = _frustum_indices(p, cam_params, grid, bins, image_hw)
        if d > 1:
            entropy = -(p * p.clamp_min(1e-12).log()).sum(dim=1, keepdim=True)
            p = p * (1 - entropy / math.log(d)).clamp(0, 1)
        mass = p.new_zeros(b * math.prod(grid.shape_xyz))
        mass.scatter_add_(0, indices, p[valid])
        return (-torch.expm1(-mass)).view(b, 1, *grid.shape_xyz[::-1]).to(depth.dtype)


def _polar(grid, like):
    """Range and azimuth relative to the BEV origin, not to a sensor."""
    nx, ny, _ = grid.shape_xyz
    ox, oy, _ = grid.origin_xyz
    sx, sy, _ = grid.spacing_xyz
    x = ox + (torch.arange(nx, device=like.device, dtype=like.dtype) + 0.5) * sx
    y = oy + (torch.arange(ny, device=like.device, dtype=like.dtype)[:, None] + 0.5) * sy
    r = torch.hypot(x, y)
    scale = math.hypot(max(abs(ox), abs(ox + nx * sx)), max(abs(oy), abs(oy + ny * sy)))
    safe = r.masked_fill(r == 0, 1)
    return torch.stack((r / scale, x / safe, y / safe)).view(1, 3, 1, ny, nx)


class SpatialFusion(nn.Module):
    """Weight aligned features before the existing Cross_Modal_Fusion."""

    def __init__(self, channels):
        super().__init__()
        if type(channels) is not int or channels <= 0:
            raise ValueError("channels must be a positive integer")
        self.channels = channels
        # Channel summaries avoid concatenating two full-resolution volumes.
        self.relative = nn.Sequential(nn.Conv3d(7, 8, 1), nn.SiLU(), nn.Conv3d(8, 2, 1))
        self.calibration = nn.Conv3d(7, 1, 1)
        for head in (self.relative[-1], self.calibration):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, camera, lidar, camera_support, density, grid: Grid):
        if not isinstance(grid, Grid):
            raise ValueError("expected a Grid")
        for t in (camera, lidar, camera_support, density):
            grid.check_features(t)
            _check_float(t, "fusion input")
            if t.device != camera.device:
                raise ValueError("fusion inputs must share a device")
        if (camera.shape != lidar.shape or camera.dtype != lidar.dtype
                or camera.shape[1] != self.channels):
            raise ValueError("aligned camera and lidar features must match")
        shape = (camera.shape[0], 1, *camera.shape[2:])
        if camera_support.shape != shape or density.shape != shape:
            raise ValueError("expected one support score and count per cell")
        if (camera_support < 0).any() or (camera_support > 1).any() or (density < 0).any():
            raise ValueError("expected support in [0,1] and nonnegative density")

        dtype = torch.float64 if camera.dtype == torch.float64 else torch.float32
        cam = camera_support.to(dtype)
        laser = -torch.expm1(-density.to(dtype))
        polar = _polar(grid, cam).expand(camera.shape[0], -1, camera.shape[2], -1, -1)
        features = torch.cat((camera.mean(1, keepdim=True), lidar.mean(1, keepdim=True),
                              cam, laser, polar), dim=1).to(self.calibration.weight.dtype)
        weights = self.relative(features).to(dtype).softmax(dim=1).to(camera.dtype)
        # Independent absolute support. The bounded correction cannot invent
        # evidence when both modalities are absent, or leave the unit interval.
        prior = cam + (1 - cam) * laser
        delta = self.calibration(features).to(dtype).tanh()
        q = (prior + prior * (1 - prior) * delta).clamp(0, 1).to(camera.dtype)
        # Normalize gains around one so zero logits preserve both inputs.
        return camera * (2 * weights[:, :1]), lidar * (2 * weights[:, 1:]), q, weights
