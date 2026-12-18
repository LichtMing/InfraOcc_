"""Causal instance alignment on the shared, augmented M2 metric grid.

The short-window model is rigid translation. A visible part can correct the
displacement of the whole object. Heading and articulated motion are not
recovered. All association decisions are hard. The selected transforms,
confidence scores and single-frame predictions retain autograd edges.
"""
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from ..temporal import Grid


@dataclass(frozen=True, eq=False)
class Motion:
    """[B,C,Z,Y,X]. Positive logits vote for a possible dynamic extent."""

    extent_logits: torch.Tensor  # 1 channel, including potentially hidden parts
    velocity: torch.Tensor       # 3 channels, object center XYZ in m/s
    offset: torch.Tensor         # 3 channels, voxel -> object center XYZ in m


@dataclass(frozen=True, eq=False)
class Alignment:
    """Backward XYZ grid for align_corners=False, and [1,1,Z,Y,X] masks.

    `matched` is a geometric same-part gate. The caller must additionally
    require a real hit at that exact nearest source voxel for direct retrieval.
    """

    sampling_grid: torch.Tensor
    confidence: torch.Tensor
    propagated: torch.Tensor
    matched: torch.Tensor
    owner: torch.Tensor  # current instance index, -1 if unresolved


@dataclass(frozen=True, eq=False)
class _Instances:
    cells: torch.Tensor        # active flat ZYX indices
    group: torch.Tensor        # group id per cell
    center: torch.Tensor       # [instances,3] relative to voxel (0,0,0)
    velocity: torch.Tensor
    support: torch.Tensor
    coherent: torch.Tensor


def _xyz(cells, shape):
    x, y, _ = shape
    return torch.stack((cells % x, cells // x % y, cells // (x*y)), dim=1)


def _vectors(field, cells, dtype):
    return field.reshape(3, -1).T.index_select(0, cells).to(dtype)


def _mean(values, group, counts):
    sums = values.new_zeros((len(counts), values.size(1)))
    return sums.index_add_(0, group, values) / counts[:, None]


# Metric coordinates are subtracted after pooling. Keep exact one-cell
# ambiguities closed under translation despite floating-point cancellation.
_DISTANCE_EPS_M = 1e-9


def _distances(a, b):
    return torch.linalg.vector_norm(a[:, None] - b[None, :], dim=-1)


def _instances(motion, grid, spacing):
    """Pool predicted center votes. Pairwise work is bounded by 384 bins."""
    logits = motion.extent_logits.flatten()
    cells = (logits > 0).nonzero().flatten()
    xyz = _xyz(cells, grid.shape_xyz)
    # A common offset of origin + 0.5 * spacing cancels in all differences.
    votes = xyz * spacing + _vectors(motion.offset, cells, spacing.dtype)
    bins = (votes.detach() / 0.4).round().long()
    _, group, counts = torch.unique(bins, dim=0, return_inverse=True, return_counts=True)
    if len(counts) > 384:
        # Bound quadratic work on diffuse/noisy predictions. Drop ties at
        # the cutoff rather than breaking an identity tie by array order.
        keep = (counts > counts.topk(385).values[-1])[group]
        cells, votes = cells[keep], votes[keep]
        _, group, counts = torch.unique(group[keep], return_inverse=True, return_counts=True)
    if not len(cells):
        return None

    # Reunite close votes split by a bin edge. Every occupied bin nominates
    # the densest local bin. One hop avoids chaining across separate cars.
    centers = _mean(votes.detach(), group, counts)
    near = _distances(centers, centers) <= 0.4 + _DISTANCE_EPS_M
    strength = near * counts
    best, peaks = strength.max(dim=1)
    # Equal-density bins with identical closed neighborhoods represent
    # the same peak. Otherwise choosing the first tied bin can reverse
    # an association when the entire scene is mirrored. Keep contested
    # bins in the graph as separate blockers, never as valid tracks.
    nominated = strength == best[:, None]
    _, signature = torch.unique(near, dim=0, return_inverse=True)
    split = (nominated & (signature[None, :] != signature[peaks, None])).any(dim=1)
    contested = split | (nominated & split[:, None]).any(dim=0)
    # A weaker vote must not shift one of two disputed blockers just
    # because it was listed first. Propagate disputes up nomination
    # chains by pointer doubling (at most nine passes for 384 bins).
    # Tied nominees with equal signatures have identical neighborhoods,
    # density and dispute status, so the representative is immaterial.
    target = peaks
    for _ in range((len(peaks) - 1).bit_length()):
        contested = contested | contested[target]
        target = target[target]
    separate = torch.arange(len(peaks), device=peaks.device) + len(peaks)
    peaks = torch.where(contested, separate, signature[peaks])
    ids, group, counts = torch.unique(peaks[group], return_inverse=True, return_counts=True)
    velocity = _vectors(motion.velocity, cells, spacing.dtype)
    prob = logits[cells].to(spacing.dtype).sigmoid()
    stats = _mean(torch.cat((votes, velocity, prob[:, None]), dim=1), group, counts)
    # Opposing motions can vote for one center. Keep the disputed center in
    # the association graph, but never accept its average as a velocity.
    scatter = velocity.detach() - stats.detach()[group, 3:6]
    variance = _mean(scatter.square().sum(dim=1, keepdim=True), group, counts)
    coherent = (ids < len(peaks)) & (variance[:, 0] <= 1.5**2)  # RMS speed disagreement, m/s
    return _Instances(cells, group, stats[:, :3], stats[:, 3:6], stats[:, 6], coherent)


def _associate(source, current, age):
    """Match centers in both directions. Never propagate a disputed track."""
    forecast = source.center + age * source.velocity
    close = _distances(forecast, forecast) <= 0.4 + _DISTANCE_EPS_M
    isolated = source.coherent & (close.sum(dim=1) == 1)
    if current is None:
        partner = torch.full_like(source.support, -1, dtype=torch.long)
        quality = source.support.new_full(source.support.shape, 0.4)
        return forecast, partner, quality * isolated

    error = _distances(forecast, current.center)
    best, nearest = error.min(dim=1)
    # Require reciprocal uniqueness with a margin on both sides. A current
    # center within the gate but with a conflicting motion is not occlusion.
    near = error <= 1.5 + _DISTANCE_EPS_M
    contenders = near & (error <= best[:, None] + 0.4 + _DISTANCE_EPS_M)
    competing = near & (error <= error.min(dim=0).values + 0.4 + _DISTANCE_EPS_M)
    pair = contenders & competing & (contenders.sum(dim=1, keepdim=True) == 1)
    unique = (pair & (competing.sum(dim=0) == 1)).any(dim=1)
    drift = torch.linalg.vector_norm(current.velocity[nearest] - source.velocity, dim=1)
    matched = isolated & unique & current.coherent[nearest] & (drift <= 3.0)
    hidden = isolated & ~near.any(dim=1)
    score = current.support[nearest] * torch.exp(-0.5 * ((best / 1.5)**2 + (drift / 3)**2))
    center = torch.where(matched[:, None], current.center[nearest], forecast)
    partner = torch.where(matched, nearest, -1)
    return center, partner, torch.where(matched, score, hidden.to(score.dtype) * 0.4)


class MotionAligner(nn.Module):
    """Shared single-frame predictor and stateless, one-stream alignment."""

    def __init__(self, channels):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(),
            nn.Conv3d(channels, 7, 1),
        )
        # Start conservatively on mostly empty grids.
        with torch.no_grad():
            self.head[-1].bias[0] = -1.0

    def predict(self, features: torch.Tensor, grid: Grid) -> Motion:
        grid.check_features(features)
        return Motion(*self.head(features).split((1, 3, 3), dim=1))

    def align(self, current: Motion, source: Motion, age: float, grid: Grid) -> Alignment:
        """Align one strictly older prediction. Age is the actual gap in seconds."""
        if type(age) not in (int, float) or not isfinite(age) or age <= 0:
            raise ValueError("history age must be finite and positive in seconds")
        ref = current.extent_logits
        for motion in (current, source):
            for value, channels in ((motion.extent_logits, 1), (motion.velocity, 3),
                                    (motion.offset, 3)):
                grid.check_features(value)
                if (value.shape[:2] != (1, channels) or value.device != ref.device
                        or value.dtype != ref.dtype or not torch.isfinite(value).all()):
                    raise ValueError("expected finite compatible single-stream motion fields")

        dtype = torch.float64 if ref.dtype == torch.float64 else torch.float32
        # Aggregating 1,440 absolute center votes in FP32 can move a
        # 0.201 m displacement across the 0.2 m nearest-cell boundary.
        # Keep the sparse vote, association and inverse calculations in
        # double, including subtraction of two far-away instance centers.
        # Dense sampling and feature storage keep the original dtype.
        spacing = ref.new_tensor(grid.spacing_xyz, dtype=torch.float64)
        shape = ref.new_tensor(grid.shape_xyz, dtype=spacing.dtype)
        samples = ref.new_full((ref.numel(), 3), 3.0, dtype=dtype)  # invalid for singleton axes too
        confidence = ref.new_zeros(ref.numel(), dtype=dtype)
        matched = torch.zeros_like(confidence, dtype=torch.bool)
        current_owner = torch.full_like(confidence, -1, dtype=torch.long)
        src = _instances(source, grid, spacing)
        if src is not None:
            dst = _instances(current, grid, spacing)
            center, partner, quality = _associate(src, dst, age)
            # Forward rasterization determines support, including hidden
            # cells. The actual lookup uses the inverse metric transform.
            displacement = ((center - src.center) / spacing)[src.group]
            xyz = _xyz(src.cells, grid.shape_xyz)
            target = (xyz + displacement).round()
            query = target - displacement
            inside = ((target >= 0) & (target < shape) & (query >= -1e-5)
                      & (query <= shape - 1 + 1e-5)).all(dim=1)
            # Half-cell ties are ambiguous under nearest sampling, including
            # small floating-point errors after coordinate normalization.
            inside &= ((query - xyz).abs() < 0.5 - 1e-4).all(dim=1)
            x, y, z = target[inside].long().unbind(dim=1)
            flat = (z * grid.shape_xyz[1] + y) * grid.shape_xyz[0] + x
            _, inverse, counts = torch.unique(flat, return_inverse=True, return_counts=True)
            single = counts[inverse] == 1  # two source instances claim the same cell
            rows = inside.nonzero().flatten()[single]
            flat, query = flat[single], query[rows]
            groups, cells = src.group[rows], src.cells[rows]
            pair = partner[groups]
            visible = ref.flatten()[flat] > 0
            owner = torch.full_like(flat, -1)
            if dst is not None:
                # Cells are sorted by nonzero(). Reject other instances and
                # current votes dropped during proposal pruning.
                idx = torch.searchsorted(dst.cells, flat).clamp_max(len(dst.cells) - 1)
                owner = torch.where(dst.cells[idx] == flat, dst.group[idx], -1)
            consistent = ~visible | ((pair >= 0) & (owner == pair))

            # Compare the source cell's own center vote with the destination
            # vote in object-relative coordinates, correcting fractional
            # displacement. Use the corrected instance for a hidden part.
            historical = _vectors(source.offset, cells, spacing.dtype)
            local = torch.where(visible[:, None], _vectors(current.offset, flat, spacing.dtype),
                                center[groups] - target[rows] * spacing)
            delta = (historical - local) / spacing - (query - xyz[rows])
            same_part = (delta.abs() < 0.5 - 1e-9).all(dim=1)
            prob = source.extent_logits.flatten()[cells].to(spacing.dtype).sigmoid()
            score = prob * quality[groups] * torch.exp(-delta.square().sum(dim=1) / 2 - age / 3)
            valid = consistent & (score >= 0.08)
            out = flat[valid]
            samples[out] = ((query[valid] + 0.5) * (2 / shape) - 1).to(dtype)
            confidence[out] = score[valid].to(dtype)
            matched[out] = ((pair >= 0) & same_part)[valid]
            current_owner[out] = pair[valid]

        confidence = confidence.view_as(ref)
        return Alignment(samples.view(1, *ref.shape[2:], 3), confidence,
                         confidence > 0, matched.view_as(ref), current_owner.view_as(ref))
