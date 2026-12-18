"""V9 training labels. Neither tracks nor future observations enter memory."""
from dataclasses import dataclass, fields
from math import pi
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ...datasets.temporal import Frame, HistoryIndex, age_seconds, seconds
from ..temporal import Grid
from .observability import _indices, _planes, metric_cells


# Detection order from tools/create_info_pkl.py. Compare by name with the M
# config's dynamic_occ_class_names, never by occupancy channel number.
_DETECTION = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
              "motorcycle", "bicycle", "pedestrian", "traffic_cone")
_DYNAMIC = {"bicycle", "bus", "car", "motorcycle", "pedestrian", "truck"}
# Initial engineering bounds per adjacent keyframe link, not calibrated limits.
MAX_SPEED_MPS = 30.0
MAX_YAW_STEP = pi / 3
MAX_SIZE_RATIO = 1.5


@dataclass(frozen=True, eq=False)
class TrackFrame:
    """Verified training tracks in a common unaugmented roadside frame.

    Boxes are metric center xyz, lengths xyz, yaw in radians, optional extras.
    With classes=None the caller certifies all boxes as dynamic. Keep other
    classes when available so they can disqualify overlapping measurements.
    Rays follow M2 (0 unknown, 1 hit, 2 reliable traversal) on the *augmented*
    grid shared by this window. Missing future rays give no geometry labels.
    Real hit targets require the original augmented XYZ returns. Ray maps
    supplied alone are only for fixtures with certified voxel ownership.
    """

    frame: Frame
    ids: Tuple[str, ...]
    boxes: torch.Tensor
    rays: Optional[torch.Tensor] = None
    classes: Optional[Tuple[str, ...]] = None
    returns: Optional[torch.Tensor] = None

    @classmethod
    def from_info(cls, frame, info, rays=None):
        """Adapt the converter's aligned training arrays, discarding velocities."""
        if (type(frame) is not Frame or frame.split != "train"
                or frame.scene != info["scene_token"]
                or frame != Frame.from_info(info, split="train", scene=frame.scene,
                                            position=frame.position, clock=frame.clock,
                                            image_ok=frame.image_ok)):
            raise ValueError("training annotation row does not match the frame")
        boxes, labels = info["ann_infos"]
        ids = info["gt_instance_tokens"]
        if (not isinstance(ids, (list, tuple))
                or len(ids) != len(labels) or len(ids) != len(boxes)
                or any(type(i) is not int or not 0 <= i < len(_DETECTION)
                       for i in labels)):
            raise ValueError("unaligned annotations or invalid detection classes")
        device = rays.device if rays is not None else "cpu"
        # get_gt_with_tokens emits a list of NumPy rows and Python class ids.
        data = (torch.stack([torch.as_tensor(b, dtype=torch.float64) for b in boxes])
                if len(ids) else torch.empty(0, 7, dtype=torch.float64))
        return cls(frame, tuple(ids), data[:, :7].to(device), rays,
                   tuple(_DETECTION[i] for i in labels))

    def validate(self, grid):
        if type(self.frame) is not Frame or self.frame.split != "train":
            raise ValueError("training frames only")
        if (not isinstance(self.ids, (list, tuple))
                or any(type(k) is not str or not k.strip() for k in self.ids)
                or len(set(self.ids)) != len(self.ids)):
            raise ValueError("a unique trusted instance id is required per box")
        n = len(self.ids)
        if self.classes is not None and (
                len(self.classes) != n or any(c not in _DETECTION for c in self.classes)):
            raise ValueError("expected one known detection name per box")
        b = self.boxes
        if (not isinstance(b, torch.Tensor) or b.layout != torch.strided
                or b.dtype not in (torch.float32, torch.float64)
                or b.ndim != 2 or b.shape[0] != n or b.shape[1] < 7
                or not torch.isfinite(b[:, :7]).all() or (b[:, 3:6] <= 0).any()):
            raise ValueError("expected finite float [N,7+] boxes with positive sizes")
        r = self.rays
        if r is not None and (
                not isinstance(r, torch.Tensor) or r.layout != torch.strided
                or r.device != b.device or r.dtype != torch.uint8
                or r.shape != (1, 1, *grid.shape_xyz[::-1]) or r.max() > 2):
            raise ValueError("expected M2 ray states on the same grid and device")
        xyz = self.returns
        if xyz is not None and (r is None or not isinstance(xyz, torch.Tensor)
                                or xyz.device != b.device or xyz.ndim != 2
                                or xyz.shape[1] != 3 or not xyz.is_floating_point()
                                or not torch.isfinite(xyz).all()):
            raise ValueError("expected original augmented XYZ returns and ray states")


@dataclass(frozen=True, eq=False)
class Targets:
    """Float32 [1,C,Z,Y,X], C=3 for xyz vectors and 1 for scalar labels.

    Each boolean mask has one channel. Geometry is occupied=1, free=0,
    meaningful only under geometry_mask. No future measurements are retained.
    """

    extent: torch.Tensor
    extent_mask: torch.Tensor
    offset: torch.Tensor
    offset_mask: torch.Tensor
    velocity: torch.Tensor
    velocity_mask: torch.Tensor
    geometry: torch.Tensor
    geometry_mask: torch.Tensor

    def to(self, device):
        return Targets(*(getattr(self, f.name).to(device) for f in fields(self)))


def _augment(track, grid):
    # Match BEVAug.box_transform for the M config's independent X/Y flips.
    # Both poses see the same reflection, so their local-frame handedness
    # cancels in the relative transform. Compute velocity after reflection.
    sx, sy = grid.augmentation[0], grid.augmentation[5]
    b = track.boxes[:, :7].double().clone()
    b[:, 0] *= sx
    b[:, 1] *= sy
    b[:, 6] = torch.atan2(sy * b[:, 6].sin(), sx * b[:, 6].cos())
    return b


def _window(current, future, grid, planes):
    if type(grid) is not Grid or grid.coordinates != "roadside":
        raise ValueError("targets require a fixed roadside grid")
    sx, sy = grid.augmentation[0], grid.augmentation[5]
    if (sx not in (-1, 1) or sy not in (-1, 1)
            or grid.augmentation != (sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, 1, 0)):
        raise ValueError("only shared M-config X/Y flips are supported")
    if len(future) > 3:
        raise ValueError("expected at most the next three original frames")
    timeline = HistoryIndex(k=3)
    previous = None
    labels = {}
    for track in (current, *future):
        track.validate(grid)
        f = track.frame
        if seconds(f.ticks, f.clock) is None or not f.image_ok:
            raise ValueError("unavailable training frame")
        timeline.step(f)
        for i, key in enumerate(track.ids):
            name = track.classes[i] if track.classes is not None else None
            known = labels.setdefault(key, name)
            if known != name:
                # An unnamed track is explicitly certified as dynamic.
                named = name if known is None else known
                if named not in _DYNAMIC or (known is not None and name is not None):
                    raise ValueError("inconsistent instance class")
                labels[key] = named
        if previous is None:
            previous = f
            continue
        dt = age_seconds(f.ticks, previous.ticks, f.clock, previous.clock)
        if (f.scene != previous.scene or f.position != previous.position + 1
                or dt is None or track.boxes.device != current.boxes.device):
            raise ValueError("expected adjacent ordered training frames on one device")
        previous = f
        boxes = _augment(track, grid)
        yield (dict(zip(track.ids, boxes)), boxes, track.rays, dt,
               _return_index(track, grid, planes))


def _link_failures(a, b, dt):
    """Untrusted adjacent links by speed, wrapped angle or symmetric size ratio."""
    speed = torch.linalg.vector_norm(b[..., :3] - a[..., :3], dim=-1) / dt
    yaw = ((b[..., 6] - a[..., 6] + pi) % (2 * pi) - pi).abs()
    low = torch.minimum(a[..., 3:6], b[..., 3:6])
    high = torch.maximum(a[..., 3:6], b[..., 3:6])
    ratio = (high / low).amax(-1)
    return torch.stack((~(speed <= MAX_SPEED_MPS), ~(yaw <= MAX_YAW_STEP),
                        ~(ratio <= MAX_SIZE_RATIO)), -1)


def _rotate(xyz, yaw):
    x, y, z = xyz.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y, z), -1)


def _inside(xyz, boxes):
    local = _rotate(xyz - boxes[..., :3], -boxes[..., 6])
    return (local.abs() <= boxes[..., 3:6] * 0.5).all(-1)


def _unique(xyz, boxes):
    """Count owners only at queried points, avoiding a boxes x full-grid map."""
    if not len(xyz):
        return xyz.new_empty(0, dtype=torch.bool)
    return torch.cat([_inside(chunk[:, None], boxes).sum(1) == 1
                      for chunk in xyz.split(2048)])


def _cells(box, origin, step, size):
    # Axis-aligned bounds of the oriented box. Clip before allocating indices.
    c, s = box[6].cos().abs(), box[6].sin().abs()
    x, y, z = box[3:6] * 0.5
    radius = torch.stack((c * x + s * y, s * x + c * y, z))
    low = ((box[:3] - radius - origin) / step).floor().clamp(min=0)
    high = torch.minimum(((box[:3] + radius - origin) / step).ceil(), size)
    if (low >= high).any():
        return size.new_empty((0, 3))
    indices = torch.cartesian_prod(*[
        torch.arange(a, b, device=box.device)
        for a, b in zip(low.long().tolist(), high.long().tolist())])
    return indices[_inside(origin + (indices + 0.5) * step, box)]


def _flat(ijk, size):
    x, y, z = ijk.unbind(-1)
    return x + size[0] * (y + size[1] * z)


def _return_index(track, grid, planes):
    """Sort measured endpoints once per frame, using the exact O discretization."""
    if track.returns is None:
        return None
    points = track.returns
    keep, cells = _indices(metric_cells(points, planes), grid)
    keys, order = cells.sort()
    return keys, points[keep][order].double()


def _verify_hits(state, endpoints, ijk, indices, box, other, boxes, other_boxes,
                 planes, size):
    # A hit at the border can share a voxel with a return on another object.
    # Reject the entire hit if even one endpoint has a different owner or cell.
    keys, points = endpoints
    hits = (state == 1).nonzero().flatten()
    cells = _flat(ijk[hits], size)
    starts = torch.searchsorted(keys, cells)
    counts = torch.searchsorted(keys, cells, right=True) - starts
    state[hits[counts == 0]] = 0
    rows = torch.arange(len(hits), device=state.device).repeat_interleave(counts)
    base = starts - (counts.cumsum(0) - counts)
    xyz = points[base[rows] + torch.arange(len(rows), device=state.device)]
    # Preserve exact boundary values for an identity transform.
    relative = xyz - other[:3]
    moved = _rotate(relative, box[6] - other[6]) - relative
    reverse = xyz + (box[:3] - other[:3]) + moved
    same = (metric_cells(reverse, planes) == indices[hits[rows]]).all(-1)
    good = (same & _inside(xyz, other) & _unique(xyz, other_boxes)
            & _inside(reverse, box) & _unique(reverse, boxes))
    state[hits[rows[~good]]] = 0


def _reobserve(local, indices, box, other, boxes, other_boxes, rays, origin, step, size,
               endpoints, planes):
    """Pull future ray states through T_future @ inverse(T_current).

    Require a unique owner at each center and its transform in the other frame.
    The sampled center must map back to this same current cell and object.
    This conservative round trip suppresses many-to-one resampling collisions.
    """
    xyz = _rotate(local, other[6]) + other[:3]
    ijk = metric_cells(xyz, planes)
    in_grid = ((ijk >= 0) & (ijk < size)).all(-1)
    center = origin + (ijk + 0.5) * step
    reverse = _rotate(center - other[:3], box[6] - other[6]) + box[:3]
    same = (metric_cells(reverse, planes) == indices).all(-1)
    ok = (in_grid & same & _inside(reverse, box) & _unique(reverse, boxes)
          & _inside(xyz, other) & _inside(center, other)
          & _unique(xyz, other_boxes) & _unique(center, other_boxes))
    state = rays.new_zeros(len(local))
    state[ok] = rays.reshape(-1)[_flat(ijk[ok], size)]
    if endpoints is not None:
        # A future crossing may miss this local cell after even a sub-voxel
        # translation. The ray map stores no segment, so accept only exact
        # cell correspondences up to double-precision roundoff.
        delta = (other[:3] - box[:3]) / step
        tolerance = 8 * torch.finfo(delta.dtype).eps * size
        whole = (box[6] == other[6]) & ((delta - delta.round()).abs() <= tolerance).all()
        state.masked_fill_((state == 2) & ~whole, 0)
        _verify_hits(state, endpoints, ijk, indices, box, other, boxes, other_boxes,
                     planes, size)
    return state


@torch.no_grad()
def build_targets(current, future, grid):
    """Offline labels, using the immediately following trusted center for speed.

    Input frames must come from the verified original training timeline. A
    missing current ray map leaves the update-region test to the legal mask.
    """
    future = tuple(future)
    planes = _planes(grid, current.boxes.device)
    window = list(_window(current, future, grid, planes))
    boxes = _augment(current, grid)
    origin, step = boxes.new_tensor(grid.origin_xyz), boxes.new_tensor(grid.spacing_xyz)
    size = boxes.new_tensor(grid.shape_xyz, dtype=torch.long)
    shape = (1, 1, *grid.shape_xyz[::-1])
    extent = torch.zeros(shape, device=boxes.device, dtype=torch.float32)
    valid = torch.ones_like(extent, dtype=torch.bool)
    offset = extent.new_zeros(1, 3, *shape[2:])
    velocity = torch.zeros_like(offset)
    speed_mask = torch.zeros_like(valid)
    geometry = torch.zeros_like(extent)
    observed = torch.zeros_like(valid)
    for i, (key, box) in enumerate(zip(current.ids, boxes)):
        if current.classes is not None and current.classes[i] not in _DYNAMIC:
            continue
        ijk = _cells(box, origin, step, size)
        xyz = origin + (ijk + 0.5) * step
        unique = _unique(xyz, boxes)
        valid.view(-1)[_flat(ijk[~unique], size)] = False
        ijk, xyz = ijk[unique], xyz[unique]
        if not len(ijk):
            continue
        idx = _flat(ijk, size)
        extent.view(-1)[idx] = 1
        offset.view(3, -1)[:, idx] = (box[:3] - xyz).T.float()
        local = _rotate(xyz - box[:3], -box[6])
        states = torch.zeros_like(idx, dtype=torch.uint8)
        previous = box
        for j, (lookup, other_boxes, rays, dt, endpoints) in enumerate(window):
            if key not in lookup:
                break  # Never bridge a missing or physically implausible link.
            other = lookup[key]
            if _link_failures(previous, other, dt).any():
                break
            previous = other
            if j == 0:
                speed = ((other[:3] - box[:3]) / dt).float()
                velocity.view(3, -1)[:, idx] = speed[:, None]
                speed_mask.view(-1)[idx] = True
            if rays is not None:
                states |= _reobserve(local, ijk, box, other, boxes, other_boxes,
                                     rays, origin, step, size, endpoints, planes)
        # OR over 0=unknown, 1=hit, 2=free. A hit/free conflict gives 3.
        geometry.view(-1)[idx] = (states == 1).float()
        observed.view(-1)[idx] = (states == 1) | (states == 2)
    if current.rays is not None:
        observed &= current.rays == 0
    return Targets(extent, valid, offset, extent.bool(), velocity, speed_mask,
                   geometry, observed)


def motion_loss(motion, targets):
    """Class-balanced extent BCE plus mean per-component metric Smooth L1."""
    logits = motion.extent_logits
    if (logits.shape != targets.extent.shape or motion.offset.shape != targets.offset.shape
            or motion.velocity.shape != targets.velocity.shape):
        raise ValueError("motion and target tensors must use the same grid")
    mask = targets.extent_mask
    y = targets.extent.detach()[mask]
    error = F.binary_cross_entropy_with_logits(logits.float()[mask], y, reduction="none")
    # Equal weight to foreground and background when both are present. An
    # empty foreground still permits supervised background in a clear scene.
    counts = torch.stack(((y == 0).sum(), (y == 1).sum()))
    denom = counts.clamp_min(1)[y.long()] * (counts > 0).sum()
    loss = (error / denom).sum()
    for pred, truth, valid in ((motion.offset, targets.offset, targets.offset_mask),
                               (motion.velocity, targets.velocity, targets.velocity_mask)):
        selected = valid.expand_as(pred)
        loss = loss + F.smooth_l1_loss(pred.float()[selected], truth.detach()[selected],
                                      reduction="sum") / selected.sum().clamp_min(1)
    return loss


def preference_loss(scores, legal, occupancy, targets):
    """Train selector logits on detached geometric comparisons of legal actions."""
    shape = (1, 3, *targets.geometry.shape[2:])
    if (scores.shape != shape or legal.shape != shape or occupancy.shape != shape
            or legal.dtype != torch.bool or not scores.is_floating_point()
            or not occupancy.is_floating_point() or not legal[:, 0].all()):
        raise ValueError("expected Keep/Retrieve/Infer maps with Keep always legal")
    with torch.no_grad():
        # Share support across all legal actions. Do not silently drop one
        # legal competitor with missing probability and re-rank the others.
        mask = targets.geometry_mask[:, 0] & (legal[:, 1] | legal[:, 2])
        actions = legal.movedim(1, -1)[mask]
        p = occupancy.detach().movedim(1, -1)[mask].float()
        support = (~actions | ((p >= 0) & (p <= 1))).all(1)
        y = targets.geometry[:, 0][mask].bool().unsqueeze(1)
        p = p.clamp(1e-6, 1 - 1e-6)
        error = -torch.where(y, p.log(), torch.log1p(-p))
        error.masked_fill_(~actions, torch.inf)
        best, label = error.min(1)  # first minimum wins, hence Keep on a tie
        use = support & ((label == 0) | ((error == best[:, None]).sum(1) == 1))
    logits = scores.movedim(1, -1)[mask][use].float()
    if not len(logits):
        return logits.sum()
    return F.cross_entropy(logits.masked_fill(~actions[use], -torch.inf), label[use])
