"""One causal K=3 read. Never cache the candidates or the selected residual."""
from dataclasses import dataclass
from math import exp

import torch
from torch import nn
import torch.nn.functional as F

from ..temporal import Readout
from .motion import Motion, MotionAligner


@dataclass(frozen=True)
class Switches:
    raw_bypass: bool = False
    spatial_fusion: bool = False
    shape_infer: bool = False
    history: bool = False
    motion_align: bool = False
    quality_gate: bool = False
    part_match: bool = False
    hit_required: bool = False
    free_guard: bool = False
    revisit_train: bool = False

    @property
    def completion(self):
        return self.history or self.shape_infer

    def __post_init__(self):
        if any(type(x) is not bool for x in vars(self).values()):
            raise ValueError("V9 flags must be booleans")
        if self.raw_bypass:
            raise ValueError("raw_only uses the existing author head directly")
        if ((self.motion_align or self.hit_required) and not self.history
                or self.part_match and not self.motion_align
                or self.quality_gate and not self.spatial_fusion
                or (self.free_guard or self.quality_gate) and not self.completion
                or self.revisit_train and not (self.shape_infer and self.part_match
                                               and self.hit_required and self.free_guard)):
            raise ValueError("invalid V9 branch dependencies")


@dataclass(frozen=True)
class Decision:
    motion: Motion
    scores: torch.Tensor
    legal: torch.Tensor
    action: torch.Tensor
    retrieve: torch.Tensor
    infer: torch.Tensor
    delta: torch.Tensor


def sample(value, alignment, mode):
    if alignment is None:
        return value
    coords = alignment.sampling_grid
    return F.grid_sample(value.to(coords.dtype), coords, mode=mode,
                         padding_mode="zeros", align_corners=False).to(value.dtype)


def _check(obs, flags):
    obs.validate()
    if obs.rays is None:
        raise ValueError("ray states required even in the unguarded controls")
    if flags.quality_gate and (obs.support is None or (obs.support < 0).any()
                               or (obs.support > 1).any()):
        raise ValueError("quality_gate requires absolute support in [0,1]")


class ShapeContext(nn.Module):
    """Local convolution and a pooled, larger receptive field at half resolution."""

    def __init__(self, channels, out):
        super().__init__()
        self.local = nn.Conv3d(channels, channels, 3, padding=1, groups=channels)
        self.wide = nn.Conv3d(channels, channels, 3, padding=1, groups=channels)
        self.project = nn.Conv3d(channels, out, 1, bias=False)

    def forward(self, x):
        reduced = F.avg_pool3d(x, tuple(min(2, n) for n in x.shape[2:]), ceil_mode=True)
        enlarged = F.interpolate(self.wide(reduced), x.shape[2:],
                                 mode="trilinear", align_corners=False)
        return self.project(F.silu(self.local(x) + enlarged))


class TemporalCompletion(nn.Module):
    """Inputs and decision maps use ZYX. Action indices are Keep, Retrieve, Infer."""

    def __init__(self, channels, compact, flags):
        super().__init__()
        if not flags.completion:
            raise ValueError("a completion branch must be enabled")
        self.flags = flags
        self.encode = nn.Conv3d(channels, compact, 1, bias=False)
        self.motion = MotionAligner(compact)
        if flags.history:
            self.retrieve = nn.Conv3d(compact, channels, 1, bias=False)
        if flags.shape_infer:
            self.infer = ShapeContext(2 * compact + 1 if flags.history else compact, channels)
        # The same two learned channels summarize B, Rh and Rg. History
        # context mass, direct support and alignment quality are distinct.
        self.view = nn.Conv3d(channels, 2, 1, bias=False)
        count = compact + 10 + int(flags.quality_gate)
        self.selector = nn.Sequential(nn.Conv3d(count, compact, 1), nn.SiLU(),
                                      nn.Conv3d(compact, 3, 1))

    def _history(self, read, motion):
        flags = self.flags
        f = read.current.features
        extent = motion.extent_logits > 0
        # Accumulate in FP32 or better. Weak support must not underflow in FP16.
        dtype = torch.float64 if f.dtype == torch.float64 else torch.float32
        direct = torch.zeros_like(f, dtype=dtype)
        weight = torch.zeros_like(motion.extent_logits, dtype=dtype)
        context, mass = torch.zeros_like(direct), torch.zeros_like(weight)
        quality = torch.zeros_like(weight)
        if flags.motion_align:
            owner = torch.full_like(weight, -1, dtype=torch.long)
            disputed = torch.zeros_like(weight, dtype=torch.bool)
        if flags.history:
            for slot, old in zip(read.history.slots, read.slots):
                if old is None:
                    continue
                _check(old, flags)
                source = self.motion.predict(old.features, old.grid)
                alignment = None
                if flags.motion_align:
                    alignment = self.motion.align(motion, source, slot.age, old.grid)
                    extent = extent | alignment.propagated
                    confidence = alignment.confidence
                else:
                    extent = extent | (source.extent_logits > 0)
                    confidence = torch.ones_like(weight) * exp(-slot.age / 3)
                quality = torch.maximum(quality, confidence)
                trust = confidence
                if flags.quality_gate:
                    trust = trust * sample(old.support, alignment, "nearest")
                if flags.shape_infer:
                    context = context + sample(old.features, alignment, "bilinear") * trust
                    mass = mass + trust
                if flags.motion_align:
                    # The same current prediction is clustered for all K
                    # sources. Two different owners of an occluded cell
                    # must not be averaged into a single direct candidate.
                    claim = alignment.propagated & (alignment.owner >= 0)
                    disputed |= claim & (owner >= 0) & (owner != alignment.owner)
                    owner = torch.where(claim, alignment.owner, owner)
                    if flags.part_match:
                        trust = trust * (claim & alignment.matched)
                if flags.hit_required:
                    trust = trust * (sample(old.rays, alignment, "nearest") == 1)
                # Same nearest neighbour for the feature and its return status.
                direct = direct + sample(old.features, alignment, "nearest") * trust
                weight = weight + trust
        if flags.part_match:
            direct = direct.masked_fill(disputed, 0)
            weight = weight.masked_fill(disputed, 0)
        if flags.motion_align:
            # Keep context filtering invariant on part_match and hit_required
            # edges. Only the direct branch changes across these controls.
            context = context.masked_fill(disputed, 0)
            mass = mass.masked_fill(disputed, 0)
            quality = quality.masked_fill(disputed, 0)
        return (extent, (direct / weight.clamp_min(1e-6)).to(f.dtype),
                (context / mass.clamp_min(1e-6)).to(f.dtype), weight, mass, quality)

    def forward(self, read: Readout, base):
        flags, obs = self.flags, read.current
        _check(obs, flags)
        if (len(read.slots) != 3 or len(read.history.slots) != 3
                or not read.history.target_valid or read.history.frame != obs.frame):
            raise ValueError("expected an eligible M2 read with K=3")
        f = obs.features
        motion = self.motion.predict(f, obs.grid)
        if (base.shape != (1, self.encode.in_channels, *f.shape[2:])
                or base.device != f.device or not base.is_floating_point()):
            raise ValueError("base must be the same-grid suppressed feature")
        extent, direct, context, weight, mass, quality = self._history(read, motion)
        writable = extent & ((obs.rays == 0) if flags.free_guard else (obs.rays != 1))
        allowed_h = writable & (weight > 0) & flags.history
        allowed_g = writable & flags.shape_infer
        legal = torch.cat((torch.ones_like(writable), allowed_h, allowed_g), 1)
        gain = 1 - obs.support if flags.quality_gate else 1.
        mass = mass.clamp_max(1).to(f.dtype)
        # Retain exact zeros outside legal support, including forced Keep.
        rh = rg = f.new_zeros(1).expand(1, self.encode.in_channels, *f.shape[2:])
        if flags.history:
            rh = (self.retrieve(direct) * gain).masked_fill(~allowed_h, 0)
        if flags.shape_infer:
            x = torch.cat((f, context, mass), 1) if flags.history else f
            rg = (self.infer(x) * gain).masked_fill(~allowed_g, 0)
        zero = f.new_zeros(1).expand(1, 2, *f.shape[2:])
        evidence = [f, weight.clamp_max(1).to(f.dtype), mass, quality.to(f.dtype),
                    motion.extent_logits.sigmoid(), self.view(base.to(f.dtype)),
                    self.view(rh) if flags.history else zero,
                    self.view(rg) if flags.shape_infer else zero]
        if flags.quality_gate:
            evidence.append(obs.support)
        scores = self.selector(torch.cat(evidence, 1))
        masked = scores.masked_fill(~legal, -torch.inf)
        action = masked.argmax(1, keepdim=True)
        choice = torch.zeros_like(scores).scatter_(1, action, 1.)
        if self.training:
            soft = masked.softmax(1)
            choice = choice + (soft - soft.detach())
        delta = rh * choice[:, 1:2] + rg * choice[:, 2:3]
        return Decision(motion, scores, legal, action, rh, rg, delta)
