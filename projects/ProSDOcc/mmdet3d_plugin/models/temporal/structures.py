"""Geometry and pre-completion inputs for the standalone feature memory."""
from dataclasses import dataclass
from math import isfinite
from typing import Optional, Tuple

import torch

from ...datasets.temporal import Frame


def _identifier(name, value):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _finite_tuple(values, length):
    return (type(values) is tuple and len(values) == length
            and all(type(v) in (float, int) and isfinite(v) for v in values))


@dataclass(frozen=True)
class Grid:
    """XYZ lower boundaries and voxel sizes in the augmented metric frame."""

    shape_xyz: Tuple[int, int, int]
    origin_xyz: Tuple[float, float, float]
    spacing_xyz: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    coordinates: str = "roadside"
    # Row-major 3 x 4 affine from unaugmented XYZ to this grid's metric XYZ.
    augmentation: Tuple[float, ...] = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)

    def __post_init__(self):
        if (type(self.shape_xyz) is not tuple or len(self.shape_xyz) != 3
                or any(type(n) is not int or n <= 0 for n in self.shape_xyz)):
            raise ValueError("expected three positive XYZ sizes")
        _identifier("coordinates", self.coordinates)
        if not _finite_tuple(self.origin_xyz, 3):
            raise ValueError("expected a finite XYZ origin")
        if not _finite_tuple(self.spacing_xyz, 3) or min(self.spacing_xyz) <= 0:
            raise ValueError("expected positive finite XYZ spacing")
        if not _finite_tuple(self.augmentation, 12):
            raise ValueError("expected a finite 3 x 4 affine tuple")
        a, b, c, _, d, e, f, _, g, h, i, _ = self.augmentation
        det = a * (e*i - f*h) - b * (d*i - f*g) + c * (d*h - e*g)
        if not isfinite(det) or det == 0:
            raise ValueError("augmentation must be invertible")

    def center(self, index_xyz):
        """Return the voxel center in augmented metric coordinates."""
        if (type(index_xyz) is not tuple or len(index_xyz) != 3
                or any(type(i) is not int or not 0 <= i < n
                       for i, n in zip(index_xyz, self.shape_xyz))):
            raise ValueError("voxel outside grid")
        return tuple(o + (i + 0.5) * s for o, i, s in
                     zip(self.origin_xyz, index_xyz, self.spacing_xyz))

    def continuous_index(self, point_xyz):
        """Return fractional center indices without rounding or clipping."""
        if not _finite_tuple(point_xyz, 3):
            raise ValueError("expected a finite XYZ point")
        return tuple((p - o) / s - 0.5 for p, o, s in
                     zip(point_xyz, self.origin_xyz, self.spacing_xyz))

    def check_features(self, features):
        if (not isinstance(features, torch.Tensor) or features.ndim != 5
                or min(features.shape) < 1 or features.shape[2:] != self.shape_xyz[::-1]):
            raise ValueError("expected nonempty [B,C,Z,Y,X] on this grid")
        if (features.layout != torch.strided or features.device.type == "meta"
                or features.dtype not in (torch.float16, torch.bfloat16,
                                          torch.float32, torch.float64)):
            raise ValueError("expected dense floating features with real storage")

    def prediction_layout(self, logits):
        """Reorder same-grid class logits only. No upsampling or prediction."""
        self.check_features(logits)
        return logits.permute(0, 4, 3, 2, 1)


@dataclass(frozen=True, eq=False)
class Observation:
    """One named sample, with the singleton batch axis preserved."""

    stream: str
    frame: Frame
    grid: Grid
    features: torch.Tensor
    support: Optional[torch.Tensor] = None
    rays: Optional[torch.Tensor] = None

    def __post_init__(self):
        _identifier("stream", self.stream)
        if type(self.frame) is not Frame or type(self.grid) is not Grid:
            raise TypeError("expected an M1 Frame and a Grid")
        self.validate()

    def validate(self):
        """Tensor storage and shape can change even on a frozen dataclass."""
        f = self.features
        self.grid.check_features(f)
        if f.shape[0] != 1:
            raise ValueError("slice each stream with [i:i+1] before lookup")
        for name, value, dtype in (("support", self.support, f.dtype),
                                   ("rays", self.rays, torch.uint8)):
            if value is None:
                continue
            if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                    or value.shape != (1, 1, *f.shape[2:])
                    or value.dtype != dtype or value.device != f.device):
                raise ValueError(f"{name} must match [1,1,Z,Y,X], {dtype} and {f.device}")
        if self.support is not None and not torch.isfinite(self.support).all().item():
            raise ValueError("support must be finite")
        if self.rays is not None and self.rays.max().item() > 2:
            raise ValueError("ray states are 0 unknown, 1 hit or 2 free")

    def compatible(self, other):
        return (self.grid == other.grid and self.features.shape == other.features.shape
                and self.features.dtype == other.features.dtype
                and self.features.device == other.features.device)

    def snapshot(self):
        """No autograd edges or shared storage in either direction."""
        def copy(value):
            return None if value is None else value.detach().clone()

        return Observation(self.stream, self.frame, self.grid, copy(self.features),
                           copy(self.support), copy(self.rays))

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size()
                   for t in (self.features, self.support, self.rays) if t is not None)
