"""Inference-only fields and image dependencies for a single sample."""
from dataclasses import dataclass
from typing import Optional

from .time_utils import Clock, age_seconds, seconds, valid_ticks


def _identifier(name, value):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class Frame:
    """Zero-based position in the unfiltered scene, including absent samples."""

    split: str
    scene: str
    token: str
    position: int
    ticks: Optional[int]
    clock: Clock
    image_ok: bool = True
    prev: Optional[str] = None

    def __post_init__(self):
        for field in ("split", "scene", "token"):
            _identifier(field, getattr(self, field))
        if type(self.position) is not int or self.position < 0:
            raise ValueError("position must be a nonnegative integer")
        if type(self.clock) is not Clock:
            raise ValueError("a validated clock is required")
        if type(self.image_ok) is not bool:
            raise ValueError("image_ok must be an explicit bool")
        if self.prev is not None and (type(self.prev) is not str or self.prev):
            _identifier("prev", self.prev)
        if self.prev == self.token:
            raise ValueError("self-reference in the original timeline")
        # A valid integer survives even when the absolute second value overflows.
        if not valid_ticks(self.ticks):
            object.__setattr__(self, "ticks", None)

    @classmethod
    def from_info(cls, info, *, split, scene, position, clock, image_ok):
        """Copy three whitelisted fields. Never invoke a defaultdict factory."""
        if not isinstance(info, dict):
            raise TypeError("info must be a sample dictionary")
        return cls(split, scene, dict.get(info, "token"), position,
                   dict.get(info, "timestamp"), clock, image_ok, dict.get(info, "prev"))


def causal_age(current, previous):
    """Compare raw integers before consulting a reference's availability."""
    if (current.clock != previous.clock or current.ticks is None
            or previous.ticks is None or previous.ticks >= current.ticks):
        return None
    return age_seconds(current.ticks, previous.ticks, current.clock, previous.clock)


def image_inputs_ok(current, previous):
    """Only the physical image of the immediate predecessor is needed for stereo."""
    if not current.image_ok or seconds(current.ticks, current.clock) is None:
        return False
    if current.position == 0:
        return True
    if previous is None or causal_age(current, previous) is None:
        return False
    return seconds(previous.ticks, previous.clock) is not None and previous.image_ok
