"""Clock contracts for raw integer timestamps. No sensor defaults are inferred."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Optional


@dataclass(frozen=True)
class Clock:
    """Two streams share a clock only when both the domain and scale match."""

    domain: str
    seconds_per_tick: float

    def __post_init__(self):
        if type(self.domain) is not str or not self.domain.strip():
            raise ValueError("a nonempty clock domain is required")
        scale = self.seconds_per_tick
        if type(scale) not in (int, float) or scale <= 0:
            raise ValueError("seconds_per_tick must be a positive number")
        try:
            value = float(scale)
        except OverflowError as exc:
            raise ValueError("seconds_per_tick exceeds float range") from exc
        if not isfinite(value) or value != scale:
            raise ValueError("seconds_per_tick must be a finite representable float")
        object.__setattr__(self, "seconds_per_tick", value)

    @classmethod
    def from_sample_metadata(cls, metadata: Mapping, *, domain: str) -> "Clock":
        """Use only the explicit sample scale. Do not populate missing keys."""
        key = "sample_timestamp_to_sec"
        if not isinstance(metadata, Mapping) or key not in metadata:
            raise ValueError("missing sample_timestamp_to_sec")
        return cls(domain, metadata.get(key))


def valid_ticks(value: object) -> bool:
    """Accept signed Python integers, excluding booleans and coercions."""
    return type(value) is int


def seconds(ticks: int, clock: Clock) -> Optional[float]:
    """Return finite seconds or None. Keep original ticks for order checks."""
    if not valid_ticks(ticks) or type(clock) is not Clock:
        return None
    # Multiply integers before rounding once. Even an integer outside binary64
    # range can represent a finite time when the tick period is small.
    numerator, denominator = clock.seconds_per_tick.as_integer_ratio()
    try:
        result = (ticks * numerator) / denominator
    except OverflowError:
        return None
    return result if isfinite(result) else None


def age_seconds(current_ticks: int, previous_ticks: int, clock: Clock,
                previous_clock: Optional[Clock] = None) -> Optional[float]:
    """Return a strictly positive age or None. Omit previous_clock for one stream."""
    if type(clock) is not Clock:
        return None
    if previous_clock is not None and (type(previous_clock) is not Clock or previous_clock != clock):
        return None
    if not valid_ticks(current_ticks) or not valid_ticks(previous_ticks):
        return None
    if previous_ticks >= current_ticks:
        return None
    age = seconds(current_ticks - previous_ticks, clock)
    return age if age is not None and age > 0 else None
