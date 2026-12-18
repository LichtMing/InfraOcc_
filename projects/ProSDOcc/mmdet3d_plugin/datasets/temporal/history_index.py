"""One-pass indexing of original, unfiltered sample positions."""
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

from .time_utils import seconds
from .validity import Frame, causal_age, image_inputs_ok


@dataclass(frozen=True)
class Slot:
    token: Optional[str]
    seconds: Optional[float]
    age: Optional[float]
    valid: bool
    reason: str


@dataclass(frozen=True)
class History:
    frame: Frame
    slots: Tuple[Slot, ...]
    target_valid: bool
    source_valid: bool

    @property
    def mask(self):
        return tuple(slot.valid for slot in self.slots)

    @property
    def history_complete(self):
        return all(self.mask)


def _absent(reason):
    return Slot(None, None, None, False, reason)


class HistoryIndex:
    """Use one instance per pass through a sequence of contiguous scenes."""

    def __init__(self, k=3):
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        self._k = k
        self._scene = None
        self._closed = set()
        self._seen = set()
        self._window = deque(maxlen=k)

    def step(self, frame):
        if type(frame) is not Frame:
            raise TypeError("expected a Frame")
        scene = (frame.split, frame.scene)
        changed = scene != self._scene
        if changed and scene in self._closed:
            raise ValueError("a previous scene cannot be reopened in one pass")
        last = self._window[-1][0] if self._window and not changed else None
        if last is not None and last.position >= frame.position:
            raise ValueError("positions must strictly increase within a scene")
        seen = set() if changed else self._seen
        if frame.token in seen:
            raise ValueError("duplicate or reserved token")
        adjacent = last is not None and last.position + 1 == frame.position
        if frame.position == 0 and frame.prev not in (None, ""):
            raise ValueError("the scene origin cannot name a predecessor")
        if frame.position and frame.prev == "":
            raise ValueError("an empty predecessor is reserved for the scene origin")
        if adjacent and frame.prev is not None and frame.prev != last.token:
            raise ValueError("predecessor disagrees with adjacent sample")
        if not adjacent and frame.prev and frame.prev in seen:
            raise ValueError("missing predecessor reuses a known identity")

        # Build the row before writing current state. Never fill a gap with an
        # older record. Broken image data alone does not break chronology.
        slots = []
        right = frame
        continuous = True
        entries = iter(reversed(self._window)) if not changed else iter(())
        item = next(entries, None)
        for pos in range(frame.position - 1, frame.position - self._k - 1, -1):
            if pos < 0:
                slots.append(_absent("scene_start"))
                continue
            if item is None or pos != item[0].position:
                continuous = False
                slots.append(_absent("missing"))
                continue
            source, usable = item
            item = next(entries, None)
            if not continuous:
                slots.append(_absent("discontinuity"))
                continue
            if causal_age(right, source) is None:
                continuous = False
                slots.append(_absent("invalid_order_or_clock"))
                continue
            right = source
            age = causal_age(frame, source)
            stamp = seconds(source.ticks, source.clock)
            if age is None or stamp is None or seconds(frame.ticks, frame.clock) is None:
                slots.append(_absent("invalid_time"))
            elif not usable:
                slots.append(Slot(source.token, stamp, None, False, "source_unavailable"))
            else:
                slots.append(Slot(source.token, stamp, age, True, "ok"))

        target_valid = image_inputs_ok(frame, last if adjacent else None)
        # M1 historical features need exactly the same images as targets.
        # History completeness is not an input to either decision.
        source_valid = target_valid
        row = History(frame, tuple(reversed(slots)), target_valid, source_valid)
        if changed:
            if self._scene is not None:
                self._closed.add(self._scene)
            self._window.clear()
            self._scene = scene
            self._seen = seen
        if not adjacent and frame.prev:
            self._seen.add(frame.prev)
        self._seen.add(frame.token)
        self._window.append((frame, source_valid))
        return row


def iter_history(frames, k=3):
    """Consume only the input prefix needed for each yielded row."""
    index = HistoryIndex(k)
    for frame in frames:
        yield index.step(frame)
