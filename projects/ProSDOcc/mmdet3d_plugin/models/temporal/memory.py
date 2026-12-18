"""Causal, stream-local storage of observations before temporal completion."""
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple
from weakref import ReferenceType, ref

from ...datasets.temporal import Frame, History, HistoryIndex, age_seconds, seconds
from .structures import Observation, _identifier


@dataclass(frozen=True)
class _Window:
    """M1 output with the original Frame for each eligible slot."""

    stream: str
    history: History
    sources: Tuple[Optional[Frame], ...]


@dataclass(frozen=True, eq=False)
class Readout:
    current: Observation
    history: History
    slots: Tuple[Optional[Observation], ...]

    @property
    def mask(self):
        return tuple(item is not None for item in self.slots)


class _Timeline:
    def __init__(self, k):
        self.index = HistoryIndex(k)
        self.previous = deque([None] * k, maxlen=k)

    def advance(self, stream, frame):
        row = self.index.step(frame)
        # A valid slot is on an unbroken run of adjacent positions. After
        # any gap M1 masks the entire earlier portion of the deque.
        sources = tuple(src if valid else None
                        for src, valid in zip(self.previous, row.mask))
        self.previous.append(frame if row.source_valid else None)
        return _Window(stream, row, sources)


def iter_windows(stream, frames, k=3):
    """Pre-index the unfiltered timeline once, before sampling training rows."""
    _identifier("stream", stream)
    timeline = _Timeline(k)
    for frame in frames:
        yield timeline.advance(stream, frame)


def lookup(current, window, observations):
    """Read an explicit token -> Observation dict without retaining any state."""
    if type(current) is not Observation or type(window) is not _Window:
        raise TypeError("expected an Observation and a window from iter_windows")
    if not isinstance(observations, dict):
        raise TypeError("expected a token dictionary")
    current.validate()
    row = window.history
    target = row.frame
    k = len(row.slots)
    if (window.stream != current.stream or target != current.frame
            or len(window.sources) != k):
        raise ValueError("window does not match the current observation")

    slots = [None] * k
    for i, (slot, source) in enumerate(zip(row.slots, window.sources)):
        if not slot.valid:
            continue
        if (type(source) is not Frame or not source.image_ok
                or source.token != slot.token or source.token == target.token
                or source.position != target.position - k + i
                or (source.split, source.scene) != (target.split, target.scene)
                or slot.seconds is None or slot.seconds != seconds(source.ticks, source.clock)
                or slot.age is None or slot.age != age_seconds(
                    target.ticks, source.ticks, target.clock, source.clock)):
            raise ValueError("inconsistent M1 source identity")
        # A slot's floating timestamp and age can both collide. Compare the
        # complete Frame, including integer ticks, against the indexed source.
        item = dict.get(observations, slot.token)
        if item is None:
            continue
        if type(item) is not Observation:
            raise TypeError("expected a pre-completion Observation")
        if item.stream == current.stream and item.frame == source:
            item.validate()
            if item.compatible(current):
                slots[i] = item.snapshot()
    return Readout(current, row, tuple(slots))


@dataclass(frozen=True)
class _Pending:
    owner: ReferenceType
    token: str
    snapshot: Optional[Observation]


class _Stream:
    def __init__(self, k):
        self.timeline = _Timeline(k)
        self.entries = {}
        self.pending = None

    def advance(self, stream, frame):
        window = self.timeline.advance(stream, frame)
        self.pending = None
        # Remove stale entries even when the new frame cannot be written.
        # A grid mismatch affects this read only, not the source's lifetime.
        self.entries = {s.token: self.entries[s.token] for s in window.sources
                        if s is not None and s.token in self.entries
                        and self.entries[s.token].frame == s}
        return window

    def expire_oldest(self, window):
        oldest = window.sources[0]
        if oldest is not None:
            self.entries.pop(oldest.token, None)


class FeatureMemory:
    """Sequential inference. Use lookup with explicit windows for random access."""

    def __init__(self, k=3, *, enabled=True):
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool")
        self._k = k
        self._enabled = enabled
        self._streams = {}

    def _advance(self, stream, frame):
        _identifier("stream", stream)
        state = self._streams.get(stream)
        if state is None:
            state = _Stream(self._k)
        window = state.advance(stream, frame)
        self._streams[stream] = state
        return state, window

    def read(self, current):
        """Advance once and read earlier observations before any current write."""
        if type(current) is not Observation:
            raise TypeError("expected a pre-completion Observation")
        current.validate()
        state, window = self._advance(current.stream, current.frame)
        result = lookup(current, window, state.entries)
        state.expire_oldest(window)
        # Snapshot after reading and expiry, before the caller can modify F.
        # Only a weak reference to the current graph and read copies survives.
        eligible = self._enabled and window.history.source_valid
        state.pending = _Pending(ref(result), current.frame.token,
                                 current.snapshot() if eligible else None)
        return result

    def write(self, result):
        """Store only the current measured input of the latest read."""
        if type(result) is not Readout:
            raise TypeError("expected a Readout")
        current = result.current
        state = self._streams.get(current.stream)
        if state is None or state.pending is None or state.pending.owner() is not result:
            raise ValueError("stale, foreign or already consumed read")
        pending = state.pending
        state.pending = None
        if pending.snapshot is None:
            return False
        state.entries[pending.token] = pending.snapshot
        return True

    def step(self, current):
        """Read, then immediately snapshot the unmodified observation."""
        result = self.read(current)
        self.write(result)
        return result

    def skip(self, stream, frame):
        """Consume a real row without a feature, preserving its stereo metadata."""
        state, window = self._advance(stream, frame)
        state.expire_oldest(window)
        return window.history

    def invalidate(self, stream, token=None):
        """Discard one or all observations without rewinding the M1 timeline."""
        _identifier("stream", stream)
        if token is not None:
            _identifier("token", token)
        state = self._streams.get(stream)
        if state is None:
            return
        if token is None:
            state.entries.clear()
            state.pending = None
        else:
            state.entries.pop(token, None)
            if state.pending is not None and state.pending.token == token:
                state.pending = None

    def reset(self, stream=None):
        """Start a new pass for a reused stream, or for all streams at an epoch."""
        if stream is None:
            self._streams.clear()
        else:
            _identifier("stream", stream)
            self._streams.pop(stream, None)

    def usage(self, stream):
        """Return (entry count, tensor payload bytes), including a pending snapshot."""
        _identifier("stream", stream)
        state = self._streams.get(stream)
        if state is None:
            return 0, 0
        items = list(state.entries.values())
        if state.pending is not None and state.pending.snapshot is not None:
            items.append(state.pending.snapshot)
        return len(items), sum(x.nbytes for x in items)
