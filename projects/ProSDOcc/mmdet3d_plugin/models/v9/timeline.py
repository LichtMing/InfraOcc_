"""Bind only the current frame and preceding skipped records to an online step."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Tuple

from ...datasets.temporal import Clock, Frame, HistoryIndex
from ..temporal import iter_windows
from .observability import Beams


@dataclass(frozen=True)
class Step:
    order: int
    index: int
    frame: Frame
    skipped: Tuple[Frame, ...]
    mask: Tuple[bool, ...]


def verify_metadata(meta, frame):
    if "ego_frame_reanchoring" in meta:
        raise ValueError("V9 does not support ego frame reanchoring")
    # The author pipeline rescales timestamp with a different factor. Only
    # compare the original clock ticks. Do not retain curr or adjacent dicts.
    curr = meta["curr"]
    adjacent = meta["adjacent"]
    if (frame != Frame.from_info(curr, split=frame.split, scene=curr["scene_token"],
                                 position=frame.position, clock=frame.clock,
                                 image_ok=frame.image_ok)
            or meta["sample_idx"] != frame.token or len(adjacent) != 1
            or adjacent[0]["token"] != (frame.prev if frame.position else frame.token)
            or adjacent[0]["scene_token"] != frame.scene):
        raise ValueError("metadata disagrees with the original stereo timeline")


def explicit_steps(steps):
    """Recreate original windows for rank-strided evaluation, including bad rows."""
    frames = (frame for step in steps for frame in (*step.skipped, step.frame))
    windows = (w for w in iter_windows("eval", frames) if w.history.target_valid)
    result = {}
    for step in steps:
        window = next(windows)
        if window.history.frame != step.frame or window.history.mask != step.mask:
            raise ValueError("explicit evaluation dependencies differ from M3")
        result[step.frame] = window
    return result


def causal_inputs(metas, training, batch=None):
    """Detector-side boundary. Only verified Frame, Step and past sensors cross."""
    if training:
        if batch is None or len(batch) != len(metas):
            raise ValueError("training requires independent explicit windows")
    elif len(metas) != 1 or batch is not None:
        raise ValueError("online inference requires a single stream without targets")
    records = []
    for i, meta in enumerate(metas):
        step = None if training else meta["v9_step"]
        if not training and (type(step) is not Step or meta["index"] != step.index):
            raise ValueError("wrong M3 index")
        item = batch[i] if training else meta.get("v9_explicit")
        window = item["window"] if item is not None else None
        frame = window.history.frame if training else step.frame
        verify_metadata(meta, frame)
        sources = item["sources"] if item is not None else ()
        for source in sources:
            if (set(source) - {"beams"} != {"points", "img_inputs", "meta", "frame"}
                    or source.get("beams") is not None and type(source["beams"]) is not Beams
                    or set(source["meta"]) != {"can_bus", "lidar2img", "ego2lidar"}):
                raise ValueError("only causal source fields are allowed")
        beams = meta.get("v9_beams")
        if beams is not None and (type(beams) is not Beams or beams.frame != frame):
            raise ValueError("ray metadata must identify the current observation")
        records.append((frame, window, sources, item["missing"] if training else (), step, beams))
    return records


def load_steps(directory, summary_sha256, partition):
    """Read an externally pinned M3 export once in the evaluation dataset."""
    if partition not in ("val", "test", "paired"):
        raise ValueError("expected val, test or paired")
    root = Path(directory)

    def decode(name, digest):
        raw = (root / (name + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("M3 digest mismatch for " + name)
        return json.loads(raw)

    summary = decode("summary", summary_sha256)
    if (summary["schema"] != 1 or summary["status"] != "reference_matched"
            or summary["k"] != 3):
        raise ValueError("requires a verified M3 K=3 export")
    clock = Clock("infraocc.sample", summary["seconds_per_tick"])
    full = decode("full", summary["sets"]["full"]["sha256"])
    paired = decode("paired", summary["sets"]["paired"]["sha256"])
    if (full["kind"] != "full" or paired["kind"] != "paired"
            or paired["rows"] != [r for r in full["rows"] if r["target_valid"]]):
        raise ValueError("paired does not match the valid original rows")
    steps, pending, index = [], [], HistoryIndex()
    for i, row in enumerate(full["rows"]):
        if row["index"] != i or row["split"] not in ("val", "test"):
            raise ValueError("bad original index or split")
        if partition != "paired" and row["split"] != partition:
            continue
        frame = Frame(row["split"], row["scene"], row["token"], row["position"],
                      row["ticks"], clock, not row["failed_cameras"],
                      row["stereo"] if row["position"] else "")
        result = index.step(frame)
        if (result.target_valid != row["target_valid"]
                or result.source_valid != row["source_valid"]
                or "".join(str(int(v)) for v in result.mask) != row["mask"]):
            raise ValueError("M3 dependency mismatch")
        if result.target_valid:
            steps.append(Step(len(steps), i, frame, tuple(pending), result.mask))
            pending.clear()
        else:
            pending.append(frame)
    if not steps:
        raise ValueError("empty evaluation sequence")
    return steps, summary["inputs"]["infraocc_infos_val.pkl"]
