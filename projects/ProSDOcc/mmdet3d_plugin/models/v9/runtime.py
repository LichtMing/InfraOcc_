"""Opt-in author adapter. Runtime memory and per-forward decisions are not weights."""
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from ..temporal import FeatureMemory, Grid, Observation, lookup
from .completion import Switches, TemporalCompletion
from .observability import SpatialFusion, depth_support, frame_rays, ray_state
from .supervision import build_targets, motion_loss, preference_loss
from .timeline import Step


@contextmanager
def _fixed_statistics(*roots):
    # Restore even partially frozen networks exactly. Use the same deterministic
    # read-only heads for each candidate, regardless of prediction order.
    modules = {m: m.training for root in roots for m in root.modules()}
    try:
        for m in modules:
            m.training = False
        with torch.no_grad():
            yield
    finally:
        for m, state in modules.items():
            m.training = state


def candidate_occupancy(head, b, raw, static, conf, last, decisions):
    """Three full recompositions under shared weights. No sequential BN updates."""
    maps = []
    with _fixed_statistics(head.dynamic_predictor, head.fusion_head):
        coarse = head._upsample_last_occ_pred(last) if last is not None else None
        for key in (None, "retrieve", "infer"):
            x = b.detach()
            if key:
                x = x + torch.cat([getattr(d, key) for d in decisions])
            logits = head.dynamic_predictor(x, raw)["dynamic_logits"]
            prob = head._compute_branch_conf(logits, head.dynamic_other_index)
            final = head.fusion_head(static, logits, conf, prob)["final_logits"]
            if coarse is not None:
                final = final + 0.5 * coarse.type_as(final)
            occupied = 1 - final.float().softmax(-1)[..., head.empty_idx]
            maps.append(occupied.permute(0, 3, 2, 1))
    return torch.stack(maps, 1)


def with_bda(grid, matrix):
    if matrix.shape != (4, 4):
        raise ValueError("expected a homogeneous BDA matrix")
    sx, sy = matrix[0, 0].item(), matrix[1, 1].item()
    if (sx not in (-1, 1) or sy not in (-1, 1)
            or not torch.equal(matrix, matrix.new_tensor([sx, sy, 1, 1]).diag())):
        raise ValueError("V9 currently supports M-config X/Y flips only")
    return replace(grid, augmentation=tuple(matrix[:3].flatten().tolist()))


class Online:
    """One sequential evaluation pass, one sample per call, no automatic rewind."""

    def __init__(self, history):
        self.history = history
        self.memory = FeatureMemory(enabled=history)
        self.order = 0
        self.pending = False

    def begin(self, step, obs):
        if (self.pending or type(step) is not Step or step.order != self.order
                or obs.frame != step.frame or obs.stream != "eval"
                or step.frame.split not in ("val", "test")):
            raise ValueError("expected the next original M3 row, reset before replay")
        self.pending = True
        for frame in step.skipped:
            if self.memory.skip("eval", frame).target_valid:
                raise ValueError("cannot skip eligible observations")
        read = self.memory.read(obs)
        if (not read.history.target_valid or read.history.mask != step.mask
                or self.history and read.mask != step.mask):
            raise ValueError("M2 read disagrees with M3 eligibility or grid")
        return read

    def commit(self, read):
        if not self.pending or self.memory.write(read) != self.history:
            raise ValueError("missing or stale pending observation")
        self.pending = False
        self.order += 1


class V9(nn.Module):
    """Relative fusion on the author pyramid, compact F and raw O on the head grid."""

    def __init__(self, channels, num_stage, grid_config, flags, compact=16):
        super().__init__()
        self.flags = Switches(**flags)
        if set(flags) != set(vars(self.flags)) or not any(flags.values()):
            raise ValueError("use a complete non-baseline switch set")
        self.depth_config = tuple(grid_config["depth"])
        axes = [grid_config[k] for k in "xyz"]
        self.origin = tuple(lo for lo, _, _ in axes)
        self.spacing = tuple(step for _, _, step in axes)
        self.shape = tuple(round((hi - lo) / d) for lo, hi, d in axes)
        if any(abs((hi-lo) - d*n) > 1e-5 for (lo, hi, d), n in zip(axes, self.shape)):
            raise ValueError("grid extents must match voxel sizes")
        self.fine = self.grid(0.5)
        self.num_stage = num_stage
        if self.flags.spatial_fusion:
            self.spatial = nn.ModuleList(SpatialFusion(channels) for _ in range(num_stage))
            if not self.flags.quality_gate:
                for layer in self.spatial:
                    layer.calibration.requires_grad_(False)
        if self.flags.completion:
            self.completion = TemporalCompletion(channels, compact, self.flags)
        self.reset()

    def grid(self, factor):
        shape = tuple(int(n / factor) for n in self.shape)
        if any(x * factor != n for x, n in zip(shape, self.shape)):
            raise ValueError("non-integral scale")
        return Grid(shape, self.origin, tuple(d * factor for d in self.spacing))

    def reset(self):
        self.online = Online(self.flags.history)

    def train(self, mode=True):
        if mode != self.training:
            self.reset()
        return super().train(mode)

    def fuse(self, camera, lidar, points, depth, params, image_hw):
        """Return reweighted inputs for the original fusion and optional fine Q."""
        if not self.flags.spatial_fusion:
            return camera, lidar, None
        if len(camera) != self.num_stage or len(lidar) != self.num_stage:
            raise ValueError("expected matching author pyramids")
        images, lasers, supports = [], [], []
        for i, layer in enumerate(self.spatial):
            grid = self.grid(2**i)
            _, count = ray_state(points, grid)
            support = depth_support(depth, params, grid, self.depth_config, image_hw)
            c, p, q, _ = layer(camera[i], lidar[i], support, count, grid)
            images.append(c)
            lasers.append(p)
            if self.flags.quality_gate:
                supports.append(F.interpolate(q, self.fine.shape_xyz[::-1],
                                              mode="trilinear", align_corners=False))
        return images, lasers, (sum(supports) / len(supports) if supports else None)

    def observe(self, stream, frame, processed, points, bda, support, beams=None):
        grid = with_bda(self.fine, bda)
        grid.check_features(processed)
        features = self.completion.encode(processed)
        # A point already carries the loader's BDA. Never infer first returns
        # from a missing return, sweep order or a nominal sensor translation.
        rays = frame_rays(frame, grid, points, beams)
        q = support.to(features).clamp(0, 1) if support is not None else None
        return Observation(stream, frame, grid, features, q, rays)

    def source(self, detector, source, device, stream):
        if (set(source) - {"beams"} != {"points", "img_inputs", "meta", "frame"}
                or set(source["meta"]) != {"can_bus", "lidar2img", "ego2lidar"}):
            raise ValueError("only causal source fields are allowed")
        points = source["points"].to(device)
        images = [item.unsqueeze(0).to(device) for item in source["img_inputs"]]
        # No recursive prediction, cache read or occupancy head. Preserve BN
        # and dropout state even if the historical encoder raises.
        with _fixed_statistics(detector):
            result = detector.obtain_voxel_feats([points], images, [source["meta"]])
            raw = detector.occupancy_head._preprocess_voxel_feats(result["voxel_feats"])
            return self.observe(stream, source["frame"], raw, points,
                                result["bda_mat"][0], result["v9_support"], source.get("beams"))

    def context(self, detector, points, records, bda, support):
        reads = []
        if not self.training and len(records) != 1:
            raise ValueError("one evaluation sample per call")
        stream = "train" if self.training else "eval"
        for frame, window, past, missing, step, beams in records:
            sources = {}
            if self.training:
                if step is not None or window is None or frame.split != "train":
                    raise ValueError("expected an explicit training window")
            elif (type(step) is not Step or step.frame != frame or missing
                  or frame.split not in ("val", "test")):
                raise ValueError("expected an M3 step")
            if window is not None:
                if (window.stream != stream or window.history.frame != frame
                        or step is not None and window.history.mask != step.mask):
                    raise ValueError("window disagrees with timeline")
                expected = ([f for f in window.sources if f is not None]
                            if self.flags.history else [])
                if (tuple(f for f in expected if f in missing) != missing
                        or [s["frame"] for s in past] !=
                        [f for f in expected if f not in missing]):
                    raise ValueError("incorrect source identities or order")
                for source in past:
                    old = self.source(detector, source, bda.device, stream)
                    sources[old.frame.token] = old
            elif past:
                raise ValueError("unexpected external history")
            reads.append((frame, window, sources, step, beams))
        return HeadContext(self, reads, bda, support, points)


class HeadContext:
    """Ephemeral. Deliberately holds neither future tracks nor training targets."""

    def __init__(self, module, records, bda, support, points):
        self.module, self.records = module, records
        self.bda, self.support, self.points = bda, support, points
        self.pending = self.occupancy = None
        self.decisions, self.observations = [], []

    def __call__(self, head, b, raw, static, conf, last):
        module = self.module
        if (self.decisions or head.guidance_mode != "predicted" or b.shape != raw.shape
                or b.shape[0] != len(self.records) or len(self.points) != b.shape[0]):
            raise ValueError("invalid or reused progressive head context")
        for i, (frame, window, sources, step, beams) in enumerate(self.records):
            support = None if self.support is None else self.support[i:i+1]
            obs = module.observe("train" if module.training else "eval", frame,
                                 raw[i:i+1], self.points[i], self.bda[i], support, beams)
            if not module.training and obs.grid != module.fine:
                raise ValueError("M3 evaluation requires unaugmented inputs")
            if window is not None:
                read = lookup(obs, window, sources)
                if sum(read.mask) != len(sources):
                    raise ValueError("inconsistent historical features or BDA")
            else:
                self.pending = read = module.online.begin(step, obs)
            self.observations.append(obs)
            self.decisions.append(module.completion(read, b[i:i+1]))
        if module.training and module.flags.revisit_train:
            self.occupancy = candidate_occupancy(head, b, raw, static, conf, last, self.decisions)
        delta = torch.cat([d.delta for d in self.decisions])
        if delta.shape != b.shape or delta.device != b.device or not torch.isfinite(delta).all():
            raise ValueError("invalid completion residual")
        return b + delta.to(b.dtype)

    def action_masks(self):
        # Evaluation only. Channels are legal Retrieve, selected Retrieve,
        # selected Infer. Match the author's [B,X,Y,Z] prediction layout.
        decision, = self.decisions
        masks = torch.cat((decision.legal[:, 1:2], decision.action == 1,
                           decision.action == 2), 1)
        return masks.permute(0, 1, 4, 3, 2).flatten(2).cpu().numpy()

    def commit(self):
        if self.pending is not None:
            self.module.online.commit(self.pending)
            self.pending = None

    def losses(self, batch):
        if (not self.module.training or not self.decisions or len(batch) != len(self.decisions)):
            raise ValueError("expected matched per-sample training labels")
        losses = {}
        for i, (item, obs, decision) in enumerate(zip(batch, self.observations, self.decisions)):
            track = item["current_track"]
            if track.frame != obs.frame or track.rays is not None or track.returns is not None:
                raise ValueError("wrong labels for the current frame")
            current = replace(track, rays=obs.rays.cpu())
            future = []
            packets = item.get("future_beams", {})
            if set(packets) - {t.frame.token for t, p in item["future"] if p is not None}:
                raise ValueError("unexpected future beam metadata")
            for t, points in item["future"]:
                if (t.rays is not None or t.returns is not None
                        or (points is not None) != self.module.flags.revisit_train):
                    raise ValueError("unexpected future observation")
                rays = None if points is None else frame_rays(
                    t.frame, obs.grid, points, packets.get(t.frame.token))
                future.append(replace(t, rays=rays, returns=None if points is None else points[:, :3]))
            labels = build_targets(current, future, obs.grid).to(obs.features.device)
            parts = {"loss_v9_motion": motion_loss(decision.motion, labels)}
            if self.module.flags.revisit_train:
                parts["loss_v9_revisit"] = preference_loss(
                    decision.scores, decision.legal, self.occupancy[i:i+1], labels)
            for key, value in parts.items():
                losses[key] = losses.get(key, 0.) + 0.1 * value / len(batch)
        return losses
