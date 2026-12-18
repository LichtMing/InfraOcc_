"""M-config training windows. Resolve stereo on the original timeline first."""
import hashlib
import operator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


_TRAIN_SHA256 = "ffb2d482e77fbebde6830f863dadea142cd559addba5097c4fa66bacea4581d5"


def _bindings():
    from mmcv.parallel import DataContainer
    from mmdet3d.datasets.builder import build_dataset
    from projects.ProSDOcc.mmdet3d_plugin.datasets import temporal as m1
    from projects.ProSDOcc.mmdet3d_plugin.models import temporal as m2
    from projects.ProSDOcc.mmdet3d_plugin.models.v9.supervision import TrackFrame
    from projects.ProSDOcc.mmdet3d_plugin.models.v9.timeline import verify_metadata
    return build_dataset, m1, m2, TrackFrame, verify_metadata, DataContainer


def _frames(infos, clock, frame_type):
    previous = None
    for info in infos:
        scene = info["scene_token"]
        position = previous.position + 1 if previous and previous.scene == scene else 0
        # This is the timeline before physical decoding. Only successfully
        # loaded observations can populate a history slot in M2 lookup.
        previous = frame_type.from_info(info, split="train", scene=scene,
                                        position=position, clock=clock, image_ok=True)
        yield previous


def _cameras(info):
    fields = ("data_path", "cam_intrinsic", "sensor2ego_rotation",
              "sensor2ego_translation", "ego2global_rotation", "ego2global_translation")
    return {name: {key: cam[key] for key in fields} for name, cam in info["cams"].items()}


def _images(inputs):
    if (not isinstance(inputs, (tuple, list)) or len(inputs) != 6
            or not all(torch.is_tensor(v) for v in inputs)
            or inputs[0].ndim != 4 or inputs[0].shape[:2] != (8, 3)
            or any(t.shape != (8, 4, 4) for t in inputs[1:5])
            or inputs[-1].shape != (4, 4)):
        raise ValueError("expected four cameras with the original stereo inputs and BDA")
    return tuple(inputs)


class V9TrainDataset(Dataset):
    """Keep author samples intact. Each access builds an independent M2 window."""

    def __init__(self, dataset, history, revisit, **kwargs):
        if type(history) is not bool or type(revisit) is not bool:
            raise TypeError("expected explicit history and revisit switches")
        if dataset.get("test_mode") or kwargs.get("test_mode"):
            raise ValueError("training only")
        if hashlib.sha256(Path(dataset["ann_file"]).read_bytes()).hexdigest() != _TRAIN_SHA256:
            raise ValueError("expected the verified M1 training PKL")
        build, m1, m2, self._track, self._verify, self._container = _bindings()
        self.dataset = base = build(dataset, default_args=kwargs or None)
        if (base.test_mode or base.load_interval != 1 or not base.stereo
                or tuple(base.multi_adj_frame_id_cfg) != (1, 1, 1)):
            raise ValueError("training requires the original unfiltered stereo timeline")
        self.history, self.revisit = history, revisit
        self.data_infos = base.data_infos
        self.flag, self.CLASSES = base.flag, base.CLASSES
        clock = m1.Clock.from_sample_metadata(base.metadata, domain="infraocc.sample")
        frames = _frames(self.data_infos, clock, m1.Frame)
        self.windows = list(m2.iter_windows("train", frames, k=3))
        if len(self.windows) != len(base):
            raise ValueError("the inner dataset must use the original indices")
        transforms = {type(t).__name__: t for t in base.pipeline.transforms}
        self._images = transforms["PrepareImageInputs"]
        self._bda = transforms["BEVAug"]
        self._points = transforms["LoadMultiFramePointsFromFiles"]
        if (not self._images.sequential or self._points.num_adj_frames != 0
                or self._points.sweeps_num != 1):
            raise ValueError("requires sequential images and keyframe-only LiDAR")

    def __len__(self):
        return len(self.windows)

    def _shared_bda(self, matrix):
        # BEVAug.__call__ unconditionally flips voxel_semantic when flipped.
        # Invoke its geometry only. Do not construct or load historical labels.
        dx, dy = bool(matrix[0, 0] < 0), bool(matrix[1, 1] < 0)
        bda = torch.eye(4, dtype=matrix.dtype)
        bda[:3, :3] = self._bda.bev_transform(0., 1., dx, dy, (0., 0., 0.))
        if not torch.equal(matrix, bda):
            raise ValueError("only the M configuration's shared X/Y flips are supported")
        return bda

    def _point_input(self, i, bda):
        info = self.data_infos[i]
        frame = self.windows[i].history.frame
        # The author's loader divides curr.timestamp by 1e6. With one
        # keyframe omit this field to use its default (the same physical
        # timestamp as the reference frame), hence an exact zero point lag.
        curr = {k: info[k] for k in ("token", "lidar_path", "lidar2ego_rotation",
                                     "lidar2ego_translation")}
        return dict(curr=curr, pts_filename=curr["lidar_path"], bda_mat=bda,
                    timestamp=frame.ticks * frame.clock.seconds_per_tick)

    def _load_points(self, data):
        points = self._points(data)["points"].tensor
        if points.ndim != 2 or points.shape[1] != 5 or not points.is_floating_point():
            raise ValueError("expected augmented [N,5] M points")
        return points

    def _source(self, i, bda):
        frame = self.windows[i].history.frame
        raw = self.dataset.get_data_info(i)
        self._verify(raw, frame)
        data = self._point_input(i, bda)
        curr = raw["curr"]
        data["curr"].update(cams=_cameras(curr), ego2global_rotation=curr["ego2global_rotation"],
                            ego2global_translation=curr["ego2global_translation"])
        data["adjacent"] = [dict(cams=_cameras(raw["adjacent"][0]))]
        try:
            data = self._images(data)
        except OSError:
            # Missing/corrupt JPEG in this stereo pair. M2 lookup will see a
            # missing observation for this token. Never shift older slots.
            return None
        data["img_inputs"] = _images((*data["img_inputs"], bda))
        points = self._load_points(data)
        meta = dict(can_bus=raw["can_bus"].copy(), lidar2img=data["lidar2img"],
                    ego2lidar=data["ego2lidar"])
        return dict(frame=frame, points=points, img_inputs=data["img_inputs"], meta=meta)

    def __getitem__(self, index):
        # GroupEachSampleInBatchSamplerEpoch emits scalar indices, including
        # padded repeats. Do not call Custom3DDataset's random retry loop.
        i = operator.index(index)
        if i < 0 or i >= len(self):
            raise IndexError(i)
        window = self.windows[i]
        if not window.history.target_valid:
            raise ValueError("invalid current frame or stereo reference")
        sample = self.dataset.prepare_train_data(i)
        if sample is None or sample["img_metas"].data["index"] != i:
            raise ValueError("missing or substituted current training sample")
        self._verify(sample["img_metas"].data, window.history.frame)
        bda = self._shared_bda(_images(sample["img_inputs"])[-1])
        sources, missing = [], []
        if self.history:
            # The author dataset and image transform both draw from numpy.
            # Historical augmentation must not alter later keyframe draws.
            state = np.random.get_state()
            try:
                np.random.seed(int.from_bytes(hashlib.sha256(
                    state[1].tobytes() + i.to_bytes(8, "little")
                    + int(state[2]).to_bytes(4, "little")).digest()[:4], "little"))
                for j, slot in enumerate(window.history.slots, start=i-3):
                    if slot.valid:
                        source = self._source(j, bda)
                        if source is None:
                            missing.append(self.windows[j].history.frame)
                        else:
                            sources.append(source)
            finally:
                np.random.set_state(state)

        # Motion targets need the next track even without revisit supervision.
        # Only the revisit branch opens future point files. It never requests
        # another sample's pipeline, images, or accumulated occupancy labels.
        current_track = self._track.from_info(window.history.frame, self.data_infos[i])
        future = []
        for j in range(i+1, min(i+4, len(self))):
            row = self.windows[j].history
            if not row.target_valid or not row.slots[-1].valid:
                break
            track = self._track.from_info(row.frame, self.data_infos[j])
            points = self._load_points(self._point_input(j, bda)) if self.revisit else None
            future.append((track, points))
        payload = dict(window=window, sources=sources, missing=tuple(missing),
                       current_track=current_track, future=future)
        sample["v9_batch"] = self._container(payload, cpu_only=True)
        return sample


def register():
    from mmdet3d.datasets.builder import DATASETS
    if DATASETS.module_dict.get("V9TrainDataset") is not V9TrainDataset:
        DATASETS.register_module()(V9TrainDataset)
