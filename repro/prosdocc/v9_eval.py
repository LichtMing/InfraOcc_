"""Evaluation-only M3 view. Build all original stereo references before filtering."""
import hashlib
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


class V9EvalDataset(Dataset):
    def __init__(self, dataset, manifest, digest, partition, history, test_mode=True):
        from mmcv.runner import get_dist_info
        from mmdet3d.datasets.builder import build_dataset
        from projects.ProSDOcc.mmdet3d_plugin.models.v9.timeline import explicit_steps, load_steps

        self.steps, expected = load_steps(manifest, digest, partition)
        if not test_mode or not dataset["test_mode"]:
            raise ValueError("V9EvalDataset is evaluation-only")
        if hashlib.sha256(Path(dataset["ann_file"]).read_bytes()).hexdigest() != expected:
            raise ValueError("expected the M3 evaluation PKL")
        self.dataset = build_dataset(dataset)
        self.indices = [s.index for s in self.steps]
        self.flag = np.asarray(self.dataset.flag)[self.indices]
        self.windows = explicit_steps(self.steps) if get_dist_info()[1] > 1 else None
        self.history = history
        self.by_frame = {s.frame: s for s in self.steps}

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self):
        return len(self.steps)

    def _sample(self, step):
        from projects.ProSDOcc.mmdet3d_plugin.models.v9.timeline import verify_metadata

        sample = self.dataset[step.index]
        meta, = sample["img_metas"]
        if meta.data["index"] != step.index:
            raise ValueError("unexpected original evaluation index")
        verify_metadata(meta.data, step.frame)
        # Validate against the original before reducing it. The author's
        # curr/adjacent dictionaries also contain annotation paths and boxes.
        info = meta.data
        clean = {k: info[k] for k in ("index", "sample_idx", "can_bus", "ego2lidar", "lidar2img")}
        clean["curr"] = {k: info["curr"][k] for k in
                         ("token", "scene_token", "timestamp", "prev") if k in info["curr"]}
        clean["adjacent"] = [{k: info["adjacent"][0][k] for k in ("token", "scene_token")}]
        if "v9_beams" in info:
            clean["v9_beams"] = info["v9_beams"]
        view = {k: sample[k] for k in ("points", "img_inputs")}
        view["img_metas"] = [type(meta)(data=clean, cpu_only=True)]
        return view, clean

    def __getitem__(self, index):
        step = self.steps[index]
        sample, meta = self._sample(step)
        meta["v9_step"] = step
        if self.windows is not None:
            # DistributedSampler may stride or pad. Each prediction is an
            # independent M2 query. Never pass a historical sample wholesale.
            window = self.windows[step.frame]
            sources = []
            if self.history:
                for frame in window.sources:
                    if frame is None:
                        continue
                    old, info = self._sample(self.by_frame[frame])
                    sources.append(dict(
                        frame=frame, points=old["points"][0].data,
                        img_inputs=tuple(old["img_inputs"][0]),
                        beams=info.get("v9_beams"),
                        meta={k: info[k] for k in ("can_bus", "ego2lidar", "lidar2img")}))
            meta["v9_explicit"] = dict(window=window, sources=sources)
        return sample

    def evaluate(self, results, **kwargs):
        if [i for result in results for i in result["index"]] != self.indices:
            raise ValueError("results must match the M3 original order exactly")
        return self.dataset.evaluate(results, **kwargs)


def register():
    from mmdet3d.datasets.builder import DATASETS
    if DATASETS.module_dict.get("V9EvalDataset") is not V9EvalDataset:
        DATASETS.register_module()(V9EvalDataset)
