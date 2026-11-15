"""Activate the supplied plugin, then run the unchanged author entrypoints.

The base repository and the separately supplied plugin both register a dataset
named NuScenesDatasetOccupancy. The plugin is the intended main-table dataset;
remove the base registration before importing it. No model layers are replaced.
"""
import argparse
import importlib
import os
from pathlib import Path
import runpy
import sys


def bootstrap():
    # Author checkpoints contain trusted optimizer/numpy metadata. PyTorch 2.6+
    # changed torch.load's default; scope the compatibility setting to this job.
    os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
    from .compat import install
    install()
    from mmdet3d.datasets.builder import DATASETS
    existing = DATASETS.module_dict.get('NuScenesDatasetOccupancy')
    if existing is not None and existing.__module__ == 'mmdet3d.datasets.nuscenes_dataset_occ':
        del DATASETS.module_dict['NuScenesDatasetOccupancy']
    importlib.import_module('mmdet3d.models.middle_encoders')
    importlib.import_module('projects.ProSDOcc.mmdet3d_plugin')
    # The supplied datasets/__init__.py exports pipelines only, so explicitly
    # register the supplied occupancy dataset rather than falling back to the
    # unrelated base-repository occupancy/flow dataset with the same name.
    importlib.import_module('projects.ProSDOcc.mmdet3d_plugin.datasets.nuscenes_dataset_occ')
    importlib.import_module('repro.prosdocc.training_hooks')
    importlib.import_module('repro.prosdocc.valid_subset')
    dataset = DATASETS.module_dict['NuScenesDatasetOccupancy']
    assert dataset.__module__.startswith('projects.ProSDOcc.'), dataset


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('entrypoint', choices=['train', 'test', 'prepare', 'multiscale'])
    args, remaining = parser.parse_known_args()
    bootstrap()
    names = {'train': 'train.py', 'test': 'test.py',
             'prepare': 'create_info_pkl.py', 'multiscale': 'create_ms_occ.py'}
    tool = Path(__file__).resolve().parents[2] / 'tools' / names[args.entrypoint]
    # Match ``python tools/<entry>.py``, including its import search path.
    sys.path.insert(0, str(tool.parent))
    sys.argv = [str(tool)] + remaining
    from .training_hooks import ControlledStop
    try:
        runpy.run_path(str(tool), run_name='__main__')
    except ControlledStop:
        # All ranks exit successfully; the Slurm wrapper maps a verified
        # epoch-boundary partial status to exit code 75 for continuation.
        pass


if __name__ == '__main__':
    main()
