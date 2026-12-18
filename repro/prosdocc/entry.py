"""Activate the supplied plugin, then run the unchanged author entrypoints.

The base repository and the separately supplied plugin both register a dataset
named NuScenesDatasetOccupancy. The plugin is the intended main-table dataset;
remove the base registration before importing it. No model layers are replaced.
"""
import argparse
import importlib
from pathlib import Path
import runpy
import sys


def bootstrap():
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
    runpy.run_path(str(tool), run_name='__main__')


if __name__ == '__main__':
    main()
