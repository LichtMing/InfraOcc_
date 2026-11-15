"""Evaluation subset that preserves the author's original stereo references."""
import json
import numpy as np
from torch.utils.data import Dataset
from mmdet3d.datasets.builder import DATASETS, build_dataset


@DATASETS.register_module()
class ProSDValidSubset(Dataset):
    def __init__(self, dataset, indices_file, **kwargs):
        self.dataset = build_dataset(dataset)
        if not self.dataset.test_mode:
            raise ValueError('Valid-input subset is evaluation-only')
        with open(indices_file) as stream:
            self.indices = json.load(stream)['valid_indices']
        if len(set(self.indices)) != len(self.indices) or any(i<0 or i>=len(self.dataset) for i in self.indices):
            raise ValueError('Invalid/duplicate evaluation indices')
        self.flag = np.asarray(self.dataset.flag)[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        # The inner dataset retains its complete data_infos and selects the
        # exact same stereo reference as the original author configuration.
        return self.dataset[self.indices[index]]

    def __getattr__(self, name):
        if name == 'dataset':
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def evaluate(self, results, **kwargs):
        return self.dataset.evaluate(results, **kwargs)
