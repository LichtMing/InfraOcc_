"""Proposed opt-in runtime adapter. Not enabled in any submitted experiment.

Requires a new admission decision after the approved GPU-only fallbacks fail.
No modules, parameter keys, tensor resolutions, or loss terms are replaced.
"""
import torch
from mmdet3d.models.builder import DETECTORS
from projects.ProSDOcc.mmdet3d_plugin.models.detectors.infraocc import InfraOcc


@DETECTORS.register_module()
class InfraOccCpuSavedActivations(InfraOcc):
    def forward_train(self, *args, **kwargs):
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            return super().forward_train(*args, **kwargs)
