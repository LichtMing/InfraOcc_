"""MMCV 1.x infrastructure compatibility with the author's PyTorch 2.7 stack."""
import torch


def install():
    # PyTorch changed _get_stream from integer CUDA indices to torch.device.
    # MMCV 1.7 passes integer indices when scattering DataContainers, in both
    # DataParallel and DDP. Adapt only this private transport API boundary.
    from mmcv.parallel import _functions
    original = _functions._get_stream
    if getattr(original, '_prosd_device_compat', False):
        return
    if int(torch.__version__.split('.')[0]) < 2:
        return

    def get_stream(device):
        if isinstance(device, int):
            device = torch.device('cuda', device)
        return original(device)

    get_stream._prosd_device_compat = True
    _functions._get_stream = get_stream
