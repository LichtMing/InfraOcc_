"""Single-GPU memory profile of the unchanged author ProSD-Occ training step.

Diagnostic only: builds the author config (FP32, author ``with_cp`` flags, all
losses), runs one real forward/backward/AdamW step on real training samples at
a given per-GPU batch, and records CUDA memory per top-level stage. It does not
write checkpoints, touch controller state, or change any model/loss setting.
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from .entry import bootstrap


def mib(value):
    return round(value / 2**20, 1)


def profile(track, batch, out):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import build_optimizer
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(f'projects/ProSDOcc/configs/infraocc_{track}_4x4_36e_prosd.py')
    cfg.model.SAVED_INTERVALS = 0
    record = dict(track=track, batch=batch, precision='fp32_author_cp',
                  gpu=torch.cuda.get_device_name(0),
                  total_mib=mib(torch.cuda.get_device_properties(0).total_memory))
    dataset = build_dataset(cfg.data.train)
    # Memory does not depend on weight values; skip pretrained/init loading.
    model = build_model(cfg.model)
    model.init_weights = lambda: None
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.train()
    optimizer = build_optimizer(model.module, cfg.optimizer)
    record['param_mib'] = mib(sum(p.numel() * p.element_size() for p in model.parameters()))

    stages = []

    def hook(name):
        def _post(module, inputs, output):
            torch.cuda.synchronize()
            stages.append(dict(stage=name, allocated_mib=mib(torch.cuda.memory_allocated()),
                               peak_mib=mib(torch.cuda.max_memory_allocated())))
        return _post

    for name, child in model.module.named_children():
        child.register_forward_hook(hook(name))
        if isinstance(child, torch.nn.ModuleList):
            for index, sub in enumerate(child):
                sub.register_forward_hook(hook(f'{name}[{index}]'))

    # Spread samples across the training set (author sampler interleaves sequences).
    indices = [int(i * len(dataset) / max(batch, 1)) for i in range(batch)]
    data = collate([dataset[i] for i in indices], samples_per_gpu=batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    record['before_forward_mib'] = mib(base)
    try:
        start = time.time()
        outputs = model.train_step(data, optimizer)
        torch.cuda.synchronize()
        record['forward_s'] = round(time.time() - start, 2)
        record['after_forward_allocated_mib'] = mib(torch.cuda.memory_allocated())
        record['forward_peak_mib'] = mib(torch.cuda.max_memory_allocated())
        record['loss_keys'] = sorted(outputs['log_vars'])
        record['loss'] = float(outputs['loss'].detach())
        start = time.time()
        optimizer.zero_grad()
        outputs['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, norm_type=2)
        optimizer.step()
        torch.cuda.synchronize()
        record['backward_step_s'] = round(time.time() - start, 2)
        record['step_peak_mib'] = mib(torch.cuda.max_memory_allocated())
        record['reserved_peak_mib'] = mib(torch.cuda.max_memory_reserved())
        record['status'] = 'ok'
    except torch.OutOfMemoryError as error:
        record['status'] = 'oom'
        record['error'] = str(error).split('. See documentation')[0][:600]
        record['oom_at'] = [line.strip() for line in traceback.format_exc().splitlines()
                            if 'File "' in line and ('projects/' in line or 'mmdet3d/' in line)][-4:]
        record['peak_before_oom_mib'] = mib(torch.cuda.max_memory_allocated())
    record['stages'] = stages
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'stages'}))
    for stage in stages:
        print(stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', choices=['c', 'l', 'm'], required=True)
    parser.add_argument('--batch', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bootstrap()
    profile(args.track, args.batch, args.output)


if __name__ == '__main__':
    main()
