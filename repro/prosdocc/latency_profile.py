"""Batch-1 inference latency of an author checkpoint (paper Table 10 analogue).

Times only the model call used by tools/test.py (``model(return_loss=False,
rescale=True, **data)``), synchronised with CUDA, after warm-up; data loading is
excluded. Hardware differs from the paper (RTX 4090), so results are reference
measurements, not a reproduction of the reported milliseconds.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .entry import bootstrap


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iters', type=int, default=200)
    args = p.parse_args()
    bootstrap()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, **{**dict(samples_per_gpu=1, workers_per_gpu=2, dist=False,
                                                  shuffle=False), **cfg.data.get('test_dataloader', {})})
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    params = sum(p.numel() for p in model.parameters())
    times = []
    with torch.no_grad():
        for step, data in enumerate(loader):
            if step >= args.warmup + args.iters:
                break
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize()
            if step >= args.warmup:
                times.append((time.perf_counter() - start) * 1000)
    times = np.asarray(times)
    report = dict(config=args.config, checkpoint=args.checkpoint,
                  gpu=torch.cuda.get_device_name(0), batch=1, warmup=args.warmup,
                  iters=len(times), params=params, params_M=round(params / 1e6, 2),
                  latency_ms_mean=round(float(times.mean()), 2),
                  latency_ms_median=round(float(np.median(times)), 2),
                  latency_ms_p90=round(float(np.percentile(times, 90)), 2),
                  peak_mem_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
