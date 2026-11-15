"""Verify every model tensor against the provided main-table checkpoints."""
import argparse
import json
from pathlib import Path
import torch
from mmcv import Config
from .entry import bootstrap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    bootstrap()
    from mmdet3d.models import build_model
    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    obj = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = obj.get('state_dict', obj)
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    expected = model.state_dict()
    buffers = dict(model.named_buffers())
    adaptations = []
    for key in list(state):
        # The released code marks deterministic label maps/loss weights and an
        # inactive bypass scale nonpersistent. Older checkpoints saved them.
        # Accept only an actual declared buffer with exactly identical values;
        # learned parameters and other unexpected keys remain hard failures.
        if key not in expected and key in buffers:
            actual, saved = buffers[key].cpu(), state[key].cpu()
            if actual.shape != saved.shape or not torch.equal(actual, saved):
                raise ValueError(f'Checkpoint nonpersistent buffer differs from author config: {key}')
            adaptations.append({'key': key, 'reason': 'identical deterministic buffer; released code marks it nonpersistent'})
            del state[key]
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shape_mismatches = {key: [list(expected[key].shape), list(state[key].shape)]
                        for key in set(expected) & set(state)
                        if expected[key].shape != state[key].shape}
    report = {'config': args.config, 'checkpoint': args.checkpoint,
              'parameters': sum(p.numel() for p in model.parameters()),
              'missing': missing, 'unexpected': unexpected,
              'shape_mismatches': shape_mismatches, 'adaptations': adaptations}
    report['complete'] = not (missing or unexpected or shape_mismatches)
    if report['complete']:
        model.load_state_dict(state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    if not report['complete']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
