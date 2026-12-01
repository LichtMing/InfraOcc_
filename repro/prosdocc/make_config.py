"""Derive an auditable runtime configuration from an unchanged author file."""
import argparse
import hashlib
import json
from pathlib import Path
from mmcv import Config
from .entry import bootstrap


def enable_checkpointing(obj):
    if isinstance(obj, dict):
        if 'with_cp' in obj:
            obj['with_cp'] = True
        for value in obj.values():
            enable_checkpointing(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            enable_checkpointing(value)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--track', choices=['c','l','m'], required=True)
    p.add_argument('--gpus', type=int, required=True)
    p.add_argument('--batch', type=int, required=True)
    p.add_argument('--precision', choices=['fp32','amp_cp'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--work-dir', required=True)
    p.add_argument('--pilot-updates', type=int, default=0)
    p.add_argument('--stop-after-epoch', type=int, default=0)
    p.add_argument('--resume', default=None)
    # Checkpoint-only verification extras (defaults reproduce the original behaviour).
    p.add_argument('--variant', choices=['prosd','plain'], default='prosd')
    p.add_argument('--reanchor-translation', type=float, nargs=3, default=None)
    p.add_argument('--reanchor-yaw', type=float, default=0.0)
    args=p.parse_args()
    bootstrap()
    if args.variant=='plain' and args.track!='c':
        raise SystemExit('The authors only released a camera Plain configuration')
    author=Path(f'projects/ProSDOcc/configs/infraocc_{args.track}_4x4_36e_{args.variant}.py')
    cfg=Config.fromfile(str(author))
    cfg.gpu_ids=list(range(args.gpus))
    cfg.num_gpus=args.gpus
    cfg.samples_per_gpu=cfg.data.samples_per_gpu=args.batch
    cfg.work_dir=args.work_dir
    cfg.model.SAVED_INTERVALS=0
    if args.track in ('c','m'):
        valid=Path('data/infraocc/prosd_camera_valid_indices.json')
        if not valid.is_file():
            raise RuntimeError('Camera input audit must finish before generating runtime config')
        for split in ('val','test'):
            cfg.data[split]=dict(type='ProSDValidSubset',dataset=cfg.data[split],indices_file=str(valid))
    if args.reanchor_translation is not None or args.reanchor_yaw:
        # Paper Table 12: author transform re-anchors all sensor poses before any
        # loading step; the dataset discovers it and warps GT identically.
        reanchor=dict(type='InfraOccEgoFrameReanchoring',
                      translation=tuple(args.reanchor_translation or (0.0,0.0,0.0)),
                      yaw_deg=float(args.reanchor_yaw))
        for split in ('val','test'):
            inner=cfg.data[split].get('dataset',cfg.data[split])
            inner['pipeline']=[reanchor]+list(inner['pipeline'])
            # The dataset only warps GT when it can discover point_cloud_range from a
            # transform; LoadStaticPrior is the author hook for it (prior disabled = zeros).
            hooked=0
            for transform in inner['pipeline']:
                if transform['type']=='LoadStaticPrior':
                    transform['point_cloud_range']=list(cfg.point_cloud_range)
                    hooked+=1
            if hooked!=1:
                raise RuntimeError('Expected exactly one LoadStaticPrior to carry point_cloud_range')
    # Logging/figure output is excluded from numerical configuration fingerprints.
    if args.precision=='amp_cp':
        enable_checkpointing(cfg.model)
        cfg.fp16=dict(loss_scale='dynamic')
    source_hash=hashlib.sha256()
    sources=list(Path('mmdet3d').rglob('*.py'))+list(Path('projects/ProSDOcc').rglob('*.py'))
    sources += [Path(__file__),Path(__file__).with_name('training_hooks.py'),
                Path(__file__).with_name('entry.py'),Path(__file__).with_name('valid_subset.py'),
                Path(__file__).with_name('compat.py'),
                Path('tools/train.py')]
    for source in sorted(sources):
        source_hash.update(str(source).encode())
        source_hash.update(source.read_bytes())
    fingerprint=hashlib.sha256(json.dumps(dict(
        source_sha256=source_hash.hexdigest(),
        metadata_sha256={name:hashlib.sha256(Path('data/infraocc',name).read_bytes()).hexdigest()
                         for name in ('infraocc_infos_train.pkl','infraocc_infos_val.pkl')},
        author_sha256=hashlib.sha256(author.read_bytes()).hexdigest(),
        model=cfg.model, optimizer=cfg.optimizer, lr_config=cfg.lr_config,
        runner=cfg.runner, gpus=args.gpus, batch=args.batch,
        precision=args.precision, seed=0,
        **({} if args.variant=='prosd' and args.reanchor_translation is None and not args.reanchor_yaw
           else dict(variant=args.variant, reanchor_translation=args.reanchor_translation,
                     reanchor_yaw=args.reanchor_yaw))),sort_keys=True,default=str).encode()).hexdigest()
    cfg.custom_hooks.append(dict(type='ProSDRunHook',priority='LOWEST',
        pilot_updates=args.pilot_updates,stop_after_epoch=args.stop_after_epoch,
        fingerprint=fingerprint,resume=bool(args.resume)))
    cfg.resume_from=args.resume
    if args.resume:
        cfg.load_from=None
    if args.pilot_updates:
        cfg.evaluation.interval=1000
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cfg.dump(str(args.output))
    args.output.with_suffix('.provenance.json').write_text(json.dumps(dict(
        author=str(author),fingerprint=fingerprint,arguments=vars(args)),default=str,indent=2)+'\n')
    print(str(args.output))


if __name__=='__main__':
    main()
