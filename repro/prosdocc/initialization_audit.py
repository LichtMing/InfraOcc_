"""Check the official renamed BEVDet frontend initialization against ProSD-Occ."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from mmcv import Config
from .entry import bootstrap


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    bootstrap()
    from mmdet3d.models import build_model
    source=json.loads(Path('repro/prosdocc/initialization_source.json').read_text())
    path=Path('projects/ProSDOcc/checkpoints')/source['filename']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==source['sha256']
    obj=torch.load(path,map_location='cpu',weights_only=False)
    state={k.removeprefix('module.'):v for k,v in obj.get('state_dict',obj).items()}
    cfg=Config.fromfile('projects/ProSDOcc/configs/infraocc_c_4x4_36e_prosd.py')
    model=build_model(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
    target=model.state_dict()
    matched=[k for k in target if k in state and target[k].shape==state[k].shape]
    mismatched={k:[list(target[k].shape),list(state[k].shape)] for k in target if k in state and target[k].shape!=state[k].shape}
    groups={}
    # New 3D BEV decoding blocks are initialized by the supplied ProSD config;
    # image backbone, neck and learned view-transformer/depth parameters must
    # have real matching pretrained tensors.
    for group in ('img_backbone','img_neck','img_view_transformer'):
        prefix='forward_projection.'+group+'.'
        parameters=[k for k,p in model.named_parameters() if k.startswith(prefix)]
        covered=[k for k in parameters if k in matched]
        groups[group]=dict(parameters=len(parameters),matched=len(covered),missing=[k for k in parameters if k not in covered])
    complete=not mismatched and all(v['parameters'] and v['matched']==v['parameters'] for v in groups.values())
    report=dict(complete=complete,sha256=source['sha256'],groups=groups,
                shape_mismatches=mismatched,matched_tensors=len(matched),
                source_extra_tensors=sorted(set(state)-set(target)),
                author_exact_hash_available=False,
                provenance=source['source_readme'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    if not complete:
        raise SystemExit(2)


if __name__=='__main__':
    main()
