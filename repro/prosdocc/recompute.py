"""Independently aggregate full-grid InfraOcc metrics from saved predictions."""
import argparse
import json
from pathlib import Path
import pickle
import numpy as np


CLASSES=['others','barrier','bicycle','bus','car','construction_vehicle','motorcycle',
         'pedestrian','traffic_cone','trailer','truck','driveable_surface',
         'other_flat','sidewalk','terrain','manmade','vegetation','free']
DYNAMIC=[2,3,4,6,7,10]
STATIC=[0,1,8,11,13,14,15,16]


def metrics(cm):
    tp=np.diag(cm).astype(np.float64)
    union=cm.sum(0)+cm.sum(1)-tp
    iou=np.divide(tp,union,out=np.full(18,np.nan),where=union>0)*100
    geom_tp=cm[:17,:17].sum()
    geom_union=geom_tp+cm[17,:17].sum()+cm[:17,17].sum()
    return dict(gIoU=float(100*geom_tp/max(int(geom_union),1)),
                mIoUall=float(np.nanmean(iou[DYNAMIC+STATIC])),
                mIoUdyn=float(np.nanmean(iou[DYNAMIC])),mIoUsta=float(np.nanmean(iou[STATIC])),
                free_IoU=float(iou[17]),per_class_IoU={k:float(v) if np.isfinite(v) else None for k,v in zip(CLASSES,iou)})


def reanchor_gt(gt, translation, yaw_deg, bounds=(-64.0,-64.0,-4.8,64.0,64.0,1.6), empty=17):
    """Independent numpy pullback of GT into a re-anchored frame (Table 12).

    Target voxel centre p_new maps to the original frame as R(yaw) p_new + t;
    nearest source voxel by rounding, outside the grid becomes free.
    """
    yaw=np.deg2rad(yaw_deg)
    size_x,size_y,_=gt.shape
    vx=(bounds[3]-bounds[0])/size_x; vy=(bounds[4]-bounds[1])/size_y
    cx=bounds[0]+(np.arange(size_x)+.5)*vx; cy=bounds[1]+(np.arange(size_y)+.5)*vy
    tx,ty=np.meshgrid(cx,cy,indexing='ij')
    sx=np.cos(yaw)*tx-np.sin(yaw)*ty+translation[0]
    sy=np.sin(yaw)*tx+np.cos(yaw)*ty+translation[1]
    ix=(sx-bounds[0])/vx-.5; iy=(sy-bounds[1])/vy-.5
    valid=(ix>=0)&(ix<=size_x-1)&(iy>=0)&(iy<=size_y-1)
    ix=np.clip(np.rint(ix).astype(np.int64),0,size_x-1); iy=np.clip(np.rint(iy).astype(np.int64),0,size_y-1)
    return np.where(valid[...,None],gt[ix,iy,:],empty).astype(gt.dtype)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--infos',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--valid-indices',type=Path)
    p.add_argument('--reanchor-translation',type=float,nargs=3,default=None)
    p.add_argument('--reanchor-yaw',type=float,default=0.0)
    args=p.parse_args()
    if abs(args.reanchor_translation[2] if args.reanchor_translation else 0.0)>0:
        raise SystemExit('Only planar (x/y) re-anchoring translations are supported')
    reanchor=args.reanchor_translation is not None or bool(args.reanchor_yaw)
    infos=sorted(pickle.load(open(args.infos,'rb'))['infos'],key=lambda x:x['timestamp'])
    predictions=pickle.load(open(args.predictions,'rb'))
    confusion=np.zeros((18,18),dtype=np.int64)
    seen=set()
    for item in predictions:
        indices=item['index']
        if np.isscalar(indices):
            indices=[indices]
        arrays=item['occ_results']
        if isinstance(arrays,np.ndarray) and arrays.ndim==3:
            arrays=[arrays]
        for idx,pred in zip(indices,arrays):
            idx=int(idx)
            if idx in seen:
                continue
            if not 0<=idx<len(infos):
                raise ValueError(f'Invalid prediction sample index {idx}')
            with np.load(Path(infos[idx]['occ_path'])/'labels.npz') as labels:
                gt=labels['semantics']
                if reanchor:
                    gt=reanchor_gt(gt,args.reanchor_translation or (0.0,0.0,0.0),args.reanchor_yaw)
                pred=np.asarray(pred)
                if pred.shape!=gt.shape or pred.shape!=(320,320,16):
                    raise ValueError(f'Full-grid shape mismatch for {idx}: {pred.shape}/{gt.shape}')
                if np.any((pred<0)|(pred>=18)):
                    raise ValueError(f'Invalid predicted class for {idx}')
                valid=(gt>=0)&(gt<18)
                confusion+=np.bincount(18*gt[valid].astype(np.int64)+pred[valid].astype(np.int64),minlength=324).reshape(18,18)
            seen.add(idx)
    expected=set(json.loads(args.valid_indices.read_text())['valid_indices']) if args.valid_indices else set(range(len(infos)))
    if seen != expected:
        raise RuntimeError(f'Incomplete/misaligned prediction coverage: missing={sorted(expected-seen)[:20]}, extra={sorted(seen-expected)[:20]}')
    report=dict(complete=True,paper_test_complete=len(seen)==len(infos),frames=len(seen),dataset_total=len(infos),
                reanchor=dict(translation=args.reanchor_translation,yaw_deg=args.reanchor_yaw) if reanchor else None,
                frame_indices=sorted(seen),confusion_matrix=confusion.tolist(),**metrics(confusion))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('confusion_matrix','frame_indices')}))


if __name__=='__main__':
    main()
