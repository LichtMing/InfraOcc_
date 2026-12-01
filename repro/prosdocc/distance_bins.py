"""Distance-binned dynamic mIoU (paper Table 11) from saved full-grid predictions.

The paper only says "BEV distance intervals from the infrastructure sensor
origin", so several origin definitions are evaluated side by side; none is
assumed to be the authors' definition unless it reproduces their numbers.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

DYNAMIC = [2, 3, 4, 6, 7, 10]
BINS = [(0.0, 20.0), (20.0, 40.0), (40.0, 60.0)]


def origins(info):
    lidar = np.asarray(info['lidar2ego_translation'][:2], dtype=np.float64)
    cams = np.stack([np.asarray(c['sensor2ego_translation'][:2], dtype=np.float64)
                     for c in info['cams'].values()])
    # Two roadside units: cluster cameras by proximity to the LiDAR-bearing unit.
    near = np.linalg.norm(cams - lidar, axis=1) < 5.0
    units = [cams[near].mean(0), cams[~near].mean(0)]
    return dict(grid_center=[np.zeros(2)], lidar_top=[lidar], nearest_unit=units)


def bev_distance(points):
    centers = -64.0 + 0.4 * (np.arange(320) + 0.5)
    x, y = np.meshgrid(centers, centers, indexing='ij')
    return np.min([np.hypot(x - p[0], y - p[1]) for p in points], axis=0)


def dyn_miou(cm):
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.divide(tp, union, out=np.full(18, np.nan), where=union > 0) * 100
    return float(np.nanmean(iou[DYNAMIC]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--infos', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    infos = sorted(pickle.load(open(args.infos, 'rb'))['infos'], key=lambda x: x['timestamp'])
    defs = origins(infos[0])
    masks = {name: [(d >= lo) & (d < hi) for lo, hi in BINS]
             for name, d in ((n, bev_distance(pts)) for n, pts in defs.items())}
    cms = {name: [np.zeros((18, 18), np.int64) for _ in BINS] for name in defs}
    seen = set()
    for item in pickle.load(open(args.predictions, 'rb')):
        idx = item['index']
        idx = [idx] if np.isscalar(idx) else idx
        arrays = item['occ_results']
        arrays = [arrays] if isinstance(arrays, np.ndarray) and arrays.ndim == 3 else arrays
        for i, pred in zip(idx, arrays):
            i = int(i)
            if i in seen:
                continue
            seen.add(i)
            with np.load(Path(infos[i]['occ_path']) / 'labels.npz') as labels:
                gt = labels['semantics'].astype(np.int64)
            pred = np.asarray(pred).astype(np.int64)
            code = 18 * gt + pred
            for name in defs:
                for b, mask in enumerate(masks[name]):
                    cms[name][b] += np.bincount(code[mask].ravel(), minlength=324).reshape(18, 18)
    report = dict(frames=len(seen), bins=[f'{int(lo)}-{int(hi)}m' for lo, hi in BINS],
                  origins={n: [list(map(float, pt)) for pt in pts] for n, pts in defs.items()},
                  mIoUdyn={n: [round(dyn_miou(cm), 2) for cm in cms[n]] for n in defs})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
