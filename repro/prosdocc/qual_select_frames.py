"""Pick frames for qualitative figures by a model-independent rule.

Rule: frames with the most GT dynamic-class voxels, at most one per scene,
restricted to frames all three tracks predicted (camera-valid subset).
Run from the repro worktree (data/infraocc resolves to the local dataset).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

DYN = [2, 3, 4, 6, 7, 10]  # bicycle, bus, car, motorcycle, pedestrian, truck
root = Path(sys.argv[1])    # reports/prosdocc
out = Path(sys.argv[2])

infos = sorted(pickle.load(open(root / 'downloaded/metadata/infraocc_infos_val.pkl', 'rb'))['infos'],
               key=lambda x: x['timestamp'])
valid = set(json.loads((root / 'downloaded/metadata/prosd_camera_valid_indices.json').read_text())['valid_indices'])
rows = []
for idx, info in enumerate(infos):
    if idx not in valid:
        continue
    with np.load(Path(info['occ_path']) / 'labels.npz') as f:
        gt = f['semantics']
    counts = np.bincount(gt.ravel(), minlength=256)
    rows.append(dict(idx=idx, scene=Path(info['occ_path']).parent.name.rsplit('_sub', 1)[0], dyn=int(counts[DYN].sum()),
                     per_class={c: int(counts[c]) for c in DYN},
                     occ_path=info['occ_path'], cam_front=info['cams']['CAM_FRONT']['data_path'],
                     values=sorted(int(v) for v in np.nonzero(counts)[0])))
rows.sort(key=lambda r: -r['dyn'])
picked, scenes = [], set()
for r in rows:
    if r['scene'] in scenes:
        continue
    picked.append(r)
    scenes.add(r['scene'])
    if len(picked) == 8:
        break
out.write_text(json.dumps(dict(rule='most GT dynamic voxels, one per scene, camera-valid frames',
                               frames=len(rows), picked=picked), indent=1))
for r in picked:
    print(r['idx'], r['dyn'], r['per_class'], r['values'], r['cam_front'])
