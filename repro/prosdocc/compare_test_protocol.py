"""Score ProSD-Occ (author checkpoints) and the local SurroundOcc run on the same
InfraOcc *test* frames with one metric definition (recompute.metrics).

Run from the repro worktree with an env that has numpy:
  python -I repro/prosdocc/compare_test_protocol.py <InfraOcc_ root> <out.json>
Reads only; writes the JSON report.
"""
import json
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repro.prosdocc.recompute import metrics  # noqa: E402

DYN = [2, 3, 4, 6, 7, 10]
old, out = Path(sys.argv[1]), Path(sys.argv[2])
rep = Path('reports/prosdocc')
infos = sorted(pickle.load(open(rep / 'downloaded/metadata/infraocc_infos_val.pkl', 'rb'))['infos'],
               key=lambda x: x['timestamp'])
tok2idx = {inf['token']: i for i, inf in enumerate(infos)}
cam_valid = set(json.loads((rep / 'downloaded/metadata/prosd_camera_valid_indices.json').read_text())['valid_indices'])

sdir = old / 'work_dirs/surroundocc_full_infraocc/test_predictions'
surround_files = {p.stem: p for p in sdir.glob('*.npz')}
baseline = json.loads((old / 'reports/four_baselines/manifest.json').read_text())
skipped_by_baselines = set()
for name in ('bevfusion_full_infraocc', 'bevdet_full_infraocc'):
    d = json.loads(next((old / 'work_dirs' / name).glob('test_metrics*.json')).read_text())
    skipped_by_baselines |= {s['token'] for s in d['skipped_frames']}
zero_byte_test = {infos[i]['token'] for i in range(len(infos)) if i not in cam_valid}
test_tokens = set(surround_files) | (skipped_by_baselines & set(tok2idx))
assert set(surround_files) <= set(tok2idx), 'SurroundOcc token missing from infos'
common = sorted(t for t in test_tokens if t in surround_files and t not in skipped_by_baselines
                and tok2idx[t] in cam_valid)
want = {tok2idx[t] for t in test_tokens}


def take(items, keep):
    got = {}
    for item in items:
        idx, arr = item['index'], item['occ_results']
        idxs = [idx] if np.isscalar(idx) else list(idx)
        arrs = [arr] if isinstance(arr, np.ndarray) and arr.ndim == 3 else list(arr)
        for i, a in zip(idxs, arrs):
            if int(i) in keep:
                got[int(i)] = np.asarray(a, dtype=np.uint8)
    return got


preds = {}
for m in ('c', 'l', 'm'):
    with open(rep / f'downloaded/evaluation/{m}/author/results.pkl', 'rb') as f:
        preds[m] = take(pickle.load(f), want)
with tarfile.open(rep / 'verification_export/export_verify/c__plain.tar.gz', 'r|gz') as tar:
    for info in tar:
        if info.name.endswith('results.pkl'):
            preds['plain'] = take(pickle.load(tar.extractfile(info)), want)
            break

# Find the SurroundOcc axis order by matching its saved target to our GT.
first = common[0]
with np.load(Path(infos[tok2idx[first]]['occ_path']) / 'labels.npz') as f:
    g0 = f['semantics']
t0 = np.load(surround_files[first])['target']
perm = next(p for p in [(2, 1, 0), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (0, 1, 2)]
            if t0.transpose(p).shape == g0.shape and np.array_equal(t0.transpose(p), g0))

names = ('surroundocc', 'c', 'l', 'm', 'plain')
cms = {n: np.zeros((18, 18), np.int64) for n in names}
cm_surround_full = np.zeros((18, 18), np.int64)
gt_mismatch, dyn_counts = 0, {}
for tok in sorted(test_tokens):
    i = tok2idx[tok]
    with np.load(Path(infos[i]['occ_path']) / 'labels.npz') as f:
        gt = f['semantics'].astype(np.int64)
    dyn_counts[tok] = int(np.isin(gt, DYN).sum())
    if tok in surround_files:
        z = np.load(surround_files[tok])
        sp = z['prediction'].transpose(perm).astype(np.int64)
        gt_mismatch += int(not np.array_equal(z['target'].transpose(perm), gt))
        cm_surround_full += np.bincount(18 * gt.ravel() + sp.ravel(), minlength=324).reshape(18, 18)
    if tok not in common:
        continue
    cms['surroundocc'] += np.bincount(18 * gt.ravel() + sp.ravel(), minlength=324).reshape(18, 18)
    for n in ('c', 'l', 'm', 'plain'):
        cms[n] += np.bincount(18 * gt.ravel() + preds[n][i].astype(np.int64).ravel(), minlength=324).reshape(18, 18)

scene = {t: Path(infos[tok2idx[t]]['occ_path']).parent.name.rsplit('_sub', 1)[0] for t in common}
picked, seen = [], set()
for t in sorted(common, key=lambda t: -dyn_counts[t]):
    if scene[t] not in seen:
        picked.append(dict(token=t, idx=tok2idx[t], dyn=dyn_counts[t], sequence=scene[t]))
        seen.add(scene[t])
    if len(picked) == 4:
        break

report = dict(
    note='Same metric definition (recompute.metrics) on InfraOcc test frames; GT = labels.npz',
    test_frames=len(test_tokens), common_frames=len(common),
    excluded=dict(baseline_skipped=sorted(skipped_by_baselines), camera_invalid_in_test=sorted(zero_byte_test & test_tokens)),
    surroundocc_axis_perm=list(perm), surroundocc_target_mismatches=gt_mismatch,
    surroundocc_own_1252=metrics(cm_surround_full),
    common={n: metrics(cms[n]) for n in names},
    baseline_reported={r['name']: {k: r['metrics'][k] for k in ('frames', 'gIoU', 'mIoUall', 'mIoUdyn', 'mIoUsta', 'per_class')}
                       for r in baseline['results']},
    baseline_sample_tokens={s['index']: s['token'] for s in baseline['samples']},
    picked_by_dynamic_voxels=picked)
out.write_text(json.dumps(report, indent=1))
for n in names:
    c = report['common'][n]
    print(n, {k: round(c[k], 2) for k in ('gIoU', 'mIoUall', 'mIoUdyn', 'mIoUsta')})
print('surround own 1252', {k: round(report['surroundocc_own_1252'][k], 2) for k in ('gIoU', 'mIoUall', 'mIoUdyn', 'mIoUsta')})
print('frames', len(test_tokens), len(common), 'perm', perm, 'gt mismatches', gt_mismatch)
print('excluded', report['excluded'])
print('picked', [(p['idx'], p['dyn'], p['sequence']) for p in picked])
