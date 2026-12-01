"""Same-frame qualitative comparison of all local baselines, SurroundOcc and ProSD-Occ.

Run from the repro worktree:
  python -I repro/prosdocc/compare_render.py <InfraOcc_ root> <out_dir>
Uses the BEV / iso / error renderers of qual_render.py (copied, no text in images).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DYN = [2, 3, 4, 6, 7, 10]
FREE = 17
PALETTE = np.array([
    (0, 0, 0), (255, 120, 50), (255, 192, 203), (255, 255, 0), (0, 150, 245), (0, 255, 255),
    (200, 180, 0), (255, 0, 0), (255, 240, 150), (135, 60, 0), (160, 32, 240), (255, 0, 255),
    (139, 137, 137), (75, 0, 75), (150, 240, 80), (170, 170, 195), (0, 175, 0), (251, 250, 247),
], dtype=np.uint8)
BG = (251, 250, 247)
old, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rep = Path('reports/prosdocc')
infos = sorted(pickle.load(open(rep / 'downloaded/metadata/infraocc_infos_val.pkl', 'rb'))['infos'],
               key=lambda x: x['timestamp'])
tok2idx = {inf['token']: i for i, inf in enumerate(infos)}
manifest = json.loads((old / 'reports/four_baselines/manifest.json').read_text())
BASE = [('pointpillars', 'PointPillars'), ('voxelnet', 'VoxelNet'), ('bevdet', 'BEVDet-Occ'), ('bevfusion', 'BEVFusion')]
sample_tokens = {s['index']: s['token'] for s in manifest['samples']}
FOCUS = 1361


def gt_of(i):
    with np.load(Path(infos[i]['occ_path']) / 'labels.npz') as f:
        return f['semantics'].astype(np.uint8)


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


def geo_iou(gt, pred):
    g, p = gt != FREE, pred != FREE
    return (g & p).sum() / max((g | p).sum(), 1)


def dyn_iou(gt, pred):
    g, p = np.isin(gt, DYN), np.isin(pred, DYN)
    tp = int((g & (gt == pred)).sum())
    fn = int((g & (gt != pred)).sum())
    fp = int((p & (gt != pred)).sum())
    return round(100 * tp / max(tp + fn + fp, 1), 1)


def top_class(sem):
    occ = sem != FREE
    k = 15 - np.argmax(occ[..., ::-1], axis=2)
    top = np.take_along_axis(sem, k[..., None], axis=2)[..., 0]
    return np.where(occ.any(2), top, FREE)


def crop_box(gt, size):
    xs, ys, _ = np.nonzero(np.isin(gt, DYN))
    cx, cy = int(np.median(xs)), int(np.median(ys))
    return int(np.clip(cx - size // 2, 0, 320 - size)), int(np.clip(cy - size // 2, 0, 320 - size))


def to_img(rgb_xy):
    return Image.fromarray(np.ascontiguousarray(rgb_xy.transpose(1, 0, 2)[::-1]))


def bev(sem, box, size, px):
    x0, y0 = box
    return to_img(PALETTE[top_class(sem)[x0:x0 + size, y0:y0 + size]]).resize((px, px), Image.NEAREST)


def error_map(gt, pred, box, size, px):
    x0, y0 = box
    g, p = np.isin(gt, DYN), np.isin(pred, DYN)
    tp = (g & (gt == pred)).any(2)
    fn = (g & (gt != pred)).any(2) & ~tp
    fp = (p & ~g).any(2) & ~tp & ~fn
    top = top_class(gt)
    rgb = np.empty(top.shape + (3,), np.uint8)
    rgb[:] = BG
    rgb[top != FREE] = (226, 223, 214)
    rgb[np.isin(top, [15, 16, 1])] = (196, 191, 180)
    rgb[tp] = (79, 88, 104)
    rgb[fn] = (235, 104, 52)
    rgb[fp] = (42, 120, 214)
    return to_img(rgb[x0:x0 + size, y0:y0 + size]).resize((px, px), Image.NEAREST)


def iso(sem, box, size, s=4.0, ss=2):
    x0, y0 = box
    v = sem[x0:x0 + size, y0:y0 + size, :]
    occ = v != FREE
    pad = np.pad(occ, ((0, 1), (0, 1), (0, 1)))
    exposed = occ & (~pad[1:, :-1, :-1] | ~pad[:-1, 1:, :-1] | ~pad[:-1, :-1, 1:])
    xs, ys, zs = np.nonzero(exposed)
    order = np.lexsort((zs, xs + ys))
    xs, ys, zs = xs[order], ys[order], zs[order]
    s *= ss
    cx, cy, cz = s * 0.866, s * 0.5, s
    W, H = int(2 * size * cx) + 8, int(2 * size * cy + 16 * cz) + 8
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    ox, oy = size * cx + 4, 16 * cz + 4

    def P(x, y, z):
        return (ox + (x - y) * cx, oy + (x + y) * cy - z * cz)

    for x, y, z in zip(xs, ys, zs):
        col = PALETTE[v[x, y, z]].astype(float)
        d.polygon([P(x + 1, y, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x + 1, y, z + 1)],
                  fill=tuple((col * 0.78).astype(int)))
        d.polygon([P(x, y + 1, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)],
                  fill=tuple((col * 0.62).astype(int)))
        d.polygon([P(x, y, z + 1), P(x + 1, y, z + 1), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)],
                  fill=tuple(col.astype(int)))
    return img.resize((W // ss, H // ss), Image.LANCZOS)


def surround(tok):
    return np.load(old / f'work_dirs/surroundocc_full_infraocc/test_predictions/{tok}.npz')['prediction'].transpose(2, 1, 0)


frames = {k: tok2idx[t] for k, t in sample_tokens.items()}
keep = set(frames.values()) | {FOCUS}
prosd = {}
for m in ('c', 'l', 'm'):
    with open(rep / f'downloaded/evaluation/{m}/author/results.pkl', 'rb') as f:
        prosd[m] = take(pickle.load(f), keep)

report = dict(frames={})
for k, i in frames.items():
    tok, gt = infos[i]['token'], gt_of(i)
    preds = {}
    for key, _ in BASE:
        raw = np.load(old / f'reports/four_baselines/predictions/{key}_{k:04d}.npz')
        assert str(raw['token']) == tok
        a = raw['prediction'].astype(np.uint8)
        preds[key] = max((a, a.transpose(1, 0, 2)), key=lambda x: geo_iou(gt, x))
        report.setdefault('baseline_transposed', {})[key] = bool(preds[key] is not a)
    preds['surroundocc'] = surround(tok)
    for m in ('c', 'l', 'm'):
        preds[f'prosd_{m}'] = prosd[m][i]
    report['frames'][k] = dict(idx=i, token=tok, gt_dyn_voxels=int(np.isin(gt, DYN).sum()),
                               dyn_iou={n: dyn_iou(gt, p) for n, p in preds.items()},
                               geo_iou={n: round(100 * float(geo_iou(gt, p)), 1) for n, p in preds.items()})
    box = crop_box(gt, 200)
    cam = Image.open(infos[i]['cams']['CAM_FRONT']['data_path']).convert('RGB')
    px, gap = 512, 28
    cam = cam.resize((int(round(cam.size[0] * px / cam.size[1])), px), Image.LANCZOS)
    row1 = [cam, bev(gt, box, 200, px)] + [bev(preds[key], box, 200, px) for key, _ in BASE]
    row2 = [bev(preds[n], box, 200, px) for n in ('surroundocc', 'prosd_c', 'prosd_l', 'prosd_m')]
    for name, row in (('row1', row1), ('row2', row2)):
        canvas = Image.new('RGB', (sum(p.size[0] for p in row) + gap * (len(row) - 1), px), (247, 246, 242))
        x = 0
        for p in row:
            canvas.paste(p, (x, 0))
            x += p.size[0] + gap
        canvas.save(out / f'all_{k:04d}_{name}.png', optimize=True)

gt = gt_of(FOCUS)
s_pred = surround(infos[FOCUS]['token'])
box3, box2 = crop_box(gt, 160), crop_box(gt, 200)
iso(s_pred, box3, 160).save(out / f'iso_surroundocc_{FOCUS}.png', optimize=True)
err = [bev(gt, box2, 200, 600), error_map(gt, s_pred, box2, 200, 600), error_map(gt, prosd['c'][FOCUS], box2, 200, 600)]
canvas = Image.new('RGB', (600 * 3 + 32 * 2, 600), (247, 246, 242))
for n, p in enumerate(err):
    canvas.paste(p, (n * 632, 0))
canvas.save(out / f'err_surround_vs_prosd_{FOCUS}.png', optimize=True)
g = np.isin(gt, DYN)
stats = {}
for n, p in (('surroundocc', s_pred), ('prosd_c', prosd['c'][FOCUS]), ('prosd_m', prosd['m'][FOCUS])):
    pd_ = np.isin(p, DYN)
    stats[n] = dict(tp=int((g & (gt == p)).sum()), fn=int((g & (gt != p)).sum()),
                    fp=int((pd_ & (gt != p)).sum()), dyn_iou=dyn_iou(gt, p))
report['focus'] = dict(idx=FOCUS, iso_box=box3, bev_box=box2, stats=stats)
(out / 'report.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1)[:3000])
