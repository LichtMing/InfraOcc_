"""Qualitative figures from author-checkpoint predictions vs GT (no text in images).

Usage (from the repro worktree): python -I render.py <reports/prosdocc> <out_dir> <picked.json>
"""
import json
import pickle
import sys
import tarfile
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

root, out = Path(sys.argv[1]), Path(sys.argv[2])
picked = json.loads(Path(sys.argv[3]).read_text())['picked']
WANT = [picked[0]['idx'], picked[1]['idx']]
out.mkdir(parents=True, exist_ok=True)
infos = sorted(pickle.load(open(root / 'downloaded/metadata/infraocc_infos_val.pkl', 'rb'))['infos'],
               key=lambda x: x['timestamp'])


def take(items, want):
    got = {}
    for item in items:
        idx, arr = item['index'], item['occ_results']
        idxs = [idx] if np.isscalar(idx) else list(idx)
        arrs = [arr] if isinstance(arr, np.ndarray) and arr.ndim == 3 else list(arr)
        for i, a in zip(idxs, arrs):
            if int(i) in want:
                got[int(i)] = np.asarray(a).astype(np.uint8)
    return got


cache = out / 'preds.npz'
if cache.exists():
    z = np.load(cache)
    preds = {m: {i: z[f'{m}_{i}'] for i in WANT} for m in ('c', 'l', 'm', 'plain')}
else:
    preds = {}
    for m in ('c', 'l', 'm'):
        with open(root / f'downloaded/evaluation/{m}/author/results.pkl', 'rb') as f:
            preds[m] = take(pickle.load(f), set(WANT))
        print('loaded', m, sorted(preds[m]), flush=True)
    with tarfile.open(root / 'verification_export/export_verify/c__plain.tar.gz', 'r|gz') as tar:
        for info in tar:
            if info.name.endswith('results.pkl'):
                preds['plain'] = take(pickle.load(tar.extractfile(info)), set(WANT))
                break
    print('loaded plain', sorted(preds['plain']), flush=True)
    np.savez_compressed(cache, **{f'{m}_{i}': preds[m][i] for m in preds for i in WANT})

gts = {}
for i in WANT:
    with np.load(Path(infos[i]['occ_path']) / 'labels.npz') as f:
        gts[i] = f['semantics'].astype(np.uint8)


def top_class(sem):
    occ = sem != FREE
    k = 15 - np.argmax(occ[..., ::-1], axis=2)
    top = np.take_along_axis(sem, k[..., None], axis=2)[..., 0]
    return np.where(occ.any(2), top, FREE)


def crop_box(gt, size):
    xs, ys, _ = np.nonzero(np.isin(gt, DYN))
    cx, cy = int(np.median(xs)), int(np.median(ys))
    x0 = int(np.clip(cx - size // 2, 0, 320 - size))
    y0 = int(np.clip(cy - size // 2, 0, 320 - size))
    return x0, y0


def to_img(rgb_xy):
    """[x, y, 3] -> image with +x to the right and +y up."""
    return Image.fromarray(np.ascontiguousarray(rgb_xy.transpose(1, 0, 2)[::-1]))


def bev(sem, box, size, px):
    x0, y0 = box
    top = top_class(sem)[x0:x0 + size, y0:y0 + size]
    return to_img(PALETTE[top]).resize((px, px), Image.NEAREST)


def dyn_stats(gt, pred):
    g, p = np.isin(gt, DYN), np.isin(pred, DYN)
    tp = int((g & (gt == pred)).sum())
    fn = int((g & (gt != pred)).sum())
    fp = int((p & (gt != pred)).sum())
    return dict(tp=tp, fn=fn, fp=fp, iou=round(100 * tp / max(tp + fn + fp, 1), 2))


def error_map(gt, pred, box, size, px):
    x0, y0 = box
    g, p = np.isin(gt, DYN), np.isin(pred, DYN)
    tp = (g & (gt == pred)).any(2)
    fn = (g & (gt != pred)).any(2) & ~tp
    fp = (p & ~g).any(2) & ~tp & ~fn
    top = top_class(gt)
    rgb = np.empty(top.shape + (3,), np.uint8)
    rgb[:] = BG
    rgb[top != FREE] = (226, 223, 214)                       # static context
    rgb[np.isin(top, [15, 16, 1])] = (196, 191, 180)          # buildings / vegetation / barrier
    rgb[tp] = (79, 88, 104)                                    # correct dynamic
    rgb[fn] = (235, 104, 52)                                   # missed / wrong class
    rgb[fp] = (42, 120, 214)                                   # false alarm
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
    W = int(2 * size * cx) + 8
    H = int(2 * size * cy + 16 * cz) + 8
    img = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(img)
    ox, oy = size * cx + 4, 16 * cz + 4

    def P(x, y, z):
        return (ox + (x - y) * cx, oy + (x + y) * cy - z * cz)

    for x, y, z in zip(xs, ys, zs):
        col = PALETTE[v[x, y, z]].astype(float)
        top = [P(x, y, z + 1), P(x + 1, y, z + 1), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)]
        fx = [P(x + 1, y, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x + 1, y, z + 1)]
        fy = [P(x, y + 1, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)]
        d.polygon(fx, fill=tuple((col * 0.78).astype(int)))
        d.polygon(fy, fill=tuple((col * 0.62).astype(int)))
        d.polygon(top, fill=tuple(col.astype(int)))
    return img.resize((W // ss, H // ss), Image.LANCZOS)


report = dict(rule=json.loads(Path(sys.argv[3]).read_text())['rule'], frames={})
SIZE, PX = 200, 512
for i in WANT:
    gt, box = gts[i], crop_box(gts[i], SIZE)
    cam = Image.open(infos[i]['cams']['CAM_FRONT']['data_path']).convert('RGB')
    report['frames'][i] = dict(box=box, cam=infos[i]['cams']['CAM_FRONT']['data_path'], cam_size=cam.size,
                               stats={m: dyn_stats(gt, preds[m][i]) for m in ('plain', 'c', 'l', 'm')})
    cam_h = PX
    cam_w = int(round(cam.size[0] * cam_h / cam.size[1]))
    panels = [cam.resize((cam_w, cam_h), Image.LANCZOS), bev(gt, box, SIZE, PX)] + \
             [bev(preds[m][i], box, SIZE, PX) for m in ('c', 'l', 'm')]
    gap = 32
    row = Image.new('RGB', (sum(p.size[0] for p in panels) + gap * 4, PX), (247, 246, 242))
    x = 0
    for p in panels:
        row.paste(p, (x, 0))
        x += p.size[0] + gap
    row.save(out / f'bev_{i}.png', optimize=True)
    err = [error_map(gt, gt, box, SIZE, 600), error_map(gt, preds['plain'][i], box, SIZE, 600),
           error_map(gt, preds['c'][i], box, SIZE, 600)]
    gt_dyn = bev(np.where(np.isin(gt, DYN + [11, 13, 14, 15, 16, 1, 0, 8]), gt, FREE).astype(np.uint8), box, SIZE, 600)
    err[0] = gt_dyn
    row = Image.new('RGB', (600 * 3 + gap * 2, 600), (238, 236, 229))
    for k, p in enumerate(err):
        row.paste(p, (k * (600 + gap), 0))
    row.save(out / f'err_{i}.png', optimize=True)
    print('frame', i, report['frames'][i], flush=True)

i = WANT[0]
box3 = crop_box(gts[i], 160)
for name, sem in (('gt', gts[i]), ('m', preds['m'][i]), ('c', preds['c'][i])):
    iso(sem, box3, 160).save(out / f'iso_{name}_{i}.png', optimize=True)
report['iso'] = dict(frame=i, box=box3, size=160)
(out / 'report.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report['iso']))
