"""Compare checkpoint-only measurements with the paper (2608.30657v1) tables.

Reads locally downloaded metric files and prints/writes one comparison report.
Paper numbers are transcribed from Tables 2, 3, 10, 11 and 12.
"""
import json
from pathlib import Path

ROOT = Path('reports/prosdocc')
COLS = ['gIoU', 'mIoUall', 'mIoUdyn', 'mIoUsta']
PAPER_T2 = {'c': [89.08, 60.08, 28.97, 83.42], 'l': [90.86, 63.66, 33.87, 85.99],
            'm': [91.78, 65.87, 37.92, 86.82]}
PAPER_T3_PLAIN = [78.54, 50.71, 23.48, 71.14]
PAPER_T10 = {'c_prosd': (57.65, 72.06), 'l_prosd': (30.24, 109.55), 'm_prosd': (87.02, 164.42)}
PAPER_T11 = {'c': [29.66, 31.90, 8.24], 'l': [35.36, 34.08, 21.22], 'm': [37.58, 39.60, 23.28]}
PAPER_T12 = {  # mIoUdyn at clean, 0.4, 0.8, 1.2 (m / deg)
    ('plain', 'tx'): [23.48, 23.35, 22.36, 21.64], ('c', 'tx'): [28.97, 28.32, 27.80, 26.95],
    ('l', 'tx'): [33.87, 31.05, 27.70, 29.34], ('m', 'tx'): [37.92, 36.42, 33.51, 33.91],
    ('plain', 'yawp'): [23.48, 22.79, 21.93, 21.60], ('c', 'yawp'): [28.97, 27.77, 26.55, 26.08],
    ('l', 'yawp'): [33.87, 32.43, 32.27, 25.92], ('m', 'yawp'): [37.92, 36.20, 34.40, 28.85]}


TOL = 0.05  # pp; cells beyond this are listed individually


def flag(outliers, name, got, ref, labels):
    for g, r, lab in zip(got or [], ref, labels):
        if g is not None and abs(g - r) > TOL:
            outliers.append(f'{name} [{lab}]: measured {g:.2f}, paper {r:.2f} ({g - r:+.2f} pp)')


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def row(name, got, ref, frames=None):
    if got is None:
        return f'| {name} | missing | ' + ' | '.join(f'{r:.2f}' for r in ref) + ' | – | – |', None
    diff = max(abs(g - r) for g, r in zip(got, ref))
    return (f'| {name} | ' + ' / '.join(f'{g:.2f}' for g in got) + ' | '
            + ' / '.join(f'{r:.2f}' for r in ref) + f' | {diff:.3f} | {frames or ""} |'), diff


def main():
    lines, worst, outliers = ['# Checkpoint-only verification vs paper', ''], {}, []
    lines += ['## Table 2 (ProSD-Occ) and Table 3 (Plain(C)) — gIoU / All / Dyn / Sta', '',
              '| Model | measured | paper | max abs diff (pp) | frames |', '|---|---|---|---|---|']
    for t in 'clm':
        d = load(ROOT / f'downloaded/evaluation/{t}/author/locally_recomputed.json')
        got = None if d is None else [d[c] for c in COLS]
        text, diff = row(f'ProSD-Occ ({t.upper()})', got, PAPER_T2[t], d and f"{d['frames']}/{d['dataset_total']}")
        lines.append(text); worst[f't2_{t}'] = diff
        flag(outliers, f'Table 2 ProSD-Occ ({t.upper()})', got, PAPER_T2[t], COLS)
    d = load(ROOT / 'verify/c-plain_metrics.json')
    got = None if d is None else [d[c] for c in COLS]
    text, diff = row('Plain (C)', got, PAPER_T3_PLAIN, d and f"{d['frames']}/{d['dataset_total']}")
    lines.append(text); worst['t3_plain'] = diff
    flag(outliers, 'Table 3 Plain (C)', got, PAPER_T3_PLAIN, COLS)

    lines += ['', '## Table 11 — mIoUdyn by BEV distance from grid origin (0–20 / 20–40 / 40–60 m)', '',
              '| Model | measured | paper | max abs diff (pp) | frames |', '|---|---|---|---|---|']
    for t in 'clm':
        d = load(ROOT / f'table11/{t}.json')
        got = None if d is None else d['mIoUdyn']['grid_center']
        text, diff = row(f'ProSD-Occ ({t.upper()})', got, PAPER_T11[t], d and d['frames'])
        lines.append(text); worst[f't11_{t}'] = diff
        flag(outliers, f'Table 11 ProSD-Occ ({t.upper()})', got, PAPER_T11[t], ['0-20m', '20-40m', '40-60m'])

    lines += ['', '## Table 12 — mIoUdyn under re-anchoring (clean / 0.4 / 0.8 / 1.2)', '',
              'Translation along +x (m); rotation +yaw (deg). Clean column = unperturbed evaluation.', '',
              '| Model | perturbation | measured | paper | max abs diff (pp) | frames |', '|---|---|---|---|---|---|']
    for (model, kind), ref in PAPER_T12.items():
        track, prefix = ('c', 'plain_') if model == 'plain' else (model, '')
        clean = load(ROOT / ('verify/c-plain_metrics.json' if model == 'plain'
                             else f'downloaded/evaluation/{model}/author/locally_recomputed.json'))
        got, frames = [None if clean is None else clean['mIoUdyn']], set()
        if clean: frames.add(clean['frames'])
        for v in ('0.4', '0.8', '1.2'):
            d = load(ROOT / f'verify/{track}-{prefix}reanchor_{kind}{v}_metrics.json')
            got.append(None if d is None else d['mIoUdyn'])
            if d: frames.add(d['frames'])
        label = 'Plain (C)' if model == 'plain' else f'ProSD-Occ ({model.upper()})'
        pert = 'translation x' if kind == 'tx' else 'rotation +yaw'
        if any(g is None for g in got):
            lines.append(f'| {label} | {pert} | ' + ' / '.join('–' if g is None else f'{g:.2f}' for g in got)
                         + ' | ' + ' / '.join(f'{r:.2f}' for r in ref) + ' | incomplete | |')
            worst[f't12_{model}_{kind}'] = None
            continue
        diff = max(abs(g - r) for g, r in zip(got, ref))
        lines.append(f'| {label} | {pert} | ' + ' / '.join(f'{g:.2f}' for g in got) + ' | '
                     + ' / '.join(f'{r:.2f}' for r in ref) + f' | {diff:.3f} | {"/".join(map(str, sorted(frames)))} |')
        worst[f't12_{model}_{kind}'] = diff
        flag(outliers, f'Table 12 {label} {pert}', got, ref, ['clean', '0.4', '0.8', '1.2'])

    lines += ['', f'## Cells differing from the paper by more than {TOL} pp', '']
    lines += [f'- {o}' for o in outliers] or ['- none']
    worst['outliers'] = outliers

    lines += ['', '## Table 10 — parameters and batch-1 latency', '',
              'Paper latency: single RTX 4090. Ours: single RTX 3080 (reference only, not comparable).', '',
              '| Model | params measured (M) | params paper (M) | latency ours mean/median (ms) | latency paper (ms) |',
              '|---|---|---|---|---|']
    for key in ('c_prosd', 'l_prosd', 'm_prosd', 'c_plain'):
        t, v = key.split('_')
        d = load(ROOT / f'verify/{t}-{v}-latency.json')
        ref = PAPER_T10.get(key, ('–', '–'))
        params = '–' if d is None else f"{d['params_M']:.2f}"
        lat = '–' if d is None else f"{d['latency_ms_mean']:.1f} / {d['latency_ms_median']:.1f} ({d['gpu']})"
        lines.append(f'| {key} | {params} | {ref[0]} | {lat} | {ref[1]} |')

    report = '\n'.join(lines) + '\n'
    (ROOT / 'verify').mkdir(parents=True, exist_ok=True)
    (ROOT / 'verify/summary.md').write_text(report)
    (ROOT / 'verify/summary.json').write_text(json.dumps(worst, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
