#!/usr/bin/env python3
import argparse
import os
import pickle

import numpy as np


DEFAULT_OCC_CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free'
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Stat occupancy class distribution and suggested class_weights.')
    parser.add_argument(
        '--pkl_path',
        type=str,
        required=True,
        help='Path to infos pkl, e.g. data/infraocc/infraocc_infos_train.pkl')
    parser.add_argument(
        '--num_classes',
        type=int,
        default=18,
        help='Number of occupancy classes in semantics labels.')
    parser.add_argument(
        '--class_names',
        type=str,
        nargs='*',
        default=DEFAULT_OCC_CLASS_NAMES,
        help='Class names ordered by class id.')
    parser.add_argument(
        '--labels_name',
        type=str,
        default='labels.npz',
        help='Occupancy label file name under each occ_path.')
    parser.add_argument(
        '--weight_method',
        type=str,
        default='enet',
        choices=['enet', 'inv', 'sqrt_inv', 'freq'],
        help='How to compute suggested class_weights.')
    parser.add_argument(
        '--enet_c',
        type=float,
        default=1.2,
        help='Constant c in ENet weighting: w=1/log(c+freq).')
    parser.add_argument(
        '--drop_zero_classes',
        action='store_true',
        help='Only output classes with non-zero count.')
    parser.add_argument(
        '--ignore_class_names',
        type=str,
        nargs='*',
        default=[],
        help='Class names to keep in statistics but zero out in suggested class_weights.')
    parser.add_argument(
        '--ignore_class_indices',
        type=int,
        nargs='*',
        default=[],
        help='Class indices to keep in statistics but zero out in suggested class_weights.')
    return parser.parse_args()


def load_infos(pkl_path):
    with open(pkl_path, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        if 'infos' in obj:
            return obj['infos']
        if 'data_list' in obj:
            return obj['data_list']
    if isinstance(obj, list):
        return obj
    raise ValueError(f'Unsupported pkl format: {type(obj)}')


def compute_weights(freq, method='enet', enet_c=1.2):
    eps = 1e-12
    if method == 'freq':
        w = freq.copy()
    elif method == 'inv':
        w = 1.0 / np.maximum(freq, eps)
    elif method == 'sqrt_inv':
        w = 1.0 / np.sqrt(np.maximum(freq, eps))
    elif method == 'enet':
        w = 1.0 / np.log(enet_c + np.maximum(freq, 0.0))
    else:
        raise ValueError(f'Unknown method: {method}')
    w = w / np.sum(w)
    return w


def resolve_ignore_indices(class_names,
                           num_classes,
                           ignore_class_names=None,
                           ignore_class_indices=None):
    ignore_indices = set(int(idx) for idx in (ignore_class_indices or []))
    ignore_class_names = list(ignore_class_names or [])

    unknown_names = [name for name in ignore_class_names if name not in class_names]
    if unknown_names:
        raise ValueError(
            f'Unknown ignored classes: {unknown_names}. '
            f'Available classes: {class_names}')

    for class_name in ignore_class_names:
        ignore_indices.add(class_names.index(class_name))

    return tuple(sorted(idx for idx in ignore_indices if 0 <= idx < num_classes))


def zero_ignored_weights(weights, ignore_indices):
    weights = weights.copy()
    if not ignore_indices:
        return weights
    weights[list(ignore_indices)] = 0.0
    denom = np.sum(weights)
    if denom <= 0:
        raise ValueError('All class weights were removed after applying ignored classes.')
    return weights / denom


def main():
    args = parse_args()
    infos = load_infos(args.pkl_path)
    ignore_indices = resolve_ignore_indices(
        args.class_names,
        args.num_classes,
        ignore_class_names=args.ignore_class_names,
        ignore_class_indices=args.ignore_class_indices)

    counts = np.zeros(args.num_classes, dtype=np.int64)
    for i, info in enumerate(infos):
        occ_path = info.get('occ_path', None)
        if occ_path is None:
            raise KeyError(f'No occ_path in infos[{i}]')
        label_path = os.path.join(occ_path, args.labels_name)
        semantics = np.load(label_path)['semantics']
        binc = np.bincount(semantics.reshape(-1), minlength=args.num_classes)
        counts += binc[:args.num_classes]
        if (i + 1) % 500 == 0:
            print(f'processed {i + 1}/{len(infos)}')

    freq = counts / np.sum(counts)
    weights = compute_weights(freq, method=args.weight_method, enet_c=args.enet_c)
    weights = zero_ignored_weights(weights, ignore_indices)

    keep_ids = np.arange(args.num_classes)
    if args.drop_zero_classes:
        keep_ids = np.where(counts > 0)[0]

    print('\n=== Class Distribution ===')
    for cid in range(args.num_classes):
        name = args.class_names[cid] if cid < len(args.class_names) else f'class_{cid}'
        ignore_suffix = '  [ignored in class_weights]' if cid in ignore_indices else ''
        print(
            f'{cid:2d} {name:22s} count={counts[cid]:12d}  '
            f'freq={freq[cid]*100:10.6f}%{ignore_suffix}')

    print('\n=== Suggested config snippet ===')
    if ignore_indices:
        print('miou_ignore_class_names = [')
        for cid in ignore_indices:
            name = args.class_names[cid] if cid < len(args.class_names) else f'class_{cid}'
            print(f"    '{name}',")
        print(']')
    print('occ_class_names = [')
    for cid in keep_ids:
        name = args.class_names[cid] if cid < len(args.class_names) else f'class_{cid}'
        print(f"    '{name}',")
    print(']')

    if len(keep_ids) != args.num_classes:
        print(f'occ_label_mapping = dict(kept_labels={keep_ids.tolist()}, ignore_label=255)')

    kept_weights = weights[keep_ids]
    kept_weights = kept_weights / np.sum(kept_weights)
    print('class_weights = [')
    for w in kept_weights:
        print(f'    {float(w):.8f},')
    print(']')


if __name__ == '__main__':
    main()
