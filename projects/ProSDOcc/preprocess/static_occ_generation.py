#!/usr/bin/env python3
import argparse
import os
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
from pyquaternion import Quaternion


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_PKL_PATH = str(REPO_ROOT / 'data' / 'infraocc' / 'infraocc_infos_train.pkl')
DEFAULT_OUTPUT_PATH = str(SCRIPT_DIR / 'stat_occ_sparse.npz')
DEFAULT_DENSE_OUTPUT_PATH = str(SCRIPT_DIR / 'stat_occ_dense.npz')
DEFAULT_POINT_CLOUD_RANGE = [-64.0, -64.0, -4.8, 64.0, 64.0, 1.6]
DEFAULT_VOXEL_SIZE = [0.4, 0.4, 0.4]
DEFAULT_OCC_CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free'
]
DEFAULT_DYNAMIC_CLASS_NAMES = [
    'bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle',
    'pedestrian', 'traffic_cone', 'trailer', 'truck'
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Accumulate train lidar into a sparse static occupancy prior and build a dense filled prior.')
    parser.add_argument(
        '--pkl-path',
        type=str,
        default=DEFAULT_PKL_PATH,
        help='Path to the train infos pkl.')
    parser.add_argument(
        '--output',
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help='Output .npz path for the sparse prior.')
    parser.add_argument(
        '--dense-output',
        type=str,
        default=DEFAULT_DENSE_OUTPUT_PATH,
        help='Output .npz path for the dense prior.')
    parser.add_argument(
        '--coord-frame',
        type=str,
        default='ego',
        choices=['lidar', 'ego', 'global'],
        help='Coordinate frame used for accumulation. For InfraOcc labels, ego matches the GT grid.')
    parser.add_argument(
        '--point-cloud-range',
        type=float,
        nargs=6,
        default=DEFAULT_POINT_CLOUD_RANGE,
        metavar=('X_MIN', 'Y_MIN', 'Z_MIN', 'X_MAX', 'Y_MAX', 'Z_MAX'),
        help='Target occupancy range.')
    parser.add_argument(
        '--voxel-size',
        type=float,
        nargs=3,
        default=DEFAULT_VOXEL_SIZE,
        metavar=('VX', 'VY', 'VZ'),
        help='Voxel size used for accumulation.')
    parser.add_argument(
        '--load-dim',
        type=int,
        default=5,
        help='Number of float32 values stored per lidar point.')
    parser.add_argument(
        '--disable-gt-static-filter',
        action='store_true',
        help='Do not use occupancy GT semantics to remove dynamic-object hits.')
    parser.add_argument(
        '--min-hit-count',
        type=int,
        default=578,
        help='Minimum number of frames that must hit a voxel to mark it as sparse static prior.')
    parser.add_argument(
        '--min-hit-ratio',
        type=float,
        default=0.10,
        help='Minimum hit_count / num_frames ratio to mark a voxel as sparse static prior.')
    parser.add_argument(
        '--ground-layer-ratio',
        type=float,
        default=0.35,
        help='Keep low-z sparse layers whose support is at least this fraction of the low-z peak.')
    parser.add_argument(
        '--ground-closing-kernel',
        type=int,
        default=5,
        help='Odd kernel size used for BEV constrained closing on ground-like layers.')
    parser.add_argument(
        '--max-fill-gap',
        type=float,
        default=2.5,
        help='Maximum BEV voxel distance from sparse support for newly filled voxels.')
    parser.add_argument(
        '--min-neighbor-support',
        type=int,
        default=3,
        help='Minimum 3x3 sparse-neighbor support required for a filled voxel.')
    parser.add_argument(
        '--max-samples',
        type=int,
        default=-1,
        help='Only process the first N samples. Use -1 for all samples.')
    parser.add_argument(
        '--print-every',
        type=int,
        default=200,
        help='Progress print interval.')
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


def make_transform(rotation, translation):
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = Quaternion(rotation).rotation_matrix.astype(np.float32)
    transform[:3, 3] = np.asarray(translation, dtype=np.float32)
    return transform


def load_points_xyz(path, load_dim):
    if path.endswith('.npy'):
        points = np.load(path)
    else:
        points = np.fromfile(path, dtype=np.float32)
    points = points.reshape(-1, load_dim)
    points = points[:, :3].astype(np.float32, copy=False)
    valid = np.isfinite(points).all(axis=1)
    valid &= np.abs(points).sum(axis=1) > 0
    return points[valid]


def load_occ_semantics(occ_path):
    return np.load(os.path.join(occ_path, 'labels.npz'))['semantics']


def build_gt_static_mask(semantics):
    dynamic_ids = {
        DEFAULT_OCC_CLASS_NAMES.index(class_name)
        for class_name in DEFAULT_DYNAMIC_CLASS_NAMES
    }
    free_id = DEFAULT_OCC_CLASS_NAMES.index('free')
    static_mask = np.ones_like(semantics, dtype=bool)
    static_mask &= semantics != free_id
    for dynamic_id in dynamic_ids:
        static_mask &= semantics != dynamic_id
    return static_mask


def transform_points(points_xyz, info, coord_frame):
    if coord_frame == 'lidar':
        return points_xyz

    lidar_to_ego = make_transform(
        info['lidar2ego_rotation'], info['lidar2ego_translation'])
    xyz1 = np.concatenate(
        [points_xyz, np.ones((points_xyz.shape[0], 1), dtype=np.float32)],
        axis=1)
    ego_points = (xyz1 @ lidar_to_ego.T)[:, :3]

    if coord_frame == 'ego':
        return ego_points

    ego_to_global = make_transform(
        info['ego2global_rotation'], info['ego2global_translation'])
    xyz1 = np.concatenate(
        [ego_points, np.ones((ego_points.shape[0], 1), dtype=np.float32)],
        axis=1)
    return (xyz1 @ ego_to_global.T)[:, :3]


def compute_grid_shape(point_cloud_range, voxel_size):
    dims = (point_cloud_range[3:] - point_cloud_range[:3]) / voxel_size
    rounded = np.round(dims).astype(np.int64)
    if not np.allclose(dims, rounded):
        raise ValueError(
            'point_cloud_range is not divisible by voxel_size: '
            f'dims={dims.tolist()}, rounded={rounded.tolist()}')
    return rounded


def summarize_pose_span(infos):
    translations = np.asarray(
        [info['ego2global_translation'] for info in infos], dtype=np.float32)
    spans = translations.max(axis=0) - translations.min(axis=0)
    return spans


def orient_xy_grid_to_image(grid):
    grid = np.asarray(grid)
    if grid.ndim == 2:
        return grid.transpose(1, 0)[::-1, ::-1]
    if grid.ndim == 3:
        return grid.transpose(1, 0, 2)[::-1, ::-1, :]
    return grid


def render_z_count_heatmap(occupancy, image_size=(800, 800)):
    occupancy = np.asarray(occupancy)
    if occupancy.ndim != 3:
        raise ValueError(f'occupancy must have shape [x, y, z], got {occupancy.shape}')
    z_count = occupancy.sum(axis=2).astype(np.float32)
    if z_count.max() <= 0:
        canvas = np.full((*z_count.shape, 3), 255, dtype=np.uint8)
        canvas = orient_xy_grid_to_image(canvas)
        return cv2.resize(canvas, image_size, interpolation=cv2.INTER_NEAREST)

    z_dim = max(int(occupancy.shape[2]), 1)
    z_count_norm = np.clip(z_count / float(z_dim), 0.0, 1.0)
    heatmap = cv2.applyColorMap(
        np.round(z_count_norm * 255.0).astype(np.uint8),
        cv2.COLORMAP_VIRIDIS)
    heatmap[z_count <= 0] = np.array([255, 255, 255], dtype=np.uint8)
    heatmap = orient_xy_grid_to_image(heatmap)
    return cv2.resize(heatmap, image_size, interpolation=cv2.INTER_NEAREST)


def add_panel_title(image_bgr, title):
    image_bgr = image_bgr.copy()
    cv2.rectangle(image_bgr, (0, 0), (image_bgr.shape[1] - 1, 36), (255, 255, 255), -1)
    cv2.putText(
        image_bgr,
        str(title),
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (48, 48, 48),
        2,
        cv2.LINE_AA,
    )
    return image_bgr


def save_visualizations(sparse_mask, dense_mask, dense_fill_mask, output_dir):
    sparse_img = add_panel_title(render_z_count_heatmap(sparse_mask), 'Sparse Static Prior Z-Count')
    dense_img = add_panel_title(render_z_count_heatmap(dense_mask), 'Dense Static Prior Z-Count')
    fill_img = add_panel_title(render_z_count_heatmap(dense_fill_mask), 'Filled Increment Z-Count')
    compare_img = cv2.hconcat([sparse_img, dense_img, fill_img])

    # cv2.imwrite(str(Path(output_dir) / 'stat_occ_sparse.png'), sparse_img)
    # cv2.imwrite(str(Path(output_dir) / 'stat_occ_dense.png'), dense_img)
    # cv2.imwrite(str(Path(output_dir) / 'stat_occ_dense_fill.png'), fill_img)
    cv2.imwrite(str(Path(output_dir) / 'stat_occ_compare.png'), compare_img)


def infer_ground_layers(sparse_mask, layer_ratio):
    layer_counts = sparse_mask.sum(axis=(0, 1)).astype(np.int64)
    z_dim = int(sparse_mask.shape[2])
    low_z_limit = max(1, z_dim // 2)
    low_counts = layer_counts[:low_z_limit]
    if low_counts.max() <= 0:
        return np.array([], dtype=np.int32), layer_counts

    peak_z = int(np.argmax(low_counts))
    keep_threshold = float(low_counts[peak_z]) * float(layer_ratio)
    selected = np.where(low_counts >= keep_threshold)[0]
    if selected.size == 0:
        selected = np.array([peak_z], dtype=np.int32)

    # Keep a contiguous band around the low-z peak to avoid touching high structures.
    selected = np.sort(selected.astype(np.int32))
    start = peak_z
    end = peak_z
    while start - 1 in selected:
        start -= 1
    while end + 1 in selected:
        end += 1
    return np.arange(start, end + 1, dtype=np.int32), layer_counts


def constrained_ground_fill(sparse_mask,
                            ground_layers,
                            closing_kernel=5,
                            max_fill_gap=2.5,
                            min_neighbor_support=3):
    dense_mask = sparse_mask.copy().astype(np.uint8)
    if ground_layers.size == 0:
        return dense_mask, np.zeros_like(dense_mask, dtype=np.uint8)

    if closing_kernel % 2 == 0:
        closing_kernel += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (closing_kernel, closing_kernel))
    support_kernel = np.ones((3, 3), dtype=np.float32)

    dense_fill_mask = np.zeros_like(dense_mask, dtype=np.uint8)
    for z_index in ground_layers.tolist():
        layer = sparse_mask[:, :, z_index].astype(np.uint8)
        if layer.max() == 0:
            continue

        closed = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, kernel)
        if closed.max() == 0:
            continue

        empty_mask = (1 - layer).astype(np.uint8)
        distance_to_sparse = cv2.distanceTransform(empty_mask, cv2.DIST_L2, 5)
        support = cv2.filter2D(
            layer.astype(np.float32),
            ddepth=cv2.CV_32F,
            kernel=support_kernel)

        fill_candidate = (
            (closed > 0) &
            (layer == 0) &
            (distance_to_sparse <= float(max_fill_gap)) &
            (support >= int(min_neighbor_support))
        )

        dense_mask[:, :, z_index][fill_candidate] = 1
        dense_fill_mask[:, :, z_index][fill_candidate] = 1

    return dense_mask.astype(np.uint8), dense_fill_mask.astype(np.uint8)


def save_sparse_npz(path, payload):
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(path, **payload)


def save_dense_npz(path,
                   sparse_payload,
                   dense_mask,
                   dense_fill_mask,
                   ground_layers,
                   dense_fill_config):
    dense_payload = dict(sparse_payload)
    dense_payload['background_mask_sparse'] = sparse_payload['background_mask']
    dense_payload['background_mask'] = dense_mask.astype(np.uint8)
    dense_payload['background_mask_bev_sparse'] = sparse_payload['background_mask_bev']
    dense_payload['background_mask_bev'] = dense_mask.any(axis=2).astype(np.uint8)
    dense_payload['background_z_count_bev_sparse'] = sparse_payload['background_mask'].sum(axis=2).astype(np.uint8)
    dense_payload['background_z_count_bev'] = dense_mask.sum(axis=2).astype(np.uint8)
    dense_payload['dense_fill_mask'] = dense_fill_mask.astype(np.uint8)
    dense_payload['dense_fill_mask_bev'] = dense_fill_mask.any(axis=2).astype(np.uint8)
    dense_payload['ground_layers'] = ground_layers.astype(np.int32)
    dense_payload['dense_fill_method'] = np.array('constrained_ground_closing')
    dense_payload['dense_fill_config'] = np.array(str(dense_fill_config))
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(path, **dense_payload)


def main():
    args = parse_args()
    infos = load_infos(args.pkl_path)
    if args.max_samples > 0:
        infos = infos[:args.max_samples]
    if len(infos) == 0:
        raise ValueError('No infos found to process.')

    point_cloud_range = np.asarray(args.point_cloud_range, dtype=np.float32)
    voxel_size = np.asarray(args.voxel_size, dtype=np.float32)
    grid_shape = compute_grid_shape(point_cloud_range, voxel_size)
    num_voxels = int(np.prod(grid_shape))

    point_count = np.zeros(num_voxels, dtype=np.uint32)
    hit_count = np.zeros(num_voxels, dtype=np.uint32)
    apply_gt_static_filter = not args.disable_gt_static_filter

    if apply_gt_static_filter and args.coord_frame != 'ego':
        raise ValueError(
            'GT static filtering assumes the occupancy grid is in ego frame. '
            'Use --coord-frame ego or disable the filter explicitly.')

    total_points = 0
    total_points_in_range = 0
    total_unique_hits = 0
    total_unique_hits_after_gt_filter = 0
    start_time = time.time()

    for idx, info in enumerate(infos):
        points_xyz = load_points_xyz(info['lidar_path'], args.load_dim)
        total_points += points_xyz.shape[0]

        points_xyz = transform_points(points_xyz, info, args.coord_frame)
        in_range = np.logical_and(
            points_xyz >= point_cloud_range[:3],
            points_xyz < point_cloud_range[3:]).all(axis=1)
        points_xyz = points_xyz[in_range]
        total_points_in_range += points_xyz.shape[0]
        if points_xyz.shape[0] == 0:
            continue

        voxel_xyz = np.floor(
            (points_xyz - point_cloud_range[:3]) / voxel_size).astype(np.int32)
        voxel_xyz = np.clip(voxel_xyz, 0, grid_shape - 1)
        linear_idx = np.ravel_multi_index(voxel_xyz.T, grid_shape)
        unique_idx, counts = np.unique(linear_idx, return_counts=True)
        total_unique_hits += unique_idx.size

        if apply_gt_static_filter:
            gt_semantics = load_occ_semantics(info['occ_path'])
            if gt_semantics.shape != tuple(grid_shape.tolist()):
                raise ValueError(
                    f'GT semantics shape {gt_semantics.shape} does not match '
                    f'grid_shape {tuple(grid_shape.tolist())}.')
            gt_static_mask = build_gt_static_mask(gt_semantics).reshape(-1)
            keep_mask = gt_static_mask[unique_idx]
            unique_idx = unique_idx[keep_mask]
            counts = counts[keep_mask]
            total_unique_hits_after_gt_filter += unique_idx.size
            if unique_idx.size == 0:
                continue

        point_count[unique_idx] += counts.astype(np.uint32)
        hit_count[unique_idx] += 1

        if (idx + 1) % args.print_every == 0 or (idx + 1) == len(infos):
            elapsed = time.time() - start_time
            print(
                f'processed {idx + 1}/{len(infos)} '
                f'frames | elapsed={elapsed:.1f}s | '
                f'points_in_range={total_points_in_range}',
                flush=True)

    point_count = point_count.reshape(tuple(grid_shape.tolist()))
    hit_count = hit_count.reshape(tuple(grid_shape.tolist()))
    hit_frequency = hit_count.astype(np.float32) / float(len(infos))
    sparse_mask = np.logical_and(
        hit_count >= args.min_hit_count,
        hit_frequency >= args.min_hit_ratio).astype(np.uint8)

    nonzero_frequency = hit_frequency[hit_count > 0]
    pose_span = summarize_pose_span(infos)
    scene_tokens = sorted({info['scene_token'] for info in infos if 'scene_token' in info})

    sparse_payload = dict(
        coord_frame=np.array(args.coord_frame),
        pkl_path=np.array(args.pkl_path),
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        grid_shape=grid_shape.astype(np.int32),
        num_frames=np.array(len(infos), dtype=np.int32),
        num_scenes=np.array(len(scene_tokens), dtype=np.int32),
        ego_pose_span=pose_span.astype(np.float32),
        min_hit_count=np.array(args.min_hit_count, dtype=np.int32),
        min_hit_ratio=np.array(args.min_hit_ratio, dtype=np.float32),
        gt_static_filter_enabled=np.array(apply_gt_static_filter, dtype=np.uint8),
        point_count=point_count,
        hit_count=hit_count,
        hit_frequency=hit_frequency.astype(np.float32),
        background_mask=sparse_mask.astype(np.uint8),
        point_count_bev=point_count.sum(axis=2),
        background_mask_bev=sparse_mask.any(axis=2).astype(np.uint8),
    )
    save_sparse_npz(args.output, sparse_payload)

    ground_layers, layer_counts = infer_ground_layers(sparse_mask, args.ground_layer_ratio)
    dense_mask, dense_fill_mask = constrained_ground_fill(
        sparse_mask=sparse_mask,
        ground_layers=ground_layers,
        closing_kernel=args.ground_closing_kernel,
        max_fill_gap=args.max_fill_gap,
        min_neighbor_support=args.min_neighbor_support,
    )
    dense_fill_config = dict(
        ground_layer_ratio=float(args.ground_layer_ratio),
        ground_closing_kernel=int(args.ground_closing_kernel),
        max_fill_gap=float(args.max_fill_gap),
        min_neighbor_support=int(args.min_neighbor_support),
    )
    save_dense_npz(
        args.dense_output,
        sparse_payload=sparse_payload,
        dense_mask=dense_mask,
        dense_fill_mask=dense_fill_mask,
        ground_layers=ground_layers,
        dense_fill_config=dense_fill_config,
    )

    output_dir = str(Path(args.output).resolve().parent)
    save_visualizations(
        sparse_mask=sparse_mask,
        dense_mask=dense_mask,
        dense_fill_mask=dense_fill_mask,
        output_dir=output_dir,
    )

    elapsed = time.time() - start_time
    occupied_voxels = int((hit_count > 0).sum())
    sparse_voxels = int(sparse_mask.sum())
    dense_voxels = int(dense_mask.sum())
    fill_voxels = int(dense_fill_mask.sum())
    print('\n=== Static Occupancy Summary ===', flush=True)
    print(f'frames: {len(infos)}', flush=True)
    print(f'scenes: {len(scene_tokens)}', flush=True)
    print(f'coord_frame: {args.coord_frame}', flush=True)
    print(f'grid_shape: {grid_shape.tolist()}', flush=True)
    print(f'point_cloud_range: {point_cloud_range.tolist()}', flush=True)
    print(f'voxel_size: {voxel_size.tolist()}', flush=True)
    print(f'ego_pose_span: {pose_span.tolist()}', flush=True)
    print(f'total_points: {total_points}', flush=True)
    print(f'total_points_in_range: {total_points_in_range}', flush=True)
    print(f'avg_unique_hit_voxels_per_frame: {total_unique_hits / len(infos):.2f}', flush=True)
    if apply_gt_static_filter:
        print(
            f'avg_unique_static_hit_voxels_per_frame: '
            f'{total_unique_hits_after_gt_filter / len(infos):.2f}',
            flush=True)
    print(f'occupied_voxels: {occupied_voxels} / {num_voxels}', flush=True)
    print(f'sparse_static_voxels: {sparse_voxels} / {num_voxels}', flush=True)
    print(f'dense_static_voxels: {dense_voxels} / {num_voxels}', flush=True)
    print(f'filled_increment_voxels: {fill_voxels}', flush=True)
    print(f'ground_layers: {ground_layers.tolist()}', flush=True)
    print(f'ground_layer_counts: {layer_counts.tolist()}', flush=True)
    if nonzero_frequency.size > 0:
        for pct in [50, 75, 90, 95, 99]:
            print(
                f'hit_frequency_p{pct}: '
                f'{float(np.percentile(nonzero_frequency, pct)):.6f}',
                flush=True)
    print(f'sparse_saved_to: {args.output}', flush=True)
    print(f'dense_saved_to: {args.dense_output}', flush=True)
    print(f'visualizations_saved_to: {output_dir}', flush=True)
    print(f'elapsed: {elapsed:.1f}s', flush=True)


if __name__ == '__main__':
    main()
