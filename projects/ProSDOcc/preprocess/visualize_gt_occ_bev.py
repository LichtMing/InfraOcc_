#!/usr/bin/env python3
import argparse
import os
import pickle
from pathlib import Path

import cv2
import numpy as np

from mmdet3d.core.visualizer.occ_visualization import (make_occ_color_map,
                                                       render_occ_bev)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_PKL_PATH = str(REPO_ROOT / 'data' / 'infraocc' / 'infraocc_infos_train.pkl')
DEFAULT_OUTPUT_DIR = str(SCRIPT_DIR / 'gtocc')
FREE_CLASS_IDX = 17
CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free'
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Render GT occupancy labels into BEV heatmaps for visual inspection.')
    parser.add_argument(
        '--pkl-path',
        type=str,
        default=DEFAULT_PKL_PATH,
        help='Path to the infos pkl.')
    parser.add_argument(
        '--output-dir',
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help='Directory to save GT occupancy BEV images.')
    parser.add_argument(
        '--image-size',
        type=int,
        nargs=2,
        default=(800, 800),
        metavar=('H', 'W'),
        help='Output visualization size.')
    parser.add_argument(
        '--max-samples',
        type=int,
        default=-1,
        help='Only render the first N samples. Use -1 for all samples.')
    parser.add_argument(
        '--fps',
        type=int,
        default=10,
        help='FPS used for per-scene MP4 videos.')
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


def add_panel_title(image_bgr, title):
    image_bgr = image_bgr.copy()
    cv2.rectangle(
        image_bgr, (0, 0), (image_bgr.shape[1] - 1, 36), (255, 255, 255), -1)
    cv2.putText(
        image_bgr,
        str(title),
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (48, 48, 48),
        2,
        cv2.LINE_AA)
    return image_bgr


def render_gt_occ_bev(semantics, image_size_hw, color_map, token):
    image_size_wh = (int(image_size_hw[1]), int(image_size_hw[0]))
    bev = render_occ_bev(
        semantics, empty_idx=FREE_CLASS_IDX, color_map=color_map, image_size=image_size_wh)
    occupied = int(np.not_equal(semantics, FREE_CLASS_IDX).sum())
    title = f'GT Semantic Occ BEV | {token} | occupied={occupied}'
    return add_panel_title(bev, title)


def build_video_writer(video_path, image_shape, fps):
    height, width = image_shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    return cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))


def group_infos_by_scene(infos):
    scene_infos = {}
    for info in infos:
        scene_token = info.get('scene_token', 'unknown_scene')
        scene_infos.setdefault(scene_token, []).append(info)
    for scene_token in scene_infos:
        scene_infos[scene_token].sort(key=lambda item: item.get('timestamp', 0))
    return scene_infos


def main():
    args = parse_args()
    infos = load_infos(args.pkl_path)
    if args.max_samples > 0:
        infos = infos[:args.max_samples]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    color_map = make_occ_color_map(CLASS_NAMES)
    scene_infos = group_infos_by_scene(infos)

    rendered_count = 0
    for scene_token, scene_samples in scene_infos.items():
        scene_dir = output_dir / scene_token
        scene_dir.mkdir(parents=True, exist_ok=True)
        video_path = scene_dir / f'{scene_token}.mp4'
        video_writer = None
        last_save_path = None

        for info in scene_samples:
            occ_path = Path(info['occ_path'])
            semantics = np.load(occ_path / 'labels.npz')['semantics']
            token = info.get('token', occ_path.name)
            save_path = scene_dir / f'{token}.png'

            image = render_gt_occ_bev(
                semantics, tuple(args.image_size), color_map=color_map, token=token)
            cv2.imwrite(str(save_path), image)
            last_save_path = save_path

            if video_writer is None:
                video_writer = build_video_writer(video_path, image.shape, args.fps)
            video_writer.write(image)

            rendered_count += 1
            if rendered_count % args.print_every == 0 or rendered_count == len(infos):
                print(f'rendered {rendered_count}/{len(infos)} -> {last_save_path}', flush=True)

        if video_writer is not None:
            video_writer.release()
            print(f'video_saved -> {video_path}', flush=True)


if __name__ == '__main__':
    main()
