"""Four-camera InfraOcc loader with the released reference-frame voxel labels."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from repro.pointpillars.data import GRID, NUM_CLASSES, quaternion_matrix


CAMERAS = ('CAM_FRONT', 'CAM_RIGHT', 'CAM_LEFT', 'CAM_BACK')
INPUT_SIZE = (256, 704)  # H, W; matches published BEVDet-Occ R50 config
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def build_manifests(data_root):
    root = Path(data_root).resolve()
    meta = root / 'v1.0-trainval'
    with open(meta / 'calibrated_sensor.json') as f:
        calibrations = {r['token']: r for r in json.load(f)}
    with open(meta / 'sample_data.json') as f:
        sample_data = json.load(f)
    by_sample = {}
    for sd in sample_data:
        if not sd['is_key_frame']:
            continue
        calib = calibrations[sd['calibrated_sensor_token']]
        name = calib['sensor_name']
        if name not in CAMERAS:
            continue
        image = Path(sd['filename'])
        if image.is_absolute() or '..' in image.parts or not (root / image).is_file():
            raise FileNotFoundError(root / image)
        sample = by_sample.setdefault(sd['sample_token'], {})
        if name in sample:
            raise ValueError('Duplicate camera %s for %s' % (name, sd['sample_token']))
        sample[name] = {'image': str(image), 'intrinsic': calib['camera_intrinsic'],
                        'rotation': calib['rotation'], 'translation': calib['translation']}
    counts = {}
    for split in ('train', 'val', 'test'):
        old = root / ('pointpillars_%s.jsonl' % split)
        if not old.is_file():
            raise FileNotFoundError(old)
        rows = [json.loads(line) for line in old.read_text().splitlines()]
        target = root / ('bevdet_%s.jsonl' % split)
        with target.open('w') as f:
            for row in rows:
                cams = by_sample.get(row['token'], {})
                if set(cams) != set(CAMERAS):
                    raise ValueError('Missing cameras for ' + row['token'])
                label = Path(row['label'])
                if not (root / label).is_file():
                    raise FileNotFoundError(root / label)
                f.write(json.dumps({'token': row['token'], 'scene': row['scene'],
                                    'label': str(label), 'cameras': cams},
                                   separators=(',', ':')) + '\n')
        counts[split] = len(rows)
    return counts


def image_and_calibration(root, camera, flip_image=False,
                          source_color_order=False, resize_delta=0.0,
                          crop_fraction=0.5, rotate_degrees=0.0):
    with Image.open(root / camera['image']) as original:
        image = original.convert('RGB')
        width, height = image.size
        scale = INPUT_SIZE[1] / width + resize_delta
        resized_w, resized_h = int(width * scale), int(height * scale)
        image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
        crop_x = int(max(0, resized_w - INPUT_SIZE[1]) * crop_fraction)
        crop_y = resized_h - INPUT_SIZE[0]  # BEVDet source uses bottom crop
        image = image.crop((crop_x, crop_y,
                            crop_x + INPUT_SIZE[1], crop_y + INPUT_SIZE[0]))
        if flip_image:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if rotate_degrees:
            image = image.rotate(rotate_degrees)
        pixels = np.asarray(image, dtype=np.float32)
        if source_color_order:
            # BEVDet's mmlabNormalize uses mmcv.imnormalize(to_rgb=True)
            # on a PIL image. Match that source operation for the full model.
            pixels = pixels[..., ::-1]
        pixels = (pixels - MEAN) / STD
    affine = np.array([[scale, 0., -crop_x], [0., scale, -crop_y],
                       [0., 0., 1.]], dtype=np.float32)
    if flip_image:
        flip_offset = INPUT_SIZE[1] if source_color_order else INPUT_SIZE[1] - 1
        affine = np.array([[-1., 0., flip_offset],
                           [0., 1., 0.], [0., 0., 1.]], dtype=np.float32) @ affine
    if rotate_degrees:
        angle = np.deg2rad(rotate_degrees)
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]], dtype=np.float32)
        center = np.array([INPUT_SIZE[1] / 2, INPUT_SIZE[0] / 2], dtype=np.float32)
        turn[:2, 2] = center - turn[:2, :2] @ center
        affine = turn @ affine
    intrinsic = affine @ np.asarray(camera['intrinsic'], dtype=np.float32)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = quaternion_matrix(camera['rotation'])
    transform[:3, 3] = camera['translation']
    return (torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1))),
            torch.from_numpy(intrinsic), torch.from_numpy(transform))


class InfraOccCameras(Dataset):
    def __init__(self, data_root, split, augment=False):
        self.root = Path(data_root).resolve()
        if split not in ('train', 'val', 'test'):
            raise ValueError(split)
        manifest = self.root / ('bevdet_%s.jsonl' % split)
        if not manifest.is_file():
            raise FileNotFoundError(str(manifest) + ' (run build_manifest.py)')
        self.rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.split = split
        self.augment = bool(augment)
        if self.augment and split != 'train':
            raise ValueError('Augmentation is restricted to training data')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        images, intrinsics, transforms = zip(*(
            image_and_calibration(self.root, row['cameras'][name],
                                  self.augment and np.random.rand() < 0.5)
            for name in CAMERAS))
        with np.load(self.root / row['label']) as data:
            label = data['semantics']
        if label.shape != GRID or label.max() >= NUM_CLASSES:
            raise ValueError('Invalid occupancy label: ' + row['label'])
        flip_x = self.augment and np.random.rand() < 0.5
        flip_y = self.augment and np.random.rand() < 0.5
        if flip_x or flip_y:
            reference_flip = np.eye(4, dtype=np.float32)
            if flip_x:
                reference_flip[0, 0] = -1.
                label = np.flip(label, axis=0)
            if flip_y:
                reference_flip[1, 1] = -1.
                label = np.flip(label, axis=1)
            transforms = tuple(torch.from_numpy(reference_flip) @ matrix
                               for matrix in transforms)
        label = np.ascontiguousarray(label.transpose(2, 1, 0).astype(np.int64))
        return {'images': torch.stack(images), 'intrinsics': torch.stack(intrinsics),
                'cam_to_ref': torch.stack(transforms),
                'label': torch.from_numpy(label), 'token': row['token']}
