"""Shared InfraOcc split, geometry and label indexing for both baselines."""

import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


GRID = (320, 320, 16)  # x, y, z
LOWER = np.array([-64.0, -64.0, -4.8], dtype=np.float32)
UPPER = np.array([64.0, 64.0, 1.6], dtype=np.float32)
VOXEL = 0.4
NUM_CLASSES = 18
FREE = 17


def quaternion_matrix(q):
    """Quaternion in the released metadata is ordered w, x, y, z."""
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = w * w + x * x + y * y + z * z
    if n == 0:
        raise ValueError('Zero quaternion')
    s = 2.0 / n
    return np.array([
        [1 - s * (y*y + z*z), s * (x*y - z*w), s * (x*z + y*w)],
        [s * (x*y + z*w), 1 - s * (x*x + z*z), s * (y*z - x*w)],
        [s * (x*z - y*w), s * (y*z + x*w), 1 - s * (x*x + y*y)],
    ], dtype=np.float32)


def _read_json(path):
    with open(path) as stream:
        return json.load(stream)


def build_manifests(data_root):
    """Index the existing InfraOcc files and verify every referenced sample."""
    root = Path(data_root).resolve()
    meta = root / 'v1.0-trainval'
    split = _read_json(meta / 'split.json')
    scenes = {s['token']: s for s in _read_json(meta / 'scene.json')}
    samples = _read_json(meta / 'sample.json')
    sensors = {s['token']: s for s in _read_json(meta / 'calibrated_sensor.json')}
    lidar = {}
    for item in _read_json(meta / 'sample_data.json'):
        if not item['is_key_frame']:
            continue
        calib = sensors[item['calibrated_sensor_token']]
        if calib['sensor_name'] == 'LIDAR_TOP':
            token = item['sample_token']
            if token in lidar:
                raise ValueError('Duplicate keyframe LiDAR: ' + token)
            lidar[token] = (item, calib)
    outputs = {'train': [], 'val': [], 'test': []}
    valid_names = {key: set(value) for key, value in split.items()}
    if set(outputs) != set(valid_names):
        raise ValueError('Expected train/val/test in split.json')
    for sample in samples:
        scene = scenes[sample['scene_token']]
        name = scene['name']
        matching = [key for key, names in valid_names.items()
                    if name in names or name.rsplit('_sub', 1)[0] in names]
        if len(matching) != 1:
            raise ValueError('Scene has ambiguous split: ' + name)
        subset = matching[0]
        if scene['split_name'] != subset:
            raise ValueError('Scene split disagrees with split.json: ' + name)
        sd, calib = lidar[sample['token']]
        point_rel = Path(sd['filename'])
        label_rel = Path('gts') / name / sample['token'] / 'labels.npz'
        if point_rel.is_absolute() or '..' in point_rel.parts:
            raise ValueError('Unsafe point path: ' + str(point_rel))
        if not (root / point_rel).is_file() or not (root / label_rel).is_file():
            raise FileNotFoundError((root / point_rel, root / label_rel))
        outputs[subset].append({
            'token': sample['token'], 'scene': name,
            'point': str(point_rel), 'label': str(label_rel),
            'translation': calib['translation'], 'rotation': calib['rotation'],
        })
    for subset, rows in outputs.items():
        path = root / ('pointpillars_%s.jsonl' % subset)
        with open(path, 'w') as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')
        print('%s: %d samples, %s' % (subset, len(rows), path))
    return outputs


class InfraOccManifestIndex(Dataset):
    """Hold a released split manifest for the full PointPillars loader."""

    def __init__(self, data_root, split, max_points=32, max_pillars=20000,
                 augment=False):
        self.root = Path(data_root).resolve()
        if split not in ('train', 'val', 'test'):
            raise ValueError(split)
        self.split = split
        self.augment = bool(augment)
        if self.augment and split != 'train':
            raise ValueError('Augmentation is restricted to training data')
        manifest = self.root / ('pointpillars_%s.jsonl' % split)
        if not manifest.is_file():
            raise FileNotFoundError(str(manifest) + ' (run build_manifest.py)')
        with open(manifest) as stream:
            self.rows = [json.loads(line) for line in stream]
        self.max_points, self.max_pillars = max_points, max_pillars

    def __len__(self):
        return len(self.rows)
