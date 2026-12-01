"""CPU-only pre-flight for checkpoint verification configs (no model inference).

Runs the coordinate regression tests against tools/infraocc/common.py and checks
that generated evaluation configs build the intended dataset: Plain vs ProSD
head, first pipeline transform, and that the dataset discovers the re-anchor
matrix and point_cloud_range needed to warp GT.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from .entry import bootstrap

SPECS = [('c', 'prosd', 0.4, 0.0, 0.0), ('l', 'prosd', 0.0, 0.0, 1.2),
         ('m', 'prosd', 0.0, 0.8, 0.0), ('c', 'plain', 0.0, 0.0, 0.0)]


def main():
    bootstrap()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromName('repro.prosdocc.test_coordinates'))
    if not result.wasSuccessful():
        raise SystemExit('coordinate tests failed')
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as tmp:
        for track, variant, tx, ty, yaw in SPECS:
            out = Path(tmp) / f'{track}-{variant}.py'
            extra = [] if (tx, ty, yaw) == (0, 0, 0) else [
                '--reanchor-translation', str(tx), str(ty), '0', '--reanchor-yaw', str(yaw)]
            subprocess.run([sys.executable, '-m', 'repro.prosdocc.make_config', '--track', track,
                            '--variant', variant, '--gpus', '1', '--batch', '1', '--precision',
                            'fp32', '--output', str(out), '--work-dir', str(Path(tmp) / 'w')] + extra,
                           check=True, stdout=subprocess.DEVNULL)
            cfg = Config.fromfile(str(out))
            ds = build_dataset(cfg.data.test)
            inner = getattr(ds, 'dataset', ds)
            mat = inner._get_eval_reanchor_mat()
            pcr = inner._get_eval_point_cloud_range()
            print(f'{track}-{variant}: head={cfg.model.occupancy_head.type} frames={len(ds)} '
                  f'first={type(inner.pipeline.transforms[0]).__name__} '
                  f'mat_t={None if mat is None else mat[:2, 3].round(3).tolist()} pcr={pcr}')
            if extra:
                assert mat is not None and pcr is not None, (track, variant)
            else:
                assert mat is None, (track, variant)
    print('verify_config_check ok')


if __name__ == '__main__':
    main()
