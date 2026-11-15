#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = arwen
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
ENV_PREFIX=/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 MPLCONFIGDIR="$NODE_ROOT/tmp/mpl"
cd "$RUN_ROOT/code"
python -m unittest repro.prosdocc.test_coordinates -v
python - <<'PY'
from repro.prosdocc.entry import bootstrap
bootstrap()
import torch, mmcv, mmdet, mmseg, json, os
from pathlib import Path
root=Path('/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z')
for name in ['metadata_audit','destination_manifest_summary']:
    assert json.load(open(root/'artifacts'/f'{name}.json'))['complete'],name
print(json.dumps(dict(torch=torch.__version__,mmcv=mmcv.__version__,mmdet=mmdet.__version__,mmseg=mmseg.__version__)))
PY
for track in c l m; do
  python -m repro.prosdocc.checkpoint_audit \
    --config "projects/ProSDOcc/configs/infraocc_${track}_4x4_36e_prosd.py" \
    --checkpoint "projects/ProSDOcc/ckpt_final/${track}_prosd.pth" \
    --output "$RUN_ROOT/artifacts/${track}_checkpoint_audit.json"
done
python -m repro.prosdocc.initialization_audit --output "$RUN_ROOT/artifacts/initialization_audit.json"
printf '%s\n' 'CPU_ADMISSION_COMPLETE'
