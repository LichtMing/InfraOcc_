#!/usr/bin/env bash
set -euo pipefail
test "$(hostname -s)" = arwen
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
ENV_PREFIX=/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc
cd "$RUN_ROOT/code"
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX" FORCE_CUDA=1
export CC="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-cc" CXX="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4
export TMPDIR="$NODE_ROOT/tmp" MPLCONFIGDIR="$NODE_ROOT/tmp/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CPATH=$(python - <<'PY'
from pathlib import Path
import sys
base=Path(sys.prefix)
print(':'.join([str(p) for p in sorted((base/'lib/python3.9/site-packages/nvidia').glob('*/include'))]+[str(base/'targets/x86_64-linux/include')]))
PY
)
mkdir -p data projects/ProSDOcc/checkpoints
test ! -e data/infraocc && ln -s "$NODE_ROOT/data/infraocc" data/infraocc || test "$(readlink -f data/infraocc)" = "$NODE_ROOT/data/infraocc"
test ! -e projects/ProSDOcc/ckpt_final && ln -s "$NODE_ROOT/weights/ckpt_final" projects/ProSDOcc/ckpt_final || test "$(readlink -f projects/ProSDOcc/ckpt_final)" = "$NODE_ROOT/weights/ckpt_final"
INIT_FILE=forward_projection-r50-4d-stereo-pretrained.pth
test ! -e "projects/ProSDOcc/checkpoints/$INIT_FILE" && ln -s "$NODE_ROOT/weights/checkpoints/$INIT_FILE" "projects/ProSDOcc/checkpoints/$INIT_FILE" || test "$(readlink -f "projects/ProSDOcc/checkpoints/$INIT_FILE")" = "$NODE_ROOT/weights/checkpoints/$INIT_FILE"
python -m pip install trimesh==3.23.5
python -m pip install -v -e . --no-build-isolation --no-deps
python -m repro.prosdocc.entry prepare --root-path data/infraocc --extra-tag infraocc --version v1.0-trainval --max-sweeps 0
python -m repro.prosdocc.audit_metadata --root data/infraocc --report "$RUN_ROOT/artifacts/metadata_audit.json"
cp data/infraocc/prosd_camera_valid_indices.json "$RUN_ROOT/artifacts/camera_valid_indices.json"
python -m repro.prosdocc.entry multiscale --dataset infraocc --pkl_path data/infraocc/infraocc_infos_train.pkl
python -m repro.prosdocc.entry multiscale --dataset infraocc --pkl_path data/infraocc/infraocc_infos_val.pkl
python -m pip freeze > "$RUN_ROOT/artifacts/environment_final.txt"
printf '%s\n' 'PROJECT_AND_DATA_PREPARATION_COMPLETE'
