#!/usr/bin/env bash
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.err
# Checkpoint-only verification: one full 1970-frame evaluation of an author checkpoint.
# Usage: sbatch -J NAME verify_eval.sbatch TRACK VARIANT KIND CHECKPOINT [TX TY YAW_DEG]
set -euo pipefail
test "$(hostname -s)" = arwen
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
ENV_PREFIX=/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1
export TMPDIR="$NODE_ROOT/tmp" TORCH_HOME="$NODE_ROOT/torch-cache" MPLCONFIGDIR="$NODE_ROOT/tmp/mpl"
cd "$RUN_ROOT/code"
TRACK=$1; VARIANT=$2; KIND=$3; CHECKPOINT=$4
REANCHOR_CFG=(); REANCHOR_RC=()
if [[ $# -ge 7 ]]; then
  REANCHOR_CFG=(--reanchor-translation "$5" "$6" 0 --reanchor-yaw "$7")
  REANCHOR_RC=(--reanchor-translation "$5" "$6" 0 --reanchor-yaw "$7")
fi
WORK_DIR="$NODE_ROOT/evaluation/$TRACK/$KIND"
test ! -e "$WORK_DIR/results.pkl"   # never overwrite an existing evaluation
mkdir -p "$WORK_DIR" "$RUN_ROOT/artifacts/configs" "$RUN_ROOT/artifacts/verify"
CONFIG="$RUN_ROOT/artifacts/configs/${TRACK}-eval-${KIND}.py"
python -m repro.prosdocc.make_config --track "$TRACK" --variant "$VARIANT" --gpus 1 --batch 1 \
  --precision fp32 --output "$CONFIG" --work-dir "$WORK_DIR" "${REANCHOR_CFG[@]}"
if [[ "$VARIANT" == plain ]]; then
  python -m repro.prosdocc.checkpoint_audit --config "$CONFIG" --checkpoint "$CHECKPOINT" \
    --output "$RUN_ROOT/artifacts/verify/${TRACK}-${KIND}-checkpoint_audit.json"
fi
if [[ ${#REANCHOR_CFG[@]} -gt 0 ]]; then
  python - "$CONFIG" "$5" "$6" "$7" <<'PY'
import sys, numpy as np
from repro.prosdocc.entry import bootstrap
bootstrap()
from mmcv import Config
from mmdet3d.datasets import build_dataset
cfg = Config.fromfile(sys.argv[1])
ds = build_dataset(cfg.data.test)
ds = getattr(ds, 'dataset', ds)
mat, pcr = ds._get_eval_reanchor_mat(), ds._get_eval_point_cloud_range()
tx, ty, yaw = map(float, sys.argv[2:5])
assert mat is not None and pcr is not None, (mat, pcr)
assert np.allclose(mat[:2, 3], [tx, ty]) and np.isclose(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])), yaw), mat
print('reanchor check ok', pcr, mat.tolist())
PY
fi
python -m repro.prosdocc.entry test --config "$CONFIG" --checkpoint "$CHECKPOINT" \
  --launcher none --compact-out --work-dir "$WORK_DIR" --eval miou
EXTRA=()
if [[ "$TRACK" != l ]]; then EXTRA+=(--valid-indices data/infraocc/prosd_camera_valid_indices.json); fi
python -m repro.prosdocc.recompute --predictions "$WORK_DIR/results.pkl" \
  --infos data/infraocc/infraocc_infos_val.pkl --output "$WORK_DIR/recomputed_metrics.json" \
  "${EXTRA[@]}" "${REANCHOR_RC[@]}"
cp "$WORK_DIR/recomputed_metrics.json" "$RUN_ROOT/artifacts/verify/${TRACK}-${KIND}_metrics.json"
