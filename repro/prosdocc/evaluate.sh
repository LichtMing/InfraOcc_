#!/usr/bin/env bash
set -euo pipefail
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
ENV_PREFIX=/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1
export TORCH_HOME="$NODE_ROOT/torch-cache" MPLCONFIGDIR="$NODE_ROOT/tmp/mpl"
cd "$RUN_ROOT/code"
TRACK=$1
KIND=$2
CHECKPOINT=$3
WORK_DIR="$NODE_ROOT/evaluation/$TRACK/$KIND"
mkdir -p "$WORK_DIR" "$RUN_ROOT/artifacts/configs"
CONFIG="$RUN_ROOT/artifacts/configs/${TRACK}-eval-${KIND}.py"
python -m repro.prosdocc.make_config --track "$TRACK" --gpus 1 --batch 1 \
  --precision fp32 --output "$CONFIG" --work-dir "$WORK_DIR"
python -m repro.prosdocc.entry test --config "$CONFIG" --checkpoint "$CHECKPOINT" \
  --launcher none --compact-out --work-dir "$WORK_DIR" --eval miou
EXTRA=()
if [[ "$TRACK" != l ]]; then EXTRA+=(--valid-indices data/infraocc/prosd_camera_valid_indices.json); fi
python -m repro.prosdocc.recompute --predictions "$WORK_DIR/results.pkl" \
  --infos data/infraocc/infraocc_infos_val.pkl --output "$WORK_DIR/recomputed_metrics.json" "${EXTRA[@]}"
mkdir -p "$RUN_ROOT/artifacts/$TRACK"
cp "$WORK_DIR/recomputed_metrics.json" "$RUN_ROOT/artifacts/$TRACK/${KIND}_metrics.json"
