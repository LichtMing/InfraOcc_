#!/usr/bin/env bash
# One Slurm task starts exactly one torchrun controller.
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
TRACK=$1
STAGE=$2
GPUS=$3
BATCH=$4
PRECISION=$5
test "$((GPUS * BATCH))" -eq 16
RESUME=${6:-}
WORK_DIR="$NODE_ROOT/work/$TRACK/$STAGE"
mkdir -p "$WORK_DIR" "$RUN_ROOT/artifacts/configs" "$RUN_ROOT/artifacts/$TRACK"
CONFIG="$RUN_ROOT/artifacts/configs/${TRACK}-${STAGE}.py"
ARGS=(--track "$TRACK" --gpus "$GPUS" --batch "$BATCH" --precision "$PRECISION"
      --work-dir "$WORK_DIR" --output "$CONFIG")
case "$STAGE" in
  pilot*) ARGS+=(--pilot-updates 100) ;;
  first_epoch) ARGS+=(--stop-after-epoch 1) ;;
  train*)
    test -n "$RESUME"
    ARGS+=(--resume "$RESUME")
    ;;
  *) printf '%s\n' 'Unknown training stage'; exit 2 ;;
esac
python -m repro.prosdocc.make_config "${ARGS[@]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
rm -f "$WORK_DIR/REQUEST_STOP"
trap 'touch "$WORK_DIR/REQUEST_STOP"' USR1 TERM
set +e
python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" \
  -m repro.prosdocc.entry train --config "$CONFIG" --seed 0 --launcher pytorch &
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do
  wait "$CHILD"
  RESULT=$?
done
set -e
RESULT=${RESULT:-1}
cp "$WORK_DIR/status.json" "$RUN_ROOT/artifacts/$TRACK/${STAGE}.json" 2>/dev/null || true
if [[ "$RESULT" -ne 0 ]]; then
  exit "$RESULT"
fi
python - "$WORK_DIR/status.json" <<'PY'
import json,sys
state=json.load(open(sys.argv[1]))
if state['phase']=='partial':
    assert state.get('checkpoint') and state.get('completed_epochs',-1)>=0
    raise SystemExit(75)
assert state['phase'] in ('pilot_complete','complete'),state
PY
