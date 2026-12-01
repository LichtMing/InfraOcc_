#!/usr/bin/env bash
#SBATCH --job-name=psd-memprobe
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.err
# Diagnostic: per-GPU memory of the unchanged author FP32 training step.
set -uo pipefail
test "$(hostname -s)" = arwen || exit 3
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
ENV_PREFIX=/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc
export PATH="$ENV_PREFIX/bin:$PATH" CUDA_HOME="$ENV_PREFIX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONUNBUFFERED=1
export TMPDIR="$NODE_ROOT/tmp" TORCH_HOME="$NODE_ROOT/torch-cache" MPLCONFIGDIR="$NODE_ROOT/tmp/mpl"
cd "$RUN_ROOT/code"
OUT="$RUN_ROOT/artifacts/memprobe"
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
for TRACK in c l m; do
  for BATCH in 1 2; do
    echo "=== track=$TRACK batch=$BATCH $(date -Is)"
    python -m repro.prosdocc.memory_profile --track "$TRACK" --batch "$BATCH" \
      --output "$OUT/${TRACK}_b${BATCH}.json"
    echo "=== exit=$?"
  done
done
