#!/usr/bin/env bash
#SBATCH --job-name=psd-latency
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.err
# Batch-1 latency of the four author checkpoints on one RTX 3080 (reference only;
# the paper measured on an RTX 4090). Run alone so other jobs do not share the GPU.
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
mkdir -p "$RUN_ROOT/artifacts/verify"
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm --format=csv,noheader
for SPEC in c:prosd l:prosd m:prosd c:plain; do
  TRACK=${SPEC%%:*}; VARIANT=${SPEC##*:}
  CONFIG="$RUN_ROOT/artifacts/configs/${TRACK}-latency-${VARIANT}.py"
  python -m repro.prosdocc.make_config --track "$TRACK" --variant "$VARIANT" --gpus 1 --batch 1 \
    --precision fp32 --output "$CONFIG" --work-dir "$NODE_ROOT/evaluation/$TRACK/latency_$VARIANT"
  python -m repro.prosdocc.latency_profile --config "$CONFIG" \
    --checkpoint "projects/ProSDOcc/ckpt_final/${TRACK}_${VARIANT}.pth" \
    --output "$RUN_ROOT/artifacts/verify/${TRACK}-${VARIANT}-latency.json"
done
