#!/usr/bin/env bash
#SBATCH --job-name=psd-v-t12
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --array=1-22%8
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%A_%a.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%A_%a.err
# Paper Table 12 re-anchoring evaluations (x translation, +yaw), one spec line per task.
set -euo pipefail
cd /Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/code
SPEC=$(sed -n "${SLURM_ARRAY_TASK_ID}p" repro/prosdocc/table12_specs.txt)
test -n "$SPEC"
echo "task ${SLURM_ARRAY_TASK_ID}: $SPEC"
# shellcheck disable=SC2086
exec bash repro/prosdocc/verify_eval.sbatch $SPEC
