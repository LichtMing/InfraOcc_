#!/usr/bin/env bash
#SBATCH --job-name=psd-v-cleanup
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.err
# CPU-only. Uses the system python because the run's conda env is deleted.
set -euo pipefail
test "$(hostname -s)" = arwen
cd /
exec /usr/bin/python3 -I /Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/artifacts/cleanup_checkpoint_verification.py
