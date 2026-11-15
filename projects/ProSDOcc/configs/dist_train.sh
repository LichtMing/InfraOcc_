#!/usr/bin/env bash
# TORCH_DISTRIBUTED_DEBUG=DETAIL
# tmux new -s prosd_occ
# conda activate infraocc
# Optional: force GLOO without editing config 
# — export INFRAOCC_DIST_BACKEND=gloo

# ProSD-Occ 36-epoch launcher for the InfraOcc benchmark.

set -euo pipefail

if [ "$#" -lt 2 ]; then
  cat <<'EOF'
Usage:
  bash projects/ProSDOcc/configs/dist_train.sh <config> <gpus> [extra args...]

Before nohup:
  mkdir -p logs/prosd_occ

Released 36e configs:
  projects/ProSDOcc/configs/infraocc_c_4x4_36e_prosd.py
  projects/ProSDOcc/configs/infraocc_l_4x4_36e_prosd.py
  projects/ProSDOcc/configs/infraocc_m_4x4_36e_prosd.py

Recommended nohup commands:
  nohup bash projects/ProSDOcc/configs/dist_train.sh \
    projects/ProSDOcc/configs/infraocc_c_4x4_36e_prosd.py 4 \
    --work-dir work_dirs/prosd_occ/c_prosd_occ_4x4_36e \
    > logs/prosd_occ/c_prosd_occ_4x4_36e.log 2>&1 &

  nohup bash projects/ProSDOcc/configs/dist_train.sh \
    projects/ProSDOcc/configs/infraocc_l_4x4_36e_prosd.py 4 \
    --work-dir work_dirs/prosd_occ/l_prosd_occ_4x4_36e \
    > logs/prosd_occ/l_prosd_occ_4x4_36e.log 2>&1 &

  nohup bash projects/ProSDOcc/configs/dist_train.sh \
    projects/ProSDOcc/configs/infraocc_m_4x4_36e_prosd.py 4 \
    --work-dir work_dirs/prosd_occ/m_prosd_occ_4x4_36e \
    > logs/prosd_occ/m_prosd_occ_4x4_36e.log 2>&1 &
EOF
  exit 1
fi

CONFIG=$1
GPUS=$2
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-$((29500 + RANDOM % 500))}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
VISIBLE_CUDA_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3"}

REPO_ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$REPO_ROOT"

CUDA_VISIBLE_DEVICES="$VISIBLE_CUDA_DEVICES" \
PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" \
torchrun \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" \
  --nproc_per_node="$GPUS" \
  --master_port="$PORT" \
  tools/train.py \
  --config "$CONFIG" \
  --seed 0 \
  --launcher pytorch "${@:3}"
