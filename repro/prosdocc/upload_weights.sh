#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
tar -h -C "$REPO_ROOT/projects/ProSDOcc" -cf - ckpt_final checkpoints |
  ssh -T -F /home/students2026/Hongen_sshkey/.ssh/config \
    -i /home/students2026/Hongen_sshkey/.ssh/rplcluster_rsa -p 2222 \
    -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no \
    -o ConnectTimeout=15 hongen@moria.csc.kth.se \
    "srun --partition=pdebug --nodes=1 --ntasks=1 --nodelist=arwen --cpus-per-task=2 --gres=gpu:0 --mem=4G --time=02:00:00 bash -c 'mkdir -p /local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z/weights; tar -C /local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z/weights -xf -'"
printf '%s WEIGHT_TRANSFER_COMPLETE\n' "$(date -Is)"
