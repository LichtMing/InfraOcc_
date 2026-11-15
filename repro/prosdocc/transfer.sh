#!/usr/bin/env bash
# Copy independent archive streams; each completed part is resumable.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SOURCE="$REPO_ROOT/data/infraocc"
DEST=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z/data/infraocc
STATE="$REPO_ROOT/reports/prosdocc/transfer"
mkdir -p "$STATE"
SSH=(ssh -T -F /home/students2026/Hongen_sshkey/.ssh/config
  -i /home/students2026/Hongen_sshkey/.ssh/rplcluster_rsa -p 2222
  -o BatchMode=yes -o StrictHostKeyChecking=yes -o UpdateHostKeys=no -o ConnectTimeout=15)
# The interactive rsync protocol was unreliable through this site's srun IO.
# A 1 MiB random stdin stream was SHA-256 verified before using tar streams.
for part in v1.0-trainval samples/CAM_FRONT samples/CAM_BACK samples/CAM_LEFT samples/CAM_RIGHT samples/LIDAR_TOP gts; do
  marker="$STATE/${part//\//_}.done"
  [[ ! -f "$marker" ]] || continue
  printf '%s BEGIN %s\n' "$(date -Is)" "$part"
  tar -C "$SOURCE" -cf - "$part" | "${SSH[@]}" hongen@moria.csc.kth.se \
    "srun --partition=pdebug --nodes=1 --ntasks=1 --nodelist=arwen --cpus-per-task=2 --gres=gpu:0 --mem=4G --time=06:00:00 tar -C '$DEST' -xf -"
  date -Is > "$marker"
  printf '%s COMPLETE %s\n' "$(date -Is)" "$part"
done
printf '%s DATA_TRANSFER_COMPLETE\n' "$(date -Is)"
