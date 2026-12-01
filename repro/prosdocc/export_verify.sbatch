#!/usr/bin/env bash
#SBATCH --job-name=psd-v-export
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.err
# CPU-only. Packs every checkpoint-verification evaluation directory on arwen
# (all NODE_ROOT/evaluation/<track>/<kind> with results.pkl, except the author
# runs already exported in the first archive) into one tar.gz per directory on
# shared Home, with per-file and per-archive SHA-256, plus a manifest of the
# whole shared run root. Read-only on NODE_ROOT.
set -euo pipefail
test "$(hostname -s)" = arwen
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
OUT=$RUN_ROOT/export_verify
test ! -e "$OUT"
test ! -L "$NODE_ROOT" && test -d "$NODE_ROOT/evaluation"
mkdir "$OUT"
cd "$NODE_ROOT/evaluation"

find . -mindepth 3 -maxdepth 3 -type f -name results.pkl ! -path './*/author/*' -printf '%h\n' \
  | sed 's#^\./##' | sort > "$OUT/dirs.txt"
echo "verification directories: $(wc -l < "$OUT/dirs.txt")"

pack() {  # $1 = <track>/<kind>
  local name=${1//\//__}
  find "$1" -type f -print0 | sort -z | xargs -0 sha256sum > "$OUT/$name.files.sha256"
  tar -cf - "$1" | gzip -6 > "$OUT/$name.tar.gz"
  sha256sum "$OUT/$name.tar.gz" | sed "s#$OUT/##" > "$OUT/$name.tar.gz.sha256"
}
export -f pack
export OUT
xargs -a "$OUT/dirs.txt" -P 4 -I{} bash -c 'pack "$@"' _ {}

# Files on the node created after the first export that are not in this export.
find "$NODE_ROOT" -xdev -type f -newer "$RUN_ROOT/artifacts/export.json" \
  ! -path "$NODE_ROOT/tmp/*" ! -path "$NODE_ROOT/torch-cache/*" -printf '%P\n' | sort \
  | grep -v -F -f <(sed 's#^#evaluation/#; s#$#/#' "$OUT/dirs.txt") > "$OUT/node_unexported_new_files.txt" || true
du -sh "$NODE_ROOT"/* > "$OUT/node_root_du.txt"

cat "$OUT"/*.tar.gz.sha256 > "$OUT/archives.sha256"
(cd "$RUN_ROOT" && find . -path ./export_verify -prune -o -type f ! -name "psd-v-export-${SLURM_JOB_ID}.*" -print0 \
  | sort -z | xargs -0 sha256sum) \
  > "$OUT/run_root_files.sha256"
(cd "$RUN_ROOT" && find . -path ./export_verify -prune -o -type l -printf '%p -> %l\n' | sort) \
  > "$OUT/run_root_symlinks.txt"
du -sh "$OUT"
echo "unexported new node files: $(wc -l < "$OUT/node_unexported_new_files.txt")"
cat "$OUT/node_root_du.txt"
echo export_verify ok
