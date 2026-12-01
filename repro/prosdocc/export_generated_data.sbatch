#!/usr/bin/env bash
#SBATCH --job-name=psd-v-export-data
#SBATCH --partition=pdebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=arwen
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.out
#SBATCH --error=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z/logs/%x-%j.err
# CPU-only. Packs every file under NODE_ROOT/data/infraocc that is not in the
# upload manifest (i.e. generated on the cluster: multi-scale GT labels, info
# PKLs, jsonl indices) so the node copy can be deleted. Read-only on NODE_ROOT.
set -euo pipefail
test "$(hostname -s)" = arwen
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
OUT=$RUN_ROOT/export_verify
test -d "$OUT" && test ! -e "$OUT/generated_data.tar.gz"
cd "$NODE_ROOT/data/infraocc"
/usr/bin/python3 -I -c '
import json, os, sys
src = {json.loads(line)["path"] for line in open(sys.argv[1])}
out = []
for d, dirs, files in os.walk("."):
    dirs.sort()
    out += [os.path.join(d, f)[2:] for f in sorted(files) if os.path.join(d, f)[2:] not in src]
open(sys.argv[2], "w").write("".join(r + "\n" for r in out))
print("upload manifest", len(src), "generated", len(out))
' "$RUN_ROOT/artifacts/source_manifest.jsonl" "$OUT/generated_data.list"
tr '\n' '\0' < "$OUT/generated_data.list" | xargs -0 sha256sum > "$OUT/generated_data.files.sha256"
tar -cf - -T "$OUT/generated_data.list" | gzip -6 > "$OUT/generated_data.tar.gz"
(cd "$OUT" && sha256sum generated_data.tar.gz > generated_data.tar.gz.sha256)
ls -l "$OUT"/generated_data.*
echo export_generated_data ok
