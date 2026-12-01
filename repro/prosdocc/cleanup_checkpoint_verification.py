"""Remove this run's cluster copies after checkpoint-only verification (stdlib only).

Run on arwen with the system python (the run's conda env is one of the targets):
    /usr/bin/python3 -I cleanup_checkpoint_verification.py
Deletes exactly: NODE_ROOT (data, weights, MMCV build, evaluations, caches),
the run's conda env, the shared-Home code checkout and the export staging dir.
Keeps RUN_ROOT/artifacts, RUN_ROOT/logs and bootstrap.sh. Refuses unless the
local download receipt matches the export manifests, every evaluation and every
cluster-generated data file is in the export, and nothing uses the paths.
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

RUN_ID = 'prosd_20261115T015944Z'
RUN_ROOT = Path('/Midgard/home/hongen/projects/InfraOcc-ProSDOcc') / RUN_ID
NODE_ROOT = Path('/local_storage/users/hongen/infraocc-prosdocc') / RUN_ID
ENV = Path('/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc')
CODE, EXPORT = RUN_ROOT / 'code', RUN_ROOT / 'export_verify'
TARGETS = [NODE_ROOT, ENV, CODE, EXPORT]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def under(path, roots):
    return any(path == r or r in path.parents for r in roots)


def busy(roots):
    """Processes of this user (other than this job's own chain) using a target path."""
    mine, ancestors, hits = os.getuid(), set(), []
    pid = os.getpid()
    while pid > 1:
        ancestors.add(pid)
        pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) in ancestors:
            continue
        try:
            if proc.stat().st_uid != mine:
                continue
            links = [proc / 'cwd', proc / 'exe'] + list((proc / 'fd').iterdir())
            for link in links:
                target = Path(os.readlink(link))
                if target.is_absolute() and under(target, roots):
                    hits.append(f'{proc.name}: {link.name} -> {target}')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return hits


def main():
    assert socket.gethostname().split('.')[0] == 'arwen'
    run = json.loads((RUN_ROOT / 'artifacts/run.json').read_text())
    assert run['run_id'] == RUN_ID and run['account'] == 'hongen'
    assert Path(run['node_root']) == NODE_ROOT and Path(run['env_prefix']) == ENV
    for target in TARGETS:
        assert target.is_dir() and not target.is_symlink(), target
        assert os.path.realpath(target) == str(target), target
    assert (NODE_ROOT / 'RUN_OWNER').read_text().strip() == RUN_ID
    assert (ENV / 'PROSD_RUN_OWNER').read_text().strip() == RUN_ID
    assert not RUN_ROOT.is_symlink() and os.path.realpath(RUN_ROOT) == str(RUN_ROOT)

    receipt = json.loads((RUN_ROOT / 'artifacts/verify_download_receipt.json').read_text())
    assert receipt['complete'] and receipt['run_id'] == RUN_ID
    assert receipt['archives_manifest_sha256'] == sha256_file(EXPORT / 'archives.sha256')
    assert receipt['run_root_manifest_sha256'] == sha256_file(EXPORT / 'run_root_files.sha256')
    assert receipt['dirs_sha256'] == sha256_file(EXPORT / 'dirs.txt')
    exported = set((EXPORT / 'dirs.txt').read_text().split())
    current = {str(p.parent.relative_to(NODE_ROOT / 'evaluation'))
               for p in (NODE_ROOT / 'evaluation').glob('*/*/results.pkl') if p.parent.name != 'author'}
    assert current == exported, f'evaluations not in the export: {sorted(current - exported)}'
    assert receipt['generated_data_manifest_sha256'] == sha256_file(EXPORT / 'generated_data.files.sha256')
    assert receipt['generated_data_list_sha256'] == sha256_file(EXPORT / 'generated_data.list')
    assert receipt['generated_data_archive_sha256'] == sha256_file(EXPORT / 'generated_data.tar.gz')
    uploaded = {json.loads(line)['path'] for line in open(RUN_ROOT / 'artifacts/source_manifest.jsonl')}
    data = NODE_ROOT / 'data/infraocc'
    generated = {str(p.relative_to(data)) for p in data.rglob('*')
                 if (p.is_file() or p.is_symlink()) and str(p.relative_to(data)) not in uploaded}
    listed = set((EXPORT / 'generated_data.list').read_text().splitlines())
    assert generated == listed, f'generated data not exported: {sorted(generated - listed)[:5]}'

    own = os.environ.get('SLURM_JOB_ID', '')
    queued = subprocess.check_output(['squeue', '-h', '-u', 'hongen', '-o', '%A|%j'], text=True)
    others = [l for l in queued.splitlines() if l.split('|')[1].startswith('psd-') and l.split('|')[0] != own]
    assert not others, f'run jobs still queued or running: {others}'
    hits = busy(TARGETS)
    assert not hits, hits

    removed = []
    for target in TARGETS:
        shutil.rmtree(target)
        removed.append(dict(path=str(target), removed=not target.exists()))
    parent = NODE_ROOT.parent
    if parent.is_dir() and not parent.is_symlink() and not any(parent.iterdir()):
        parent.rmdir()
    report = dict(complete=all(r['removed'] for r in removed), run_id=RUN_ID, removed=removed,
                  node_parent_removed=not parent.exists(),
                  retained=[str(RUN_ROOT / 'artifacts'), str(RUN_ROOT / 'logs'), str(RUN_ROOT / 'bootstrap.sh')])
    (RUN_ROOT / 'artifacts/cleanup_checkpoint_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
