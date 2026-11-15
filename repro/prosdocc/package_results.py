"""CPU-only export of this run; never includes datasets or the conda prefix."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tarfile


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    run = json.loads(Path(__file__).with_name('run.json').read_text())
    assert socket.gethostname().split('.')[0] == run['node']
    root, node = Path(run['remote_root']), Path(run['node_root'])
    assert (node / 'RUN_OWNER').read_text().strip() == run['run_id']
    export = node / 'export'
    export.mkdir(exist_ok=True)
    env = Path(run['env_prefix'])
    for name, cmd in [
        ('pip-freeze.txt', [str(env/'bin/python'), '-m', 'pip', 'freeze']),
        ('python-version.txt', [str(env/'bin/python'), '--version']),
        ('conda-explicit.txt', ['/Midgard/home/hongen/miniforge3/bin/mamba',
                                'list', '-p', str(env), '--explicit']),
    ]:
        output = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        (root/'artifacts'/name).write_text(output)
    sources = []
    for directory, prefix in [(root/'artifacts', 'artifacts'), (root/'logs', 'logs'),
                              (node/'work', 'work'), (node/'evaluation', 'evaluation')]:
        if directory.exists():
            for path in sorted(directory.rglob('*')):
                if (path.is_file() and not path.is_symlink()
                        and not (prefix == 'logs' and os.getenv('SLURM_JOB_ID', 'nojob') in path.stem)):
                    sources.append((path, str(Path(prefix)/path.relative_to(directory))))
    for name in ['infraocc_infos_train.pkl', 'infraocc_infos_val.pkl',
                 'prosd_camera_valid_indices.json']:
        path = node/'data/infraocc'/name
        assert path.is_file(), path
        sources.append((path, 'metadata/'+name))
    assert any(name.endswith('results.pkl') for _, name in sources), 'No saved predictions to preserve'
    manifest = [dict(path=name, bytes=p.stat().st_size, sha256=sha256(p)) for p, name in sources]
    manifest_path = export/'manifest.json'
    manifest_path.write_text(json.dumps(dict(run_id=run['run_id'], files=manifest), indent=2)+'\n')
    archive = export/(run['run_id']+'.tar.gz')
    temporary = archive.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=1, dereference=False) as tar:
        tar.add(manifest_path, arcname='manifest.json', recursive=False)
        for path, name in sources:
            tar.add(path, arcname=name, recursive=False)
    os.replace(temporary, archive)
    report = dict(complete=True, run_id=run['run_id'], archive=str(archive),
                  bytes=archive.stat().st_size, sha256=sha256(archive), files=len(sources),
                  unpacked_bytes=sum(v['bytes'] for v in manifest))
    (root/'artifacts/export.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
