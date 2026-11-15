"""Remove exactly this run's node copy after receiving a verified local receipt."""
import json
from pathlib import Path
import shutil
import socket


def main():
    run = json.loads(Path(__file__).with_name('run.json').read_text())
    assert socket.gethostname().split('.')[0] == run['node']
    root, node = Path(run['remote_root']), Path(run['node_root'])
    assert str(node) == '/local_storage/users/hongen/infraocc-prosdocc/'+run['run_id']
    assert not node.is_symlink() and (node/'RUN_OWNER').read_text().strip() == run['run_id']
    env = Path(run['env_prefix'])
    assert str(env) == '/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc'
    assert not env.is_symlink() and (env/'PROSD_RUN_OWNER').read_text().strip() == run['run_id']
    receipt = json.loads((root/'artifacts/download_verified.json').read_text())
    export = json.loads((root/'artifacts/export.json').read_text())
    state = json.loads((root/'artifacts/controller.json').read_text())
    assert receipt['complete'] and receipt['run_id'] == run['run_id']
    assert receipt['archive_sha256'] == export['sha256']
    assert state['phase'] == 'ready_for_verified_download'
    assert state['complete'], 'Incomplete model training must retain preparation for recovery'
    assert set(state['tracks']) == set(run['tracks'])
    assert all(track['terminal'] for track in state['tracks'].values())
    # squeue is a scheduler query, not sacct's missing compute-node library.
    import subprocess
    queued = subprocess.check_output(['squeue', '-h', '-u', run['account'], '-o', '%i|%j'], text=True)
    for line in queued.splitlines():
        job_id, name = line.split('|', 1)
        if name.startswith('psd-') and name.endswith(run['run_id'].split('T')[-1]):
            raise RuntimeError(f'Model job still queued: {job_id} {name}')
    shutil.rmtree(node)
    shutil.rmtree(env)
    report = dict(complete=not node.exists() and not env.exists(), run_id=run['run_id'],
                  node_root_removed=not node.exists(), environment_removed=not env.exists(),
                  removed_paths=[str(node),str(env)], retained_shared_root=str(root))
    (root/'artifacts/cleanup.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
