"""Wait for all tracks, download and hash results, then clean this run only."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import time

from .controller import Controller, ROOT, RUN, SSH, REMOTE, NODE, remote
from .package_results import sha256


def write_status(path, **value):
    value['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    os.replace(temp, path)


def fetch_report(path):
    return json.loads(remote('cat '+shlex.quote(REMOTE+'/artifacts/'+path)))


def submit_cpu(key, command, hours=2, memory=8):
    args = ['sbatch', '--parsable', '--partition=pdebug', '--nodes=1', '--ntasks=1',
            '--chdir='+REMOTE+'/code',
            '--nodelist='+RUN['node'], '--gres=gpu:0', '--cpus-per-task=2',
            f'--mem={memory}G', f'--time={hours:02d}:00:00', '--job-name=psd-'+key,
            '--output='+REMOTE+'/logs/'+key+'-%j.out',
            '--error='+REMOTE+'/logs/'+key+'-%j.err', '--wrap', command]
    response = remote(shlex.join(args))
    assert re.fullmatch(r'\d+(?:;[^\s]+)?', response), response
    return int(response.split(';')[0])


def await_job(job):
    # Use accounting on moria; do not construct a second model controller.
    while True:
        result = Controller.status(None, job)
        if result['state'] == 'COMPLETED' and result['code'] == 0:
            return
        if result['state'] in ('FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL'):
            raise RuntimeError(f'Export/cleanup job {job}: {result}')
        time.sleep(30)


def all_run_jobs_terminal(state):
    ids = [state['cpu_job'], state['prepare_job']]
    ids += [v['job_id'] for v in state['jobs'].values()]
    for job in ids:
        s = Controller.status(None, job)
        assert s['state'] in ('COMPLETED', 'FAILED', 'CANCELLED', 'OUT_OF_MEMORY'), (job, s)


def extract_verified(archive, target):
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for item in members:
            path = Path(item.name)
            if path.is_absolute() or '..' in path.parts or not item.isfile():
                raise ValueError(f'Unsafe/nonregular archive member: {item.name}')
        assert len({m.name for m in members}) == len(members), 'Duplicate archive member'
        tar.extractall(target, members=members)
    manifest = json.loads((target/'manifest.json').read_text())
    assert manifest['run_id'] == RUN['run_id']
    expected = {'manifest.json'} | {v['path'] for v in manifest['files']}
    actual = {str(p.relative_to(target)) for p in target.rglob('*') if p.is_file()}
    assert actual == expected, (actual-expected, expected-actual)
    for item in manifest['files']:
        path = target/item['path']
        assert path.stat().st_size == item['bytes'] and sha256(path) == item['sha256'], path
    return len(manifest['files'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true', help='check readiness, then exit if still training')
    args = parser.parse_args()
    folder = ROOT/'reports/prosdocc'
    status_path = folder/'finalization.json'
    while True:
        state = json.loads((folder/'controller.json').read_text())
        if state.get('phase') == 'ready_for_verified_download':
            break
        if args.once:
            print(json.dumps(dict(ready=False, phase=state.get('phase'))))
            return
        if state.get('phase') == 'stopped_on_error':
            # Controller fixes/restarts are manual; retain all diagnostic files.
            write_status(status_path, phase='waiting_for_controller_recovery', complete=False)
        time.sleep(30)
    all_run_jobs_terminal(state)
    remote('cp '+shlex.quote(REMOTE+'/code/repro/prosdocc/run.json')+' '+
           shlex.quote(REMOTE+'/artifacts/run.json'))
    # Keep controller evidence with the export, before node-local paths vanish.
    subprocess.run(['rsync', '-a', '-e', shlex.join(SSH[:-1]),
                    str(folder/'controller.json'),
                    'hongen@moria.csc.kth.se:'+REMOTE+'/artifacts/controller.json'], check=True)
    job = submit_cpu('export', shlex.join([RUN['env_prefix']+'/bin/python', '-m',
                         'repro.prosdocc.package_results']), hours=4, memory=8)
    # sbatch starts in the requested code directory, independent of moria cwd.
    write_status(status_path, phase='packaging', job_id=job, complete=False)
    await_job(job)
    export = fetch_report('export.json')
    assert export['complete'] and export['run_id'] == RUN['run_id']
    assert export['archive'] == NODE+'/export/'+RUN['run_id']+'.tar.gz'
    if shutil.disk_usage(folder).free < export['bytes'] + export['unpacked_bytes'] + 10*1024**3:
        raise RuntimeError('Insufficient local disk for archive and verified extraction; remote files retained')
    archive = folder/(RUN['run_id']+'.tar.gz')
    partial = archive.with_suffix('.partial')
    command = shlex.join(['srun', '--partition=pdebug', '--nodes=1', '--ntasks=1',
                          '--nodelist='+RUN['node'], '--gres=gpu:0', '--cpus-per-task=1',
                          '--mem=256M', '--time=04:00:00', 'cat', export['archive']])
    write_status(status_path, phase='downloading', complete=False, expected=export)
    with partial.open('wb') as stream, (folder/'download.log').open('ab') as log:
        result = subprocess.run(SSH+[command], stdout=stream, stderr=log)
    assert result.returncode == 0, 'Download failed; remote files retained'
    assert partial.stat().st_size == export['bytes'] and sha256(partial) == export['sha256'], 'Archive verification failed; no cleanup'
    os.replace(partial, archive)
    target = folder/'downloaded'
    count = extract_verified(archive, target)
    verification = dict(complete=True, run_id=RUN['run_id'], archive_sha256=export['sha256'],
                        files=count, local_results=str(target))
    receipt = folder/'download_verified.json'
    receipt.write_text(json.dumps(verification, indent=2)+'\n')
    # Recompute all saved final metrics on the original local InfraOcc labels.
    for track in RUN['tracks']:
        for kind in ('author', 'trained'):
            directory = target/'evaluation'/track/kind
            if not (directory/'results.pkl').is_file():
                continue
            cmd = ['/home/students2026/miniconda3/envs/infraocc-surroundocc/bin/python',
                   '-m', 'repro.prosdocc.recompute', '--predictions', str(directory/'results.pkl'),
                   '--infos', str(target/'metadata/infraocc_infos_val.pkl'),
                   '--output', str(directory/'locally_recomputed.json')]
            if track != 'l':
                cmd += ['--valid-indices', str(target/'metadata/prosd_camera_valid_indices.json')]
            # Local path is configured below rather than downloading another dataset.
            subprocess.run(cmd, cwd=ROOT, check=True)
            saved = json.loads((directory/'recomputed_metrics.json').read_text())
            local = json.loads((directory/'locally_recomputed.json').read_text())
            assert saved['confusion_matrix'] == local['confusion_matrix'], (track, kind)
    if not state.get('complete'):
        # Capacity-stopped tracks are not completed 36-epoch experiments.
        # Preserve the expensive prepared environment/data for a revised run,
        # while still securing all diagnostic results locally.
        write_status(status_path, phase='downloaded_verified_training_incomplete',
                     complete=False, cluster_retained=True, local_results=str(target),
                     archive_sha256=export['sha256'], tracks=state['tracks'])
        return
    all_run_jobs_terminal(state)
    subprocess.run(['rsync', '-a', '-e', shlex.join(SSH[:-1]), str(receipt),
                    'hongen@moria.csc.kth.se:'+REMOTE+'/artifacts/download_verified.json'], check=True)
    # Only the run-owned node directory and dedicated run-owned environment
    # are removed. Shared miniforge package caches and other environments stay.
    cleanup_script = REMOTE+'/code/repro/prosdocc/cleanup_verified.py'
    cleanup = submit_cpu('cleanup', shlex.join([RUN['env_prefix']+'/bin/python', cleanup_script]), hours=1)
    write_status(status_path, phase='cleaning_node_copy', complete=False, job_id=cleanup)
    await_job(cleanup)
    cleanup_report = fetch_report('cleanup.json')
    assert cleanup_report['complete'] and cleanup_report['node_root_removed']
    assert cleanup_report['environment_removed']
    write_status(status_path, phase='downloaded_verified_and_cleaned', complete=True,
                 local_results=str(target), archive_sha256=export['sha256'], cleanup=cleanup_report)


if __name__ == '__main__':
    main()
