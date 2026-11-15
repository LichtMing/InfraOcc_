"""Persistent workstation controller; Slurm accounting is queried on moria."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


ROOT=Path(__file__).resolve().parents[2]
RUN=json.loads((Path(__file__).with_name('run.json')).read_text())
REMOTE=RUN['remote_root']
NODE=RUN['node_root']
SSH=['ssh','-T','-F','/home/students2026/Hongen_sshkey/.ssh/config',
     '-i','/home/students2026/Hongen_sshkey/.ssh/rplcluster_rsa','-p','2222',
     '-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no',
     '-o','ConnectTimeout=10','hongen@moria.csc.kth.se']
REFERENCE={'c':dict(gIoU=89.08,mIoUall=60.08,mIoUdyn=28.97,mIoUsta=83.42),
           'l':dict(gIoU=90.86,mIoUall=63.66,mIoUdyn=33.87,mIoUsta=85.99),
           'm':dict(gIoU=91.78,mIoUall=65.87,mIoUdyn=37.92,mIoUsta=86.82)}


def remote(command):
    result=subprocess.run(SSH+[command],text=True,capture_output=True,timeout=60)
    if result.returncode:
        raise RuntimeError(f'SSH command failed ({result.returncode}): {result.stderr[-1500:]}')
    return result.stdout.strip()


class Controller:
    def __init__(self,cpu_job,prepare_job):
        self.path=ROOT/'reports/prosdocc/controller.json'
        if self.path.exists():
            self.state=json.loads(self.path.read_text())
            assert self.state['run_id']==RUN['run_id']
            if cpu_job:
                self.state['cpu_job']=int(cpu_job)
        else:
            self.state=dict(run_id=RUN['run_id'],cpu_job=int(cpu_job),jobs={},tracks={},phase='waiting_for_admission',complete=False)
        self.save()
        self.state['prepare_job']=int(prepare_job)
        self.state.pop('error', None)
        self.state['phase']='waiting_for_admission'
        self.save()

    def save(self):
        self.state['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.state,indent=2)+'\n')
        os.replace(temp,self.path)

    def status(self,job):
        output=remote(f'sacct -X -n -P -j {int(job)} --format=JobIDRaw,State,ExitCode,ElapsedRaw')
        rows=[line.split('|') for line in output.splitlines() if line.split('|')[0]==str(job)]
        if not rows:
            return dict(state='UNKNOWN',code=None,elapsed_s=0)
        row=rows[-1]
        return dict(state=row[1].split()[0].rstrip('+'),code=int(row[2].split(':')[0]),elapsed_s=int(row[3]))

    def wait(self,job,partial=False,allow_failure=False):
        transient_failures=0
        while True:
            try:
                status=self.status(job)
                transient_failures=0
            except (RuntimeError,subprocess.TimeoutExpired):
                transient_failures+=1
                if transient_failures>=5:
                    raise
                time.sleep(30)
                continue
            self.state['active_job']=int(job)
            self.state['active_job_status']=status
            self.save()
            if status['state']=='COMPLETED' and status['code']==0:
                return status
            if status['state'] in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED'):
                if partial and status['state']=='FAILED' and status['code']==75:
                    return status
                if allow_failure:
                    return status
                raise RuntimeError(f'Job {job} did not pass: {status}')
            if status['state']=='PENDING':
                detail=remote(f'scontrol show job -o {int(job)}')
                if 'Reason=DependencyNeverSatisfied' in detail:
                    parents=re.search(r'Dependency=([^ ]+)',detail)
                    ids=re.findall(r'(?:afterok:|:)(\d+)',parents.group(1)) if parents else []
                    for parent in ids:
                        p=self.status(int(parent))
                        if p['state'] in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL'):
                            raise RuntimeError(f'Admission dependency {parent} failed: {p}')
            time.sleep(30)

    def artifact(self,path):
        text=remote('cat '+shlex.quote(REMOTE+'/artifacts/'+path))
        obj=json.loads(text)
        local=ROOT/'reports/prosdocc/artifacts'/path
        local.parent.mkdir(parents=True,exist_ok=True)
        local.write_text(json.dumps(obj,indent=2)+'\n')
        return obj

    def submit(self,key,command,gpus,cpus,memory,hours=3,dependency=None,dependency_type='afterany'):
        if key in self.state['jobs']:
            return self.state['jobs'][key]['job_id']
        name='psd-'+key+'-'+RUN['run_id'].split('T')[-1]
        args=['sbatch','--parsable','--partition=pdebug','--nodes=1','--ntasks=1',
              '--nodelist=arwen',f'--gres=gpu:{gpus}',f'--cpus-per-task={cpus}',
              f'--mem={memory}G',f'--time={hours:02d}:00:00',f'--job-name={name}',
              '--signal=B:USR1@300',f'--output={REMOTE}/logs/{name}-%j.out',
              f'--error={REMOTE}/logs/{name}-%j.err']
        if dependency:
            assert dependency_type in ('afterany','afterok')
            args.append(f'--dependency={dependency_type}:{int(dependency)}')
        args+=['--wrap',command]
        result=remote(shlex.join(args))
        if not re.fullmatch(r'\d+(?:;[^\s]+)?',result):
            raise RuntimeError(f'Unexpected sbatch reply: {result}')
        job=int(result.split(';')[0])
        self.state['jobs'][key]=dict(job_id=job,name=name,gpus=gpus,cpus=cpus,memory_gib=memory,command=command)
        self.save()
        print(json.dumps(dict(submitted=key,job_id=job,gpus=gpus)),flush=True)
        return job

    def is_cuda_oom(self,key):
        name=self.state['jobs'][key]['name']
        job=self.state['jobs'][key]['job_id']
        paths=[f'{REMOTE}/logs/{name}-{job}.{suffix}' for suffix in ('out','err')]
        code='from pathlib import Path; import json; text="\\n".join(Path(p).read_text(errors="replace") for p in '+repr(paths)+'); print(json.dumps({"cuda_oom":("CUDA out of memory" in text or "CUDA error: out of memory" in text)}))'
        return json.loads(remote('python3 -c '+shlex.quote(code)))['cuda_oom']

    def submit_evaluation(self,track,kind,checkpoint,dependency=None):
        key=f'{track}-{kind}'
        command=shlex.join(['bash',REMOTE+'/code/repro/prosdocc/evaluate.sh',track,kind,checkpoint])
        return self.submit(key,command,1,4,24,hours=4,dependency=dependency)

    def evaluate(self,track,kind,checkpoint,dependency=None):
        job=self.submit_evaluation(track,kind,checkpoint,dependency)
        self.wait(job)
        value=self.artifact(f'{track}/{kind}_metrics.json')
        assert value['complete'] and value['frames']==(1970 if track=='l' else 1968),value
        return job,value

    def pilot(self,track):
        for gpus,batch,precision in [(4,4,'fp32'),(4,4,'amp_cp'),(8,2,'amp_cp')]:
            stage=f'pilot_{gpus}x{batch}_{precision}'
            key=f'{track}-{stage}'
            command=shlex.join(['bash',REMOTE+'/code/repro/prosdocc/gpu_job.sh',track,stage,str(gpus),str(batch),precision])
            job=self.submit(key,command,gpus,24 if gpus==4 else 40,128 if gpus==4 else 192,
                            hours=2,dependency=self.state['prepare_job'],dependency_type='afterok')
            result=self.wait(job,allow_failure=True)
            if result['state']=='COMPLETED' and result['code']==0:
                value=self.artifact(f'{track}/{stage}.json')
                assert value['phase']=='pilot_complete' and value['optimizer_updates']>=100 and value['parameters_changed']
                return dict(gpus=gpus,batch=batch,precision=precision,pilot=value,pilot_job=job)
            if not self.is_cuda_oom(key):
                raise RuntimeError(f'{key} failed for a reason other than CUDA capacity: {result}')
        return None

    def train(self,track,choice):
        checkpoint=None
        parent=choice['pilot_job']
        for segment in range(1,RUN['max_segments_per_track']+1):
            stage='first_epoch' if segment==1 else f'train{segment:02d}'
            args=['bash',REMOTE+'/code/repro/prosdocc/gpu_job.sh',track,stage,
                  str(choice['gpus']),str(choice['batch']),choice['precision']]
            if checkpoint:
                args.append(checkpoint)
            g=choice['gpus']
            job=self.submit(f'{track}-{stage}',shlex.join(args),g,24 if g==4 else 40,
                            128 if g==4 else 192,hours=47,dependency=parent)
            result=self.wait(job,partial=True)
            value=self.artifact(f'{track}/{stage}.json')
            if value['phase']=='complete':
                assert result['state']=='COMPLETED' and value['completed_epochs']==36,value
                return job,value['checkpoint']
            assert result['code']==75 and value['phase']=='partial',value
            assert value['checkpoint_sha256'] and value['completed_epochs']<36,value
            checkpoint=value['checkpoint']
            parent=job
        raise RuntimeError(f'{track} exceeded the approved continuation segment limit')

    def run(self):
        self.wait(self.state['cpu_job'])
        self.state['phase']='model_admission'
        self.save()
        # Independent reference-checkpoint inference can overlap CPU target
        # preparation. Formal training still runs one track at a time.
        for track in RUN['tracks']:
            if not self.state['tracks'].get(track,{}).get('terminal'):
                self.submit_evaluation(track,'author',REMOTE+f'/code/projects/ProSDOcc/ckpt_final/{track}_prosd.pth')
        for track in RUN['tracks']:
            if self.state['tracks'].get(track,{}).get('terminal'):
                continue
            self.state['current_track']=track
            self.save()
            self.artifact(f'{track}_checkpoint_audit.json')
            _,reference=self.evaluate(track,'author',REMOTE+f'/code/projects/ProSDOcc/ckpt_final/{track}_prosd.pth')
            delta={key:reference[key]-value for key,value in REFERENCE[track].items()}
            self.state['tracks'].setdefault(track,{})['reference_delta']=delta
            self.save()
            if max(abs(v) for v in delta.values())>1.0:
                raise RuntimeError(f'{track} author-checkpoint discrepancy needs investigation: {delta}')
            # Author-weight inference reads full-resolution GT only. It can
            # overlap generation of training-only multi-scale targets.
            self.state['phase']='training_admission'
            self.save()
            choice=self.pilot(track)
            if choice is None:
                self.state['tracks'][track].update(terminal=True,status='stopped_gpu_capacity')
                self.save()
                continue
            self.state['tracks'][track]['choice']=choice
            self.state['phase']='training'
            self.save()
            job,checkpoint=self.train(track,choice)
            _,metrics=self.evaluate(track,'trained',checkpoint,dependency=job)
            self.state['tracks'][track].update(terminal=True,status='trained_and_evaluated',metrics=metrics,checkpoint=checkpoint)
            self.save()
        self.state['phase']='ready_for_verified_download'
        self.state['complete']=all(v['status']=='trained_and_evaluated' for v in self.state['tracks'].values())
        self.save()
        print('MODEL_PIPELINE_FINISHED; results require verified download before cleanup',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cpu-job',type=int,required=True)
    p.add_argument('--prepare-job',type=int,required=True)
    p.add_argument('--retry-key',action='append',default=[])
    args=p.parse_args()
    controller=Controller(args.cpu_job,args.prepare_job)
    for key in args.retry_key:
        previous=controller.state['jobs'][key]
        status=controller.status(previous['job_id'])
        assert status['state'] in ('FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY'),status
        controller.state.setdefault('failed_attempts',[]).append(dict(key=key,**previous,status=status))
        del controller.state['jobs'][key]
        controller.save()
    try:
        controller.run()
    except BaseException as exc:
        controller.state.update(phase='stopped_on_error',error=str(exc),complete=False)
        controller.save()
        raise


if __name__=='__main__':
    main()
