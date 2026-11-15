"""Admission, progress and epoch-boundary continuation for author training."""
import json
import hashlib
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from mmcv.runner import HOOKS, Hook, get_dist_info, save_checkpoint


class ControlledStop(Exception):
    """All ranks stopped at a verified admission/continuation boundary."""


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(tmp, path)


@HOOKS.register_module()
class ProSDRunHook(Hook):
    def __init__(self, pilot_updates=0, stop_after_epoch=0, fingerprint='',
                 resume=False, max_pilot_iterations=500):
        self.pilot_updates = int(pilot_updates)
        self.stop_after_epoch = int(stop_after_epoch)
        self.fingerprint = fingerprint
        self.resume = resume
        self.max_pilot_iterations = max_pilot_iterations
        self.start = self.epoch_start = time.time()
        self.updates = self.skipped = 0
        self.last_optimizer_step = 0
        self.initial_parameters = []
        self.last_epoch_seconds = 0

    @staticmethod
    def _model(runner):
        return getattr(runner.model, 'module', runner.model)

    def _state(self, runner, phase, **extra):
        value=dict(phase=phase, complete=phase in ('pilot_complete', 'complete'),
                    job_id=os.getenv('SLURM_JOB_ID'), fingerprint=self.fingerprint,
                    epoch=runner.epoch, iteration=runner.iter,
                    optimizer_updates=self.updates, amp_skipped=self.skipped,
                    elapsed_s=time.time()-self.start,
                    peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
                    learning_rates=[float(g['lr']) for g in runner.optimizer.param_groups])
        value.update(extra)
        value.setdefault('completed_epochs',getattr(self,'completed_epochs',runner.epoch))
        value['iterations_per_epoch']=getattr(self,'iterations_per_epoch',None)
        value['checkpoint_sha256']=getattr(self,'checkpoint_sha256',None)
        return value

    @staticmethod
    def _rng_state():
        return dict(python=random.getstate(), numpy=np.random.get_state(),
                    torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())

    def before_run(self, runner):
        self.rank, self.world = get_dist_info()
        self.root = Path(runner.work_dir)
        if self.resume:
            states = runner.meta.get('rpl_rng_states')
            if states is None or len(states) != self.world:
                raise RuntimeError('Resume requires saved per-rank RNG states and the same world size')
            state = states[self.rank]
            random.setstate(state['python'])
            np.random.set_state(state['numpy'])
            torch.set_rng_state(state['torch'].cpu())
            torch.cuda.set_rng_state(state['cuda'].cpu())
            if runner.meta.get('rpl_fingerprint') != self.fingerprint:
                raise RuntimeError('Resume configuration/source fingerprint mismatch')
            restored=next((v for v in runner.optimizer.state.values() if 'step' in v),None)
            if restored is None and runner.epoch:
                raise RuntimeError('Continuation lost the trained optimizer state')
        model = self._model(runner)
        self.initial_parameters = [(name, p.detach().flatten()[:2048].cpu().clone())
                                   for name, p in model.named_parameters() if p.requires_grad][:6]
        if self.rank == 0:
            atomic_json(self.root/'status.json', self._state(runner, 'running',
                        parameters=sum(p.numel() for p in model.parameters()), world_size=self.world))
        self.completed_epochs = runner.epoch
        if not self.pilot_updates and not self.resume:
            self._save(runner, runner.epoch)

    def before_train_epoch(self, runner):
        self.epoch_start = time.time()
        self.iterations_per_epoch=len(runner.data_loader)
        deadline = float(os.getenv('SLURM_JOB_END_TIME', '0'))
        margin = max(900., self.last_epoch_seconds * 3.5)
        if runner.epoch and ((deadline and deadline-time.time()<margin) or (self.root/'REQUEST_STOP').exists()):
            self._stop(runner, 'partial', checkpoint=str(self.root/'rpl_latest.pth'))

    def after_train_iter(self, runner):
        loss = float(runner.outputs['loss'].detach())
        if not math.isfinite(loss):
            raise FloatingPointError(f'Non-finite author training loss at iteration {runner.iter}: {loss}')
        state = next((v for v in runner.optimizer.state.values() if 'step' in v), None)
        step = int(state['step']) if state is not None else 0
        if step > self.last_optimizer_step:
            self.updates += 1
        else:
            self.skipped += 1
        self.last_optimizer_step = step
        if self.rank == 0 and (runner.iter % 10 == 0):
            atomic_json(self.root/'status.json', self._state(runner, 'running', loss=loss))
            with (self.root/'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(self._state(runner, 'running', loss=loss))+'\n')
        if self.pilot_updates and self.updates >= self.pilot_updates:
            parameters = dict(self._model(runner).named_parameters())
            changed = any(not torch.equal(old, parameters[name].detach().flatten()[:2048].cpu())
                          for name, old in self.initial_parameters)
            if not changed:
                raise RuntimeError('No actual model parameter update detected')
            if self.world > 1:
                # Verify replicas after real optimization, rather than only DDP construction.
                sample = torch.cat([parameters[name].detach().flatten()[:128]
                                    for name, _ in self.initial_parameters]).float()
                if dist.get_backend() == 'gloo':
                    sample = sample.cpu()
                replicas = [torch.empty_like(sample) for _ in range(self.world)]
                dist.all_gather(replicas, sample)
                if any(not torch.allclose(sample, other, atol=1e-6, rtol=1e-5) for other in replicas):
                    raise RuntimeError('DDP parameter replicas diverged')
            self._stop(runner, 'pilot_complete', finite_loss=loss,
                       seconds_per_update=(time.time()-self.start)/self.updates,
                       parameters_changed=changed)
        if self.pilot_updates and runner.iter+1 >= self.max_pilot_iterations:
            raise RuntimeError('AMP pilot exceeded iteration budget without enough optimizer updates')
        if not self.pilot_updates and (self.root/'REQUEST_STOP').exists():
            self._stop(runner, 'partial', completed_epochs=self.completed_epochs,
                       discarded_current_epoch=True, checkpoint=str(self.root/'rpl_latest.pth'))

    def after_train_epoch(self, runner):
        self.last_epoch_seconds = time.time()-self.epoch_start
        self.completed_epochs = runner.epoch+1
        self._save(runner, self.completed_epochs)
        if self.stop_after_epoch and runner.epoch+1 >= self.stop_after_epoch:
            self._stop(runner, 'partial', completed_epochs=runner.epoch+1,
                       checkpoint=str(self.root/'rpl_latest.pth'))

    def _save(self, runner, completed_epochs):
        local = self._rng_state()
        states = [None] * self.world
        if self.world > 1:
            dist.all_gather_object(states, local)
        else:
            states[0] = local
        if self.rank == 0:
            meta = dict(runner.meta or {})
            meta.update(epoch=completed_epochs, iter=runner.iter,
                        rpl_rng_states=states, rpl_fingerprint=self.fingerprint)
            temporary = self.root/'rpl_latest.pth.tmp'
            save_checkpoint(self._model(runner), str(temporary), optimizer=runner.optimizer, meta=meta)
            os.replace(temporary, self.root/'rpl_latest.pth')
            sha=hashlib.sha256()
            with (self.root/'rpl_latest.pth').open('rb') as stream:
                for block in iter(lambda:stream.read(4*1024*1024),b''):
                    sha.update(block)
            self.checkpoint_sha256=sha.hexdigest()
            atomic_json(self.root/'status.json', self._state(runner, 'running',
                        completed_epochs=completed_epochs, epoch_seconds=self.last_epoch_seconds))
        if self.world > 1:
            dist.barrier()

    def after_run(self, runner):
        if self.rank == 0:
            atomic_json(self.root/'status.json', self._state(runner, 'complete',
                        completed_epochs=runner.epoch, checkpoint=str(self.root/'rpl_latest.pth')))

    def _stop(self, runner, phase, **extra):
        if self.rank == 0:
            atomic_json(self.root/'status.json', self._state(runner, phase, **extra))
        if self.world > 1:
            dist.barrier()
        raise ControlledStop(phase)
