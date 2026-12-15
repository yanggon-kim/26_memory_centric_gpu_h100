"""Read-only thermal monitoring; stop only an owned numerical group on failure."""
import json
import os
from pathlib import Path
import signal
import threading
import time

ENTRIES={'h200_eager_worker_host_role.py','h200_compiler_provenance_pilot.py','h200_prefill_budget4096_resident.py','h200_prefill_budget4096_replay.py','h200_native_connector_capture.py','h200_startup_diagnostic.py','shoreline_decode.py','shoreline_restricted_decode.py','hf_full_reference.py',
         'controlled_vllm_experiments.py','shoreline_native.py','shoreline_replay.py',
         'h200_native_transport_probe.py','h200_native_model_pilot.py','h200_producer_timing_role.py',
         'shoreline_competition_v3.py','h200_serving_load.py','h200_competition_thread_probe.py','h200_prefill_resident.py','h200_prefill_replay.py','h200_producer_compute_phase.py', 'h200_model_prefill_clock.py', 'h200_prefill_budget_replay.py', 'h200_prefill_budget_resident.py'}


def validate_target(record,args,environment,uid,group,job,case,expected_uid):
    pid=record['pid'];assert type(pid) is int and pid>1
    assert uid==expected_uid and group==pid
    assert environment.get('SLURM_JOB_ID')==job
    assert any(Path(arg).name in ENTRIES for arg in args)
    assert any(arg.startswith(str(case)+'/') for arg in args)
    return pid


def target_gpu_matches(args,uuid):
    for index,value in enumerate(args):
        if value=='--gpu-uuid' and index+1<len(args) and args[index+1]==uuid:return True
        if value=='--gpu-uuid='+uuid:return True
    return False


class Guard:
    def __init__(self,session,root):
        self.session=session;self.root=Path(root);self.case=None;self.blocked=None
        self.stop=threading.Event();self.thread=None;self.nv=None;self.signalled=set();self.initialized=False
        self.root.mkdir(parents=True,exist_ok=False)

    def save_block(self,reason,sample):
        if self.blocked is None:
            self.blocked=dict(reason=reason,sample=sample,unix_ns=time.time_ns())
            (self.root/'blocked.json').write_text(json.dumps(self.blocked,indent=2)+'\n')

    def sample(self):
        nv=self.nv;reason=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(self.handle))
        bad=reason & int(nv.nvmlClocksThrottleReasonSwThermalSlowdown|nv.nvmlClocksThrottleReasonHwThermalSlowdown)
        return dict(unix_ns=time.time_ns(),gpu_uuid=self.session['gpu_uuid'],clock_event_reasons=reason,
            thermal_active=bool(bad),temperature_c=nv.nvmlDeviceGetTemperature(self.handle,nv.NVML_TEMPERATURE_GPU))

    def start(self):
        try:
            import pynvml as nv
            self.nv=nv
            nv.nvmlInit();self.initialized=True
            self.handle=nv.nvmlDeviceGetHandleByUUID(self.session['gpu_uuid'])
            assert nv.nvmlDeviceGetUUID(self.handle)==self.session['gpu_uuid']
            initial=self.sample()
        except Exception as error:
            self.save_block('thermal_monitor_initialization_failed',dict(error=repr(error)));raise
        (self.root/'initial.json').write_text(json.dumps(initial,indent=2)+'\n')
        if initial['thermal_active']:
            self.save_block('thermal_active_before_case',initial);raise RuntimeError('thermal preflight rejected')
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()

    def stop_numerical(self):
        if self.case is None:return
        for current in self.case.rglob('current_process.json'):
            try:
                record=json.loads(current.read_text());pid=record.get('pid')
                if not pid or pid in self.signalled:continue
                case=current.parent.parent
                proc=Path('/proc')/str(pid)
                args=[p.decode(errors='replace') for p in (proc/'cmdline').read_bytes().split(b'\0') if p]
                if not target_gpu_matches(args,self.session['gpu_uuid']):continue
                env=dict(part.decode(errors='replace').split('=',1) for part in (proc/'environ').read_bytes().split(b'\0') if b'=' in part)
                validate_target(record,args,env,proc.stat().st_uid,os.getpgid(pid),self.session['slurm_job_id'],case,os.getuid())
                os.killpg(pid,signal.SIGTERM);self.signalled.add(pid)
                (self.root/('stopped_'+str(pid)+'.json')).write_text(json.dumps(dict(pid=pid,case=str(case),
                    label=record.get('label'),signal='SIGTERM',reason=self.blocked),indent=2)+'\n')
            except (FileNotFoundError,ProcessLookupError,PermissionError,json.JSONDecodeError,AssertionError):continue

    def run(self):
        with (self.root/'samples.jsonl').open('a') as stream:
            while not self.stop.is_set():
                try:
                    sample=self.sample();stream.write(json.dumps(sample)+'\n');stream.flush()
                    if sample['thermal_active']:self.save_block('thermal_active_during_case',sample)
                except Exception as error:self.save_block('thermal_monitor_unavailable',dict(error=repr(error)))
                if self.blocked:self.stop_numerical()
                self.stop.wait(.25)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)
            assert not self.thread.is_alive(),'thermal writer still active; do not seal this unit'
        if self.initialized:self.nv.nvmlShutdown();self.initialized=False
