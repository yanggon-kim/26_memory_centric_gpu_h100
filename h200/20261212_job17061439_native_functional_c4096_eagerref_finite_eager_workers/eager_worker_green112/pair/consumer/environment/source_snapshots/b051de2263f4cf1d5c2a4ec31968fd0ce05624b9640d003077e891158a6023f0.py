"""CPU-only strict completion contracts, including real child process exit."""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h200_actor_completion as boundary
import h200_session as hs

CHILD="""
import os,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import h200_actor_completion as b
output=Path(sys.argv[2]);output.mkdir()
spec=b.load(os.environ[b.VARIABLE])
for name,data in {
 'run.json':{'gpu_uuid':spec['gpu_uuid'],'source_identity':spec['source_identity'],'status':'native_model_functional_captured_pending_pair_review','trials':[{'status':'functional_phase_passed','completed_unix_ns':time.time_ns()} for _ in range(12)]},
 'profiler_capture_gate.json':{'actor_pid':os.getpid(),'capture_count':1,'active':False,'events':[{'host_end_unix_ns':time.time_ns()}]},
 'connector_host_spans.json':{'actor_pid':os.getpid()},
 'cleanup.json':{'status':'complete','distributed_initialized_after':False}}.items():b.atomic_new(output/name,data)
b.actor_complete(output,lambda:None)
"""

class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'runs').mkdir()
        (self.root/'results').mkdir()
        self.output=self.root/'runs/model'
        self.session={'slurm_job_id':'CPU123','gpu_uuid':'GPU-CPU','frozen_source_identity':'a'*64,'monitor_period_s':.005}
        self.path,self.spec=boundary.create(self.root,'capture',self.session,self.output,time.time()+30)

    def spawn(self):
        env=dict(os.environ,**{boundary.VARIABLE:str(self.path),'PYTHONDONTWRITEBYTECODE':'1'})
        # The monitored root mimics NSYS, with a distinct actor child.
        parent='import subprocess,sys;subprocess.run([sys.executable,"-c",sys.argv[1],sys.argv[2],sys.argv[3]],check=True)'
        proc=subprocess.Popen([sys.executable,'-c',parent,CHILD,str(Path(hs.__file__).parent),str(self.output)],
            env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        def cleanup():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)
        self.addCleanup(cleanup)
        return proc

    def wait_ready(self):
        deadline=time.monotonic()+5
        while not Path(self.spec['ready']).exists():
            if time.monotonic()>deadline:self.fail('CPU actor never reached readiness')
            time.sleep(.01)
        return boundary.load(self.spec['ready'])

    def fake_nvml(self):
        def pids(handle):
            if not Path(self.spec['ready']).exists():return []
            return [SimpleNamespace(pid=boundary.load(self.spec['ready'])['actor_pid'])]
        return SimpleNamespace(nvmlInit=lambda:None,nvmlDeviceGetHandleByUUID=lambda u:u,
            nvmlDeviceGetComputeRunningProcesses=pids,
            nvmlDeviceGetClockInfo=lambda *a:1000,nvmlDeviceGetTemperature=lambda *a:40,
            nvmlDeviceGetPowerUsage=lambda *a:1000,
            NVML_CLOCK_SM=1,NVML_CLOCK_MEM=2,NVML_TEMPERATURE_GPU=3)

    def run_monitor(self,proc,owned_override=None):
        with patch.dict(sys.modules,{'pynvml':self.fake_nvml()}),patch.object(hs,'SESSION',self.session),patch.object(hs,'UUID','GPU-CPU'):
            if owned_override is not None:
                with patch.object(hs.ProcessMonitor,'owned',return_value=owned_override):
                    mon=hs.ProcessMonitor(self.root,'capture',proc,(self.path,self.spec))
                    proc.wait(timeout=5);result=mon.finish()
            else:
                mon=hs.ProcessMonitor(self.root,'capture',proc,(self.path,self.spec))
                proc.wait(timeout=5);result=mon.finish()
        return result

    def test_real_actor_waits_for_live_final_sample_before_exit(self):
        proc=self.spawn();ready=self.wait_ready()
        self.assertIsNone(proc.poll());self.assertFalse(Path(self.spec['ack']).exists())
        result=self.run_monitor(proc)
        self.assertEqual(proc.returncode,0);self.assertIsNone(result['failure'])
        samples=[json.loads(s) for s in Path(result['source']).read_text().splitlines()]
        record={'actor_completion_required':True,'actor_completion_spec':str(self.path),
            'label':'capture','command':['actor','--output',str(self.output)],'monitor':result}
        boundary.verify(record,samples,self.session)
        self.assertEqual(samples[-1]['completion_actor_pid'],ready['actor_pid'])
        self.assertTrue(all(v is True for s in samples for v in s['owned_ancestry'].values()))

    def test_unknown_and_foreign_samples_reject_even_when_ready(self):
        for value in (None,False):
            # None is a meaningful unknown-ancestry override, so construct
            # this path explicitly rather than using run_monitor's default.
            with self.subTest(value=value):
                proc=self.spawn();self.wait_ready()
                with patch.dict(sys.modules,{'pynvml':self.fake_nvml()}),patch.object(hs,'SESSION',self.session),patch.object(hs,'UUID','GPU-CPU'),patch.object(hs.ProcessMonitor,'owned',return_value=value):
                    mon=hs.ProcessMonitor(self.root,'reject_'+str(value),proc,(self.path,self.spec))
                    proc.wait(timeout=5);result=mon.finish()
                self.assertIsNotNone(result['failure']);self.assertFalse(Path(self.spec['ack']).exists())
                # Fresh actor artifacts for the next subcase.
                import shutil
                shutil.rmtree(self.output);Path(self.spec['ready']).unlink()

    def test_bad_identity_and_changed_output_rejected(self):
        proc=self.spawn();ready=self.wait_ready()
        sample={'unix_ns':time.time_ns(),'owned_ancestry':{str(ready['actor_pid']):True}}
        for field,value in (('nonce','bad'),('gpu_uuid','GPU-other'),('job_id','other'),('source_identity','bad'),('actor_pid',1)):
            bad=copy.deepcopy(ready);bad[field]=value
            with patch.object(boundary,'load',return_value=bad):
                with self.assertRaises(AssertionError):boundary.inspect_ready(self.spec,sample,lambda p:True,{ready['actor_pid']})
        (self.output/'cleanup.json').write_text('{}')
        with self.assertRaisesRegex(AssertionError,'output changed'):
            boundary.inspect_ready(self.spec,sample,lambda p:True,{ready['actor_pid']})

    def test_missing_boundary_still_rejects(self):
        monitor=hs.ProcessMonitor.__new__(hs.ProcessMonitor)
        import threading
        monitor.stop=threading.Event();monitor.thread=SimpleNamespace(join=lambda timeout:None,is_alive=lambda:False)
        monitor.completion=(self.path,self.spec);monitor.completion_record=None;monitor.failure=None;monitor.path=self.root/'unused'
        self.assertEqual(monitor.finish()['failure'],'synchronized actor completion boundary missing')

    def test_preexisting_and_symlink_artifacts_rejected(self):
        with self.assertRaises(AssertionError):boundary.create(self.root,'capture',self.session,self.output,time.time()+30)
        target=self.root/'original';target.write_text('preserve')
        link=self.root/'link';link.symlink_to(target)
        with self.assertRaises(AssertionError):boundary.atomic_new(link,{})
        self.assertEqual(target.read_text(),'preserve')

    def test_actor_sync_failure_never_publishes_ready(self):
        # Prepare the same literal fixture in this CPU process; a throwing
        # synchronization callback must never create readiness.
        self.output.mkdir()
        for name,data in {
            'run.json':{'gpu_uuid':self.session['gpu_uuid'],'source_identity':self.session['frozen_source_identity'],'status':'native_model_functional_captured_pending_pair_review','trials':[{'status':'functional_phase_passed','completed_unix_ns':time.time_ns()}]*12},
            'profiler_capture_gate.json':{'actor_pid':os.getpid(),'capture_count':1,'active':False,'events':[{'host_end_unix_ns':time.time_ns()}]},
            'connector_host_spans.json':{'actor_pid':os.getpid()},'cleanup.json':{'status':'complete','distributed_initialized_after':False}}.items():boundary.atomic_new(self.output/name,data)
        def fail():raise RuntimeError('sync failed')
        with patch.dict(os.environ,{boundary.VARIABLE:str(self.path)}):
            with self.assertRaisesRegex(RuntimeError,'sync failed'):boundary.actor_complete(self.output,fail)
        self.assertFalse(Path(self.spec['ready']).exists())

    def test_missing_acknowledgement_times_out_without_success(self):
        spec=boundary.load(self.path);spec['wait_s']=.1
        self.path.write_text(json.dumps(spec))
        proc=self.spawn();self.wait_ready();proc.wait(timeout=5)
        self.assertNotEqual(proc.returncode,0)
        self.assertFalse(Path(self.spec['ack']).exists())

    def test_dead_actor_cannot_pass_even_if_ancestry_callback_says_owned(self):
        proc=self.spawn();ready=self.wait_ready()
        os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=5);time.sleep(.1)
        sample={'unix_ns':time.time_ns(),'owned_ancestry':{str(ready['actor_pid']):True}}
        with self.assertRaises((AssertionError,OSError)):
            boundary.inspect_ready(self.spec,sample,lambda p:True,{ready['actor_pid']})

    def test_boundary_reader_rejects_omitted_or_tampered_proof(self):
        proc=self.spawn();self.wait_ready();result=self.run_monitor(proc)
        samples=[json.loads(s) for s in Path(result['source']).read_text().splitlines()]
        record={'actor_completion_required':True,'actor_completion_spec':str(self.path),
            'label':'capture','command':['actor','--output',str(self.output)],'monitor':result}
        for field in ('spec','ready','ack','actor_pid','final_sample_unix_ns'):
            bad=copy.deepcopy(record);del bad['monitor']['completion_boundary'][field]
            with self.assertRaises((AssertionError,KeyError)):boundary.verify(bad,samples,self.session)
        bad=copy.deepcopy(samples);bad[-1]['completion_ready_sha256']='bad'
        with self.assertRaises(AssertionError):boundary.verify(record,bad,self.session)
        ack=boundary.load(self.spec['ack']);ack['nonce']='wrong'
        Path(self.spec['ack']).write_text(json.dumps(ack))
        record['monitor']['completion_boundary']['ack_sha256']=boundary.sha(self.spec['ack'])
        with self.assertRaises(AssertionError):boundary.verify(record,samples,self.session)

    def test_legacy_monitor_keeps_rejecting_disappeared_gpu_pid(self):
        proc=self.spawn();ready=self.wait_ready()
        with patch.dict(sys.modules,{'pynvml':self.fake_nvml()}),patch.object(hs,'SESSION',self.session),patch.object(hs,'UUID','GPU-CPU'):
            monitor=hs.ProcessMonitor(self.root,'legacy',proc)
            deadline=time.monotonic()+5
            while not monitor.path.exists() or not monitor.path.read_text().strip():
                if time.monotonic()>deadline:self.fail('legacy monitor never sampled')
                time.sleep(.01)
            sample=json.loads(monitor.path.read_text().splitlines()[-1])
            boundary.acknowledge(self.path,self.spec,ready,sample)
            proc.wait(timeout=5)
            while monitor.failure is None and time.monotonic()<deadline:time.sleep(.01)
            result=monitor.finish()
        self.assertEqual(result['failure'],'GPU process ancestry unavailable')


if __name__=='__main__':unittest.main()
