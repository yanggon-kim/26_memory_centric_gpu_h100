"""Real CPU children exercise delayed/missing ownership and strict completion.

NVML is a fake here; these tests cannot qualify actual GPU visibility.
"""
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
b.atomic_new(output/'run.json',dict(gpu_uuid=spec['gpu_uuid'],
 numerical_source_identity=spec['source_identity'],status='known_data_transport_probe_passed',
 synthetic_payload=True,qualified_performance=False,
 trials=[dict(status='known_data_transport_passed',layers=[{}]*64,wall_end_unix_ns=time.time_ns()) for _ in range(6)]))
b.transport_complete(output,lambda:None)
"""


class Contracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'runs').mkdir();(self.root/'results').mkdir()
        self.output=self.root/'runs/component'
        self.session=dict(slurm_job_id='CPU123',gpu_uuid='GPU-CPU',frozen_source_identity='a'*64,monitor_period_s=.01)
        self.path,self.spec=boundary.create(self.root,'component',self.session,self.output,time.time()+20,kind='known_data_transport')

    def spawn(self,wait_s=3):
        self.spec['wait_s']=wait_s;self.path.write_text(json.dumps(self.spec))
        env=dict(os.environ,**{boundary.VARIABLE:str(self.path),'PYTHONDONTWRITEBYTECODE':'1'})
        p=subprocess.Popen([sys.executable,'-c',CHILD,str(Path(hs.__file__).parent),str(self.output)],
            env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        def cleanup():
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5)
        self.addCleanup(cleanup)
        deadline=time.monotonic()+5
        while not Path(self.spec['ready']).exists():
            if time.monotonic()>deadline:self.fail('child readiness missing')
            time.sleep(.01)
        return p

    def monitor(self,proc,delay=0,owned=True):
        calls=[]
        def pids(handle):
            calls.append(1)
            if delay is None or len(calls)<=delay:return []
            return [SimpleNamespace(pid=proc.pid)]
        nv=SimpleNamespace(nvmlInit=lambda:None,nvmlDeviceGetHandleByUUID=lambda u:u,
            nvmlDeviceGetComputeRunningProcesses=pids,nvmlDeviceGetClockInfo=lambda *a:1000,
            nvmlDeviceGetTemperature=lambda *a:40,nvmlDeviceGetPowerUsage=lambda *a:1000,
            NVML_CLOCK_SM=1,NVML_CLOCK_MEM=2,NVML_TEMPERATURE_GPU=3)
        with patch.dict(sys.modules,{'pynvml':nv}),patch.object(hs,'SESSION',self.session),patch.object(hs,'UUID','GPU-CPU'):
            with patch.object(hs.ProcessMonitor,'owned',return_value=owned):
                m=hs.ProcessMonitor(self.root,'component',proc,(self.path,self.spec))
                proc.wait(timeout=5);result=m.finish()
        samples=[json.loads(s) for s in Path(result['source']).read_text().splitlines()]
        return result,samples

    def record(self,result):
        return dict(actor_completion_required=True,actor_completion_kind='known_data_transport',
            actor_completion_spec=str(self.path),label='component',command=['actor','--output',str(self.output)],monitor=result)

    def test_delayed_positive_GPU_visibility_required_before_actor_exit(self):
        proc=self.spawn();self.assertIsNone(proc.poll())
        result,samples=self.monitor(proc,delay=5)
        self.assertEqual(proc.returncode,0);self.assertIsNone(result['failure'])
        self.assertTrue(all(not s['pids'] for s in samples[:5]));self.assertTrue(samples[-1]['pids'])
        boundary.verify(self.record(result),samples,self.session)

    def test_missing_GPU_visibility_times_out_without_ack(self):
        proc=self.spawn(wait_s=.15);result,samples=self.monitor(proc,delay=None)
        self.assertNotEqual(proc.returncode,0);self.assertIsNotNone(result['failure'])
        self.assertFalse(Path(self.spec['ack']).exists());self.assertFalse(any(s['pids'] for s in samples))

    def test_foreign_and_unknown_ancestry_rejected(self):
        for value in (False,None):
            with self.subTest(value=value):
                proc=self.spawn();result,_=self.monitor(proc,owned=value)
                self.assertNotEqual(proc.returncode,0);self.assertIsNotNone(result['failure'])
                self.assertFalse(Path(self.spec['ack']).exists())
                import shutil
                shutil.rmtree(self.output);Path(self.spec['ready']).unlink()

    def test_output_and_boundary_tampering_rejected(self):
        proc=self.spawn();result,samples=self.monitor(proc)
        record=self.record(result);boundary.verify(record,samples,self.session)
        bad=copy.deepcopy(samples);bad[-1]['completion_actor_pid']=1
        with self.assertRaises(AssertionError):boundary.verify(record,bad,self.session)
        bad=copy.deepcopy(record);bad['actor_completion_kind']='connector'
        with self.assertRaises(AssertionError):boundary.verify(bad,samples,self.session)
        (self.output/'run.json').write_text('{}')
        with self.assertRaises(AssertionError):boundary.verify(record,samples,self.session)

    def test_wrong_source_and_incomplete_trials_rejected(self):
        proc=self.spawn();ready=boundary.load(self.spec['ready'])
        bad=dict(self.spec,source_identity='b'*64)
        with self.assertRaises(AssertionError):boundary.transport_outputs(bad)
        run=boundary.load(self.output/'run.json');run['trials'].pop()
        (self.output/'run.json').write_text(json.dumps(run))
        with self.assertRaises(AssertionError):boundary.transport_outputs(self.spec)


if __name__=='__main__':unittest.main()
