"""CPU lifecycle tests; fake NVML does not qualify GPU monitor coverage."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
import h200_session as hs

class Spool(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir='/tmp');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=self.root/'local.jsonl';self.target=self.root/'closed.jsonl'
        self.source.write_text('{"unix_ns":123}\n')

    def monitor_fixture(self,alive=False,failure=None):
        m=hs.ProcessMonitor.__new__(hs.ProcessMonitor)
        m.stop=threading.Event();m.thread=SimpleNamespace(join=lambda timeout:None,is_alive=lambda:alive)
        m.failure=failure;m.completion=None;m.completion_record=None;m.path=self.target
        m.sample_path=self.source;m.spool_protocol='node_local_jsonl_v1'
        return m

    def test_exact_copy_after_writer_stops_and_no_overwrite(self):
        m=self.monitor_fixture();out=m.finish()
        self.assertIsNone(out['failure']);self.assertTrue(m.stop.is_set())
        self.assertEqual(self.target.read_bytes(),self.source.read_bytes())
        self.assertEqual(out['publication']['sha256'],hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertTrue(out['publication']['writer_stopped_before_copy'])
        with self.assertRaises(AssertionError):hs.publish_closed_monitor(self.source,self.target)

    def test_live_writer_still_rejected_without_copy(self):
        m=self.monitor_fixture(alive=True);out=m.finish()
        self.assertEqual(out['failure'],'isolation monitor did not stop within bound')
        self.assertEqual(out['publication']['status'],'not_published_live_writer')
        self.assertFalse(self.target.exists())

    def test_publication_error_cannot_qualify(self):
        m=self.monitor_fixture()
        with patch.object(hs,'publish_closed_monitor',side_effect=OSError('simulated storage failure')):out=m.finish()
        self.assertIn('publication failed',out['failure']);self.assertEqual(out['publication']['status'],'failed')
        self.assertFalse(self.target.exists())

    def test_original_failure_retained_even_after_valid_copy(self):
        out=self.monitor_fixture(failure='foreign GPU process detected').finish()
        self.assertEqual(out['failure'],'foreign GPU process detected')
        self.assertEqual(out['publication']['status'],'closed_writer_bytes_verified')

    def test_changed_source_during_copy_is_not_published(self):
        import shutil
        original=shutil.copyfileobj
        def changed(source,target):
            original(source,target)
            self.source.write_text('changed\n')
        with patch.object(shutil,'copyfileobj',side_effect=changed):
            with self.assertRaisesRegex(AssertionError,'bytes changed'):hs.publish_closed_monitor(self.source,self.target)
        self.assertFalse(self.target.exists())

    def test_real_monitor_samples_only_local_then_publishes_closed_log(self):
        nv=SimpleNamespace(nvmlInit=lambda:None,nvmlDeviceGetHandleByUUID=lambda u:u,
            nvmlDeviceGetComputeRunningProcesses=lambda h:[],nvmlDeviceGetClockInfo=lambda *a:1000,
            nvmlDeviceGetTemperature=lambda *a:40,nvmlDeviceGetPowerUsage=lambda *a:1000,
            NVML_CLOCK_SM=1,NVML_CLOCK_MEM=2,NVML_TEMPERATURE_GPU=3)
        session={'monitor_period_s':.001,'monitor_spool_protocol':'node_local_jsonl_v1'}
        with patch.dict(sys.modules,{'pynvml':nv}),patch.object(hs,'SESSION',session),patch.object(hs,'WORKSPACE',self.root),patch.object(hs,'UUID','GPU-CPU'):
            m=hs.ProcessMonitor(self.root,'cpu',SimpleNamespace(pid=os.getpid()))
            try:
                deadline=time.monotonic()+3
                while not m.sample_path.stat().st_size:
                    self.assertLess(time.monotonic(),deadline);time.sleep(.001)
                self.assertFalse(m.path.exists())
            finally:out=m.finish()
        self.assertFalse(m.thread.is_alive());self.assertIsNone(out['failure'])
        rows=[json.loads(s) for s in Path(out['source']).read_text().splitlines()]
        self.assertTrue(rows);self.assertTrue(all(s['gpu_uuid']=='GPU-CPU' for s in rows))
        self.assertEqual(m.path.read_bytes(),m.sample_path.read_bytes())

    def test_connector_actor_completion_with_local_spool(self):
        from test_h200_actor_completion import Contracts
        case=Contracts('test_real_actor_waits_for_live_final_sample_before_exit')
        case.setUp();self.addCleanup(case.doCleanups)
        case.session['monitor_spool_protocol']='node_local_jsonl_v1'
        with patch.object(hs,'WORKSPACE',self.root):
            case.test_real_actor_waits_for_live_final_sample_before_exit()

    def test_transport_completion_with_local_spool(self):
        from test_h200_transport_completion import Contracts
        case=Contracts('test_delayed_positive_GPU_visibility_required_before_actor_exit')
        case.setUp();self.addCleanup(case.doCleanups)
        case.session['monitor_spool_protocol']='node_local_jsonl_v1'
        with patch.object(hs,'WORKSPACE',self.root):
            case.test_delayed_positive_GPU_visibility_required_before_actor_exit()

if __name__=='__main__':unittest.main()
