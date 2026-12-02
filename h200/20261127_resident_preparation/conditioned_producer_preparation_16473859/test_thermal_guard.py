"""CPU safety contracts; no signals or GPU queries occur."""
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
import time
from thermal_guard import validate_target,Guard


class Target(unittest.TestCase):
    def test_own_numerical_group(self):
        self.assertEqual(validate_target(dict(pid=123),['python','/frozen/shoreline_decode.py',
            '--output','/case/runs/run'],{'SLURM_JOB_ID':'45'},99,123,'45',Path('/case'),99),123)

    def test_foreign_job_uid_group_and_publisher_rejected(self):
        base=[dict(pid=123),['python','/frozen/shoreline_decode.py','--output','/case/runs/run'],
              {'SLURM_JOB_ID':'45'},99,123,'45',Path('/case'),99]
        for index,value in [(2,{'SLURM_JOB_ID':'other'}),(3,0),(4,122),
                            (1,['python','/repo/checkpoint_h200.py','--root','/case']),
                            (1,['python','/frozen/shoreline_decode.py','--output','/other/run'])]:
            with self.subTest(index=index,value=value):
                args=list(base);args[index]=value
                with self.assertRaises(AssertionError):validate_target(*args)


class Monitor(unittest.TestCase):
    def fake(self,flags):
        values=iter(flags);closed=[]
        def reasons(handle):
            value=next(values,flags[-1])
            if isinstance(value,Exception):raise value
            return value
        nv=SimpleNamespace(nvmlClocksThrottleReasonSwThermalSlowdown=32,
            nvmlClocksThrottleReasonHwThermalSlowdown=64,NVML_TEMPERATURE_GPU=0,
            nvmlInit=lambda:None,nvmlShutdown=lambda:closed.append(True),
            nvmlDeviceGetHandleByUUID=lambda uuid:uuid,nvmlDeviceGetUUID=lambda handle:handle,
            nvmlDeviceGetCurrentClocksThrottleReasons=reasons,nvmlDeviceGetTemperature=lambda handle,kind:75)
        return nv,closed

    def check(self,flags,reason):
        nv,closed=self.fake(flags)
        with tempfile.TemporaryDirectory() as folder,patch.dict('sys.modules',{'pynvml':nv}):
            guard=Guard(dict(gpu_uuid='GPU-fixture'),Path(folder)/'guard')
            try:
                if flags[0]:
                    with self.assertRaises(RuntimeError):guard.start()
                else:
                    guard.start();deadline=time.monotonic()+2
                    while guard.blocked is None and time.monotonic()<deadline:time.sleep(.01)
                self.assertEqual(guard.blocked['reason'],reason)
            finally:guard.close()
            self.assertTrue(closed)
            self.assertTrue(guard.thread is None or not guard.thread.is_alive())

    def test_healthy_monitor_closes_without_rejection(self):
        nv,closed=self.fake([0])
        with tempfile.TemporaryDirectory() as folder,patch.dict('sys.modules',{'pynvml':nv}):
            guard=Guard(dict(gpu_uuid='GPU-fixture'),Path(folder)/'guard')
            guard.start();guard.close()
            self.assertIsNone(guard.blocked);self.assertTrue(closed)
            self.assertFalse(guard.thread.is_alive())

    def test_initial_read_failure_is_rejected(self):
        nv,closed=self.fake([RuntimeError('initial fixture failure')])
        with tempfile.TemporaryDirectory() as folder,patch.dict('sys.modules',{'pynvml':nv}):
            guard=Guard(dict(gpu_uuid='GPU-fixture'),Path(folder)/'guard')
            with self.assertRaises(RuntimeError):guard.start()
            guard.close()
            self.assertEqual(guard.blocked['reason'],'thermal_monitor_initialization_failed')
            self.assertTrue(closed)

    def test_hot_preflight_refuses(self):self.check([32],'thermal_active_before_case')
    def test_live_thermal_blocks_and_closes_writer(self):self.check([0,32],'thermal_active_during_case')
    def test_missing_monitor_fails_closed(self):self.check([0,RuntimeError('fixture readout failure')],'thermal_monitor_unavailable')


if __name__=='__main__':unittest.main()
