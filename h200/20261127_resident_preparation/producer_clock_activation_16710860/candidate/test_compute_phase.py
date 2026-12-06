import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('phase', HERE/'h200_producer_compute_phase.py')
phase = importlib.util.module_from_spec(spec); spec.loader.exec_module(phase)
spec_driver = importlib.util.spec_from_file_location('driver', HERE/'h200_producer_compute_clock_pilot.py')
driver = importlib.util.module_from_spec(spec_driver); spec_driver.loader.exec_module(driver)


class PhaseContracts(unittest.TestCase):
    def descriptor(self):
        return dict(session=dict(gpu_uuid='GPU-owned', slurm_job_id='1', expected_hostname='owned',
                                 frozen_source_identity='epoch', launch_cutoff='2100-01-01T00:00:00+00:00'),
                    proof=dict(job_id='1', hostname='owned', state='RUNNING', effective_launch_cutoff_unix_s=1000),
                    uuid='GPU-owned', job='1', hostname='owned', root=Path('/owned'),
                    output=Path('/owned/runs/pilot'), now=100)

    def test_owned_complete_bound_admitted(self):
        self.assertEqual(phase.admit(**self.descriptor()), 1000)

    def test_foreign_uuid_job_host_or_nonrunning_rejected(self):
        for key, value in [('uuid','GPU-foreign'),('job','2'),('hostname','foreign')]:
            data=self.descriptor();data[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):phase.admit(**data)
        data=self.descriptor();data['proof']['state']='PENDING'
        with self.assertRaises(AssertionError):phase.admit(**data)

    def test_deadline_and_traversal_rejected(self):
        for key,value in [('now',731),('output',Path('/owned/runs/../../foreign')),
                          ('output',Path('/owned/runs')),('output',Path('relative'))]:
            data=self.descriptor();data[key]=value
            with self.subTest(key=key,value=value),self.assertRaises(AssertionError):phase.admit(**data)

    def test_configured_cutoff_can_only_tighten(self):
        data=self.descriptor();data['session']['launch_cutoff']=dt.datetime.fromtimestamp(500,dt.timezone.utc).isoformat()
        self.assertEqual(phase.admit(**data),500)
        data['now']=231
        with self.assertRaises(AssertionError):phase.admit(**data)

    def test_fixed_balanced_arm_orders(self):
        for acquisition in range(3):self.assertEqual(set(phase.order(acquisition)),{'idle','memory','gemm'})
        self.assertEqual({phase.order(a)[0] for a in range(3)},{'idle','memory','gemm'})
        for value in (True,-1,3,'0'):
            with self.assertRaises(AssertionError):phase.order(value)

    def rows(self):
        return [dict(arm=arm,trial=i,warmup=i<3,status='complete')
                for arm in phase.order(0) for i in range(6)]

    def test_complete_pilot_not_partial_failed_or_reordered(self):
        rows=self.rows();self.assertTrue(phase.complete_rows(rows,0))
        self.assertFalse(phase.complete_rows(rows[:-1],0))
        rows[-1]['status']='failed';self.assertFalse(phase.complete_rows(rows,0))
        rows=self.rows();rows[0],rows[1]=rows[1],rows[0]
        with self.assertRaises(AssertionError):phase.complete_rows(rows,0)

    def test_integer_warmup_flag_or_duplicate_rejected(self):
        rows=self.rows();rows[0]['warmup']=1
        with self.assertRaises(AssertionError):phase.complete_rows(rows,0)
        rows=self.rows()
        with self.assertRaises(AssertionError):phase.complete_rows(rows+[rows[-1]],0)

    def test_private_main_refuses_before_runtime_imports(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(AssertionError,'owned frozen session'):
                phase.main(SimpleNamespace())

    def fake_nvml(self, thermal=False):
        return SimpleNamespace(NVML_CLOCK_SM=0,NVML_CLOCK_MEM=1,NVML_TEMPERATURE_GPU=0,
            nvmlClocksThrottleReasonSwThermalSlowdown=32,nvmlClocksThrottleReasonHwThermalSlowdown=64,
            nvmlDeviceGetCurrentClocksThrottleReasons=lambda h:32 if thermal else 4,
            nvmlDeviceGetClockInfo=lambda h,k:1200 if k==0 else 3201,
            nvmlDeviceGetPowerUsage=lambda h:550000,nvmlDeviceGetPowerManagementLimit=lambda h:560000,
            nvmlDeviceGetTemperature=lambda h,k:60)

    def test_sensor_query_bracket_and_raw_units(self):
        now=[100];nv=self.fake_nvml();finished=[]
        def instrument(fn):
            def query(*args):
                now[0]+=10;value=fn(*args);finished.append(now[0]);return value
            return query
        for name in vars(nv):
            if name.startswith('nvmlDeviceGet'):setattr(nv,name,instrument(getattr(nv,name)))
        with patch.object(phase.time,'time_ns',side_effect=lambda:now[0]):
            row=phase.sample(nv,object(),'GPU-owned')
        self.assertEqual(row['query_start_unix_ns'],100)
        self.assertEqual(len(finished),6)
        self.assertEqual(row['query_end_unix_ns'],max(finished))
        self.assertEqual(row['raw_power_mw'],550000);self.assertFalse(row['thermal_active'])
        self.assertEqual(row['clock_event_reasons'],4)

    def test_sampler_thermal_failure_retained_and_joined(self):
        sampler=phase.Sampler(self.fake_nvml(thermal=True),object(),'GPU-owned')
        sampler.start();sampler.thread.join(timeout=1);sampler.close()
        self.assertTrue(sampler.snapshot()[0]['thermal_active'])
        with self.assertRaisesRegex(AssertionError,'thermal slowdown'):sampler.check()

    def test_sampler_api_failure_is_not_silently_missing(self):
        nv=self.fake_nvml()
        def fail(h):raise RuntimeError('sensor unavailable')
        nv.nvmlDeviceGetPowerUsage=fail
        sampler=phase.Sampler(nv,object(),'GPU-owned');sampler.start();sampler.thread.join(timeout=1);sampler.close()
        with self.assertRaisesRegex(AssertionError,'sensor unavailable'):sampler.check()


class DriverContracts(unittest.TestCase):
    def exercise(self, fail_at=None, mutate=None, budget=10000):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);calls=[];limitations=[]
            def write(path,value):
                path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
            def sha(path):
                if path.name in ('shoreline_native.py','shoreline_kernels.py','shoreline_green.py'):
                    return hashlib.sha256(('CPUfixture:'+path.name).encode()).hexdigest()
                return hashlib.sha256(path.read_bytes()).hexdigest()
            def execute(label,command,timeout):
                acquisition=int(command[command.index('--acquisition')+1]);calls.append((label,command,timeout))
                output=Path(command[command.index('--output')+1])
                if Path(command[1]).name=='shoreline_native.py':
                    data=dict(status='complete',hardware=dict(uuid='GPU-owned'),
                        policy=dict(warmups=3,trials=10,seed=20261013),
                        source_sha256={name:sha(HERE/name) for name in ('shoreline_native.py','shoreline_kernels.py','shoreline_green.py')},
                        cases=[dict(id='stream_512mib',correctness='passed',
                                    metadata=dict(pattern='stream',footprint_bytes=512*1024**2),
                                    trials=[dict(gpu_event_ms=1)]*10)])
                    write(output/'run.json',data)
                    return dict(status='failed' if fail_at=='native' else 'complete')
                rows=[dict(arm=arm,trial=i,warmup=i<3,status='complete')
                      for arm in phase.order(acquisition) for i in range(6)]
                data=dict(status='synthetic_pilot_complete_pending_independent_review',
                    protocol=phase.PROTOCOL,configuration=phase.configuration(),
                    acquisition=acquisition,gpu_uuid='GPU-owned',numerical_identity='epoch',
                    source_sha256=sha(HERE/driver.ENTRY),clock_samples=[dict(gpu_uuid='GPU-owned',thermal_active=False)],
                    rows=rows,model_loaded=False,producer_timing_qualified=False)
                if mutate:mutate(data)
                write(output/'run.json',data)
                return dict(status='failed' if acquisition==fail_at else 'complete')
            worker=SimpleNamespace(script=HERE,root=root,py='/python',uuid='GPU-owned',
                settings=dict(frozen_source_identity='epoch'),execute=execute,
                hs=SimpleNamespace(verify_allocation=lambda:dict(effective_launch_cutoff_unix_s=time.time()+budget)))
            helper=SimpleNamespace(load=lambda path:json.loads(path.read_text()),write=write,sha=sha,
                                   limitation=lambda *args:limitations.append(args))
            error=None;result=None
            with patch.dict(sys.modules,dict(h200_priority_campaign=helper,h200_producer_compute_phase=phase)):
                try:result=driver.run(worker)
                except AssertionError as failure:error=failure
            output=root/'results/producer_compute_phase_pilot.json'
            retained=json.loads(output.read_text()) if output.exists() else None
            return result,error,calls,limitations,retained

    def test_three_independent_processes_fixed_240second_limits(self):
        result,error,calls,limitations,retained=self.exercise()
        self.assertIsNone(error);self.assertEqual(len(calls),4);self.assertFalse(limitations)
        self.assertEqual([c[2] for c in calls],[240,240,240,240])
        self.assertEqual([c[1][c[1].index('--acquisition')+1] for c in calls],['0','0','1','2'])
        self.assertEqual(result['status'],'fixed_native_phase_pilot_captured_pending_independent_review')
        self.assertFalse(result['producer_timing_qualified']);self.assertEqual(len(retained['captures']),3)
        self.assertTrue(result['native_memory_control']['correctness_passed'])

    def test_failed_second_process_preserves_first_and_stops_without_retry(self):
        result,error,calls,limitations,retained=self.exercise(fail_at=1)
        self.assertIsNotNone(error);self.assertEqual(len(calls),3);self.assertEqual(len(limitations),1)
        self.assertEqual(retained['status'],'failed_or_partial');self.assertEqual(len(retained['captures']),1)

    def test_wrong_source_or_foreign_sensor_cannot_complete_pilot(self):
        for mutate in (lambda d:d.update(source_sha256='wrong'),
                       lambda d:d['clock_samples'][0].update(gpu_uuid='GPU-foreign'),
                       lambda d:d.update(sampler_error='unavailable')):
            result,error,calls,limitations,retained=self.exercise(mutate=mutate)
            self.assertIsNotNone(error);self.assertEqual(len(calls),2)
            self.assertEqual(retained['captures'],[]);self.assertFalse(retained['producer_timing_qualified'])

    def test_whole_pilot_budget_rejects_before_any_gpu_process(self):
        result,error,calls,limitations,retained=self.exercise(budget=1079)
        self.assertIsNotNone(error);self.assertEqual(calls,[]);self.assertIsNone(retained)

    def test_native_correctness_control_failure_stops_before_phase_processes(self):
        result,error,calls,limitations,retained=self.exercise(fail_at='native')
        self.assertIsNotNone(error);self.assertEqual(len(calls),1)
        self.assertEqual(retained['captures'],[]);self.assertEqual(retained['status'],'failed_or_partial')


if __name__ == '__main__':unittest.main()
