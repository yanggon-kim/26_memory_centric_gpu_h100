"""CPU terminal/source/monitor fixtures; no actual scheduler, job or capture read."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('eager_terminal_contracts',Path(__file__).with_name('contracts.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


class Contracts(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.root=Path(directory.name)
        self.session=dict(slurm_job_id='123',gpu_uuid='GPU-a',expected_hostname='node',
            frozen_source_identity='source',frozen_source_root='/frozen',python='/python',
            workspace='/tmp/job123',monitor_spool_protocol='node_local_jsonl_v1')
        self.files={}
        for name in ('h200_session.py','capture.py'):
            raw=('# fixture '+name).encode();digest=hashlib.sha256(raw).hexdigest()
            self.files['scripts/'+name]=digest
            path=self.root/'environment/source_snapshots'/(digest+'.py');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
        self.command=['/python','/frozen/scripts/capture.py','--gpu-uuid','GPU-a','--output',str(self.root/'runs/finite')]
        log=self.root/'logs/pilot.log';log.parent.mkdir();log.write_text('closed fixture\n')
        self.monitor=self.root/'results/monitors/pilot.jsonl';self.monitor.parent.mkdir(parents=True)
        self.samples=[dict(gpu_uuid='GPU-a',pids=[101],owned_ancestry={'101':True})]
        self.save_monitor()
        self.process=dict(label='pilot',status='complete',exit_code=0,pid=100,source_freeze_identity='source',
            allocation_verification=dict(job_id='123',state='RUNNING',hostname='node',effective_launch_cutoff_unix_s=900),
            script_sha256={Path(name).name:digest for name,digest in self.files.items()},
            actual_loaded_supervisor_source_sha256=self.files['scripts/h200_session.py'],command=self.command,
            log_sha256=module.sha(log),monitor=dict(source=str(self.monitor),failure=None,publication=self.publication()))
        write(self.root/'results/idle_checks/pilot.json',dict(passed=True,required_idle_s=10))
        self.save_process()

    def save_monitor(self):self.monitor.write_text(''.join(json.dumps(row)+'\n' for row in self.samples))
    def publication(self):
        return dict(protocol='node_local_jsonl_v1',status='closed_writer_bytes_verified',writer_stopped_before_copy=True,
            local_source='/tmp/job123/monitor_spool/pilot.jsonl',bytes=self.monitor.stat().st_size,sha256=module.sha(self.monitor))
    def save_process(self):write(self.root/'results/processes/pilot.json',self.process)
    def check(self,**kwargs):
        return module.process_contract(self.root,self.session,self.files,'123',1000,'pilot','capture.py',self.command,self.root/'runs/finite',**kwargs)

    def test_complete_terminal_parent_and_steps(self):
        raw='\n'.join(name+'|COMPLETED|0:0' for name in ('123','123.batch','123.extern','123.0'))
        self.assertEqual(len(module.terminal(raw,'123')),4)
        for changed in (raw.replace('123.0|COMPLETED','123.0|RUNNING'),raw.splitlines()[0],raw+'\n123.0|COMPLETED|0:0'):
            with self.assertRaises(AssertionError):module.terminal(changed,'123')

    def test_reader_never_called_for_live_or_incomplete_accounting(self):
        called=[]
        with patch.object(module.subprocess,'check_output',return_value='123|PENDING|0:0\n'):
            with self.assertRaises(AssertionError):module.terminal_before_read('123',lambda rows:called.append(rows))
        self.assertEqual(called,[])

    def test_source_identity_and_private_equality(self):
        actual={'scripts/f'+str(i)+'.py':str(i) for i in range(342)}
        private={str(i)+'.py':str(i) for i in range(3)}
        identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
        declaration=dict(status='activated_for_future_submission',preceding_job='17002482',numerical_files=actual,
            numerical_identity=identity,orchestration_files=private)
        self.assertEqual(module.source_contract(declaration,actual,private),identity)
        with self.assertRaises(AssertionError):module.source_contract(dict(declaration,preceding_job='16951498'),actual,private)
        with self.assertRaises(AssertionError):module.source_contract(declaration,dict(actual,extra='changed'),private)
        with self.assertRaises(AssertionError):module.source_contract(declaration,actual,dict(private,extra='changed'))

    def test_exact_source_and_closed_monitor_process_fixture(self):
        proof=self.check();self.assertEqual(proof['samples'],1)
        self.assertFalse(proof['actual_decoder_kernel_restriction_qualified'])

    def test_changed_snapshot_log_or_monitor_rejected(self):
        path=self.root/'environment/source_snapshots'/(self.files['scripts/capture.py']+'.py')
        original=path.read_bytes();path.write_bytes(b'changed')
        with self.assertRaises(AssertionError):self.check()
        path.write_bytes(original)
        log=self.root/'logs/pilot.log';raw=log.read_text();log.write_text('changed')
        with self.assertRaises(AssertionError):self.check()
        log.write_text(raw);self.monitor.write_text(self.monitor.read_text()+' ')
        with self.assertRaises(AssertionError):self.check()

    def test_unstopped_monitor_rejected(self):
        self.process['monitor']['publication']['writer_stopped_before_copy']=False;self.save_process()
        with self.assertRaises(AssertionError):self.check()

    def test_foreign_or_unmapped_gpu_pid_rejected(self):
        for ancestry in ({'101':False},{}, {'101':True,'999':True}):
            self.samples[0]['owned_ancestry']=ancestry;self.save_monitor()
            self.process['monitor']['publication']=self.publication();self.save_process()
            with self.assertRaises(AssertionError):self.check()

    def test_completion_required_and_failure_propagated(self):
        with self.assertRaises(AssertionError):self.check(require_completion=True,verify_completion=lambda *a:None)
        self.process['actor_completion_required']=True;self.save_process();called=[]
        self.check(require_completion=True,verify_completion=lambda *args:called.append(args))
        self.assertEqual(len(called),1)
        def rejected(*args):raise RuntimeError('completion rejected')
        with self.assertRaisesRegex(RuntimeError,'completion rejected'):self.check(require_completion=True,verify_completion=rejected)


if __name__=='__main__':unittest.main()
