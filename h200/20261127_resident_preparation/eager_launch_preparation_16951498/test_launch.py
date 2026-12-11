"""CPU guards and mocked publication; no Slurm/GPU/publisher execution."""
import hashlib
import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
def imported(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/'candidate'/file)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
publisher=imported('private_publisher_candidate','publication.py')
entry=imported('private_entry_candidate','allocation_entrypoint.py')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Launch(unittest.TestCase):
    def owner_flow(self,mode):
        job='123';identity='fixture_source';end=time.strftime('%Y-%m-%dT%H:%M:%S',time.localtime(time.time()+6000))
        state='JobId=123 JobState=RUNNING UserId=owner(3449576) NodeList=node AllocTRES=cpu=16,gres/gpu=2,gres/gpu:h200=2 EndTime='+end
        activation=self.private/'results/activation.json';activation.parent.mkdir()
        activation.write_text(json.dumps(dict(preceding_job='16951498')))
        progress=self.repo/'h200/20261127_resident_preparation/results/campaign_progress.json';progress.parent.mkdir(parents=True)
        progress.write_text(json.dumps(dict(closed_job_ids=['16951498'],current_job_id=job,current_source_identity_expected=identity)))
        visibility=self.repo/'visibility.json';visibility.write_text(json.dumps(dict(slurm_job_id=job,hostname='node.local',
            gpu_uuids=['GPU-a','GPU-b'],selected_cuda_visible_devices='GPU-a,GPU-b')))
        assets=self.repo/'assets.json';assets.write_text('{}')
        old_publish=lambda *args:None
        priority=NS(publish=old_publish)
        calls=[];processes=[]
        def fake_parent(args):
            self.assertEqual(args.context,4096);self.assertEqual(args.reference_engine,'eager')
            self.assertTrue(args.finite_eager_workers);self.assertFalse(args.finite_distinct_first)
            owner_roots=list((self.repo/'h200').glob('*_job123_eager_owner'))
            self.assertEqual(len(owner_roots),1)
            initial=json.loads((owner_roots[0]/'results/outcome.json').read_text())
            self.assertEqual(initial['status'],'starting')
            self.assertEqual(initial['numerical_identity'],identity)
            parent=self.repo/'h200/parent_fixture';parent.mkdir()
            priority.publish(parent,'fixture parent comparison')
            if mode=='failure':raise RuntimeError('fixture parent failure')
            if mode=='interrupt':raise SystemExit(143)
            return parent
        functional=NS(PYTHON=sys.executable,main=fake_parent)
        def start(command,**kwargs):
            calls.append(command)
            kwargs['stdout'].write(json.dumps(dict(remote_verified=True,commit='a'*40))+'\n');kwargs['stdout'].flush()
            process=NS(pid=50000+len(processes),returncode=None)
            def wait(timeout):process.returncode=0;return 0
            process.wait=wait;processes.append(process);return process
        def stopped(process,**kwargs):return dict(cleanup_complete=True,remaining_live_pids=[])
        support=NS(__file__=str(self.private/'publication.py'),Publications=publisher.Publications,write=publisher.write)
        group=NS(members=lambda pid:[],stop=stopped)
        original_sha=entry.sha
        def fixture_sha(path):
            return '8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380' if Path(path)==assets else original_sha(path)
        modules={'publication':support,'h200_priority_campaign':priority,'h200_native_functional_campaign':functional,'h200_process_group':group}
        environment=dict(SLURM_JOB_ID=job,H200_LOCAL_ASSET_PLAN=str(assets),H200_VISIBILITY_MANIFEST=str(visibility),CUDA_VISIBLE_DEVICES='GPU-a,GPU-b')
        before=list(sys.path);output=io.StringIO();caught=None
        try:
            with patch.dict(sys.modules,modules),patch.dict(os.environ,environment),patch.object(entry,'HERE',self.private),patch.object(entry,'REPO',self.repo),patch.object(entry,'source_gate',return_value=identity),patch.object(entry,'sha',fixture_sha),patch.object(entry.subprocess,'check_output',return_value=state),patch.object(entry.subprocess,'Popen',start),patch.object(entry.os,'getuid',return_value=3449576),patch.object(entry.socket,'gethostname',return_value='node.local'),contextlib.redirect_stdout(output):
                try:entry.main(NS(verify_source_only=False,preceding_job='16951498'))
                except BaseException as error:caught=error
        finally:sys.path[:]=before
        self.assertIs(priority.publish,old_publish)
        roots=list((self.repo/'h200').glob('*_job123_eager_owner'));self.assertEqual(len(roots),1)
        owner=roots[0];outcome=json.loads((owner/'results/outcome.json').read_text())
        return owner,outcome,calls,caught

    def test_owner_success_uses_installed_publisher_and_closed_bundle(self):
        owner,outcome,calls,error=self.owner_flow('success')
        self.assertIsNone(error);self.assertEqual(len(calls),2)
        self.assertEqual(outcome['status'],'parent_returned_external_measurement_review_pending')
        self.assertTrue((Path(outcome['final_publication_root'])/'results/publication.json').exists())
        self.assertEqual(len(outcome['closed_publisher_roots']),1)
        self.assertTrue(outcome['terminal_sealing_required'])

    def test_owner_failure_keeps_evidence_and_restores_publisher(self):
        owner,outcome,calls,error=self.owner_flow('failure')
        self.assertIsInstance(error,RuntimeError);self.assertEqual(len(calls),2)
        self.assertEqual(outcome['status'],'partial_or_failed')
        self.assertIn('fixture parent failure',outcome['error'])
        self.assertTrue((Path(outcome['publication_evidence'])/'results/evidence.json').exists())

    def test_owner_interruption_retains_local_evidence_without_closeout_publish(self):
        owner,outcome,calls,error=self.owner_flow('interrupt')
        self.assertIsInstance(error,SystemExit);self.assertEqual(error.code,143)
        self.assertEqual(len(calls),1)
        self.assertEqual(outcome['status'],'partial_or_failed')
        self.assertFalse(Path(outcome['final_publication_root']).exists())

    def setUp(self):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        self.repo=Path(directory.name);self.private=self.repo/'private';self.private.mkdir()

    def declaration(self):
        scripts=self.repo/'scripts';scripts.mkdir()
        numerical={}
        for i in range(342):
            path=scripts/('fixture'+str(i)+'.py');path.write_text('# fixture\n')
            numerical[str(path.relative_to(self.repo))]=sha(path)
        private={}
        for name in ('allocation_entrypoint.py','publication.py','paired_pipeline.sbatch.sh'):
            path=self.private/name;path.write_text('# fixture\n');private[name]=sha(path)
        return dict(status='activated_for_future_submission',preceding_job='16951498',numerical_files=numerical,
            numerical_identity=hashlib.sha256(json.dumps(numerical,sort_keys=True).encode()).hexdigest(),orchestration_files=private)

    def test_activated_exact_source_accepted(self):
        declaration=self.declaration()
        self.assertEqual(entry.source_gate(self.repo,self.private,declaration),declaration['numerical_identity'])

    def test_unactivated_source_rejected(self):
        with self.assertRaises(AssertionError):entry.source_gate(self.repo,self.private,dict(status='draft'))

    def test_changed_numerical_or_private_source_rejected(self):
        declaration=self.declaration()
        path=self.repo/'scripts/fixture0.py';path.write_text('# changed\n')
        with self.assertRaises(AssertionError):entry.source_gate(self.repo,self.private,declaration)
        path.write_text('# fixture\n');(self.private/'publication.py').write_text('# changed\n')
        with self.assertRaises(AssertionError):entry.source_gate(self.repo,self.private,declaration)

    def test_allocation_requires_owned_pair_and_full_first_case_budget(self):
        now=time.time();end=time.strftime('%Y-%m-%dT%H:%M:%S',time.localtime(now+6000))
        fields=dict(JobId='123',JobState='RUNNING',UserId='owner(3449576)',NodeList='node',
            AllocTRES='cpu=16,gres/gpu=2,gres/gpu:h200=2',EndTime=end)
        self.assertGreater(entry.allocation_gate(fields,'123','node.local',3449576,now),now)
        for key,value in [('JobState','PENDING'),('AllocTRES','gres/gpu=1,gres/gpu:h200=1'),('NodeList','other')]:
            changed=dict(fields,**{key:value})
            with self.assertRaises(AssertionError):entry.allocation_gate(changed,'123','node.local',3449576,now)
        with self.assertRaises(AssertionError):entry.allocation_gate(fields,'123','node.local',3449576,now+2000)

    def manager(self,mode):
        self.coordinator=self.repo/'h200/owner';self.coordinator.mkdir(parents=True)
        self.input=self.repo/'h200/measurement';self.input.mkdir()
        manager=publisher.Publications(self.repo,self.coordinator)
        events=[];process=NS(pid=45678,returncode=None)
        def start(command,**kwargs):
            self.assertTrue(kwargs['start_new_session'])
            self.assertFalse(Path(kwargs['stdout'].name).is_relative_to(self.input))
            journal=json.loads((self.coordinator/'results/publication_journal.json').read_text())
            self.assertEqual(journal['records'],manager.records)
            self.assertFalse(journal['scientific_qualified'])
            kwargs['stdout'].write(json.dumps(dict(remote_verified=True,commit='a'*40))+'\n');kwargs['stdout'].flush()
            events.append('start');return process
        def wait(timeout):
            self.assertEqual(timeout,300)
            if mode=='timeout':raise subprocess.TimeoutExpired('fixture',300)
            process.returncode=1 if mode=='nonzero' else 0
            return process.returncode
        process.wait=wait
        def stop(value,**kwargs):
            self.assertIs(value,process);events.append('stopped')
            process.returncode=process.returncode if process.returncode is not None else -15
            return dict(cleanup_complete=True,remaining_live_pids=[])
        group=NS(members=lambda pid:[],stop=stop)
        def execute():
            with patch.dict(sys.modules,{'h200_process_group':group}),patch.object(publisher.subprocess,'Popen',start):
                return manager.publish(self.input,'fixture boundary')
        return manager,group,execute,events

    def test_publication_outside_input_and_exact_remote_receipt(self):
        manager,group,execute,events=self.manager('success');result=execute()
        self.assertEqual(result['remote_commit'],'a'*40)
        self.assertEqual(events,['start','stopped'])
        self.assertEqual(result['log_sha256'],sha(Path(manager.records[0]['root'])/'logs/publication.log'))
        with patch.dict(sys.modules,{'h200_process_group':group}):manager.assert_stopped()

    def test_timeout_closes_group_and_preserves_failure(self):
        manager,group,execute,events=self.manager('timeout')
        with self.assertRaises(subprocess.TimeoutExpired):execute()
        value=json.loads(Path(manager.records[0]['receipt']).read_text())
        self.assertEqual(value['status'],'partial_or_failed');self.assertTrue(value['cleanup']['cleanup_complete'])

    def test_nonzero_exit_not_promoted_by_success_shaped_log(self):
        manager,group,execute,events=self.manager('nonzero')
        with self.assertRaisesRegex(AssertionError,'checkpoint failed'):execute()
        self.assertEqual(events[-1],'stopped')

    def test_closed_snapshot_checks_copied_bytes(self):
        manager,group,execute,events=self.manager('success');execute()
        with patch.dict(sys.modules,{'h200_process_group':group}):
            bundle=manager.snapshot_closed(self.repo/'h200/bundle')
        value=json.loads((bundle/'results/evidence.json').read_text())
        self.assertEqual(len(value['files']),2)
        self.assertTrue(all(sha(bundle/row['copy'])==row['sha256'] for row in value['files']))

    def test_mutated_closed_log_prevents_snapshot(self):
        manager,group,execute,events=self.manager('success');execute()
        (Path(manager.records[0]['root'])/'logs/publication.log').write_text('changed')
        with patch.dict(sys.modules,{'h200_process_group':group}):
            with self.assertRaises(AssertionError):manager.snapshot_closed(self.repo/'h200/bundle')


if __name__=='__main__':unittest.main()
