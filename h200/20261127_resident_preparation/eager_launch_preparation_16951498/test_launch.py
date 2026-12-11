"""CPU guards and mocked publication; no Slurm/GPU/publisher execution."""
import hashlib
import importlib.util
import json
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
