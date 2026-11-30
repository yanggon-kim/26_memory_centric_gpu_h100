import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from review_capture import Inputs,actor


class Reader(unittest.TestCase):
    def fixture(self,folder):
        root=Path(folder)/'producer'
        def put(name,value):
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value))
        session=dict(slurm_job_id='123',expected_hostname='node',gpu_uuid='GPU-a',frozen_source_identity='NUM')
        put('session.json',session)
        sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        proof=dict(job_id='123',hostname='node',state='RUNNING')
        run=dict(frozen_source_identity='NUM',session_sha256=sha(root/'session.json'),gpu_uuid='GPU-a',
                 hardware=dict(uuid='GPU-a',name='H200'),allocation=proof,performance_qualified=False,
                 clean_timing_qualified=False,transfer_drain_qualified=False,primary_J_per_token=None)
        put('runs/finite/run.json',run)
        put('runs/finite/cleanup.json',dict(status='complete',errors=[],distributed_initialized_after=False))
        monitor=root/'results/monitor.jsonl';monitor.parent.mkdir(parents=True,exist_ok=True)
        monitor.write_text(json.dumps(dict(gpu_uuid='GPU-a',pids=[123],owned_ancestry={'123':True}))+'\n')
        source=b'CPU source fixture\n';digest=hashlib.sha256(source).hexdigest()
        snapshot=root/'environment/source_snapshots'/(digest+'.py');snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(source)
        log=root/'logs/native_distinct_finite.log';log.parent.mkdir();log.write_text('CPU fixture log\n')
        process=dict(status='complete',exit_code=0,source_freeze_identity='NUM',
                     monitor=dict(failure=None,source=str(monitor)),allocation_verification=proof,
                     log_sha256=sha(log),script_sha256={'actor.py':digest})
        put('results/processes/native_distinct_finite.json',process)
        put('results/idle_checks/native_distinct_finite.json',dict(passed=True,required_idle_s=10))
        put('results/current_process.json',dict(status='idle'))
        pair=dict(job_id='123',hostname='node',roles={'producer':dict(gpu_uuid='GPU-a')})
        return root,pair,{'scripts/actor.py':digest}

    def test_accepts_supervised_actor_provenance_without_performance(self):
        with tempfile.TemporaryDirectory() as folder:
            root,pair,sources=self.fixture(folder);inputs=Inputs()
            session,run=actor(root,pair,inputs,sources);inputs.unchanged()
            self.assertFalse(run['performance_qualified'])
            self.assertIsNone(run['primary_J_per_token'])

    def test_wrong_device_foreign_ancestry_changed_source_and_busy_state_reject(self):
        for mode in ('uuid','foreign','source','busy','cleanup'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                root,pair,sources=self.fixture(folder)
                if mode=='uuid':pair['roles']['producer']['gpu_uuid']='GPU-b'
                if mode=='foreign':
                    path=root/'results/monitor.jsonl';row=json.loads(path.read_text());row['owned_ancestry']['123']=False;path.write_text(json.dumps(row)+'\n')
                if mode=='source':sources['scripts/actor.py']='b'*64
                if mode=='busy':(root/'results/current_process.json').write_text('{"status":"running"}')
                if mode=='cleanup':(root/'runs/finite/cleanup.json').write_text('{"status":"failed","errors":["failed shutdown"],"distributed_initialized_after":true}')
                with self.assertRaises(AssertionError):actor(root,pair,Inputs(),sources)

    def test_input_mutation_is_detected_without_rewriting_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'input.json';path.write_text('{}');inputs=Inputs();inputs.read(path)
            path.write_text('{"changed":true}')
            with self.assertRaisesRegex(AssertionError,'input changed'):inputs.unchanged()


if __name__=='__main__':unittest.main(verbosity=2)
