"""CPU admission, fresh-source/pair, monitor and existing connector contracts."""
import copy
import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
import allocation_entrypoint as entry
from h200_native_functional_campaign import monitor_options
from thermal_guard import validate_target,target_gpu_matches
from startup_barrier import stopped_records

class Scope(unittest.TestCase):
    def fields(self):
        return dict(JobId='123',JobState='RUNNING',UserId='jkim4112(3449576)',NodeList='node',
            AllocTRES='gres/gpu=2,gres/gpu:h200=2',EndTime='2026-12-09T04:00:00+00:00')

    def test_owned_pair_complete_deadline_required(self):
        fields=self.fields();now=dt.datetime.fromisoformat('2026-12-09T02:00:00+00:00').timestamp()
        self.assertEqual(entry.allocation_gate(fields,'123','node.domain',3449576,now),dt.datetime.fromisoformat(fields['EndTime']).timestamp()-900)
        for change in ({'JobId':'124'},{'JobState':'PENDING'},{'UserId':'other(1)'},{'NodeList':'other'},
                       {'AllocTRES':'gres/gpu=4,gres/gpu:h200=4'},{'AllocTRES':'gres/gpu=1,gres/gpu:h200=1'}):
            with self.assertRaises(AssertionError):entry.allocation_gate(dict(fields,**change),'123','node.domain',3449576,now)
        with self.assertRaises(AssertionError):entry.allocation_gate(fields,'123','node.domain',3449576,now+3000)

    def test_commands_keep_32k_graph_reference_and_explicit_monitor(self):
        root=Path('/owned');core=root/'functional'
        command=list(map(str,entry.stage_command('functional',root,core)))
        self.assertEqual(command[command.index('--context')+1],'32704')
        self.assertEqual(command[command.index('--reference-engine')+1],'graph')
        self.assertEqual(command[command.index('--monitor-spool-protocol')+1],'node_local_jsonl_v1')
        self.assertNotIn('--spare-native-counter',command)
        self.assertNotIn('--finite-distinct-first',command)
        command=list(map(str,entry.stage_command('connector',root,core)))
        self.assertIn('--semantic-modules',command)
        self.assertEqual(command[command.index('--functional-root')+1],str(core))

    def test_monitor_option_is_explicit_and_unknown_modes_fail(self):
        self.assertEqual(monitor_options(SimpleNamespace()),{})
        self.assertEqual(monitor_options(SimpleNamespace(monitor_spool_protocol='node_local_jsonl_v1')),
            {'monitor_spool_protocol':'node_local_jsonl_v1'})
        with self.assertRaises(AssertionError):monitor_options(SimpleNamespace(monitor_spool_protocol='accept_timeout'))

    def fixture(self,core):
        for folder in ('results','model/results','gpu0','gpu1'):(core/folder).mkdir(parents=True,exist_ok=True)
        cert=core/'model/results/native_model_CPU_review.json'
        cert.write_text(json.dumps(dict(status='native_model_functional_review_passed',job_id='123',errors=[])))
        (core/'results/worker_outcome.json').write_text(json.dumps(dict(status='functional_prerequisites_passed',model_review=str(cert),model_review_sha256=entry.sha(cert))))
        for i in range(2):(core/f'gpu{i}/session.json').write_text(json.dumps(dict(slurm_job_id='123',monitor_spool_protocol='node_local_jsonl_v1',gpu_uuid='GPU-'+str(i),frozen_source_identity='expected')))
        (core/'model/pair.json').write_text(json.dumps(dict(job_id='123',context=32704,generated_tokens=64,
            protocol='native_model_KV_long_context_functional_v2',roles={'producer':{'gpu_uuid':'GPU-0'},'consumer':{'gpu_uuid':'GPU-1'}})))

    def test_exact_current_functional_source_and_context_required(self):
        with tempfile.TemporaryDirectory() as folder:
            core=Path(folder);self.fixture(core);entry.functional_gate(core,'123','expected')
            for relative,key,value in [('gpu1/session.json','gpu_uuid','GPU-0'),('gpu1/session.json','frozen_source_identity','other'),
                ('gpu1/session.json','monitor_spool_protocol',None),('model/pair.json','context',16384),('model/pair.json','job_id','124')]:
                p=core/relative;old=p.read_text();data=json.loads(old);data[key]=value;p.write_text(json.dumps(data))
                with self.assertRaises(AssertionError):entry.functional_gate(core,'123','expected')
                p.write_text(old)
            cert=core/'model/results/native_model_CPU_review.json';cert.write_text('{}')
            with self.assertRaises(AssertionError):entry.functional_gate(core,'123','expected')

    def test_connector_thermal_stop_remains_exact_job_uid_case_uuid(self):
        args=['nsys','h200_native_connector_capture.py','--gpu-uuid','GPU-owned','--output','/case/runs/model']
        self.assertTrue(target_gpu_matches(args,'GPU-owned'));self.assertFalse(target_gpu_matches(args,'GPU-other'))
        self.assertEqual(validate_target({'pid':123},args,{'SLURM_JOB_ID':'321'},3449576,123,'321',Path('/case'),3449576),123)
        for env,uid,group,case in [({'SLURM_JOB_ID':'other'},3449576,123,Path('/case')),({'SLURM_JOB_ID':'321'},1,123,Path('/case')),({'SLURM_JOB_ID':'321'},3449576,999,Path('/case')),({'SLURM_JOB_ID':'321'},3449576,123,Path('/different'))]:
            with self.assertRaises(AssertionError):validate_target({'pid':123},args,env,uid,group,'321',case,3449576)

    def test_post_pair_barrier_needs_real_stopped_same_source_processes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);members=Mock(return_value=[])
            with self.assertRaises(AssertionError):stopped_records(root,'123','source',members)
            p=root/'role/results/processes/capture.json';p.parent.mkdir(parents=True)
            row=dict(pid=123,status='complete',source_freeze_identity='source',allocation_verification={'job_id':'123'})
            p.write_text(json.dumps(row));current=root/'role/results/current_process.json';current.write_text('{"status":"idle"}')
            self.assertEqual(stopped_records(root,'123','source',members)[0]['pid'],123)
            members.assert_called_with(123)
            with self.assertRaises(AssertionError):stopped_records(root,'123','source',lambda pid:[pid])
            for change in ({'status':'running'},{'source_freeze_identity':'other'},{'allocation_verification':{'job_id':'other'}}):
                p.write_text(json.dumps(dict(row,**change)))
                with self.assertRaises(AssertionError):stopped_records(root,'123','source',members)
            p.write_text(json.dumps(row));current.write_text('{"status":"running"}')
            with self.assertRaises(AssertionError):stopped_records(root,'123','source',members)

    def test_physical_stage_is_distinct_and_keeps_ncu_clock_cache_controls(self):
        from budget_prefill_traffic import counter_command
        root=Path('/owned');command=list(map(str,entry.stage_command('physical',root,root/'functional')))
        self.assertEqual(command[-1],'/owned/post_connector_prefill/c16384_chunk1024')
        worker=SimpleNamespace(cuda=Path('/cuda'),py='python',script=Path('/frozen/scripts'),uuid='GPU-owned')
        command=list(map(str,counter_command(worker,Path('/config'),root/'run',root/'profile',0,'chunk1024')))
        for key,value in [('--clock-control','none'),('--cache-control','none'),('--replay-mode','app-range')]:
            self.assertEqual(command[command.index(key)+1],value)
        self.assertIn('--selected-condition-only',command)

def load_tests(loader,tests,pattern):
    for name in ('test_h200_native_functional_campaign','test_h200_native_model_pilot','test_h200_connector_capture_campaign',
                 'test_h200_connector_capture_gate','test_h200_connector_capture_barrier','test_h200_review_native_transport',
                 'test_h200_native_semantic_ranges','test_h200_native_semantic_sqlite','test_h200_actor_completion','test_h200_transport_completion'):
        tests.addTests(loader.loadTestsFromName(name))
    path=HERE.parent.parent/'monitor_spool_preparation_16807382/test_monitor_spool.py'
    spec=importlib.util.spec_from_file_location('R42_monitor_spool_tests',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tests.addTests(loader.loadTestsFromModule(module))
    return tests
