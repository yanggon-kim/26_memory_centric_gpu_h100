from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from h200_native_functional_campaign import run_pair,run_one,start_spare_counter,finish_spare_counter,initialize_base_process_record
from h200_producer_timing_followup import admission
from unittest.mock import Mock


class PairedSupervisor(unittest.TestCase):
    def test_unused_direct_reference_base_has_explicit_idle_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            bases=[Path(folder)/('gpu'+str(i)) for i in range(2)]
            sessions=[dict(slurm_job_id='123',expected_hostname='node',gpu_uuid=uuid,
                python='python',cuda_home='cuda',frozen_source_identity='same') for uuid in ('GPU-a','GPU-b')]
            for base,session in zip(bases,sessions):
                (base/'results').mkdir(parents=True)
                (base/'session.json').write_text(json.dumps(session))
                initialize_base_process_record(base)
            # Only gpu0 runs the direct full-reference child, which later exits.
            (bases[0]/'results/current_process.json').write_text(json.dumps(dict(status='idle')))
            current=[json.loads((base/'results/current_process.json').read_text()) for base in bases]
            self.assertEqual(current[1]['lifecycle'],'initialized_before_first_child')
            pair=dict(job_id='123',hostname='node',protocol='native_model_KV_long_context_functional_v2',
                context=16384,generated_tokens=64,roles={'producer':{'gpu_uuid':'GPU-a'},'consumer':{'gpu_uuid':'GPU-b'}})
            state='JobId=123 JobState=RUNNING UserId=user('+str(os.getuid())+') NodeList=node AllocTRES=gres/gpu:h200=2'
            admission(sessions,current,'123','node',os.getuid(),state,
                dict(status='functional_prerequisites_passed'),pair,
                dict(status='native_model_functional_review_passed',job_id='123'))
            (bases[1]/'results/current_process.json').unlink()
            with self.assertRaises(FileNotFoundError):
                [json.loads((base/'results/current_process.json').read_text()) for base in bases]

    def test_lifecycle_initialization_cannot_hide_an_existing_child(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);(base/'results').mkdir()
            (base/'session.json').write_text(json.dumps(dict(slurm_job_id='123',gpu_uuid='GPU-a')))
            path=base/'results/current_process.json';original=json.dumps(dict(status='running',pid=1234))
            path.write_text(original)
            with self.assertRaises(FileExistsError):initialize_base_process_record(base)
            self.assertEqual(path.read_text(),original)

    def test_optional_counter_short_budget_never_launches(self):
        with patch('h200_native_functional_campaign.subprocess.Popen') as spawn:
            with self.assertRaises(AssertionError):
                start_spare_counter(Path('/unused'),Path('/unused'),time.time()+300)
            spawn.assert_not_called()

    def test_optional_counter_exit_zero_without_evidence_is_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'results').mkdir()
            process=Mock(returncode=0);log=Mock()
            task={'process':process,'log':log,'base':root,'command':['fake'], 'started':time.time()}
            with patch('h200_native_functional_campaign.stop_owned_role') as stop, \
                 patch('h200_native_functional_campaign.limitation') as limitation, \
                 patch('h200_native_functional_campaign.publish'):
                result=finish_spare_counter(root,task,time.time()+1000)
            self.assertEqual(result['status'],'failed_or_missing_disposition')
            stop.assert_called_once_with(process,root);log.close.assert_called_once()
            limitation.assert_called_once()

    def test_optional_counter_timeout_cleans_owned_process_before_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'results').mkdir()
            process=Mock();process.wait.side_effect=subprocess.TimeoutExpired('fake',1)
            task={'process':process,'log':Mock(),'base':root,'command':['fake'],'started':time.time()-359}
            order=[]
            with patch('h200_native_functional_campaign.stop_owned_role',side_effect=lambda *a:order.append('stop')), \
                 patch('h200_native_functional_campaign.limitation'), \
                 patch('h200_native_functional_campaign.publish',side_effect=lambda *a:order.append('publish')):
                result=finish_spare_counter(root,task,time.time()+1000)
            self.assertEqual(result['status'],'bounded_counter_coordinator_timeout')
            self.assertLessEqual(process.wait.call_args.kwargs['timeout'],1)
            self.assertEqual(order,['stop','publish'])

    def test_no_role_is_launched_without_complete_budget(self):
        with patch('h200_native_functional_campaign.subprocess.Popen') as spawn:
            with self.assertRaises(AssertionError):
                run_pair(Path('/unused'),{},'entry.py','label','output',540,time.time()+500)
            with self.assertRaises(AssertionError):
                run_one(Path('/unused'),'label','entry.py',[],300,time.time()+200)
            spawn.assert_not_called()

    def test_failed_role_stops_waiting_peer_without_waiting_native_timeout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'logs').mkdir()
            for role in ('producer','consumer'):
                (root/role/'results').mkdir(parents=True)
            pair = {'roles':{'producer':{'gpu_uuid':'GPU-a'},'consumer':{'gpu_uuid':'GPU-b'}}}
            processes = []; real_spawn = subprocess.Popen
            def command(subroot,*args):
                return [sys.executable,'-c','raise SystemExit(9)' if subroot.name=='producer' else 'import time; time.sleep(60)'],{}
            def spawn(*args,**kwargs):
                proc = real_spawn(*args,**kwargs); processes.append(proc); return proc
            began = time.time()
            try:
                with patch('h200_native_functional_campaign.supervised_command',side_effect=command), \
                     patch('h200_native_functional_campaign.subprocess.Popen',side_effect=spawn):
                    with self.assertRaises(AssertionError):
                        run_pair(root,pair,'entry.py','label','output',540,time.time()+650)
                self.assertLess(time.time()-began,5)
                self.assertEqual(len(processes),2)
                self.assertTrue(all(p.poll() is not None for p in processes))
            finally:
                for proc in processes:
                    if proc.poll() is None: proc.kill(); proc.wait()


if __name__ == '__main__': unittest.main()
