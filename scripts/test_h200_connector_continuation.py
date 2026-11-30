"""Independent serving admission and busy-device queue behavior without GPUs."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import h200_connector_continuation as follow
import h200_connector_entrypoint as entry
import h200_priority_campaign as campaign


class Continuation(unittest.TestCase):
    def setUp(self):
        recorder=patch.object(follow,'limitation')
        self.limitations=recorder.start();self.addCleanup(recorder.stop)

    def fixture(self,folder):
        base=Path(folder);core=base/'h200/20261129_job123_native_functional_c16384'
        for i in range(2):
            p=core/f'gpu{i}/session.json';p.parent.mkdir(parents=True)
            p.write_text(json.dumps(dict(slurm_job_id='123',gpu_uuid=f'GPU-{i}',
                frozen_source_identity='same',allocation_end=(dt.datetime.now().astimezone()+dt.timedelta(hours=1)).isoformat())))
        return base,core

    def test_new_roots_preserve_original_session_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            _,core=self.fixture(folder);before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in core.rglob('*') if p.is_file()}
            root=core.with_name(core.name+'_continuation')
            with patch.dict('os.environ',SLURM_JOB_ID='123'):follow.prepare(core,root)
            self.assertEqual(before,{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in core.rglob('*') if p.is_file()})
            self.assertTrue((root/'gpu0/configs').is_dir());self.assertTrue((root/'control').is_dir())
            with patch.dict('os.environ',SLURM_JOB_ID='123'),self.assertRaisesRegex(AssertionError,'never reused'):follow.prepare(core,root)

    def test_wrong_job_or_duplicate_uuid_cannot_create_continuation(self):
        for failure in ('job','uuid'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as folder:
                _,core=self.fixture(folder);p=core/'gpu1/session.json';s=json.loads(p.read_text())
                s['slurm_job_id' if failure=='job' else 'gpu_uuid']='other' if failure=='job' else 'GPU-0';p.write_text(json.dumps(s))
                root=core.with_name(core.name+'_continuation')
                with patch.dict('os.environ',SLURM_JOB_ID='123'),self.assertRaises(AssertionError):follow.prepare(core,root)
                self.assertFalse(root.exists())

    def test_failed_diagnostic_allows_independent_serving_then_preserves_error(self):
        with tempfile.TemporaryDirectory() as folder:
            package,core=self.fixture(folder);args=SimpleNamespace(context=16384,continue_allocation=True)
            failure=RuntimeError('recorded diagnostic failure')
            with patch.object(entry,'PACKAGE',package),patch.dict('os.environ',SLURM_JOB_ID='123'),patch.object(entry,'main',side_effect=failure),patch.object(follow,'continue_after') as resume:
                with self.assertRaisesRegex(RuntimeError,'recorded diagnostic'):entry.execute(args)
                resume.assert_called_once_with(core)

    def test_missing_session_pair_never_launches_independent_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            package,core=self.fixture(folder);(core/'gpu1/session.json').unlink()
            args=SimpleNamespace(context=16384,continue_allocation=True)
            with patch.object(entry,'PACKAGE',package),patch.dict('os.environ',SLURM_JOB_ID='123'),patch.object(entry,'main',return_value=core),patch.object(follow,'continue_after') as resume:
                entry.execute(args);resume.assert_not_called()

    def test_serving_process_reservation_and_cleanup_precede_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            _,core=self.fixture(folder);process=SimpleNamespace(returncode=None)
            process.poll=lambda:process.returncode
            sequence=[]
            def queue(root,end,buffer,unavailable_gpus):
                self.assertEqual(unavailable_gpus(),{0})
                self.assertTrue((root/'control/01_ordinary_window.task.json').exists())
                process.returncode=0;self.assertEqual(unavailable_gpus(),set());sequence.append('queue')
            def stop(*args):sequence.append('cleanup')
            def archive(*args,**kwargs):sequence.append('archive')
            session={'python':'fixture-python'}
            with patch.dict('os.environ',SLURM_JOB_ID='123'),patch.object(follow,'role_environment',return_value=(session,Path('/frozen/scripts'),{})),patch.object(follow,'serving_controller_command',return_value=['fixture-python','live-controller']) as controller,patch.object(follow.subprocess,'Popen',return_value=process),patch.object(follow,'continue_allocation',side_effect=queue),patch.object(follow,'stop_owned_role',side_effect=stop),patch.object(follow,'publish'),patch.object(follow.subprocess,'run',side_effect=archive):
                root=follow.continue_after(core)
            controller.assert_called_once_with(session,Path('/frozen/scripts'),root)
            self.assertEqual(sequence,['queue','cleanup','archive'])
            self.assertEqual(json.loads((root/'results/serving_coordinator.json').read_text())['exit_code'],0)

    def test_busy_gpu_task_remains_queued_until_coordinator_exits(self):
        with tempfile.TemporaryDirectory() as folder:
            package=Path(folder);root=package/'case';(root/'control').mkdir(parents=True);(root/'logs').mkdir();(root/'results').mkdir()
            (root/'gpu0/results').mkdir(parents=True);(package/'scripts').mkdir();(package/'scripts/task.py').write_text('# fixture\n')
            (root/'gpu0/session.json').write_text(json.dumps(dict(python='fixture-python',frozen_source_root=str(package),gpu_uuid='GPU-0')))
            task=root/'control/one.task.json';task.write_text(json.dumps(dict(id='one',gpu=0,script='task.py',arguments=[])))
            busy={0};sleeps=[]
            def sleep(_):
                sleeps.append(1)
                if len(sleeps)==1:
                    self.assertFalse((root/'control/one.result.json').exists());busy.clear()
                else:(root/'control/finalize').touch()
            with patch.object(campaign,'PACKAGE',package),patch.object(campaign,'publish'),patch.object(campaign.subprocess,'check_output',return_value='source'),patch.object(campaign.subprocess,'run',return_value=SimpleNamespace(returncode=0)) as run,patch.object(campaign.time,'sleep',side_effect=sleep):
                campaign.continue_allocation(root,dt.datetime.fromtimestamp(time.time()+3600).astimezone(),900,unavailable_gpus=lambda:busy)
            self.assertEqual(len(sleeps),2);self.assertEqual(run.call_count,2)
            self.assertEqual(json.loads((root/'control/one.result.json').read_text())['status'],'producer_finished')


if __name__=='__main__':unittest.main()
