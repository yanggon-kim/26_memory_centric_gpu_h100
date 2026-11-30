"""Guard tests: no runtime/GPU initialized by this unsubmitted actor."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from native_finite_actor import frozen_guard


class ActorGuards(unittest.TestCase):
    def test_actual_unsubmitted_candidate_is_refused_before_runtime_imports(self):
        script=Path(__file__).with_name('native_finite_actor.py')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); session=root/'session.json'
            session.write_text(json.dumps(dict(frozen_source_root=str(root/'frozen'),
                slurm_job_id='123',expected_hostname=socket.gethostname())))
            env=dict(os.environ,H200_SESSION_CONFIG=str(session),SLURM_JOB_ID='123',PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run([sys.executable,'-B',str(script),'--pair-config',str(root/'not_read.json'),
                '--role','producer','--gpu-uuid','GPU-unused','--output',str(root/'output')],
                env=env,text=True,capture_output=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('actor must run from the submitted frozen scripts directory',result.stderr)
            self.assertNotIn('ModuleNotFoundError',result.stderr)
            self.assertFalse((root/'output'/'run.json').exists())

    def test_frozen_path_cannot_override_wrong_job_or_host(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,SLURM_JOB_ID='123'):
            root=Path(folder); script=root/'scripts'/'actor.py'
            for job,host in [('old',socket.gethostname()),('123','wrong-node')]:
                with self.subTest(job=job,host=host),self.assertRaises(AssertionError):
                    frozen_guard(script,dict(frozen_source_root=str(root),slurm_job_id=job,expected_hostname=host))

    def test_unsubmitted_campaign_refuses_execution_before_scheduler_or_GPU(self):
        script=Path(__file__).with_name('native_finite_campaign.py')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);session=root/'session.json'
            session.write_text(json.dumps(dict(frozen_source_root=str(root/'frozen'),
                slurm_job_id='123',expected_hostname=socket.gethostname())))
            env=dict(os.environ,SLURM_JOB_ID='123',PYTHONDONTWRITEBYTECODE='1')
            result=subprocess.run([sys.executable,'-B',str(script),'--repository',str(root),
                '--root',str(root/'h200/new_run'),'--source-session',str(session),'--source-session',str(session),
                '--component-review',str(root/'not_read.json'),'--reference-template',str(root/'not_read_either.json')],
                env=env,text=True,capture_output=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('controller must run from one submitted frozen scripts directory',result.stderr)
            self.assertFalse((root/'h200/new_run').exists())

    def test_matching_guard_only_admits_path_and_identity_not_performance(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,SLURM_JOB_ID='123'):
            root=Path(folder)
            self.assertIsNone(frozen_guard(root/'scripts'/'actor.py',dict(frozen_source_root=str(root),
                slurm_job_id='123',expected_hostname=socket.gethostname())))


if __name__=='__main__':unittest.main(verbosity=2)
