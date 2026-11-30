import datetime as dt
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import launch_controller as controller


class Admission(unittest.TestCase):
    def session(self):
        return json.loads((controller.REPO/'h200/20261130_job16374593_native_functional_c16384_eagerref_finite_distinct/finite/pair/producer/session.json').read_text())

    def scheduler(self,seconds):
        session=self.session();end=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=seconds)).isoformat()
        return 'JobState=RUNNING UserId=jkim4112(3449576) AllocTRES=gres/gpu:h200=2 NodeList='+session['expected_hostname'].split('.')[0]+' EndTime='+end

    def test_wrong_job_never_queries_or_launches(self):
        with patch.dict(os.environ,SLURM_JOB_ID='wrong'),patch.object(controller,'command') as command:
            with self.assertRaises(AssertionError):controller.main(Path('/unused'))
            command.assert_not_called()

    def test_insufficient_actual_budget_never_queries_GPU_or_creates_output(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,SLURM_JOB_ID='16374593'),patch.object(controller.socket,'gethostname',return_value=self.session()['expected_hostname']),patch.object(controller,'command',side_effect=['16374593.3|COMPLETED|0:0',self.scheduler(1000)]) as command:
            output=Path(folder)/'untouched'
            with self.assertRaisesRegex(AssertionError,'below15minutes'):controller.main(output)
            self.assertFalse(output.exists());self.assertEqual(command.call_count,2)

    def test_busy_GPU_never_creates_output_or_starts_producer(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,SLURM_JOB_ID='16374593'),patch.object(controller.socket,'gethostname',return_value=self.session()['expected_hostname']),patch.object(controller,'command',side_effect=['16374593.3|COMPLETED|0:0',self.scheduler(7200),'12345']) as command:
            output=Path(folder)/'untouched'
            with self.assertRaises(AssertionError):controller.main(output)
            self.assertFalse(output.exists());self.assertEqual(command.call_count,3)


if __name__=='__main__':unittest.main(verbosity=2)
