"""Profiler admission requires a same-job/source release from the other GPU."""
import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from startup_barrier import verify_release, await_model_release


class Barrier(unittest.TestCase):
    def fixture(self):
        settings=dict(slurm_job_id='7',frozen_source_identity='source',gpu_uuid='consumer')
        data=dict(status='released_after_numerical_groups_stopped',job_id='7',numerical_identity='source',
                  gpu_uuid='producer',checked_process_group_ids=[42],qualification=False)
        return settings,data

    def test_only_exact_other_gpu_job_source_release(self):
        settings,data=self.fixture();verify_release(data,settings)
        for change in [dict(job_id='8'),dict(numerical_identity='other'),dict(gpu_uuid='consumer'),
                       dict(checked_process_group_ids=[]),dict(qualification=True),dict(status='running')]:
            with self.assertRaises(AssertionError):verify_release(dict(data,**change),settings)

    def worker(self, root, settings, cutoff):
        case=root/'20261208_job7_paired_pipeline_prefill_budget/c16384_chunk1024';case.mkdir(parents=True)
        marker=root/'20261208_job7_paired_pipeline_model_clock/model_phase/results/model_startup_release.json'
        settings=dict(settings,model_release_path=str(marker))
        return NS(root=case,settings=settings,hs=NS(verify_allocation=lambda:{'effective_launch_cutoff_unix_s':cutoff})),marker

    def test_missing_release_rejected_at_protected_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            settings,_=self.fixture();worker,_=self.worker(Path(temp),settings,time.time()+899)
            with self.assertRaises(AssertionError):await_model_release(worker)
            self.assertFalse((worker.root/'results/profiler_startup_barrier.json').exists())

    def test_verified_marker_is_recorded_before_capture(self):
        with tempfile.TemporaryDirectory() as temp:
            settings,data=self.fixture();worker,marker=self.worker(Path(temp),settings,time.time()+1800)
            marker.parent.mkdir(parents=True);marker.write_text(json.dumps(data))
            await_model_release(worker)
            result=json.loads((worker.root/'results/profiler_startup_barrier.json').read_text())
            self.assertEqual(result['status'],'verified_release_before_first_NCU')
            self.assertEqual(result['release'],data)


if __name__=='__main__':unittest.main(verbosity=2)
