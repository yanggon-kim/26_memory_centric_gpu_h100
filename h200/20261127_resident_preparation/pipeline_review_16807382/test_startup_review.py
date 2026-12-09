"""Reject the R39 failure modes and false R41 serialization claims."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import read_startup as review

class Review(unittest.TestCase):
    def test_actual_16k_case_roots_required(self):
        with tempfile.TemporaryDirectory() as directory:
            parent=Path(directory)/'paired'
            (Path(directory)/'paired_model_clock/model_phase').mkdir(parents=True)
            with self.assertRaises(AssertionError):review.case_roots(parent)
            (Path(directory)/'paired_prefill_budget/c8192_chunk1024').mkdir(parents=True)
            with self.assertRaises(AssertionError):review.case_roots(parent)
            (Path(directory)/'paired_prefill_budget/c16384_chunk1024').mkdir()
            roots=dict(review.case_roots(parent))
            self.assertEqual(roots['prefill_budget'].name,'c16384_chunk1024')

    def test_final_log_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            log=Path(directory)/'run.log';log.write_text('before shutdown\n')
            row=dict(status='complete',log_sha256=review.sha(log),source_freeze_identity=review.NUM,
                allocation_verification={'job_id':review.JOB})
            review.cleanup(row,log)
            log.write_text('before shutdown\nlate shutdown bytes\n')
            with self.assertRaises(AssertionError):review.cleanup(row,log)

    def test_timeout_needs_complete_owned_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            log=Path(directory)/'run.log';log.write_text('timeout')
            row=dict(status='timeout',pid=123,exit_code=-15,log_sha256=review.sha(log),
                source_freeze_identity=review.NUM,allocation_verification={'job_id':review.JOB})
            with self.assertRaises(AssertionError):review.cleanup(row,log)
            row['process_group_cleanup']=dict(pgid=123,cleanup_complete=True,remaining_live_pids=[],launcher_returncode=-15)
            review.cleanup(row,log)
            for change in ({'pgid':456},{'cleanup_complete':False},{'remaining_live_pids':[124]},{'launcher_returncode':0}):
                bad=copy.deepcopy(row);bad['process_group_cleanup'].update(change)
                with self.assertRaises(AssertionError):review.cleanup(bad,log)

    def fixture(self):
        release=dict(status='released_after_numerical_groups_stopped',job_id=review.JOB,
            numerical_identity=review.NUM,gpu_uuid='GPU-model',qualification=False,
            checked_process_group_ids=[123],released_utc='2026-12-08T01:00:00+00:00')
        data=dict(status='verified_release_before_first_NCU',release=copy.deepcopy(release),
            observed_unix_ns=review.unix_ns('2026-12-08T01:00:01+00:00'))
        first=dict(started_utc='2026-12-08T01:00:02+00:00',command=['python','--gpu-uuid','GPU-physical'])
        return data,release,first,[{'pid':123}],dict(model_clock='GPU-model',prefill_budget='GPU-physical')

    def test_exact_barrier(self):
        args=self.fixture();self.assertTrue(review.barrier(*args))
        for field,value in [('job_id','other'),('numerical_identity','other'),('gpu_uuid','GPU-physical'),
                ('qualification',True),('checked_process_group_ids',[124])]:
            data,release,first,rows,roles=self.fixture();release[field]=value;data['release']=copy.deepcopy(release)
            with self.assertRaises(AssertionError):review.barrier(data,release,first,rows,roles)

    def test_late_release_rejected(self):
        data,release,first,rows,roles=self.fixture()
        first['started_utc']='2026-12-08T00:59:59+00:00'
        with self.assertRaises(AssertionError):review.barrier(data,release,first,rows,roles)

    def test_all_stage_attempts_retained(self):
        values=[dict(startup_diagnostic='optimized_engine_startup_v1',stage=stage,
            unix_ns=i,monotonic_ns=i,classification='instrumented startup diagnostic, not clean timing')
            for i,stage in enumerate(['wrapper_started','llm_init_enter','wrapper_started','llm_init_enter','llm_init_return'])]
        text='engine log\n'+'\n'.join(json.dumps(v) for v in values)+'\nTimeout stack dump\n'
        self.assertEqual(review.stages(text),values)
        values[0]['classification']='clean timing'
        with self.assertRaises(AssertionError):review.stages(json.dumps(values[0]))

if __name__=='__main__':unittest.main()
