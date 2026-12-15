"""CPU-only future entry order; synthetic controllers do not execute model/GPU work."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'candidate'))
spec=importlib.util.spec_from_file_location('prospective_entry_fixture',HERE/'candidate/h200_consumer_post_prompt_campaign.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

class EntryOrder(unittest.TestCase):
    def exercise(self,reject_source=False,reject_review=False):
        events=[]
        with tempfile.TemporaryDirectory() as t:
            repo=Path(t);(repo/'h200').mkdir();(repo/'.git').mkdir();(repo/'docs').mkdir()
            (repo/'docs/h200_measurement_limitations_20261125.md').touch()
            proof=[];sessions=[]
            for arm in ['green132','green112']:
                path=repo/(arm+'.json');path.write_text('{}');proof.append(arm+'='+str(path))
            for role in ['producer','consumer']:
                base=repo/role;(base/'results').mkdir(parents=True)
                session=base/'session.json';session.write_text(json.dumps(dict(gpu_uuid='GPU-'+role)))
                (base/'results/current_process.json').write_text('{"status":"idle"}')
                sessions.append(role+'='+str(session))
            root=repo/'h200/future_pilot'
            def write(path,value):Path(path).write_text(json.dumps(value))
            def capture(args):
                prospective=json.loads((root/'environment/consumer_scope.json').read_text())
                self.assertLessEqual(prospective['created_unix_ns'],time.time_ns())
                self.assertEqual(prospective['declaration'],M.contract.DECLARATION)
                self.assertEqual(args.root,root/'pilot')
                self.assertEqual(args.question,'decoder_full_vs_restricted')
                events.append('model_capture_fixture')
            def review(actual_root,repository):
                self.assertIn('model_capture_fixture',events)
                events.append('review')
                if reject_review:raise AssertionError('fixture scope rejection')
                return dict(eligible_for_separately_declared_fresh3x10=True,original_joint_clock_envelopes_passed=False)
            base=SimpleNamespace(write=write,source_admission=lambda *a:dict(numerical_identity='epoch'),
                live_allocation=lambda *a:dict(job_id='99999',effective_launch_cutoff_unix_s=time.time()+2000),
                main=capture,checkpoint=lambda *a:events.append('checkpoint'))
            def source_gate(*args):
                events.append('extra_source_gate')
                if reject_source:raise AssertionError('unregistered scope fixture')
                return {name:'a'*64 for name in M.EXTRA}
            args=argparse.Namespace(repository=repo,root=root,proof=proof,source_session=sessions)
            with patch.object(M,'module',side_effect=lambda path:base if path.name=='h200_eager_worker_host_campaign.py' else SimpleNamespace(review=review)), \
                 patch.object(M,'extra_source_gate',side_effect=source_gate),patch.object(M,'closed_publishers',side_effect=lambda *a:events.append('closed_publishers')):
                if reject_source or reject_review:
                    with self.assertRaises(AssertionError):M.main(args)
                else:M.main(args)
            if reject_source:
                self.assertFalse(root.exists());self.assertNotIn('model_capture_fixture',events)
            else:
                outcome=json.loads((root/'results/worker_outcome.json').read_text())
                self.assertFalse(outcome['clean_timing_qualified']);self.assertFalse(outcome['serving_qualified'])
                self.assertEqual(outcome['status'],'partial_or_failed' if reject_review else 'prospective_consumer_pilot_runtime_passed_quantitative_pending')
                self.assertEqual(events[-1],'checkpoint')
                if reject_review:self.assertTrue((root/'results/limitation.json').exists())
            return events

    def test_declaration_precedes_capture_and_false_joint_gate_stays_false(self):
        events=self.exercise();self.assertLess(events.index('extra_source_gate'),events.index('model_capture_fixture'))
    def test_unregistered_source_blocks_before_run_root_and_capture(self):self.exercise(reject_source=True)
    def test_failed_scope_review_records_limitation_and_preserves_failure(self):self.exercise(reject_review=True)

if __name__=='__main__':unittest.main(verbosity=2)
