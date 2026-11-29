"""CPU-only checks for the unapplied context selector and worker dispatch."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO/'scripts'))
SPEC=importlib.util.spec_from_file_location('prefill_8k_launcher_candidate',Path(__file__).parent/'candidate/h200_priority_campaign.py')
CANDIDATE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CANDIDATE)


class Launcher(unittest.TestCase):
    def base(self):
        return ['CPU-candidate','--bootstrap','--core-first','--eager-first','--resident-first','--prior-kv-pilot','/CPU/prior.json']

    def test_bootstrap_flags_preserve_selected_context_and_legacy_default(self):
        for selected in (1024,8192):
            args=types.SimpleNamespace(resident_first=True,spare_prefill_first=True,spare_prefill_context=selected)
            flags=CANDIDATE.resident_flags(args)
            index=flags.index('--spare-prefill-context')
            self.assertEqual(flags[index+1],str(selected))

    def test_worker_context_selection_requires_published_gate_and_dispatches_actual_selected_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            review=Path(directory)/'review.json';review.write_text('{}')
            worker=types.SimpleNamespace(settings={'published_core_gate':{'review':str(review),'review_sha256':CANDIDATE.sha(review)}})
            args=types.SimpleNamespace(spare_prefill_first=True,spare_prefill_context=8192,spare_resident_batch=None)
            capture=Mock(return_value='CPU-fresh8K')
            with patch('h200_resident_campaign.verify_published_core') as gate,patch.dict(sys.modules,{'h200_prefill_campaign':types.SimpleNamespace(capture=capture)}):
                self.assertEqual(CANDIDATE.resident_worker(worker,1,args),'CPU-fresh8K')
            gate.assert_called_once_with(review);capture.assert_called_once_with(worker,8192)
            review.write_text('changed')
            with patch.dict(sys.modules,{'h200_prefill_campaign':types.SimpleNamespace(capture=capture)}):
                with self.assertRaises(AssertionError):CANDIDATE.resident_worker(worker,1,args)

    def test_8K_selector_cannot_activate_without_the_prefill_worker_scope(self):
        with patch.object(sys,'argv',self.base()+['--spare-prefill-context','8192']),patch.object(CANDIDATE,'bootstrap') as launch,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:CANDIDATE.main()
        self.assertEqual(error.exception.code,2);launch.assert_not_called()

    def test_valid_8K_selector_reaches_bootstrap_but_conflicting_spare_scopes_reject(self):
        argv=self.base()+['--spare-prefill-first','--spare-prefill-context','8192']
        with patch.object(sys,'argv',argv),patch.object(CANDIDATE,'bootstrap') as launch:
            CANDIDATE.main()
        self.assertEqual(launch.call_args.args[0].spare_prefill_context,8192)
        with patch.object(sys,'argv',argv+['--spare-resident-batch','32']),patch.object(CANDIDATE,'bootstrap') as launch,contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:CANDIDATE.main()
        self.assertEqual(error.exception.code,2);launch.assert_not_called()


if __name__=='__main__':unittest.main()
