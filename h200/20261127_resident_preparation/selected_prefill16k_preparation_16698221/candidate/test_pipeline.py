"""CPU contracts for owned lifetimes, complete cohorts and bounded archive forwarding."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
sys.path.insert(0,str(HERE))
import allocation_entrypoint as parent
import h200_sealed_handoff as handoff
import h200_priority_campaign as campaign
from case import treatment_order
from pipeline import contexts,case_bound
from prefill_traffic import counter_command


class Lifetimes(unittest.TestCase):
    def test_finished_first_child_does_not_end_live_second_pipeline(self):
        first=Mock();first.poll.return_value=0
        second=Mock();second.poll.side_effect=[None,None,0]
        sleep=Mock()
        parent.wait_children([dict(process=first),dict(process=second)],100,now=lambda:0,sleep=sleep)
        self.assertEqual(sleep.call_count,2)
        self.assertEqual(second.poll.call_count,3)

    def test_live_pipeline_at_cutoff_rejected(self):
        child=Mock();child.poll.return_value=None
        with self.assertRaises(AssertionError):
            parent.wait_children([dict(process=child)],100,now=lambda:100,sleep=Mock())

    def test_archive_failure_preserves_other_closed_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'results').mkdir()
            archive=Mock(side_effect=[RuntimeError('budget'),root/'second_handoff'])
            children=[dict(kind='competition',root=root/'first'),dict(kind='prefill_traffic',root=root/'second')]
            with patch.object(parent,'limitation') as limitation:
                rows=parent.archive_children(children,root,archive)
            self.assertEqual([r['status'] for r in rows],['failed','verified'])
            self.assertEqual(archive.call_args_list[0].kwargs,dict(max_source_bytes=1024**3,timeout_s=900))
            self.assertEqual(archive.call_args_list[1].kwargs,dict(max_source_bytes=3*1024**3,timeout_s=900))
            self.assertEqual(json.loads((root/'results/archive_outcomes.json').read_text()),rows)
            limitation.assert_called_once()


class Cohorts(unittest.TestCase):
    def test_three_independent_full_treatment_acquisitions_balanced(self):
        orders=[treatment_order(a) for a in range(3)]
        self.assertEqual(sum(map(len,orders)),9)
        for row in orders:self.assertEqual(set(row),{'idle','memory100','arithmetic50'})
        for position in range(3):self.assertEqual(len({r[position] for r in orders}),3)
        with self.assertRaises(AssertionError):treatment_order(3)

    def test_short_first_and_no_repeated_qualified8k_capture(self):
        self.assertEqual(contexts('competition'),(16384,))
        self.assertEqual(contexts('prefill_traffic'),(32704,))
        self.assertEqual(case_bound('competition',16384),5400)
        with self.assertRaises(AssertionError):case_bound('competition',4096)
        self.assertEqual(case_bound('prefill_traffic',32704),5400)
        with self.assertRaises(AssertionError):case_bound('prefill_traffic',8192)
        with self.assertRaises(AssertionError):case_bound('prefill_traffic',16384)

    def test_counter_command_retains_no_cache_or_clock_control(self):
        worker=Mock();worker.cuda=Path('/cuda');worker.py='/python';worker.script=Path('/frozen/scripts');worker.uuid='GPU-owned'
        args=list(map(str,counter_command(worker,Path('/config'),Path('/run'),Path('/report'),2,'chunk256')))
        self.assertEqual(args[args.index('--clock-control')+1],'none')
        self.assertEqual(args[args.index('--cache-control')+1],'none')
        self.assertEqual(args[args.index('--replay-mode')+1],'app-range')
        self.assertEqual(args[args.index('--acquisition')+1],'2')
        self.assertIn('dram__bytes_read.sum',args[args.index('--metrics')+1])
        self.assertIn('--selected-condition-only',args)


class ArchiveForwarding(unittest.TestCase):
    def test_defaults_and_explicit_budgets_reach_unchanged_archiver(self):
        for kwargs,budget,timeout in [({},256*1024**2,180),
                                    (dict(max_source_bytes=3*1024**3,timeout_s=900),3*1024**3,900)]:
            with self.subTest(kwargs=kwargs),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)/'source';root.mkdir()
                (root/'retained.txt').write_text('original')
                with patch.object(handoff.subprocess,'run',side_effect=RuntimeError('injected archive failure')) as run,patch.object(campaign,'publish'),patch.object(campaign,'limitation'):
                    with self.assertRaisesRegex(RuntimeError,'injected'):
                        handoff.archive_and_handoff(root,**kwargs)
                args=run.call_args.args[0]
                self.assertEqual(args[args.index('--max-source-bytes')+1],str(budget))
                self.assertEqual(run.call_args.kwargs['timeout'],timeout)
                self.assertTrue(run.call_args.kwargs['check'])
                self.assertEqual(list(root.iterdir()),[root/'retained.txt'])
                self.assertEqual((root/'retained.txt').read_text(),'original')
                receipt=json.loads((root.with_name('source_archive_handoff')/'results/archive_budget.json').read_text())
                self.assertEqual(receipt['max_source_bytes'],budget)

    def test_invalid_budget_rejected_before_creating_handoff(self):
        for kwargs in [dict(max_source_bytes=0),dict(max_source_bytes=-1),dict(max_source_bytes=True),dict(timeout_s=0),dict(timeout_s=1.5)]:
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory)/'absent'
                with self.assertRaises(ValueError):handoff.archive_and_handoff(root,**kwargs)
                self.assertEqual(list(Path(directory).iterdir()),[])


if __name__=='__main__':unittest.main()
