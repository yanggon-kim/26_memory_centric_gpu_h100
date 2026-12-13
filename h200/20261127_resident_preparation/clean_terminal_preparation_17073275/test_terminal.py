import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prospective_terminal',HERE/'review_functional.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Terminal(unittest.TestCase):
    def setUp(self):
        proposal=m.load(m.PREP/'owner_integration_preparation_17073275/results/source_preview.json')
        self.actual=proposal['numerical_sha256'];self.private=proposal['private_sha256']
        self.declaration=dict(status='activated_for_future_submission',preceding_job='17073275',
            numerical_files=copy.deepcopy(self.actual),numerical_identity=proposal['proposed_identity'],
            orchestration_files=copy.deepcopy(self.private))

    def test_exact_actual_proposal_passes_source_only(self):
        self.assertEqual(m.source_contract(self.declaration,self.actual,self.private),self.declaration['numerical_identity'])

    def test_same_count_numerical_mutation_rejected(self):
        changed=dict(self.actual);changed[next(iter(changed))]='0'*64
        self.declaration['numerical_files']=changed
        with self.assertRaises(AssertionError):m.source_contract(self.declaration,changed,self.private)

    def test_same_count_private_mutation_rejected(self):
        changed=dict(self.private);changed[next(iter(changed))]='0'*64
        self.declaration['orchestration_files']=changed
        with self.assertRaises(AssertionError):m.source_contract(self.declaration,self.actual,changed)

    def test_wrong_epoch_or_declaration_status_rejected(self):
        for key,value in [('preceding_job','17061439'),('status','isolated_shadow_only'),('numerical_identity','wrong')]:
            with self.subTest(key=key):
                changed=dict(self.declaration,**{key:value})
                with self.assertRaises(AssertionError):m.source_contract(changed,self.actual,self.private)

    def test_old_345_file_epoch_rejected(self):
        old=m.load(m.PREP/'outer_forward_launch_preparation_17061439/candidate/results/activation.json')
        with self.assertRaises(AssertionError):m.source_contract(old,old['numerical_files'],old['orchestration_files'])

    def test_dependency_mutation_rejected_without_changing_files(self):
        original=m.sha
        def changed(path):
            return 'changed' if Path(path).name=='contracts.py' else original(path)
        with patch.object(m,'sha',side_effect=changed):
            with self.assertRaises(AssertionError):m.dependencies()

    def test_all_non_source_contract_methods_are_original_objects(self):
        legacy=m.module('preserved_terminal_contracts',m.PREP/'outer_forward_review_preparation_17061439/contracts.py')
        adapted=m.adapted_contracts(legacy)
        for name in ('sha','load','terminal','terminal_before_read','closed_monitor','process_contract'):
            self.assertIs(getattr(adapted,name),getattr(legacy,name))
        self.assertIs(adapted.source_contract,m.source_contract)

    def test_pending_parent_rejected_before_any_missing_run_input_read(self):
        with patch.object(subprocess,'check_output',return_value='99999|PENDING|0:0\n') as query:
            with self.assertRaises(AssertionError):
                m.review('/missing/parent','/missing/owner','99999','/missing/declaration','green112')
        self.assertEqual(query.call_count,1)
        self.assertIn('sacct',query.call_args.args[0])

    def test_terminal_accounting_required_for_parent_and_every_step(self):
        legacy=m.module('strict_terminal_contracts',m.PREP/'outer_forward_review_preparation_17061439/contracts.py')
        adapted=m.adapted_contracts(legacy)
        valid='\n'.join(n+'|COMPLETED|0:0' for n in ('99999','99999.batch','99999.extern','99999.0'))
        self.assertEqual(len(adapted.terminal(valid,'99999')),4)
        for raw in (valid.replace('99999.0|COMPLETED','99999.0|RUNNING'),valid.splitlines()[0],valid+'\n99999.0|COMPLETED|0:0'):
            with self.assertRaises(AssertionError):adapted.terminal(raw,'99999')

    def test_failed_CLI_preserves_observer_only_report_and_limitation(self):
        with tempfile.TemporaryDirectory(dir=HERE/'results') as folder:
            output=Path(folder)/'rejected_review'
            args=SimpleNamespace(parent='/missing/parent',owner='/missing/owner',job='99999',
                declaration='/missing/declaration',arm='green112',closure_record=None,output_root=output)
            with patch.object(subprocess,'check_output',return_value='99999|PENDING|0:0\n'),patch.object(m,'record_limitation') as limitation:
                self.assertEqual(m.main(args),1)
            result=json.loads((output/'results/review.json').read_text())
            self.assertEqual(result['status'],'terminal_353_functional_review_rejected')
            for name in ('actual_decoder_kernel_restriction_qualified','trace_completeness_qualified','clean_timing_qualified','performance_qualified','serving_qualified'):
                self.assertIs(result[name],False)
            self.assertIn('AssertionError',result['error'])
            self.assertIn('AssertionError',(output/'analysis/report.md').read_text())
            limitation.assert_called_once()


if __name__=='__main__':unittest.main()
