"""Retained pilot fixtures check prospective contract predicates; no GPU execution."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
spec=importlib.util.spec_from_file_location('consumer_scope_contract',HERE/'candidate/consumer_post_prompt_contract.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.review=json.loads((PREP/'reader_repair_17093091/results/corrected_pilot_review.json').read_text())
        cls.rows={}
        cls.runs={}
        for row in cls.review['rows']:
            key=(row['arm'],row['role']);cls.rows[key]=row
            path=Path(row['run']);assert C.sha(path)==row['run_sha256']
            cls.runs[key]=json.loads(path.read_text())

    def phase(self,arm='green132'):
        return C.phase_gate(self.rows[arm,'producer'],self.rows[arm,'consumer'],
            self.runs[arm,'producer'],self.runs[arm,'consumer'],'pilot')

    def request(self):
        p=copy.deepcopy(self.runs['green132','producer']['trials'][6])
        c=copy.deepcopy(self.runs['green132','consumer']['trials'][6])
        return p,c

    def test_both_retained_arms_pass_additional_scope_checks_only(self):
        for arm in ['green132','green112']:
            result=self.phase(arm)
            self.assertEqual(len(result['selected_requests']),6)
            self.assertTrue(all(len(r['selected_calls'])==62 for r in result['selected_requests']))
            self.assertFalse(result['clean_timing_qualified'])
            self.assertFalse(result['producer_original_clock']['passed'])

    def test_changed_scope_is_rejected(self):
        bad=copy.deepcopy(C.DECLARATION);bad['selected_step_indices'].insert(0,0)
        with self.assertRaises(AssertionError):C.declaration_gate(bad)

    def test_historical_pilot_never_admitted_as_new_pilot_or_performance(self):
        result=C.historical_runtime_diagnostic(self.review,[self.phase(a) for a in ['green132','green112']],C.DECLARATION)
        self.assertFalse(result['eligible_for_separately_declared_fresh3x10'])
        self.assertTrue(result['fresh_prospective_pilot_required'])
        self.assertFalse(result['original_joint_rejection_changed'])
        self.assertFalse(result['original_joint_clock_envelopes_passed'])

    def test_late_or_unrelated_send_completion_rejected(self):
        for mutation in [lambda p,c:p.update(all_native_sends_observed_unix_ns=c['calibration']['steps'][1]['start_unix_ns']+1),
                         lambda p,c:p.update(request_id='foreign'),lambda p,c:p.update(document_index=1)]:
            p,c=self.request();mutation(p,c)
            with self.assertRaises(AssertionError):C.request_join(p,c)

    def test_bad_query_phase_or_elapsed_rejected(self):
        for mutation in [lambda s:s.update(phase='handoff_first_query'),lambda s:s.update(logical_input_queries=2),
                         lambda s:s.update(host_elapsed_ns=0),lambda s:s.update(host_elapsed_ns=True),
                         lambda s:s.update(end_unix_ns=0)]:
            p,c=self.request();mutation(c['calibration']['steps'][1])
            with self.assertRaises(AssertionError):C.request_join(p,c)

    def test_missing_calls_or_preemption_rejected(self):
        p,c=self.request();c['calibration']['steps'].pop()
        with self.assertRaises(AssertionError):C.request_join(p,c)
        p,c=self.request();c['calibration']['engine_request_preemptions']=1
        with self.assertRaises(AssertionError):C.request_join(p,c)

    def test_consumer_clock_failure_or_over5percent_rejected(self):
        for change in [lambda d:d['clock'].update(passed=False),
                       lambda d:d['clock']['clocks']['sm_clock_mhz'].update(minimum=1000,maximum=1980)]:
            row=copy.deepcopy(self.rows['green132','consumer']);change(row)
            with self.assertRaises(AssertionError):C.phase_gate(self.rows['green132','producer'],row,
                self.runs['green132','producer'],self.runs['green132','consumer'],'pilot')

    def test_missing_duplicate_or_reordered_requests_rejected(self):
        for change in [lambda d:d['trials'].pop(),lambda d:d['trials'].__setitem__(7,d['trials'][6]),
                       lambda d:d['trials'].reverse()]:
            consumer=copy.deepcopy(self.runs['green132','consumer']);change(consumer)
            with self.assertRaises(AssertionError):C.phase_gate(self.rows['green132','producer'],self.rows['green132','consumer'],
                self.runs['green132','producer'],consumer,'pilot')

    def test_new_job_source_or_device_mismatch_rejected(self):
        for key,value in [('job_id','foreign'),('source_identity','foreign'),
                          ('gpu_uuid',self.runs['green132','producer']['gpu_uuid']),('mode','comparison')]:
            consumer=copy.deepcopy(self.runs['green132','consumer']);consumer[key]=value
            with self.assertRaises(AssertionError):C.phase_gate(self.rows['green132','producer'],self.rows['green132','consumer'],
                self.runs['green132','producer'],consumer,'pilot')

    def test_forged_phase_fields_cannot_relabel_historical_source(self):
        phases=[self.phase(a) for a in ['green132','green112']]
        phases[0]['source_identity']='forged'
        with self.assertRaises(AssertionError):C.historical_runtime_diagnostic(self.review,phases,C.DECLARATION)

    def test_historical_epoch_without_registered_scope_cannot_be_prospective(self):
        phases=[self.phase(a) for a in ['green132','green112']]
        pair_path=Path(self.rows['green132','producer']['run']).parents[2].parent/'pair.json'
        pair=json.loads(pair_path.read_text());proof=json.loads(Path(pair['functional_proof']).read_text())
        prospective=dict(protocol=C.PROTOCOL,status='declared_before_model_launch',
            created_unix_ns=min(p['first_request_submit_unix_ns'] for p in phases)-1,
            job_id=phases[0]['job_id'],numerical_identity=phases[0]['source_identity'],declaration=C.DECLARATION,
            extra_source_sha256={name:C.sha(HERE/'candidate'/name) for name in ['consumer_post_prompt_contract.py','h200_consumer_post_prompt_campaign.py','h200_consumer_post_prompt_review.py']})
        with self.assertRaises((AssertionError,KeyError)):
            C.prospective_runtime_admission(self.review,phases,prospective,proof['numerical_files'])

if __name__=='__main__':unittest.main(verbosity=2)
