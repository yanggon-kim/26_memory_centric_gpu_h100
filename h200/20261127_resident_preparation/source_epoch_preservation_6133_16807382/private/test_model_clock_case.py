"""Preserve the target scope and unchanged clock rejection in the controller."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from model_clock_case import admit,LIMITS,phase_records
from shoreline_campaign import clock_qualification
import test_model_prefill_clock as fixture_module

class Controller(unittest.TestCase):
    def fixture(self):
        _,d,_=fixture_module.Integration().fixture();d.update(model_phase_protocol='stock_model_prefill_clock_v2',baseline_comparison_eligible=False)
        for t in d['cases'][0]['trials']:
            t.update(model_phase_protocol='stock_model_prefill_clock_v2',model_prequeue_conditioning=dict(
                protocol='same_engine_full_prompt_prequeue_v2',request_id='external',internal_request_id='internal',
                request_identity=dict(internal_request_id='internal',external_request_id='external',state_external_request_id='external',external_to_internal_ids=['internal']),
                internal_state_present_after=False,external_to_internal_ids_after=[],prompt_tokens=16384,first_selected_token_ids=[42],
                finished=True,cached_tokens=0,engine_steps=1,completed_unix_ns=1))
            t['prefill_and_first_token']=dict(input_prompt_tokens=16384,first_selected_tokens=1,actual_prefill_steps=1,
                whole=True,token_budget=16384,submit_start_unix_ns=2,first_token_observed_unix_ns=5,
                wall_start_unix_ns=3,wall_end_unix_ns=6,
                hardware_before=dict(sm_clock_mhz=1980,memory_clock_mhz=3201),
                hardware_after=dict(sm_clock_mhz=1250,memory_clock_mhz=3201),
                submission_hardware_before=dict(sm_clock_mhz=1980,memory_clock_mhz=3201),
                scheduler_rows=[dict(composition='prefill_only',any_preempted_request=False,post_prompt_input_queries=0,
                    requests=[dict(computed_tokens_before_step=0,original_prompt_tokens=16384,prompt_input_queries=16384)])])
        return d
    def test_budget_requires_full_bounds_and_margin(self):
        stages=['inventory','smoke','reference','pilot'];required=sum(LIMITS[x] for x in stages)+LIMITS['margin']
        self.assertEqual(admit(required,stages),required)
        with self.assertRaises(AssertionError):admit(required-1,stages)
    def test_actual_clock_gate_still_rejects_model_drift(self):
        service,submitted=phase_records(self.fixture(),[[42]*64])
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'monitor.jsonl';p.write_text(json.dumps(dict(unix_ns=4,sm_clock_mhz=1250,memory_clock_mhz=3201))+'\n')
            for rows in [service,submitted]:
                result=clock_qualification({'cases':[{'trials':rows}]},p)
                self.assertFalse(result['passed']);self.assertGreater(result['clocks']['sm_clock_mhz']['max_min_ratio'],1.05)
    def test_missing_prefix_or_priming_output_rejected(self):
        for mutate in [lambda t:t['model_prequeue_conditioning'].update(first_selected_token_ids=[43]),
                       lambda t:t['prefill_and_first_token']['scheduler_rows'][0]['requests'][0].update(prompt_input_queries=256),
                       lambda t:t['model_prequeue_conditioning'].update(cached_tokens=1),
                       lambda t:t['prefill_and_first_token'].update(submit_start_unix_ns=0)]:
            d=self.fixture();mutate(d['cases'][0]['trials'][1])
            with self.assertRaises(AssertionError):phase_records(d,[[42]*64])

if __name__=='__main__':unittest.main()
