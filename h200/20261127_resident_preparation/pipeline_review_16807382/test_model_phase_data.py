"""Synthetic CPU records only; exercise independent model data rejection gates."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from read_model_phase import records,digest

class ModelData(unittest.TestCase):
    def fixture(self,stable=False):
        prompt=[7]*16384;expected=[[42]*64]
        settings=dict(enable_prefix_caching=False,enforce_eager=False,dtype='bfloat16',tensor_parallel_size=1,async_scheduling=False)
        anchor=dict(cases=[dict(prompt_ids=[prompt],trials=[{'output_ids':expected}])],engine_settings=settings,versions={'torch':'CPU-fixture'})
        rows=[];samples=[]
        for index in range(6):
            base=index*1000;prefix='B1C16384_'+('warmup'+str(index) if index<3 else 'measured'+str(index-3))
            before=dict(sm_clock_mhz=1250 if stable else 1980,memory_clock_mhz=3201)
            after=dict(sm_clock_mhz=1250,memory_clock_mhz=3201)
            rid=prefix+'_phase_prime'
            prime=dict(protocol='same_engine_full_prompt_prequeue_v2',request_id=rid,internal_request_id=rid+'-ab12cd34',
                prompt_tokens=16384,prompt_sha256=hashlib.sha256(json.dumps([prompt]).encode()).hexdigest(),
                first_selected_token_ids=[42],finished=True,cached_tokens=0,engine_steps=1,
                model_timing_qualified=False,serving_qualified=False,primary_J_per_token=None,
                started_unix_ns=base+1,completed_unix_ns=base+2,hardware_before=before,hardware_after=after)
            raw=dict(request_id=rid,internal_request_id=rid+'-ab12cd34',expected_first_token=42,prompt_tokens=16384,
                started_unix_ns=base+1,completed_unix_ns=base+2,hardware_before=before,hardware_after=after,
                unfinished_after=False,outputs=[dict(request_id=rid,finished=True,num_cached_tokens=0,prompt_token_ids=prompt,
                    selected_outputs=[dict(token_ids=[42],finish_reason='length')])])
            identity=dict(internal_request_id=rid+'-ab12cd34',external_request_id=rid,
                state_external_request_id=rid,external_to_internal_ids=[rid+'-ab12cd34'])
            prime.update(request_identity=copy.deepcopy(identity),internal_state_present_after=False,external_to_internal_ids_after=[])
            raw.update(request_identity=copy.deepcopy(identity),internal_state_present_after=False,external_to_internal_ids_after=[],status='complete')
            prefill=dict(input_prompt_tokens=16384,first_selected_tokens=1,actual_prefill_steps=1,whole=True,token_budget=16384,
                submit_start_unix_ns=base+4,submit_end_unix_ns=base+5,first_token_observed_unix_ns=base+8,
                wall_start_unix_ns=base+6,wall_end_unix_ns=base+9,hardware_before=before,hardware_after=after,
                submission_hardware_before=before,wall_ms=1.,gpu_event_ms=1.,submit_to_first_token_wall_ms=1.,
                scheduler_rows=[dict(composition='prefill_only',any_preempted_request=False,post_prompt_input_queries=0,
                    requests=[dict(computed_tokens_before_step=0,original_prompt_tokens=16384,prompt_input_queries=16384)])])
            target=dict(output_ids=expected,output_sha256=digest(expected[0]),decode_iterations=63,timed_generated_tokens=63,
                prefill_barrier={'passed':True},model_phase_protocol='stock_model_prefill_clock_v2',
                model_prequeue_conditioning=prime,prefill_and_first_token=prefill)
            rows.append(dict(prefix=prefix,status='complete',raw_conditioning=[raw],conditioning=prime,
                conditioning_return_unix_ns=base+3,conditioning_to_target_submit_ns=2,result=target))
            samples.append(dict(unix_ns=base+7,sm_clock_mhz=1250,memory_clock_mhz=3201))
        data=dict(status='complete',baseline_comparison_eligible=False,model_phase_protocol='stock_model_prefill_clock_v2',
            engine_settings=copy.deepcopy(settings),versions={'torch':'CPU-fixture'},config={},cases=[dict(prompt_ids=[prompt],
                prompt_sha256=digest(prompt),generated_tokens=64,warmup_output_ids=[expected]*3,
                trials=[r['result'] for r in rows[3:]],output_digests_identical=True)])
        ledger=dict(protocol='stock_model_prefill_clock_v2',status='full_model_phase_pilot_captured_pending_independent_review',
            acquisition=0,producer_timing_qualified=False,serving_qualified=False,primary_J_per_token=None,records=rows)
        return data,ledger,anchor,samples
    def test_randomized_internal_ids_and_exact_external_outputs(self):
        d,l,a,s=self.fixture(stable=True)
        self.assertNotEqual(l['records'][0]['conditioning']['request_id'],l['records'][0]['conditioning']['internal_request_id'])
        self.assertTrue(records(d,l,a,s)['original_clock_gate_passed'])
    def test_bad_identity_mapping_or_leftover_state_rejected(self):
        changes=[lambda r:r['raw_conditioning'][0]['request_identity'].update(state_external_request_id='wrong'),
            lambda r:r['conditioning']['request_identity'].update(external_to_internal_ids=['extra']),
            lambda r:r['raw_conditioning'][0].update(internal_state_present_after=True),
            lambda r:r['conditioning'].update(external_to_internal_ids_after=['leftover']),
            lambda r:r['raw_conditioning'][0]['outputs'][0].update(request_id='wrong')]
        for change in changes:
            d,l,a,s=self.fixture();change(l['records'][0])
            with self.assertRaises(AssertionError):records(d,l,a,s)
    def test_clock_failure_retains_all_windows_and_one_acquisition(self):
        result=records(*self.fixture())
        self.assertFalse(result['original_clock_gate_passed']);self.assertEqual(len(result['rows']),6)
        self.assertEqual(result['service_clock']['clocks']['sm_clock_mhz']['max_min_ratio'],1980/1250)
        self.assertEqual(result['interior_clock_samples_per_trial']['service'],[1,1,1])
    def test_stable_clock_and_missing_interior_coverage_are_distinct(self):
        self.assertTrue(records(*self.fixture(stable=True))['original_clock_gate_passed'])
        d,l,a,_=self.fixture(stable=True)
        result=records(d,l,a,[]);self.assertTrue(result['service_clock']['passed'])
        self.assertFalse(result['original_clock_gate_passed'])
    def test_raw_wrong_tokens_prefix_reuse_and_bad_timestamp_rejected(self):
        changes=[lambda d,l:l['records'][0]['raw_conditioning'][0]['outputs'][0]['selected_outputs'][0].update(token_ids=[43]),
                 lambda d,l:d['engine_settings'].update(enable_prefix_caching=True),
                 lambda d,l:l['records'][4].update(conditioning_return_unix_ns=999999),
                 lambda d,l:l['records'][3]['result'].update(output_sha256='wrong'),
                 lambda d,l:l['records'][2]['conditioning'].update(cached_tokens=1)]
        for change in changes:
            d,l,a,s=self.fixture();change(d,l)
            with self.assertRaises(AssertionError):records(d,l,a,s)
    def test_only_samples_inside_declared_target_windows_enter_clock_envelope(self):
        d,l,a,s=self.fixture(stable=True);s.append(dict(unix_ns=999999,sm_clock_mhz=1980,memory_clock_mhz=3201))
        self.assertTrue(records(d,l,a,s)['original_clock_gate_passed'])
        s[-1]['unix_ns']=3007
        self.assertFalse(records(d,l,a,s)['original_clock_gate_passed'])
    def test_additional_or_duplicate_records_cannot_be_called_independent_acquisitions(self):
        d,l,a,s=self.fixture();l['records'].append(copy.deepcopy(l['records'][0]))
        with self.assertRaises(AssertionError):records(d,l,a,s)
        d,l,a,s=self.fixture();l['records'][1]['prefix']=l['records'][0]['prefix']
        with self.assertRaises(AssertionError):records(d,l,a,s)

if __name__=='__main__':unittest.main()
