"""CPU contracts for real-request priming; no GPU validation is implied."""
import copy
from types import SimpleNamespace as NS
import unittest
from model_prefill_condition import prime

class Engine:
    def __init__(self):
        self.active=False;self.calls=[];self.mutate=lambda x:None
        self.output_processor=NS(request_states={},external_req_ids={})
        self.mapping_mutate=lambda p:None
        self.leave_state=False
    def has_unfinished_requests(self): return self.active
    def add_request(self,rid,prompt,params):
        self.calls.append((rid,prompt,params));self.active=True
        internal=rid+'-ab12cd34'
        self.output_processor.request_states[internal]=NS(external_req_id=rid)
        self.output_processor.external_req_ids[rid]=[internal]
        self.mapping_mutate(self.output_processor)
        return internal
    def step(self):
        rid,prompt,params=self.calls[-1];self.active=False
        if not self.leave_state:
            self.output_processor.request_states.clear();self.output_processor.external_req_ids.clear()
        out=NS(request_id=rid,finished=True,num_cached_tokens=0,
            prompt_token_ids=prompt['prompt_token_ids'],outputs=[NS(token_ids=[42],finish_reason='length')])
        self.mutate(out);return [out]

class Contract(unittest.TestCase):
    def setUp(self):
        self.e=Engine();self.s=NS(temperature=0,repetition_penalty=1.,ignore_eos=True,
            detokenize=False,seed=20261013,max_tokens=64)
        self.settings=dict(enable_prefix_caching=False,enforce_eager=False,tensor_parallel_size=1,
            dtype='bfloat16',async_scheduling=False)
        self.events=[];self.times=iter([100,200])
    def run_prime(self,**kw):
        defaults=dict(effective_settings=self.settings,role='stock',clock=lambda:next(self.times));defaults.update(kw)
        return prime(self.e,self.s,[7]*16384,42,'prime_unique',
            lambda:self.events.append('sync'),lambda:self.events.append('sensor') or {'sm_clock_mhz':1230},**defaults)
    def test_real_request_exact_output_and_order(self):
        r=self.run_prime();self.assertEqual(self.events,['sensor','sync','sensor'])
        self.assertEqual(self.s.max_tokens,64);self.assertEqual(self.e.calls[0][2].max_tokens,1)
        self.assertEqual(r['first_selected_token_ids'],[42]);self.assertFalse(r['model_timing_qualified'])
    def test_random_internal_id_maps_to_external_output(self):
        raw=[];r=self.run_prime(observe=raw.append)
        self.assertNotEqual(r['request_id'],r['internal_request_id'])
        self.assertEqual(r['request_identity']['external_to_internal_ids'],[r['internal_request_id']])
        self.assertEqual(raw[0]['outputs'][0]['request_id'],r['request_id'])
        self.assertEqual(raw[0]['status'],'complete')
    def test_wrong_missing_duplicate_identity_mapping_retained(self):
        for mutate in [lambda p:p.request_states.clear(),
                       lambda p:setattr(next(iter(p.request_states.values())),'external_req_id','wrong'),
                       lambda p:p.external_req_ids.update(prime_unique=['wrong']),
                       lambda p:p.external_req_ids['prime_unique'].append('extra')]:
            self.setUp();self.e.mapping_mutate=mutate;raw=[]
            with self.assertRaises(AssertionError):self.run_prime(observe=raw.append)
            self.assertEqual(len(self.e.calls),1)
            self.assertEqual(raw[0]['internal_request_id'],'prime_unique-ab12cd34')
            self.assertEqual(raw[0]['status'],'identity_validation')
    def test_leftover_identity_state_rejected(self):
        self.e.leave_state=True;raw=[]
        with self.assertRaises(AssertionError):self.run_prime(observe=raw.append)
        self.assertTrue(raw[0]['internal_state_present_after'])
    def test_external_output_id_must_match(self):
        self.e.mutate=lambda o:setattr(o,'request_id','wrong');raw=[]
        with self.assertRaises(AssertionError):self.run_prime(observe=raw.append)
        self.assertEqual(raw[0]['outputs'][0]['request_id'],'wrong')
    def test_active_engine_rejected_before_launch(self):
        self.e.active=True
        with self.assertRaises(AssertionError):self.run_prime()
        self.assertEqual(self.e.calls,[])
    def test_connector_and_cache_changes_rejected_before_launch(self):
        for key,value in [('enable_prefix_caching',True),('enforce_eager',True),('tensor_parallel_size',2),
                          ('dtype','float16'),('async_scheduling',True),('kv_transfer_config',{'role':'producer'})]:
            settings=dict(self.settings);settings[key]=value
            with self.assertRaises(AssertionError):self.run_prime(effective_settings=settings)
        for role in ('producer','consumer'):
            with self.assertRaises(AssertionError):self.run_prime(role=role)
        self.assertEqual(self.e.calls,[])
    def test_output_failures_retained_without_retry(self):
        for mutate in [lambda o:setattr(o,'num_cached_tokens',1),lambda o:setattr(o,'finished',False),
                       lambda o:setattr(o.outputs[0],'token_ids',[43]),lambda o:setattr(o.outputs[0],'finish_reason','stop')]:
            self.setUp();self.e.mutate=mutate
            with self.assertRaises(AssertionError):self.run_prime()
            self.assertEqual(len(self.e.calls),1)
    def test_wrong_seed_or_target_length_rejected(self):
        for key,value in [('seed',1),('max_tokens',32)]:
            self.setUp();setattr(self.s,key,value)
            with self.assertRaises(AssertionError):self.run_prime()
            self.assertEqual(self.e.calls,[])
    def test_wrong_token_record_is_available_before_rejection(self):
        self.e.mutate=lambda o:setattr(o.outputs[0],'token_ids',[43])
        raw=[]
        with self.assertRaises(AssertionError):self.run_prime(observe=raw.append)
        self.assertEqual(raw[0]['expected_first_token'],42)
        self.assertEqual(raw[0]['outputs'][0]['selected_outputs'][0]['token_ids'],[43])

if __name__=='__main__':unittest.main()
