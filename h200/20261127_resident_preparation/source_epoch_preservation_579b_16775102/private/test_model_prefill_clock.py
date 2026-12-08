"""Exercise the target boundary, failures and real reference contract on CPU."""
import copy
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_model_prefill_clock import source_reference,conditioned_trial

class Integration(unittest.TestCase):
    def fixture(self):
        cfg=dict(model_id='Qwen/Qwen2.5-32B-Instruct',model_revision='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd',
                 precision='BF16',seed=20261013,batch_sizes=[1],context_lengths=[16384],warmup_trials=3,trials=3,engine={})
        trial=dict(output_ids=[[42]*64],prefill_barrier={'passed':True},decode_iterations=63)
        case=dict(batch_size=1,context_length=16384,generated_tokens=64,prompt_ids=[[7]*16384],
            warmup_output_ids=[[[42]*64]]*3,trials=[copy.deepcopy(trial) for _ in range(3)],output_digests_identical=True)
        ref=dict(status='complete',config=cfg,hardware={'uuid':'GPU-CPU-fixture'},cases=[case])
        cert=dict(status='passed',dynamic_cache_gate_passed=True,static_cache_gate=dict(status='passed',passed=True),
                  source_sha256='fixture-hash',gpu_uuid='GPU-CPU-fixture')
        return cfg,ref,cert
    def test_fresh_full_reference_and_config_required(self):
        cfg,ref,cert=self.fixture()
        self.assertEqual(source_reference(ref,cert,'fixture-hash','GPU-CPU-fixture',cfg)['context_length'],16384)
        for change in (lambda c:c.update(dynamic_cache_gate_passed=False),
                       lambda c:c['static_cache_gate'].update(passed=False),
                       lambda c:c.update(gpu_uuid='GPU-other'),lambda c:c.update(source_sha256='wrong')):
            bad=copy.deepcopy(cert);change(bad)
            with self.assertRaises(AssertionError):source_reference(ref,bad,'fixture-hash','GPU-CPU-fixture',cfg)
        cfg2=copy.deepcopy(cfg);cfg2['engine']['enforce_eager']=True
        with self.assertRaises(AssertionError):source_reference(ref,cert,'fixture-hash','GPU-CPU-fixture',cfg2)
    def invoke(self,prime,target):
        records=[]
        kwargs=dict(expected_prompt=[7]*16384,expected_output=[42]*64,settings={},hardware_sampler=lambda:None,
                    prime_fn=prime,target_fn=target,records=records)
        return records,lambda:conditioned_trial(None,None,[[7]*16384],None,'test',NS(cuda=NS(synchronize=lambda:None)),Path('/unused'),**kwargs)
    def test_priming_then_target_and_no_file_publication_in_between(self):
        events=[]
        def prime(*args,**kw):
            events.append('prime');kw['observe']({'raw':'retained'});return {'completed_unix_ns':time.time_ns()}
        def target(*args,**kw):
            events.append('target');return dict(output_ids=[[42]*64],prefill_and_first_token={'submit_start_unix_ns':time.time_ns()})
        records,run=self.invoke(prime,target);out=run()
        self.assertEqual(events,['prime','target']);self.assertEqual(records[0]['status'],'complete')
        self.assertEqual(records[0]['raw_conditioning'],[{'raw':'retained'}])
        self.assertGreaterEqual(records[0]['conditioning_to_target_submit_ns'],0)
        self.assertIn('model_prequeue_conditioning',out)
    def test_target_failure_retains_priming_without_retry(self):
        count=[]
        def prime(*args,**kw):kw['observe']({'token':43});return {'completed_unix_ns':time.time_ns()}
        def target(*args,**kw):count.append(1);return {'output_ids':[[43]*64]}
        records,run=self.invoke(prime,target)
        with self.assertRaises(AssertionError):run()
        self.assertEqual(count,[1]);self.assertEqual(records[0]['status'],'failed_or_partial')
        self.assertEqual(records[0]['raw_conditioning'],[{'token':43}])
    def test_priming_failure_never_launches_target(self):
        def prime(*args,**kw):kw['observe']({'token':43});raise AssertionError('wrong token')
        def target(*args,**kw):self.fail('target launched after failed priming')
        records,run=self.invoke(prime,target)
        with self.assertRaises(AssertionError):run()
        self.assertEqual(records[0]['raw_conditioning'],[{'token':43}])

if __name__=='__main__':unittest.main()
