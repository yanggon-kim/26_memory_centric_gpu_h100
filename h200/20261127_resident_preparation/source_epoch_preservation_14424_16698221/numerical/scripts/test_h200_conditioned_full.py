import copy
from pathlib import Path
import tempfile
import types
import unittest
import json
from h200_priority_campaign import sha, resident_flags
from h200_resident_campaign import verify_full_context_certificate
from h200_priority_campaign import case_conditioning_verified
from h200_eager_first import shape_summary


class ConditionedFull(unittest.TestCase):
    def test_prior_context_reuse_requires_unchanged_qualified_matching_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);summary=root/'full_graph_b1_c4096.json'
            conditioning={'protocol':'memory_settle_v3','seconds':1.0,'buffer_bytes':268435456,'scope':'conditioned_decode_only'}
            data={'qualified_timing':True,'engine':'graph','batch':1,'context':4096,
                  'sources':['CPU-a0','CPU-a1','CPU-a2'],'latency_ms':{'value':20.},
                  'pooled_clock_ratios':{'sm_clock_mhz':1.,'memory_clock_mhz':1.},'conditioning':conditioning}
            summary.write_text(json.dumps(data));certificate=root/'certificate.json'
            proof={'qualification_independently_reproduced':True,'all_inputs_unchanged':True,
                   'batch':1,'context':4096,'timed_requests':30,'pure_decode_ticks':1890,
                   'gpu_uuid':'CPU-old-device','NUM':'CPU-old-source','latency_ms':data['latency_ms'],
                   'input_sha256':{str(summary):sha(summary)}}
            certificate.write_text(json.dumps(proof));pin=sha(certificate)
            result=verify_full_context_certificate(certificate,pin,4096,True)
            self.assertEqual(result['original_gpu_uuid'],'CPU-old-device')
            self.assertIsNone(verify_full_context_certificate(certificate,pin,16384,True))
            with self.assertRaises(AssertionError):verify_full_context_certificate(certificate,pin,4096,False)
            data['qualified_timing']=False;summary.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):verify_full_context_certificate(certificate,pin,4096,True)
            proof['input_sha256'][str(summary)]=sha(summary);certificate.write_text(json.dumps(proof))
            with self.assertRaises(AssertionError):verify_full_context_certificate(certificate,sha(certificate),4096,True)

    def test_prior_context_certificate_survives_bootstrap_worker_flag_forwarding(self):
        args=types.SimpleNamespace(resident_first=True,resident_conditioned=True,
                                   reuse_full_context_certificate=[Path('/CPU/certificate.json')])
        flags=resident_flags(args)
        self.assertEqual(flags[-2:],['--reuse-full-context-certificate','/CPU/certificate.json'])

    def test_every_warmup_and_timed_conditioning_receipt_is_required(self):
        receipt={'protocol':'memory_settle_v3','copies':64,'buffer_bytes':256*1024**2,
                 'wall_ms':1001.,'gpu_event_ms':1000.}
        data={'config':{'decode_conditioning':{'protocol':'memory_settle_v3','seconds':1.,'buffer_bytes':256*1024**2,'scope':'conditioned_decode_only'}},
              'cases':[{'trials':[{'post_prefill_conditioning':copy.deepcopy(receipt)} for _ in range(10)],
                        'warmup_conditioning_receipts':[copy.deepcopy(receipt) for _ in range(3)]}]}
        self.assertTrue(case_conditioning_verified(data,True,10))
        data['cases'][0]['warmup_conditioning_receipts'][-1]=None
        self.assertFalse(case_conditioning_verified(data,True,10))
        data['cases'][0]['warmup_conditioning_receipts'][-1]=copy.deepcopy(receipt)
        data['cases'][0]['trials'][-1]['post_prefill_conditioning']=None
        self.assertFalse(case_conditioning_verified(data,True,10))

    def test_different_execution_protocols_cannot_form_one_qualified_shape(self):
        clocks={'sm_clock_mhz':{'maximum':1980,'minimum':1980},'memory_clock_mhz':{'maximum':3201,'minimum':3201}}
        rows=[{'acquisition':a,'qualified':True,'step_ms':[20.]*10,'source_identity':'CPU-fake',
               'clock':{'clocks':clocks},'id':f'CPU-fake-{a}','repair_route':'original_memory_settle_v3',
               'conditioning':{'protocol':'memory_settle_v3'}} for a in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            worker=types.SimpleNamespace(root=Path(directory))
            self.assertTrue(shape_summary(worker,rows,'graph',4096)['qualified_timing'])
            rows[-1]['repair_route']='original';rows[-1]['conditioning']=None
            self.assertFalse(shape_summary(worker,rows,'graph',4096)['qualified_timing'])


if __name__=='__main__':unittest.main()
