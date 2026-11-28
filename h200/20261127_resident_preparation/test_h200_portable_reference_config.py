"""Actual portable input/config binding; no GPU or model execution."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from h200_portable_reference_config import build
from h200_portable_serving_trace import make_trace


class Config(unittest.TestCase):
    def case(self,folder):
        trace=make_trace('lo4096','poisson',1.,30,102,'development')
        path=Path(folder)/'trace.json';path.write_text(json.dumps(trace))
        request=max(trace['requests'],key=lambda q:q['max_tokens'])
        template={'model_id':trace['model']['id'],'model_revision':trace['model']['revision'],
            'model_path':'future-pinned-snapshot','precision':'BF16','seed':20261013,
            'config_sha256':'old-template-hash','engine':{'max_model_len':8192,'gpu_memory_utilization':.85}}
        return trace,path,request,template

    def test_real5073_token_request_and_both_cache_bounds_remain_full(self):
        with tempfile.TemporaryDirectory() as folder:
            trace,path,q,template=self.case(folder);original=copy.deepcopy(template)
            config,record=build(template,path,q['id'])
            self.assertEqual(q['max_tokens'],5073)
            self.assertEqual(config['generated_tokens'],5073)
            self.assertEqual(config['maximum_cache_length'],len(q['prompt_ids'])+5073)
            self.assertEqual(config['engine']['max_model_len'],config['maximum_cache_length'])
            self.assertEqual(config['portable_trace_file_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(record['source_generated_tokens_argument'],'5073')
            self.assertEqual((config['warmup_trials'],config['trials']),(3,3))
            self.assertNotIn('config_sha256',config)
            self.assertEqual(template,original)
            self.assertFalse(record['reference_qualified']);self.assertFalse(record['GPU_execution'])

    def test_wrong_model_precision_seed_or_alternate_route_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            _,path,q,template=self.case(folder)
            for key,value in [('model_revision','other'),('precision','FP8'),('seed',101),
                    ('workload_file','text'),('decode_conditioning',{'protocol':'other'})]:
                changed=copy.deepcopy(template);changed[key]=value
                with self.subTest(field=key),self.assertRaises(AssertionError):build(changed,path,q['id'])
            for overrides in ({'enforce_eager':True},{'compilation_config':{'mode':0}}):
                changed=copy.deepcopy(template);changed['engine'].update(overrides)
                with self.assertRaises(AssertionError):build(changed,path,q['id'])

    def test_missing_request_and_tampered_sealed_trace_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            trace,path,q,template=self.case(folder)
            with self.assertRaises(AssertionError):build(template,path,'missing')
            trace['requests'][0]['max_tokens']-=1;path.write_text(json.dumps(trace))
            with self.assertRaises(AssertionError):build(template,path,q['id'])


if __name__=='__main__':unittest.main()
