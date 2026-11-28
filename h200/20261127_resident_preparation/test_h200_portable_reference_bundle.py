"""CPU binding/failure tests; stubbed certificates are not GPU evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from h200_portable_reference_bundle import bundle
from h200_portable_reference_plan import plan, digest
from h200_portable_serving_trace import make_trace


class Bundle(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'trace.json'
        self.trace=make_trace('lclo','bursty',1.,30,101,'development')
        self.path.write_text(json.dumps(self.trace))
        self.items=plan([self.path])['items']
        self.refs=[{'input_contract_sha256':r['input_contract_sha256'],
            'source_run':'unused','source_sha256':'a'*64,
            'strict_HF_reference':'unused','strict_HF_sha256':'b'*64} for r in self.items]

    def review(self,contract,*args):
        return {'input_contract_sha256':digest(contract),'source_identity':'c'*64,
            'source_versions':{'torch':'fixture'},'expected_output_ids':[7]*contract['max_tokens']}

    def test_all_offered_and_warmups_bound_without_serving_acceptance(self):
        with patch('h200_portable_reference_bundle.read_reference',side_effect=self.review) as reader:
            result=bundle(self.path,self.refs)
        self.assertEqual(reader.call_count,30)
        self.assertEqual(result['offered_requests'],30)
        self.assertEqual(result['warmup_requests'],3)
        self.assertEqual(set(result['expected_outputs']),{q['id'] for q in self.trace['requests']})
        self.assertFalse(result['serving_qualified'])
        self.assertFalse(result['GPU_execution'])
        for q in self.trace['requests']:self.assertEqual(len(result['expected_outputs'][q['id']]),q['max_tokens'])

    def test_missing_duplicate_and_unoffered_references_fail_before_reader(self):
        for rows in (self.refs[:-1],self.refs+[self.refs[0]],self.refs[:-1]+[dict(self.refs[-1],input_contract_sha256='d'*64)]):
            with patch('h200_portable_reference_bundle.read_reference') as reader:
                with self.assertRaises(AssertionError):bundle(self.path,rows)
                reader.assert_not_called()

    def test_failed_strict_reference_propagates(self):
        with patch('h200_portable_reference_bundle.read_reference',side_effect=AssertionError('full StaticCache differs')):
            with self.assertRaisesRegex(AssertionError,'StaticCache'):bundle(self.path,self.refs)

    def test_mixed_source_or_runtime_and_wrong_content_key_rejected(self):
        for field,value in (('source_identity','d'*64),('source_versions',{'torch':'other'}),('input_contract_sha256','e'*64)):
            calls=0
            def review(contract,*args):
                nonlocal calls
                result=self.review(contract);calls+=1
                if calls==2:result[field]=value
                return result
            with patch('h200_portable_reference_bundle.read_reference',side_effect=review):
                with self.assertRaises(AssertionError):bundle(self.path,self.refs)

    def test_mutated_trace_during_review_rejected(self):
        def review(contract,*args):
            result=self.review(contract)
            self.path.write_text(self.path.read_text()+' ')
            return result
        with patch('h200_portable_reference_bundle.read_reference',side_effect=review):
            with self.assertRaisesRegex(AssertionError,'trace changed'):bundle(self.path,self.refs)


if __name__=='__main__':unittest.main()
