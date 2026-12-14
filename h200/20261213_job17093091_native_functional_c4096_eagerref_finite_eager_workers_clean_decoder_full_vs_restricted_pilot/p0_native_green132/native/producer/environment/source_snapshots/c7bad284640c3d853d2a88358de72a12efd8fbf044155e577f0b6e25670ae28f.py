import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from producer_prequeue_condition import CONFIG,validate,receipt,create
import test_h200_review_producer_quant as quant_fixtures
from h200_review_producer_quant import analyze
import test_h200_review_producer_timing as trial_fixtures
from h200_review_producer_timing import check_trials

class ConditionContracts(unittest.TestCase):
    def row(self):
        return dict(producer_prequeue_conditioning=dict(protocol=CONFIG['protocol'],buffer_bytes=CONFIG['buffer_bytes'],copies=64,wall_ms=1001,gpu_event_ms=1000,start_unix_ns=100,end_unix_ns=1001000100,scope='Fixed private-buffer memory workload before producer/stock request admission; CPUfixture'),raw_energy_counter=dict(before=dict(query_start_unix_ns=1001000200)),submit_unix_ns=1001000300)
    def test_valid_receipt_precedes_primary_and_raw_energy(self):receipt(CONFIG,self.row(),'stock');receipt(CONFIG,self.row(),'producer')
    def test_missing_changed_overlap_or_consumer_conditioning_rejected(self):
        cases=[]
        row=self.row();row['producer_prequeue_conditioning']=None;cases.append((row,'producer'))
        row=self.row();row['producer_prequeue_conditioning']['end_unix_ns']=row['submit_unix_ns']+1;cases.append((row,'producer'))
        row=self.row();row['producer_prequeue_conditioning']['wall_ms']=999;cases.append((row,'stock'))
        row=self.row();row['producer_prequeue_conditioning']['copies']=63;cases.append((row,'stock'))
        row=self.row();cases.append((row,'consumer'))
        for row,role in cases:
            with self.subTest(role=role,row=row):
                with self.assertRaises(AssertionError):receipt(CONFIG,row,role)
        with self.assertRaises(AssertionError):validate(dict(CONFIG,seconds=.5))
    def test_ordinary_and_consumer_rows_have_no_conditioning(self):
        receipt(None,dict(), 'producer');receipt(CONFIG,dict(),'consumer')
        with self.assertRaises(AssertionError):receipt(None,self.row(),'stock')
    def test_wrapper_labels_actual_prequeue_placement_and_keeps_raw_work(self):
        raw=dict(protocol='memory_settle_v3',copies=64,buffer_bytes=268435456,wall_ms=1001,gpu_event_ms=1000,scope='original kernel placement description')
        with patch.dict('sys.modules',dict(decode_precondition=SimpleNamespace(create=lambda torch,config:lambda:dict(raw)))):
            run=create(object(),dict(CONFIG));result=run()
        self.assertEqual(result['protocol'],CONFIG['protocol']);self.assertEqual(result['copies'],64)
        self.assertIn('before producer/stock request admission',result['scope'])
        self.assertLessEqual(result['start_unix_ns'],result['end_unix_ns'])
    def test_conditional_reader_requires_every_warmup_and_timed_receipt(self):
        run,pair,expected=trial_fixtures.ProducerReader().fixture('producer')
        run['producer_prequeue_conditioning']=dict(CONFIG)
        pair['producer_prequeue_conditioning']=dict(CONFIG)
        with self.assertRaises(AssertionError):check_trials(run,pair,expected)
    def test_unknown_treatment_cannot_qualify_matrix(self):
        rows=quant_fixtures.QuantitativeProducer().fixture()
        for row in rows:row['producer_prequeue_conditioning']=dict(CONFIG,seconds=.5)
        self.assertFalse(analyze(rows,[],draws=128)['performance_qualified'])
    def test_mixed_treatments_cannot_qualify_full_matrix(self):
        rows=quant_fixtures.QuantitativeProducer().fixture()
        for row in rows:row['producer_prequeue_conditioning']=dict(CONFIG)
        result=analyze(rows,[],draws=128);self.assertTrue(result['performance_qualified'])
        self.assertFalse(result['ordinary_unconditioned_ratio_scope'])
        rows[-1]['producer_prequeue_conditioning']=None
        self.assertFalse(analyze(rows,[],draws=128)['performance_qualified'])

if __name__=='__main__':unittest.main()
