"""CPU negative checks using a copy of retained qualified output/conditioning data."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

UNIT=Path(__file__).resolve().parent;REPO=UNIT.parents[2]
sys.path.insert(0,str(REPO/'scripts'))
from h200_short_traffic_campaign import replay_receipts

class ReplayReceipts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=UNIT/'results',prefix='receipt_');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.out=self.root/'runs/counter/pass000';self.out.mkdir(parents=True)
        source=REPO/'h200/20261127_job16233972_priority/gpu0/runs/resident_b1_c4096_a0_pilot/stock/run.json'
        self.data=json.loads(source.read_text());self.expected=copy.deepcopy(self.data['cases'][0]);self.engine=copy.deepcopy(self.data['engine_settings'])
        self.worker=SimpleNamespace(root=self.root,uuid=self.data['hardware']['uuid'])
        self.native=self.out/'run.json';self.publication=self.out.with_suffix('.json')
        self.publication.write_text(json.dumps({'status':'complete','output':str(self.out)}))
        self.result={'status':'complete','ticks':[4,5,6],'token_denominator':3,
            'replays':{'passed':True,'passes':[{'publication':str(self.publication.relative_to(self.root)),
                'sha256':hashlib.sha256(self.publication.read_bytes()).hexdigest()}]}}
    def verify(self):
        self.native.write_text(json.dumps(self.data))
        return replay_receipts(self.worker,self.result,self.expected,self.engine)
    def test_retained_exact_outputs_and_all_conditioning_receipts_accepted(self):
        self.assertEqual(len(self.verify()),1)
    def test_changed_output_rejected(self):
        self.data['cases'][0]['trials'][0]['output_ids'][0][1]+=1
        with self.assertRaises(AssertionError):self.verify()
    def test_missing_warmup_conditioning_receipt_rejected(self):
        self.data['cases'][0]['warmup_conditioning_receipts'].pop()
        with self.assertRaises(AssertionError):self.verify()
    def test_changed_engine_capacity_rejected(self):
        self.data['engine_settings']['gpu_memory_utilization']=.88
        with self.assertRaises(AssertionError):self.verify()
    def test_foreign_UUID_rejected(self):
        self.data['hardware']['uuid']='GPU-foreign'
        with self.assertRaises(AssertionError):self.verify()
    def test_changed_publication_hash_rejected(self):
        self.publication.write_text(self.publication.read_text()+'\n')
        with self.assertRaises(AssertionError):self.verify()

if __name__=='__main__':unittest.main(verbosity=2)
