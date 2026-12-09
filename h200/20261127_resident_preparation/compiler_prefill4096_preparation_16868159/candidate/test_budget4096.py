"""Distinct16K4096-chunk protocol and every replay output remain mandatory."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_prefill_budget4096_resident import condition_plan
from h200_prefill_budget4096_replay_review import qualify
from h200_priority_campaign import write

class Budget(unittest.TestCase):
    def test_scope_and_history_are_explicit(self):
        self.assertEqual(condition_plan(16384,True,'whole',False,False),[('whole',16384,True),('chunk4096',4096,False)])
        self.assertEqual(condition_plan(16384,True,'chunk4096',True,True),[('chunk4096',4096,False)])
        for args in [(32768,True,'whole',False,False),(16384,False,'whole',False,False),
                     (16384,True,'chunk256',True,True),(16384,True,'chunk4096',True,False)]:
            with self.assertRaises(AssertionError):condition_plan(*args)
    def fixture(self,base):
        out=base/'pass000';condition='chunk4096';p=out/condition
        prefill=dict(input_prompt_tokens=16384,first_selected_tokens=1,actual_prefill_steps=4,whole=False,token_budget=4096,
            scheduler_rows=[dict(composition='prefill_only',any_preempted_request=False,post_prompt_input_queries=0,
                requests=[dict(computed_tokens_before_step=i*4096,original_prompt_tokens=16384,prompt_input_queries=4096)]) for i in range(4)])
        trial=dict(output_ids=[[42]*64],decode_iterations=63,prefill_barrier={'passed':True},prefill_and_first_token=prefill)
        native=dict(status='complete',hardware={'uuid':'GPU-CPU-fixture'},
            config=dict(model_id='fixture',model_revision='fixture',precision='BF16',seed=20261013,generated_tokens=64),
            prefill_protocol=dict(version='resident_prefill_budget4096_selected_v1'),
            cases=[dict(batch_size=1,context_length=16384,generated_tokens=64,prompt_ids=[[7]*16384],prompt_sha256='fixture',
                warmup_output_ids=[[[42]*64]]*3,trials=[copy.deepcopy(trial) for _ in range(3)],output_digests_identical=True)])
        manifest=dict(status='complete',protocol='resident_prefill_budget4096_selected_v1',selected_condition_only=True,
            profile_condition=condition,condition_order=[condition],conditions={condition:dict(status='complete',budget=4096,whole=False,warmups=[1]*3,trials=[1]*3)})
        write(base/'pass000.json',dict(status='complete',output=str(out),profile_condition=condition,selected_condition_only=True))
        write(out/'prefill_resident.json',manifest);write(p/'run.json',native)
        write(p/'prefill_interval_output.json',dict(prefix='chunk4096_measured0',prefill=prefill,first_selected_ids=[[42]]))
        return native,out,manifest
    def test_valid_replay_and_wrong_protocol_or_repetitions(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);native,out,manifest=self.fixture(base)
            self.assertTrue(qualify(base,native,'chunk4096','GPU-CPU-fixture')['passed'])
            for mutate in [lambda d:d.update(protocol='resident_prefill_selected_v1'),
                           lambda d:d['conditions']['chunk4096'].update(warmups=[1]),
                           lambda d:d['conditions']['chunk4096'].update(budget=256),
                           lambda d:d.update(condition_order=['whole','chunk4096'])]:
                bad=copy.deepcopy(manifest);mutate(bad);write(out/'prefill_resident.json',bad)
                self.assertFalse(qualify(base,native,'chunk4096','GPU-CPU-fixture')['passed'])
    def test_unpublished_replay_and_wrong_first_token_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);native,out,_=self.fixture(base)
            p=out/'chunk4096/prefill_interval_output.json';d=json.loads(p.read_text());d['first_selected_ids']=[[43]];write(p,d)
            self.assertFalse(qualify(base,native,'chunk4096','GPU-CPU-fixture')['passed'])
            self.assertTrue(p.exists())
            (base/'pass001').mkdir()
            self.assertEqual(qualify(base,native,'chunk4096','GPU-CPU-fixture')['unpublished_directories'],['pass001'])

if __name__=='__main__':unittest.main()
