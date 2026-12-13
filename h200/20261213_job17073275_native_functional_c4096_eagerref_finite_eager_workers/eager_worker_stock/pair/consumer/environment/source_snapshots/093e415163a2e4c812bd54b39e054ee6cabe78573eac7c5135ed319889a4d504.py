"""Keep selected-only profiling explicit and retain full-output/repetition gates."""
import copy
from pathlib import Path
import tempfile
import unittest
from h200_prefill_resident import condition_plan
from h200_prefill_replay_review import qualify
from h200_priority_campaign import load,write
import test_h200_prefill_replay as replay_fixture

class Selected(unittest.TestCase):
    def test_default_and_selected_histories_are_distinct(self):
        self.assertEqual(condition_plan(32704,True,'whole',False,False),[('whole',32704,True),('chunk256',256,False)])
        self.assertEqual(condition_plan(32704,True,'chunk256',True,True),[('chunk256',256,False)])
        self.assertEqual(len(condition_plan(32704,False,'whole',False,False)),5)
    def test_selected_requires_profiled_pilot(self):
        for pilot,profile,condition in [(False,True,'whole'),(True,False,'whole'),(True,True,'chunk1024')]:
            with self.assertRaises(AssertionError):condition_plan(32704,pilot,condition,True,profile)
    def fixture(self,base):
        native,out=replay_fixture.Replay().fixture(base)
        native['prefill_protocol']={'version':'resident_prefill_selected_v1'}
        write(out/'whole/run.json',native)
        manifest=load(out/'prefill_resident.json')
        manifest.update(protocol='resident_prefill_selected_v1',selected_condition_only=True,
            condition_order=['whole'],conditions={'whole':{'status':'complete','warmups':[1]*3,'trials':[1]*3}})
        write(out/'prefill_resident.json',manifest)
        publication=load(base/'pass000.json');publication['selected_condition_only']=True
        write(base/'pass000.json',publication)
        return native,out,manifest
    def test_exact_replay_accepted_and_protocol_or_repetition_changes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);native,out,manifest=self.fixture(base)
            self.assertTrue(qualify(base,native,'whole','GPU-CPU-fake')['passed'])
            for mutate in (lambda d:d.update(protocol='resident_prefill_v2'),
                           lambda d:d['conditions']['whole'].update(warmups=[1]),
                           lambda d:d.update(condition_order=['whole','chunk256'])):
                d=copy.deepcopy(manifest);mutate(d);write(out/'prefill_resident.json',d)
                self.assertFalse(qualify(base,native,'whole','GPU-CPU-fake')['passed'])
    def test_selected_protocol_cannot_be_relabelled_legacy(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);native,out,manifest=self.fixture(base)
            publication=load(base/'pass000.json');publication['selected_condition_only']=False
            write(base/'pass000.json',publication)
            self.assertFalse(qualify(base,native,'whole','GPU-CPU-fake')['passed'])

if __name__=='__main__':unittest.main()
