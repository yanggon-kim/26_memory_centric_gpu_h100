import copy
from pathlib import Path
import tempfile
import unittest
import test_budget4096 as fixture
from h200_prefill_budget4096_replay_review import qualify
from h200_priority_campaign import write

class Tail(unittest.TestCase):
    def test_32k_final_partial_chunk_and_exact_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);native,out,_=fixture.Budget().fixture(base)
            case=native['cases'][0];case.update(context_length=32704,prompt_ids=[[7]*32704])
            prefix=case['trials'][0]['prefill_and_first_token']
            prefix.update(input_prompt_tokens=32704,actual_prefill_steps=8,
                scheduler_rows=[dict(composition='prefill_only',any_preempted_request=False,post_prompt_input_queries=0,
                    requests=[dict(computed_tokens_before_step=i*4096,original_prompt_tokens=32704,prompt_input_queries=min(4096,32704-i*4096))]) for i in range(8)])
            for trial in case['trials']:trial['prefill_and_first_token']=copy.deepcopy(prefix)
            path=out/'chunk4096/run.json';write(path,native)
            interval=out/'chunk4096/prefill_interval_output.json'
            write(interval,dict(prefix='chunk4096_measured0',prefill=prefix,first_selected_ids=[[42]]))
            self.assertTrue(qualify(base,native,'chunk4096','GPU-CPU-fixture')['passed'])
            wrong=copy.deepcopy(native);wrong['cases'][0]['trials'][1]['output_ids'][0][-1]=43
            write(path,wrong)
            self.assertFalse(qualify(base,native,'chunk4096','GPU-CPU-fixture')['passed'])
            write(path,native);bad=copy.deepcopy(prefix)
            bad['scheduler_rows'][-1]['requests'][0]['prompt_input_queries']=4096
            write(interval,dict(prefix='chunk4096_measured0',prefill=bad,first_selected_ids=[[42]]))
            self.assertFalse(qualify(base,native,'chunk4096','GPU-CPU-fixture')['passed'])
