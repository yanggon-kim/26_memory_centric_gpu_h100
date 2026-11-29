"""CPU fixtures only: test the unapplied controller candidate, never use a GPU."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'scripts'))
SPEC = importlib.util.spec_from_file_location('prefill_8k_candidate', Path(__file__).parent / 'candidate/h200_prefill_campaign.py')
CANDIDATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CANDIDATE)


def trial(whole, budget, context=8192):
    rows = [{'composition':'prefill_only', 'any_preempted_request':False,
             'post_prompt_input_queries':0,
             'requests':[{'computed_tokens_before_step':offset, 'original_prompt_tokens':context,
                          'prompt_input_queries':min(budget, context-offset)}]}
            for offset in range(0, context, budget)]
    return {'output_ids':[[7]*64], 'wall_ms':1300., 'decode_iterations':63,
            'prefill_barrier':{'passed':True},
            'prefill_and_first_token':{'input_prompt_tokens':context, 'first_selected_tokens':1,
                'actual_prefill_steps':len(rows), 'whole':whole, 'token_budget':budget,
                'scheduler_rows':rows, 'submit_to_first_token_wall_ms':100.}}


class Candidate(unittest.TestCase):
    def test_unlisted_context_is_rejected_before_any_producer(self):
        _,commands,_,failed=self.exercise(context=4096)
        self.assertTrue(failed);self.assertFalse(commands)

    def test_original_1K_path_keeps_its_existing_admission_and_capture(self):
        with patch.object(CANDIDATE,'pilot_comparison_budget',side_effect=AssertionError('new estimator must not alter original1Kpath')):
            result,commands,_,failed=self.exercise(context=1024)
        self.assertFalse(failed);self.assertTrue(result['complete_acquisition_set'])
        self.assertEqual(len(commands),5)

    def exercise(self, remaining=10000, hf=True, corruption=None, context=8192):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'analysis').mkdir();commands=[]
            def execute(label,command,**kwargs):
                commands.append((label,command,kwargs))
                if label=='inventory':return {'status':'complete','elapsed_s':1.}
                output=Path(command[command.index('--output')+1]);output.mkdir(parents=True)
                cfg=json.loads(Path(command[command.index('--config')+1]).read_text())
                self.assertEqual(cfg['context_lengths'],[context])
                choices=[('whole',context,True),('chunk256',256,False)]
                if '--pilot' not in command:choices += [('chunk1024',1024,False),('chunk4096',4096,False),('whole_end',context,True)]
                records={}
                for name,budget,whole in choices:
                    warm=[trial(whole,budget,context) for _ in range(3)]
                    timed=[trial(whole,budget,context) for _ in range(cfg['trials'])]
                    records[name]={'status':'complete','warmups':warm,'trials':timed}
                    native={'status':'complete','config':cfg,'cases':[{'generated_tokens':64,
                        'warmup_output_ids':[[[7]*64] for _ in range(3)],'output_digests_identical':True,'trials':timed}]}
                    sub=output/name;sub.mkdir();(sub/'run.json').write_text(json.dumps(native))
                    if name=='whole':(output/'run.json').write_text(json.dumps(native))
                if corruption and '--pilot' in command:corruption(records)
                (output/'prefill_resident.json').write_text(json.dumps({'status':'complete','conditions':records}))
                return {'status':'complete','elapsed_s':120.}
            worker=types.SimpleNamespace(root=root,script=Path(CANDIDATE.__file__).parent,
                py='CPU-FIXTURE',uuid='CPU-FIXTURE-GPU',settings={'frozen_source_identity':'CPU-FIXTURE'},
                hs=types.SimpleNamespace(verify_allocation=lambda:{'effective_launch_cutoff_unix_s':time.time()+remaining}),
                execute=execute,reference=Mock(return_value=hf))
            with patch('h200_resident_campaign.build_environment'),patch.object(CANDIDATE,'publish'),patch.object(CANDIDATE,'limitation'):
                try:result=CANDIDATE.capture(worker,context)
                except AssertionError:
                    return None,commands,worker.reference.call_count,True
            return result,commands,worker.reference.call_count,False

    def test_low_budget_never_launches_a_producer_for_either_admitted_shape(self):
        for context in (1024,8192):
            result,commands,_,failed=self.exercise(remaining=60,context=context)
            self.assertFalse(failed);self.assertEqual(result['status'],'deferred_budget');self.assertFalse(commands)

    def test_full_HF_failure_blocks_every_quantitative_acquisition(self):
        result,commands,references,failed=self.exercise(hf=False)
        self.assertFalse(failed);self.assertEqual(result['status'],'blocked_smoke')
        self.assertEqual(references,1);self.assertEqual(len(commands),2)

    def test_actual_prefix_revisit_or_missing_pilot_trial_cannot_admit_quantitative_work(self):
        def duplicate(records):
            records['chunk256']['warmups'][0]['prefill_and_first_token']['scheduler_rows'][1]['requests'][0]['computed_tokens_before_step']=0
        def missing(records):records['chunk256']['trials'].pop()
        for corrupt in (duplicate,missing):
            _,commands,_,failed=self.exercise(corruption=corrupt)
            self.assertTrue(failed);self.assertEqual(len(commands),2)

    def test_measured_pilot_budget_can_defer_full_cohort_after_smoke(self):
        result,commands,_,failed=self.exercise(remaining=1100)
        self.assertFalse(failed);self.assertFalse(result['complete_acquisition_set'])
        self.assertEqual(result['records'],[]);self.assertEqual(len(commands),2)

    def test_complete_3x5x10_capture_is_still_not_quantitative_qualification(self):
        result,commands,_,failed=self.exercise()
        self.assertFalse(failed);self.assertTrue(result['complete_acquisition_set'])
        self.assertEqual(len(result['records']),3);self.assertEqual(len(commands),5)
        self.assertTrue(all(not row['qualified_comparison'] for row in result['records']))
        for label,command,_ in commands[2:]:
            self.assertNotIn('--pilot',command)

    def test_missing_or_nonfinite_pilot_timing_rejected(self):
        manifest={'status':'complete','conditions':{name:{'status':'complete','warmups':[trial(whole,budget) for _ in range(3)],'trials':[trial(whole,budget) for _ in range(3)]}
                  for name,whole,budget in [('whole',True,8192),('chunk256',False,256)]}}
        for elapsed in (None,0,float('nan'),float('inf')):
            with self.assertRaises(AssertionError):CANDIDATE.pilot_comparison_budget(manifest,elapsed,8192)
        manifest['conditions']['whole']['trials'][0]['wall_ms']=float('nan')
        with self.assertRaises(AssertionError):CANDIDATE.pilot_comparison_budget(manifest,120.,8192)


if __name__=='__main__':unittest.main()
