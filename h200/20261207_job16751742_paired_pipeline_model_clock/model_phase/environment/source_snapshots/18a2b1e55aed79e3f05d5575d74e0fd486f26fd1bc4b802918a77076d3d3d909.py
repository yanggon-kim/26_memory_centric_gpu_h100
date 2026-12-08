"""CPU safeguards for complete placement coverage and independent spare work."""
import copy
import json
import os
import sys
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from h200_resident_sweep import conditions
from h200_resident_campaign import acquire, reuse_pilot_placement
from h200_priority_campaign import resident_flags, resident_worker, sha
import h200_resident_sweep as sweep


class ProofReuse(unittest.TestCase):
    def test_remainder_producer_uses_one_engine_and_no_hidden_stock_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);output=root/'output';output.mkdir()
            cfg={'batch_sizes':[1],'context_lengths':[16384],'warmup_trials':3,'trials':3,
                 'engine':{'enforce_eager':True,'compilation_config':{'mode':0}}}
            config=root/'config.json';config.write_text(json.dumps(cfg))
            calls=[];validated=[];engine_loads=[]
            original=lambda *args,**kwargs:None
            baseline=types.SimpleNamespace(run_trial=original)
            torch=types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_properties=lambda i:types.SimpleNamespace(multi_processor_count=132)))
            engine=types.SimpleNamespace(has_unfinished_requests=lambda:False)
            def baseline_main(args):
                engine_loads.append(1)
                for phase in ('warmup','measured'):
                    for index in range(3):
                        baseline.run_trial(engine,[[7]*16384],types.SimpleNamespace(max_tokens=64),
                            phase+str(index),torch,args.output)
                (args.output/'run.json').write_text(json.dumps({'status':'complete','cases':[{'generated_tokens':64}]}))
            def bound(original,engine,prompts,sampling,prefix,torch,output,green,stream,proof,**kwargs):
                calls.append((prefix,kwargs['capture']))
                from software_decode_experiments import digest
                return {'output_ids':[[1]*64],'output_sha256':digest([[1]*64]),'decode_iterations':63}
            def validate(path):
                data=json.loads((path/'run.json').read_text());case=data['cases'][0]
                self.assertEqual((len(case['warmup_output_ids']),len(case['trials'])),(3,3))
                validated.append(data['resident_protocol']['condition'])
            def create(torch,fraction,**kwargs):
                return object(),object(),{'actual_sm_count':{.85:112,.75:96,.6:80,.45:56}[fraction]}
            baseline.main=baseline_main;baseline.validate=validate
            args=types.SimpleNamespace(gpu_uuid='CPU-GPU',config=str(config),output=output,
                pilot=False,external_profiler=True,proof_remainder=True,acquisition=0)
            modules={'controlled_vllm_experiments':baseline,
                     'pynvml':types.SimpleNamespace(nvmlDeviceGetHandleByUUID=lambda uuid:object()),
                     'gpu_target':types.SimpleNamespace(describe=lambda *args:None)}
            with patch.dict(os.environ),patch.dict(sys.modules,modules),patch('shoreline_green.create',side_effect=create),patch('h200_resident_sweep.bound_trial',side_effect=bound):
                sweep.main(args)
            self.assertEqual(engine_loads,[1]);self.assertIs(baseline.run_trial,original)
            self.assertEqual(len(calls),24);self.assertEqual(sum(capture for _,capture in calls),4)
            self.assertEqual(set(validated),{'green112','green96','green80','green56'})
            self.assertFalse(any(prefix.startswith(('stock_','green132_','green40_')) for prefix,_ in calls))
            manifest=json.loads((output/'resident_sweep.json').read_text())
            self.assertEqual(manifest['status'],'complete')
            self.assertEqual(manifest['template_condition'],'green112')

    def test_remainder_and_pilot_cover_every_original_proof_without_changing_quantitative_trials(self):
        pilot=conditions(pilot=True,proof=True)
        remainder=conditions(proof=True,proof_remainder=True)
        self.assertEqual(len(pilot),3);self.assertEqual(len(remainder),4)
        self.assertEqual(set(pilot)|set(remainder),set(conditions(proof=True)))
        self.assertFalse(set(pilot)&set(remainder))
        self.assertEqual(len(conditions()),9)
        self.assertEqual([r[0] for r in conditions()][4],'green132_interleaved')
        self.assertEqual(conditions()[-1][0],'green132_end')
        for args in ({'proof_remainder':True},{'pilot':True,'proof':True,'proof_remainder':True}):
            with self.assertRaises(AssertionError):conditions(**args)

    def test_remainder_launch_captures_four_windows_and_preserves_every_failed_point(self):
        with tempfile.TemporaryDirectory() as folder:
            commands=[];root=Path(folder)
            def failed(label,command,**kwargs):
                commands.append(command);return {'status':'failed','elapsed_s':1.}
            worker=types.SimpleNamespace(root=root,script=Path('/CPU/scripts'),cuda=Path('/CPU/cuda'),
                py='CPU',uuid='CPU-GPU',settings={'frozen_source_identity':'CPU'},expected=None,execute=failed)
            with patch('h200_resident_campaign.limitation'):
                rows,process,good=acquire(worker,0,proof=True,proof_remainder=True,conditioned=True,context=16384)
            self.assertFalse(good);self.assertEqual(len(rows),4)
            self.assertTrue(all(r['status']=='failed' and not r['qualified'] for r in rows))
            self.assertIn('--capture-range-end=repeat:4',commands[0])
            self.assertIn('--proof-remainder',commands[0])
            cfg=json.loads((root/'configs/qwen32b_eager_b1_c16384_t3_memory_settle_v3.json').read_text())
            self.assertEqual((cfg['warmup_trials'],cfg['trials'],cfg['generated_tokens']),(3,3,64))

    def pilot_fixture(self,root):
        (root/'results').mkdir()
        (root/'results/resident_pilot_hf.json').write_text(json.dumps({'gpu_uuid':'CPU-GPU'}))
        rows=[]
        for name,fraction,green in conditions(pilot=True,proof=True):
            run=root/(name+'.json');run.write_text(json.dumps({'CPU':'retained input '+name}))
            row={'id':'resident_b1_c16384_a0_pilot_'+name,'producer_label':'resident_b1_c16384_a0_pilot',
                 'stock':not green,'fraction':fraction,'actual_sm_count':40 if name=='green40' else 132,
                 'physical_sm_count':132,'pilot':True,
                 'gpu_uuid':'CPU-GPU','source_identity':'CPU-source','qualified':True,
                 'placement_passed':True,'sm_grant_matches_requested_scope':True,
                 'run':str(run),'run_sha256':sha(run),'exact_outputs':True,'conditioning_scope_verified':True,
                 'batch':1,'context':16384,'repair_route':'resident_eager_memory_settle_v3',
                 'timeline':{'restriction_passed':True,'windows':[{'restriction_passed':True,'launches':2553,'graph_kernel_count':0}]}}
            (root/'results'/(row['id']+'.json')).write_text(json.dumps(row));rows.append(row)
        worker=types.SimpleNamespace(root=root,uuid='CPU-GPU',settings={'frozen_source_identity':'CPU-source'})
        return worker,rows

    def test_reuse_keeps_original_producer_and_raw_proof_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            worker,rows=self.pilot_fixture(Path(folder));original=copy.deepcopy(rows)
            with patch('h200_priority_campaign.strict_reference_record',return_value=True):
                reused=reuse_pilot_placement(worker,rows)
            self.assertEqual(rows,original);self.assertEqual(len(reused),3)
            for old,new in zip(rows,reused):
                self.assertEqual(new['producer_label'],old['producer_label'])
                self.assertEqual(new['run'],old['run'])
                self.assertEqual(new['timeline'],old['timeline'])
                self.assertEqual(new['placement_reuse']['original_case'],old['id'])
                self.assertEqual(new['placement_reuse']['original_case_sha256'],sha(worker.root/'results'/(old['id']+'.json')))

    def test_reuse_rejects_failed_HF_or_changed_device_source_output_or_placement(self):
        corruptions=[lambda rows:rows[0].update(gpu_uuid='OTHER-GPU'),
                     lambda rows:rows[0].update(source_identity='OTHER-SOURCE'),
                     lambda rows:rows[0].update(placement_passed=False),
                     lambda rows:rows[0].update(run_sha256='changed'),
                     lambda rows:rows[0].update(conditioning_scope_verified=False)]
        for corrupt in corruptions:
            with tempfile.TemporaryDirectory() as folder:
                worker,rows=self.pilot_fixture(Path(folder));corrupt(rows)
                with patch('h200_priority_campaign.strict_reference_record',return_value=True):
                    with self.assertRaises(AssertionError):reuse_pilot_placement(worker,rows)
        with tempfile.TemporaryDirectory() as folder:
            worker,rows=self.pilot_fixture(Path(folder))
            with patch('h200_priority_campaign.strict_reference_record',return_value=False):
                with self.assertRaises(AssertionError):reuse_pilot_placement(worker,rows)
            self.assertFalse(list((worker.root/'results').glob('*proof_reused*')))

    def test_spare_width_is_forwarded_and_dispatched_without_repeating_full_context_cohorts(self):
        args=types.SimpleNamespace(resident_first=True,resident_batch=1,resident_context=16384,
            resident_conditioned=True,spare_resident_batch=32,spare_prefill_first=False)
        flags=resident_flags(args)
        self.assertEqual(flags[-2:],['--spare-resident-batch','32'])
        with tempfile.TemporaryDirectory() as folder:
            review=Path(folder)/'review.json';review.write_text('{}')
            worker=types.SimpleNamespace(settings={'published_core_gate':{'review':str(review),'review_sha256':sha(review)}})
            with patch('h200_resident_campaign.verify_published_core'),patch('h200_resident_campaign.primary',return_value='pending-case') as primary,patch('h200_resident_campaign.secondary') as secondary:
                self.assertEqual(resident_worker(worker,1,args),'pending-case')
                primary.assert_called_once_with(worker,conditioned=True,batch=32,context=4096)
                secondary.assert_not_called()
            with patch('h200_resident_campaign.primary') as primary:
                resident_worker(worker,0,args)
                primary.assert_called_once_with(worker,conditioned=True,batch=1,context=16384)


if __name__=='__main__':unittest.main()
