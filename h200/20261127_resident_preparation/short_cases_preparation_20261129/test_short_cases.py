"""CPU control-flow/admission safeguards; never GPU qualification."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

UNIT=Path(__file__).resolve().parent;REPO=UNIT.parents[2]
sys.path.insert(0,str(REPO/'scripts'))
import h200_priority_campaign as priority
import h200_resident_campaign as resident
import h200_short_traffic_campaign as traffic
import h200_native_counter_campaign as native

class ShortCases(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=UNIT/'results',prefix='fixture_');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for name in ('results','configs','runs','profiles','logs','analysis','environment'):(self.root/name).mkdir()
    def worker(self):
        return SimpleNamespace(root=self.root,script=REPO/'scripts',py='CPUfixture',cuda=Path('/CPUfixture'),uuid='CPUfixture',
            settings={'frozen_source_identity':'CPUfixture','published_core_gate':{'review':'CPUfixture','review_sha256':'fixture'}},
            records=[],execute=lambda *a,**k:{'status':'complete'},reference=lambda *a,**k:True)
    def args(self):
        return SimpleNamespace(resident_first=True,resident_batch=32,resident_context=4096,resident_conditioned=True,
            resident_capacity_profile='b32_headroom087_v1',resident_pilot_only=True,spare_traffic_first=True,
            spare_resident_batch=None,spare_prefill_first=False,reuse_full_context_certificate=[])
    def test_new_flags_reach_bootstrap_and_primary(self):
        args=self.args();flags=priority.resident_flags(args)
        self.assertIn('--resident-pilot-only',flags);self.assertIn('--spare-traffic-first',flags)
        with patch.object(resident,'primary',return_value='CPU') as method:
            self.assertEqual(priority.resident_worker(self.worker(),0,args),'CPU')
            self.assertTrue(method.call_args.kwargs['pilot_only'])
            self.assertEqual(method.call_args.kwargs['capacity_profile'],'b32_headroom087_v1')
    def test_spare_dispatch_requires_published_broad_gate(self):
        with patch.object(priority,'sha',return_value='wrong'),patch.object(traffic,'capture') as capture:
            with self.assertRaises(AssertionError):priority.resident_worker(self.worker(),1,self.args())
            capture.assert_not_called()
        with patch.object(priority,'sha',return_value='fixture'),patch.object(resident,'verify_published_core'),patch.object(traffic,'capture',return_value='CPU') as capture:
            self.assertEqual(priority.resident_worker(self.worker(),1,self.args()),'CPU');capture.assert_called_once()
    def test_mutually_exclusive_spare_modes_reject_before_worker(self):
        result=subprocess.run([sys.executable,'-B',str(REPO/'scripts/h200_priority_campaign.py'),
            '--core-first','--eager-first','--resident-first','--worker','0','--spare-prefill-first','--spare-traffic-first'],capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('select one spare-worker scope',result.stderr)
    def pilot_source(self):
        path=self.root/'runs/pilot.json';path.write_text(json.dumps({'cases':[{'trials':[{'output_ids':[list(range(64))]}]}]}));return path
    def test_bounded_pilot_never_starts_remainder_or_quantitative_loop(self):
        worker=self.worker();source=self.pilot_source();pilot=[{'run':str(source)}]
        with patch.object(resident,'build_environment'),patch.object(resident,'limitation'),patch.object(resident,'publish'),patch.object(resident,'acquire',return_value=(pilot,{'elapsed_s':12},True)) as acquire,patch.object(resident,'reuse_pilot_placement',side_effect=AssertionError('must not reach')):
            result=resident.primary(worker,conditioned=True,batch=32,context=4096,capacity_profile='b32_headroom087_v1',pilot_only=True)
        self.assertEqual(acquire.call_count,1);self.assertTrue(acquire.call_args.kwargs['pilot'])
        self.assertTrue(result['pilot_only']);self.assertFalse(result['complete_acquisition_set']);self.assertFalse(result['complete_qualified_eager_curve'])
    def test_failed_HF_cannot_be_promoted_by_pilot_only(self):
        worker=self.worker();worker.reference=lambda *a,**k:False;source=self.pilot_source()
        with patch.object(resident,'build_environment'),patch.object(resident,'limitation'),patch.object(resident,'publish'),patch.object(resident,'acquire',return_value=([{'run':str(source)}],{'elapsed_s':12},True)) as acquire:
            result=resident.primary(worker,conditioned=True,batch=32,context=4096,capacity_profile='b32_headroom087_v1',pilot_only=True)
        self.assertEqual(result['status'],'blocked_resident_pilot');self.assertEqual(acquire.call_count,1)
    def test_inventory_failure_prevents_native_and_model_capture(self):
        worker=self.worker();worker.execute=lambda *a,**k:{'status':'failed'}
        with patch.object(native,'main') as probe:
            result=traffic.capture(worker)
        self.assertEqual(result['status'],'blocked_inventory');probe.assert_not_called()
    def test_actual_counter_command_receives_conditioning_and_rejects_config_mutation(self):
        worker=self.worker();commands=[]
        def execute(label,command,**kwargs):commands.append(list(map(str,command)));return {'status':'failed'}
        worker.execute=execute
        expected={'batch_size':1,'context_length':4096,'generated_tokens':64}
        with patch.object(priority,'publish'),patch.object(priority,'limitation'):
            priority.Worker.traffic(worker,acquisitions=[0],reference_case=expected,include_l2=True,conditioned=True)
        cfg=self.root/'configs/P2a_graph_b1_c4096_a0.json';data=json.loads(cfg.read_text())
        self.assertEqual(data['decode_conditioning']['protocol'],'memory_settle_v3')
        self.assertEqual(data['warmup_trials'],3);self.assertEqual(data['trials'],3)
        self.assertEqual(commands[0][commands[0].index('--replay-mode')+1],'app-range')
        self.assertEqual(commands[0][commands[0].index('--clock-control')+1],'none')
        self.assertEqual(commands[0][commands[0].index('--cache-control')+1],'none')
        self.assertIn('lts__t_bytes.sum',commands[0][commands[0].index('--metrics')+1])
        data['generated_tokens']=2;cfg.write_text(json.dumps(data));commands.clear()
        with patch.object(priority,'publish'),patch.object(priority,'limitation'):
            with self.assertRaisesRegex(AssertionError,'immutable traffic'):
                priority.Worker.traffic(worker,acquisitions=[0],reference_case=expected,include_l2=True,conditioned=True)
        self.assertFalse(commands)
    def native_result(self,status):
        def run(args):(self.root/'results/native_counter_disposition.json').write_text(json.dumps({'status':status}))
        return run
    def test_counter_permission_failure_prevents_model_capture(self):
        worker=self.worker();worker.case=lambda *a,**k:self.fail('model launch forbidden')
        with patch.object(native,'main',side_effect=self.native_result('blocked_counter_control')),patch.object(priority,'publish'):
            result=traffic.capture(worker)
        self.assertEqual(result['status'],'blocked_native_counter_control')
    def test_graph_proof_failure_prevents_HF_and_counters(self):
        worker=self.worker();worker.case=lambda *a,**k:{'qualified':False};worker.reference=lambda *a,**k:self.fail('reference forbidden')
        with patch.object(native,'main',side_effect=self.native_result('permission_functional_counter_pilot_passed')),patch.object(priority,'publish'),patch.object(priority,'limitation'):
            result=traffic.capture(worker)
        self.assertEqual(result['status'],'blocked_actual_graph_proof_or_strict_reference')
    def test_three_clock_rejected_pairs_are_retained_without_resampling(self):
        worker=self.worker();case={'prompt_ids':[[1,2]],'trials':[{'output_ids':[list(range(64))]}]};source=self.root/'runs/source.json';source.write_text(json.dumps({'cases':[case],'engine_settings':{'fixture':True}}))
        worker.case=lambda *a,**k:{'qualified':bool(k.get('pilot')),'status':'complete','sm_grant_matches_requested_scope':True,'run':str(source),'id':'CPUfixture','producer_elapsed_s':1}
        worker.hs=SimpleNamespace(verify_allocation=lambda:{'effective_launch_cutoff_unix_s':10**20})
        calls=[]
        def collect(**kwargs):
            calls.append(kwargs);i=kwargs['acquisitions'][0];(self.root/'results'/f'P2a_graph_b1_c4096_a{i}.json').write_text(json.dumps({'status':'complete'}))
        worker.traffic=collect
        with patch.object(native,'main',side_effect=self.native_result('permission_functional_counter_pilot_passed')),patch.object(priority,'publish'),patch.object(priority,'limitation'),patch.object(priority,'valid_tokens',return_value=True),patch.object(priority,'case_conditioning_verified',return_value=True),patch.object(traffic,'replay_receipts',return_value=[{'CPUfixture':True}]):
            result=traffic.capture(worker)
        self.assertEqual([x['acquisitions'] for x in calls],[[0],[1],[2]])
        self.assertTrue(all(x['conditioned'] and x['include_l2'] for x in calls))
        self.assertEqual(len(result['acquisitions']),3);self.assertTrue(all(not x['original_clean_clock_gate_passed'] for x in result['acquisitions']))
        self.assertEqual(result['status'],'complete_capture_pending_independent_review');self.assertFalse(result['scientific_qualified']);self.assertIsNone(result['clean_bandwidth_GB_s'])

if __name__=='__main__':unittest.main(verbosity=2)
