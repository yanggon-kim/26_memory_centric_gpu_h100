"""CPU safeguards for an unapplied explicit B32 capacity configuration adapter."""
import copy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

UNIT=Path(__file__).resolve().parent
REPO=UNIT.parents[2]
sys.path[:0]=[str(UNIT/'candidate'),str(REPO/'scripts')]
priority=importlib.import_module('h200_priority_campaign')
resident=importlib.import_module('h200_resident_campaign')
priority.PACKAGE=resident.PACKAGE=REPO

class CapacityController(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=UNIT/'results',prefix='fixture_')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for name in ('configs','results','runs','profiles','logs','analysis'):(self.root/name).mkdir()
        self.base=priority.config(self.root,'eager',4096,3,32)
    def test_default_returns_original_immutable_bytes(self):
        raw=self.base.read_bytes()
        self.assertEqual(resident.capacity_config(self.root,self.base,32,4096,'default'),self.base)
        self.assertEqual(self.base.read_bytes(),raw)
        self.assertEqual(len(list((self.root/'configs').glob('*.json'))),1)
    def test_only_capacity_setting_changes_and_declares_scope(self):
        old=json.loads(self.base.read_text())
        result=resident.capacity_config(self.root,self.base,32,4096,'b32_headroom087_v1')
        new=json.loads(result.read_text()); declaration=new.pop('engine_capacity_profile')
        self.assertEqual(declaration['version'],'b32_headroom087_v1')
        self.assertEqual(new['engine']['gpu_memory_utilization'],.87)
        new['engine']['gpu_memory_utilization']=.85
        self.assertEqual(new,old)
        self.assertEqual(json.loads(self.base.read_text()),old)
    def test_unsupported_profiles_and_shapes_rejected(self):
        for batch,context,profile in ((1,4096,'b32_headroom087_v1'),(32,16384,'b32_headroom087_v1'),(32,4096,'unknown')):
            with self.subTest(batch=batch,context=context,profile=profile):
                with self.assertRaises(AssertionError):resident.capacity_config(self.root,self.base,batch,context,profile)
    def test_existing_profile_config_cannot_be_replaced(self):
        result=resident.capacity_config(self.root,self.base,32,4096,'b32_headroom087_v1')
        altered=json.loads(result.read_text());altered['generated_tokens']=2;result.write_text(json.dumps(altered))
        with self.assertRaisesRegex(AssertionError,'immutable'):resident.capacity_config(self.root,self.base,32,4096,'b32_headroom087_v1')
    def worker(self,profile='default'):
        worker=SimpleNamespace(root=self.root,py='/CPUfixture/python',script=REPO/'scripts',cuda=Path('/CPUfixture/cuda'),
            uuid='CPUfixture-noGPU',settings={'frozen_source_identity':'CPUfixture'},expected=None,resident_capacity_profile=profile)
        worker.execute=lambda label,command,timeout: {'status':'failed','elapsed_s':0,'command':list(map(str,command))}
        return worker
    def test_profile_reaches_pilot_and_labels_every_failed_arm(self):
        worker=self.worker('b32_headroom087_v1')
        with patch.object(resident,'limitation'):
            rows,process,good=resident.acquire(worker,0,proof=True,pilot=True,batch=32,context=4096,conditioned=True)
        self.assertFalse(good);self.assertEqual(len(rows),3)
        command=process['command'];self.assertIn('--pilot',command);self.assertIn('--external-profiler',command)
        cfg=Path(command[command.index('--config')+1]);data=json.loads(cfg.read_text())
        self.assertEqual(data['warmup_trials'],3);self.assertEqual(data['trials'],3)
        self.assertEqual(data['engine']['gpu_memory_utilization'],.87)
        self.assertEqual(data['decode_conditioning'],{'protocol':'memory_settle_v3','seconds':1.0,'buffer_bytes':256*1024**2,'scope':'conditioned_decode_only'})
        for row in rows:
            self.assertEqual(row['engine_capacity_profile'],'b32_headroom087_v1')
            self.assertTrue(row['repair_route'].endswith('__b32_headroom087_v1'))
            self.assertEqual(row['case_config_sha256'],hashlib.sha256(cfg.read_bytes()).hexdigest())
            self.assertFalse(row['qualified'])
    def test_conditioned_profile_config_cannot_be_overwritten_on_next_acquisition(self):
        worker=self.worker('b32_headroom087_v1')
        with patch.object(resident,'limitation'):
            rows,process,good=resident.acquire(worker,0,proof=True,pilot=True,batch=32,context=4096,conditioned=True)
        cfg=Path(process['command'][process['command'].index('--config')+1]); altered=json.loads(cfg.read_text())
        altered['engine']['gpu_memory_utilization']=.88;cfg.write_text(json.dumps(altered))
        with patch.object(resident,'limitation'),patch.object(worker,'execute') as execute:
            with self.assertRaisesRegex(AssertionError,'immutable conditioned'):
                resident.acquire(worker,1,proof=True,pilot=True,batch=32,context=4096,conditioned=True)
            execute.assert_not_called()
    def test_default_acquisition_keeps_route_and_capacity(self):
        with patch.object(resident,'limitation'):
            rows,process,good=resident.acquire(self.worker(),0,proof=True,pilot=True,batch=32,context=4096,conditioned=True)
        cfg=Path(process['command'][process['command'].index('--config')+1])
        self.assertEqual(json.loads(cfg.read_text())['engine']['gpu_memory_utilization'],.85)
        self.assertTrue(all(r['repair_route']=='resident_eager_memory_settle_v3' and 'engine_capacity_profile' not in r for r in rows))
        self.assertFalse(good)
    def args(self,profile):
        return SimpleNamespace(resident_first=True,resident_batch=32,resident_context=4096,resident_conditioned=True,
            resident_capacity_profile=profile,spare_prefill_first=False,spare_resident_batch=None,reuse_full_context_certificate=[])
    def test_bootstrap_worker_forwarding_and_default_route(self):
        args=self.args('b32_headroom087_v1');flags=priority.resident_flags(args)
        self.assertEqual(flags[flags.index('--resident-capacity-profile')+1],'b32_headroom087_v1')
        with patch.object(resident,'primary',return_value='CPUfixture') as primary:
            self.assertEqual(priority.resident_worker(self.worker(),0,args),'CPUfixture')
            self.assertEqual(primary.call_args.kwargs,{'conditioned':True,'batch':32,'context':4096,'capacity_profile':'b32_headroom087_v1'})
        args=self.args('default');self.assertNotIn('--resident-capacity-profile',priority.resident_flags(args))
        with patch.object(resident,'primary',return_value='CPUfixture') as primary:
            priority.resident_worker(self.worker(),0,args)
            self.assertNotIn('capacity_profile',primary.call_args.kwargs)
    def test_CLI_rejects_wrong_primary_shape_before_any_worker(self):
        for shape in (['--resident-batch','1'],['--resident-batch','32','--resident-context','16384']):
            result=subprocess.run([sys.executable,'-B',str(UNIT/'candidate/h200_priority_campaign.py'),
                '--resident-first','--eager-first','--core-first','--worker','0',
                '--resident-capacity-profile','b32_headroom087_v1',*shape],capture_output=True,text=True)
            self.assertEqual(result.returncode,2)
            self.assertIn('--resident-capacity-profile requires',result.stderr)

if __name__=='__main__':unittest.main(verbosity=2)
