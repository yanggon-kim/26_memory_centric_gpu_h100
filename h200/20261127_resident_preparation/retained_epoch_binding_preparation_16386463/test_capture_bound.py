"""CPU coordinator lifecycle fixtures; no actual GPU, freezer or Slurm query."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import capture_bound as controller
import h200_priority_campaign as campaign


def inventory():
    return dict(target_uuid='GPU-fixture',selected_cuda=dict(uuid='GPU-fixture',name='NVIDIA H200',sm_count=132,capability=[9,0],cuda_runtime='13.0'),packages=dict(torch='2.11.0+cu130',vllm='0.22.1',transformers='4.57.6'))

def session():return dict(frozen_source_identity=controller.EXPECTED,gpu_uuid='GPU-fixture',python='CPU-not-executed')
def process():return dict(status='complete',source_freeze_identity=controller.EXPECTED,monitor=dict(failure=None))

class Smoke(unittest.TestCase):
    def test_actual_smoke_has_no_reference_or_timing_promotion(self):
        result=controller.smoke_gate(session(),process(),inventory(),dict(passed=True,monitor_stopped=True))
        self.assertFalse(result['reference_reuse_qualified']);self.assertFalse(result['timing_qualified'])
    def test_bad_source_device_runtime_isolation_or_thermal_rejected(self):
        for kind in ('source','uuid','runtime','clock','incomplete'):
            s,p,i,t=session(),process(),inventory(),dict(passed=True,monitor_stopped=True)
            if kind=='source':p['source_freeze_identity']='different'
            elif kind=='uuid':i['selected_cuda']['uuid']='foreign'
            elif kind=='runtime':i['packages']['torch']='different'
            elif kind=='clock':t['passed']=False
            elif kind=='incomplete':p['status']='failed'
            with self.subTest(kind=kind):
                with self.assertRaises(AssertionError):controller.smoke_gate(s,p,i,t)

class Lifecycle(unittest.TestCase):
    def run_case(self,bad_smoke=False,bad_close=False,sealed_publish_error=False):
        events=[]
        with tempfile.TemporaryDirectory(prefix='.CPU_binding_',dir=controller.PREP) as folder:
            root=Path(folder)/'case'
            def bind(args):
                events.append('bind');(args.root/'results').mkdir(parents=True);(args.root/'environment').mkdir();(args.root/'analysis').mkdir()
                (args.root/'analysis/report.md').write_text('CPUfixture')
                (args.root/'session.json').write_text(json.dumps(session()))
                scripts=args.root/'frozen/scripts';scripts.mkdir(parents=True)
                for name in ('h200_host_cc.sh','h200_host_cxx.sh'):(scripts/name).write_text('CPUfixture')
            class Worker:
                def __init__(self,root,source):self.root=root;self.script=root/'frozen/scripts';self.py='CPU-not-executed';self.uuid='GPU-fixture'
                def execute(self,*args,**kwargs):
                    events.append('supervised_smoke');(self.root/'environment/inventory.json').write_text(json.dumps(inventory()))
                    p=process()
                    if bad_smoke:p['monitor']['failure']='fixture foreign process'
                    return p
            class Guard:
                blocked=None
                def __init__(self,*args):pass
                def start(self):events.append('thermal_start')
                def close(self):
                    events.append('thermal_closed')
                    if bad_close:raise RuntimeError('fixture live writer')
            def finish(root,message):
                events.append('seal_binding' if root.name=='binding' else 'seal_parent')
                (root/'results/archive_transfer_fixture.json').write_text(json.dumps(dict(status='archive_transfer_verified')))
                if sealed_publish_error and root.name=='binding':raise RuntimeError('fixture receipt publication failed after seal')
            class Child:
                returncode=0
                def __init__(self,command,**kwargs):
                    events.append('child_start');target=Path(command[command.index('--root')+1]);(target/'results').mkdir(parents=True)
                    (target/'results/worker_outcome.json').write_text(json.dumps(dict(status='CPUfixture_not_science')))
                    (target/'results/archive_transfer_fixture.json').write_text(json.dumps(dict(status='archive_transfer_verified')))
                def wait(self):events.append('wait_same_child');return 0
                def poll(self):return 0
            args=NS(root=root,source_session=root/'unused',epoch=root/'unused_epoch',retained_root=root/'unused_reference')
            with patch.object(controller,'bind',bind),patch.object(campaign,'Worker',Worker),patch.object(controller,'Guard',Guard),patch.object(controller,'finish',side_effect=finish),patch.object(controller,'limitation'),patch.object(controller.subprocess,'Popen',Child):
                error=None
                try:controller.main(args)
                except BaseException as exc:error=exc
            outcome=json.loads((root/'results/worker_outcome.json').read_text());outcome['CPU_fixture_archive_deferred']=(root/'results/archive_deferred.json').exists()
            self.assertFalse((root/'binding/results/binding_failure.json').exists(),'never write into potentially sealed binding')
            return events,outcome,error
    def test_smoke_seals_before_child_and_parent_waits_for_publication(self):
        events,outcome,error=self.run_case();self.assertIsNone(error)
        self.assertEqual(events,['bind','thermal_start','supervised_smoke','thermal_closed','seal_binding','child_start','wait_same_child','seal_parent'])
        self.assertEqual(outcome['status'],'child_terminal');self.assertFalse(outcome['GPU_reference_or_timing_qualified'])
    def test_live_writer_prevents_parent_archive(self):
        events,outcome,error=self.run_case(bad_close=True);self.assertIsInstance(error,RuntimeError)
        self.assertNotIn('seal_parent',events);self.assertNotIn('child_start',events)
        self.assertTrue(outcome['CPU_fixture_archive_deferred'])
    def test_failed_receipt_publication_never_rewrites_sealed_child(self):
        events,outcome,error=self.run_case(sealed_publish_error=True);self.assertIsInstance(error,RuntimeError)
        self.assertNotIn('child_start',events);self.assertIn('seal_parent',events)
    def test_failed_smoke_stops_without_launch_or_retry(self):
        events,outcome,error=self.run_case(True);self.assertIsInstance(error,AssertionError)
        self.assertNotIn('child_start',events);self.assertEqual(outcome['status'],'failed_or_partial');self.assertEqual(events.count('supervised_smoke'),1)

if __name__=='__main__':unittest.main()
