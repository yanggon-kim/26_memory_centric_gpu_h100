"""CPU integration of an unapplied replay parser patch; no GPU imports/calls."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from shoreline_evidence import qualify_replays


class ReplayBinding(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);(self.root/'scripts').mkdir()
        pins=json.loads((PREP/'results/counter_replay_SM_binding_candidate_pins.json').read_text())
        self.canonical=REPO/pins['canonical_file'];self.before=self.canonical.read_bytes()
        self.assertEqual(hashlib.sha256(self.before).hexdigest(),pins['canonical_sha256'])
        target=self.root/pins['canonical_file'];target.write_bytes(self.before)
        self.patch_file=PREP/'counter_replay_SM_binding.patch'
        self.assertEqual(hashlib.sha256(self.patch_file.read_bytes()).hexdigest(),pins['patch_sha256'])
        for args in (['--check'],[]):
            subprocess.run(['git','--no-optional-locks','apply',*args,str(self.patch_file)],cwd=self.root,check=True,capture_output=True)
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(),pins['prepared_patched_sha256'])
        self.main=runpy.run_path(str(target),run_name='CPU_candidate')['main']
        self.calls=[];self.output=self.root/'output'

    def tearDown(self):self.assertEqual(self.canonical.read_bytes(),self.before)

    def invoke(self,extra=(),failure=False):
        def driver(a):
            self.calls.append(a)
            if failure:
                (a.output/'partial.json').write_text('{"CPU_fixture":true}')
                raise RuntimeError('CPU fixture preserves failure')
        def dump(path,value):Path(path).write_text(json.dumps(value))
        modules={'software_decode_experiments':types.SimpleNamespace(dump=dump),
            'shoreline_decode':types.SimpleNamespace(main=driver),
            'shoreline_restricted_decode':types.SimpleNamespace(main=driver)}
        argv=['CPU_candidate','--config','unused_CPU_fixture.json','--gpu-uuid','GPU-CPU-fixture',
            '--output',str(self.output),'--external-profiler',*extra]
        with patch.dict(sys.modules,modules),patch.object(sys,'argv',argv):self.main()

    def test_full_default_route_and_serial_pass_publications(self):
        self.invoke();self.invoke()
        self.assertEqual(len(self.calls),2)
        for i,a in enumerate(self.calls):
            self.assertIsNone(a.fraction);self.assertFalse(a.force_green);self.assertFalse(a.rebind_step)
            self.assertEqual(a.rounding,'ceil')
            p=json.loads((self.output/f'pass{i:03d}.json').read_text())
            self.assertEqual(p['status'],'complete');self.assertEqual(p['output'],str(a.output))

    def test_restricted_binding_and_actual_rounding_arguments_reach_driver(self):
        self.invoke(['--fraction','.6','--force-green','--rebind-step','--rounding','nearest'])
        a=self.calls[0]
        self.assertEqual(a.fraction,.6);self.assertTrue(a.force_green);self.assertTrue(a.rebind_step)
        self.assertEqual(a.rounding,'nearest');self.assertTrue(a.external_profiler)

    def test_driver_failure_retains_partial_output_and_failed_publication(self):
        with self.assertRaisesRegex(RuntimeError,'preserves failure'):self.invoke(['--fraction','.3','--rebind-step'],failure=True)
        p=json.loads((self.output/'pass000.json').read_text())
        self.assertEqual(p['status'],'failed');self.assertEqual(p['error_type'],'RuntimeError')
        self.assertTrue((self.output/'pass000/partial.json').is_file())

    def test_exit_zero_publication_does_not_override_numerical_replay_gate(self):
        self.invoke(['--fraction','.85','--rebind-step','--rounding','nearest'])
        self.assertEqual(json.loads((self.output/'pass000.json').read_text())['status'],'complete')
        checked=qualify_replays(self.output,{},self.root)
        self.assertFalse(checked['passed']);self.assertFalse(checked['passes'][0]['passed'])


if __name__=='__main__':unittest.main()
