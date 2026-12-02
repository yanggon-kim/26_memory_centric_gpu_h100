"""CPU pipeline contracts: admission and first-failure preservation only."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import window_pipeline as flow

class Pipeline(unittest.TestCase):
    def run_case(self,available=10000,fail=None):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);root=base/'pipeline';session=base/'session.json'
            session.write_text(json.dumps(dict(launch_cutoff="2099-01-01T00:00:00+00:00",python='CPU-not-executed')))
            called=[]
            class Child:
                def __init__(self,command,**kwargs):
                    script=Path(command[2]).name;target=Path(command[command.index('--root')+1]);name=target.name.rsplit('_',1)[1]
                    called.append(name);(target/'results').mkdir(parents=True)
                    status=dict(pilot='pilot_captured_source_output_clocks_passed',coverage='three_window_event_stream_coverage_verified',comparison='comparison_reviewed')[name]
                    outcome=dict(status=status,thermal_qualification=dict(passed=name!=fail),candidate_intrusion_gate_passed=True,pilot_rows=[])
                    if name=='pilot':outcome['pilot_rows']=[dict(producer_elapsed_s=100,run=str(session))]*4
                    (target/'results/worker_outcome.json').write_text(json.dumps(outcome))
                    (target/'results/archive_transfer_fixture.json').write_text(json.dumps(dict(status='archive_transfer_verified')))
                    self.returncode=0
                def wait(self):return 0
                def poll(self):return self.returncode
            with patch.object(flow.subprocess,'Popen',Child),patch.object(flow,'finish') as finish,patch.object(flow,'limitation'),patch.object(flow.time,'time',return_value=4070908800-available),patch.object(flow,'case_bound',return_value=dict(estimated_process_s=100)):
                error=None
                try:flow.main(NS(root=root,session=session,context=4096))
                except BaseException as exc:error=exc
                finish.assert_called_once()
            return called,json.loads((root/'results/worker_outcome.json').read_text()),error

    def test_complete_pipeline_requires_all_three_stages(self):
        called,outcome,error=self.run_case();self.assertIsNone(error)
        self.assertEqual(called,['pilot','coverage','comparison']);self.assertTrue(outcome['comparison_qualified'])
    def test_first_thermal_rejection_stops_without_retry(self):
        called,outcome,error=self.run_case(fail='pilot');self.assertIsInstance(error,AssertionError)
        self.assertEqual(called,['pilot']);self.assertFalse(outcome['comparison_qualified'])
    def test_coverage_rejection_prevents_comparison(self):
        called,outcome,error=self.run_case(fail='coverage');self.assertIsInstance(error,AssertionError)
        self.assertEqual(called,['pilot','coverage']);self.assertFalse(outcome['comparison_qualified'])
    def test_insufficient_initial_budget_defers(self):
        called,outcome,error=self.run_case(available=2000);self.assertIsNone(error)
        self.assertEqual(called,[]);self.assertEqual(outcome['status'],'pilot_budget_deferred')

if __name__=='__main__':unittest.main()
