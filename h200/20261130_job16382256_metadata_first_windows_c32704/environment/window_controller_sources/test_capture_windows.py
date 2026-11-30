"""CPU orchestration stubs only; no numerical or GPU acceptance."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import time
import unittest
from unittest.mock import patch
import capture_windows as capture
from window_budget import case_bound


class Budget(unittest.TestCase):
    def data(self):return {'cases':[dict(generated_tokens=64,warmup_output_ids=[[],[],[]],trials=[dict(wall_start_unix_ns=i*3000000000,wall_ms=50) for i in range(3)])]}
    def test_extra_trials_use_intertrial_cycles_and_keep_startup_once(self):
        result=case_bound(100,self.data())
        self.assertEqual(result['estimated_process_s'],205.5)
        self.assertTrue(result['all_original_pilot_cost_retained'])
    def test_bad_clock_order_or_wrong_length_refused(self):
        for mode in ('order','length'):
            d=self.data()
            if mode=='order':d['cases'][0]['trials'][1]['wall_start_unix_ns']=0
            else:d['cases'][0]['generated_tokens']=2048
            with self.assertRaises(AssertionError):case_bound(100,d)


class Controller(unittest.TestCase):
    def execute(self,mode='pilot',bad_clock=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('environment','results','logs','analysis','configs','runs','profiles'):(root/name).mkdir()
            (root/'analysis/report.md').write_text('CPU stub only\n')
            commands=[];settings=dict(slurm_job_id='synthetic',gpu_uuid='synthetic',frozen_source_identity='synthetic')
            class Fake:
                uuid='synthetic';py='not-executed';script=Path('/not-executed');settings={}
                def case(self,*a,**k):
                    p=root/'runs/reference/run.json';p.parent.mkdir();p.write_text(json.dumps(dict(cases=[dict(trials=[dict(output_ids=[list(range(64))])])])) )
                    return dict(qualified=True,run=str(p))
                def reference(self,*a):return True
                def execute(self,label,command,timeout):
                    commands.append(list(map(str,command)))
                    target=Path(command[command.index('--output')+1]);target.mkdir()
                    (target/'run.json').write_text(json.dumps(Budget().data()))
                    return dict(status='complete',monitor=dict(failure=None),elapsed_s=100)
            worker=Fake();worker.root=root;worker.settings=settings
            def config(*a):
                p=root/'configs/base.json';p.write_text('{}');return p
            def read_capture(root,label,condition,acquisition,expected,session,trials):
                return dict(condition=condition,acquisition=acquisition,signature=dict(CPU_stub=True),
                    whole_clock=dict(passed=not bad_clock),window_clocks={},run=str(root/'runs'/label/'run.json'),run_sha256='stub')
            args=NS(root=root,session=root/'session.json',mode=mode,context=4096,pilot_root=None,coverage_review=None)
            error=None
            with patch.object(capture,'prepare',return_value=(worker,time.time()+100000)),patch.object(capture,'sha',return_value='stub'),patch.object(capture,'config',side_effect=config),patch.object(capture,'read_capture',side_effect=read_capture),patch.object(capture,'publish'),patch.object(capture,'limitation'),patch.object(capture,'finish') as finish:
                try:capture.main(args)
                except BaseException as exc:error=exc
                finish.assert_called_once()
            return json.loads((root/'results/worker_outcome.json').read_text()),commands,error
    def test_four_pilot_routes_are_separate_and_wall_route_has_exact_flags(self):
        outcome,commands,error=self.execute();self.assertIsNone(error)
        self.assertEqual(outcome['status'],'pilot_captured_source_output_clocks_passed')
        self.assertEqual(len(outcome['pilot_rows']),4);self.assertEqual(outcome['rows'],[])
        self.assertFalse(outcome['comparison_qualified'])
        self.assertEqual(sum('--window-endpoints' in c for c in commands),2)
        self.assertEqual(sum('--window-wall-control' in c for c in commands),1)
    def test_comparison_without_actual_pilot_coverage_is_refused_before_GPU_producer(self):
        outcome,commands,error=self.execute('comparison');self.assertIsInstance(error,AssertionError)
        self.assertEqual(commands,[]);self.assertEqual(outcome['status'],'failed_or_partial')
    def test_first_clock_failure_is_saved_and_stops_favorable_resampling(self):
        outcome,commands,error=self.execute(bad_clock=True);self.assertIsInstance(error,AssertionError)
        self.assertEqual(len(commands),1);self.assertEqual(len(outcome['pilot_rows']),1)
        self.assertEqual(outcome['status'],'failed_or_partial')


if __name__=='__main__':unittest.main(verbosity=2)
