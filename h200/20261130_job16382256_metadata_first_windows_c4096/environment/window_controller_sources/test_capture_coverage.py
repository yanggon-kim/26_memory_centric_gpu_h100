"""Coverage orchestration CPU stubs; not actual GPU/trace validation."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import time
import unittest
from unittest.mock import patch
import capture_coverage as capture


class Coordinator(unittest.TestCase):
    def execute(self,reject=False):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root=base/'case';root.mkdir();old=base/'pilot';(old/'results').mkdir(parents=True)
            (old/'results/worker_outcome.json').write_text('{}');(old/'session.json').write_text('{}')
            ref=old/'reference.json';hf=old/'HF.json';ref.write_text('{}');hf.write_text('{}')
            for name in ('environment','results','logs','analysis','configs','runs','profiles'):(root/name).mkdir()
            (root/'analysis/report.md').write_text('CPU workflow fixture only\n')
            commands=[];signature={'context':4096,'CPU_stub':True}
            monitor=root/'results/monitor.jsonl';monitor.write_text(json.dumps(dict(pids=[1234]))+'\n')
            class Fake:
                uuid='synthetic';py='not-executed';script=Path('/not-executed');cuda=Path('/not-executed')
                settings=dict(slurm_job_id='synthetic',frozen_source_identity='synthetic')
                def execute(self,label,command,gpu=True,timeout=0):
                    commands.append(list(map(str,command)))
                    if gpu:
                        prefix=root/'profiles'/label;prefix.with_suffix('.nsys-rep').write_bytes(b'CPU fixture only')
                        output=root/'runs'/label;output.mkdir()
                        (output/'run.json').write_text(json.dumps(dict(cases=[dict(trials=[dict(window_profile_annotations=dict(span_prefix='exact_window_span/',record_prefix='exact_window_record/'))])])) )
                        return dict(status='complete',monitor=dict(failure=None,source=str(monitor)))
                    database=Path(next(str(x).split('=',1)[1] for x in command if str(x).startswith('--output=')))
                    database.write_bytes(b'CPU stub; not actual SQLite')
                    return dict(status='complete',exit_code=0,log='logs/export.log',log_sha256='stub')
            worker=Fake();worker.root=root
            def config(*a):
                p=root/'configs/base.json';p.write_text('{}');return p
            def extracted(root,label,*a,**k):
                self.assertTrue(k['profile']);self.assertEqual(k['trials'],3)
                return dict(signature=signature,actor_pid=1234,run=str(root/'runs'/label/'run.json'),input_sha256={})
            args=NS(root=root,session=root/'session.json',pilot_root=old,context=4096)
            prior=dict(reference=dict(run=str(ref),HF=str(hf)),pilot_rows=[])
            error=None
            with patch.object(capture,'prepare',return_value=(worker,time.time()+100000)),patch.object(capture,'sha',return_value='stub'),patch.object(capture,'config',side_effect=config),patch.object(capture,'pilot_inputs',return_value=(prior,[[1]*64],signature)),patch.object(capture,'read_capture',side_effect=extracted),patch.object(capture,'structural_read',return_value=dict(kernel_event_structure_verified=not reject)),patch.object(capture,'publish'),patch.object(capture,'limitation'),patch.object(capture,'finish') as finish:
                try:capture.main(args)
                except BaseException as exc:error=exc
                finish.assert_called_once()
            result=json.loads((root/'results/worker_outcome.json').read_text())
            structures=list((root/'results').glob('*_structure.json'))
            return result,commands,structures,error
    def test_three_profile_routes_are_exported_before_any_certificate(self):
        result,commands,structures,error=self.execute();self.assertIsNone(error)
        self.assertEqual(len(commands),6);self.assertEqual(len(structures),3)
        self.assertEqual(set(result['routes']),{'control','wall_control','event_treatment'})
        self.assertEqual(result['status'],'three_window_event_stream_coverage_verified')
        self.assertIsNone(result['physical_bandwidth_GB_s']);self.assertFalse(result['clean_timing_qualified'])
        profiles=[c for c in commands if 'profile' in c]
        self.assertTrue(all('--window-proof-ranges' in c and '--capture-range-end=stop' in c for c in profiles))
    def test_structural_rejection_is_saved_and_stops_after_first_route(self):
        result,commands,structures,error=self.execute(True);self.assertIsInstance(error,AssertionError)
        self.assertEqual(len(commands),2);self.assertEqual(len(structures),1)
        self.assertEqual(result['status'],'failed_or_partial_coverage')
        self.assertFalse(result['actual_supervised_GPU_capture_verified'])


if __name__=='__main__':unittest.main(verbosity=2)
