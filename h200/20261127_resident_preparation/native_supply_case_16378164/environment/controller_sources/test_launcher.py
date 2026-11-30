import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch
import allocation_entrypoint as entry
import capture_longoutput as capture
from retained_reference import original,resumed_rows,load,REPO

OLD=REPO/'h200/20261127_resident_preparation/longoutput2048_case_16374593'


class Launcher(unittest.TestCase):
    def test_resume_rechecks_actual_two_acquisitions(self):
        reference=original(OLD);session=load(OLD/'session.json')
        prior=load(OLD/'results/worker_outcome.json');review=load(OLD/'results/partial_CPU_review.json')
        self.assertEqual(len(resumed_rows(reference,session,prior,review)),2)
        for mode in ('uuid','timings'):
            changed=copy.deepcopy(prior);s=copy.deepcopy(session)
            if mode=='uuid':s['gpu_uuid']='other'
            else:changed['rows'][0]['step_ms'][0]+=1
            with self.assertRaises(AssertionError):resumed_rows(reference,s,changed,review)

    def test_prefers_old_uuid_only_if_allocated(self):
        with tempfile.TemporaryDirectory() as tmp:
            core=Path(tmp)
            for role,uuid in [('producer','old'),('consumer','new')]:
                path=core/'model'/role;path.mkdir(parents=True)
                (path/'session.json').write_text(json.dumps(dict(gpu_uuid=uuid,frozen_source_identity='source')))
            self.assertEqual(entry.assignments(core,'old')[0].name,'producer')
            self.assertEqual(entry.assignments(core,'absent')[0].name,'consumer')

    def run_controller(self,reference_only,fresh=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ('results','analysis','configs','runs'):(root/name).mkdir()
            (root/'analysis/report.md').write_text('CPU stub test only\n')
            session=load(OLD/'session.json');clock=load(OLD/'results/P4b_eager2048_pilot.json')['clock']
            if fresh:session['gpu_uuid']='CPU-test-new-GPU'
            class Fake:
                settings=session;uuid=session['gpu_uuid'];py='not-executed';script=Path('/not-executed')
                hs=SimpleNamespace(verify_allocation=lambda:dict(effective_launch_cutoff_unix_s=time.time()+10000))
                def execute(self,label,command,timeout):
                    if label=='inventory':return dict(status='complete')
                    data=load(OLD/('runs/P4b_eager2048_a0/run.json' if '_a' in label else 'runs/P4b_eager2048_pilot/run.json'))
                    data['hardware']['uuid']=session['gpu_uuid']
                    output=root/'runs'/label;output.mkdir()
                    (output/'run.json').write_text(json.dumps(data))
                    return dict(status='complete',monitor=dict(failure=None,source='not-executed'),source_freeze_identity=session['frozen_source_identity'],elapsed_s=1)
            worker=Fake();worker.root=root
            config=root/'configs/base.json';config.write_text(json.dumps(load(OLD/'runs/P4b_eager2048_pilot/run.json')['config']))
            args=SimpleNamespace(root=root,session=OLD/'session.json',generated_tokens=2048,retained_root=OLD,reference_only=reference_only)
            with patch.object(capture,'prepare',return_value=(worker,time.time()+10000)),patch.object(capture,'config',return_value=config),patch.object(capture,'clock_qualification',return_value=clock),patch.object(capture,'publish'),patch.object(capture,'finish') as finish,patch.object(capture,'hierarchical_interval',return_value={'CPU_stub':True}):
                capture.main(args)
                finish.assert_called_once()
            result=load(root/'results/worker_outcome.json')
            self.assertEqual(result['status'],'full_length_reference_captured' if reference_only else 'complete_pending_independent_review')
            self.assertEqual(result['qualified_timing_baseline'],not reference_only)
            if not reference_only:
                self.assertEqual([r['acquisition'] for r in result['rows']],[0,1,2])
                self.assertEqual('resumed_same_device_cohort' in result,not fresh)

    def test_reference_only_closes_without_claiming_three_acquisitions(self):self.run_controller(True)
    def test_resumed_controller_collects_only_missing_acquisition(self):self.run_controller(False)
    def test_different_gpu_collects_fresh_three_acquisitions(self):self.run_controller(False,True)


if __name__=='__main__':unittest.main(verbosity=2)
