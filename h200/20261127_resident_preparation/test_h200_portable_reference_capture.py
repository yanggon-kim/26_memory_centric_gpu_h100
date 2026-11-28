"""CPU toy-worker orchestration tests, never GPU/reference qualification."""
import datetime as dt
import json
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import h200_portable_reference_capture as module
from h200_portable_serving_trace import make_trace


class Worker:
    def __init__(self,root,script,session,fail=None):
        self.root=root;self.script=script;self.settings=session;self.uuid=session['gpu_uuid']
        self.py='CPU-fixture-python';self.calls=[];self.fail=fail
    def execute(self,label,command,**kwargs):
        self.calls.append((label,command,kwargs))
        if self.fail=='timeout':return {'status':'timeout'}
        output=Path(command[command.index('--output')+1])
        if '--source-run' in command:output.write_text('{}')
        else:
            count=int(command[command.index('--generated-tokens')+1]);ids=[[7]*count]
            data={'status':'complete','cases':[{'warmup_output_ids':[ids]*3,'output_digests_identical':True,
                'trials':[{'output_ids':ids,'prefill_barrier':{'passed':True},'decode_iterations':count-1} for _ in range(3)],'generated_tokens':count}]}
            if self.fail=='incomplete':data['status']='running'
            output.mkdir(parents=True);(output/'run.json').write_text(json.dumps(data))
        return {'status':'complete'}


class Capture(unittest.TestCase):
    def fixture(self,folder,fail=None):
        package=Path(folder);root=package/'h200/case';script=package/'frozen/scripts'
        for name in ('results','configs','runs','analysis'):(root/name).mkdir(parents=True)
        script.mkdir(parents=True);(package/'scripts').mkdir()
        for name in module.REQUIRED:
            content=Path(module.__file__).read_text() if name==Path(module.__file__).name else '# CPU fixture\n'
            (script/name).write_text(content);(package/'scripts'/name).write_text(content)
        session={'slurm_job_id':'42','expected_hostname':socket.gethostname(),'gpu_uuid':'GPU-CPU-fixture',
            'frozen_source_root':str(script.parent),'launch_cutoff':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=1)).isoformat()}
        (root/'session.json').write_text(json.dumps(session))
        trace=make_trace('lo4096','poisson',1.,30,102,'development');tracepath=package/'trace.json';tracepath.write_text(json.dumps(trace));request=max(trace['requests'],key=lambda q:q['max_tokens'])
        template={'model_id':trace['model']['id'],'model_revision':trace['model']['revision'],'model_path':'CPU-fixture',
            'precision':'BF16','seed':20261013,'engine':{'max_model_len':8192}}
        return package,Worker(root,script,session,fail),template,tracepath,request['id']

    def run_case(self,folder,fail=None,short=False,reader_failure=False):
        package,worker,template,tracepath,rid=self.fixture(folder,fail)
        cutoff=dt.datetime.now(dt.timezone.utc).timestamp()+(1 if short else 300)
        with patch.object(module,'PACKAGE',package),patch.dict(os.environ,SLURM_JOB_ID='42'),patch.object(
                module,'limitation') as limited,patch.object(module,'read_reference') as reader:
            reader.return_value={'full_output_contract_passed':True,'classification':'CPU fixture only'}
            if reader_failure:reader.side_effect=AssertionError('wrong final token')
            result=module.capture_one(worker,template,tracepath,rid,60,60,cutoff)
            return result,worker,limited.call_count,reader.call_count

    def test_short_budget_never_invokes_source_or_HF(self):
        with tempfile.TemporaryDirectory() as folder:
            result,worker,limited,reads=self.run_case(folder,short=True)
            self.assertFalse(result['GPU_controller_invoked']);self.assertFalse(worker.calls)
            self.assertFalse(result['reference_qualified']);self.assertEqual((limited,reads),(1,0))

    def test_timeout_or_incomplete_source_never_runs_HF(self):
        for failure in ('timeout','incomplete'):
            with tempfile.TemporaryDirectory() as folder:
                result,worker,limited,reads=self.run_case(folder,fail=failure)
                self.assertEqual(len(worker.calls),1);self.assertFalse(result['reference_qualified'])
                self.assertEqual((limited,reads),(1,0))

    def test_actual_full_count_reaches_source_and_independent_reader_is_required(self):
        with tempfile.TemporaryDirectory() as folder:
            result,worker,limited,reads=self.run_case(folder)
            self.assertEqual(len(worker.calls),2);cmd=worker.calls[0][1]
            self.assertEqual(cmd[cmd.index('--generated-tokens')+1],'5073')
            self.assertTrue(result['reference_qualified']);self.assertEqual((limited,reads),(0,1))
            self.assertFalse(result['performance_qualified']);self.assertFalse(result['serving_qualified'])

    def test_zero_exit_cannot_override_failed_full_reference_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            result,worker,limited,reads=self.run_case(folder,reader_failure=True)
            self.assertEqual(len(worker.calls),2);self.assertFalse(result['reference_qualified'])
            self.assertEqual((limited,reads),(1,1));self.assertIn('wrong final token',result['error'])

    def test_foreign_job_or_unpromoted_source_rejected_before_root_writes(self):
        for mismatch in ('job','source'):
            with tempfile.TemporaryDirectory() as folder:
                package,worker,template,path,rid=self.fixture(folder)
                if mismatch=='source':(package/'scripts'/module.REQUIRED[0]).write_text('# changed\n')
                with patch.object(module,'PACKAGE',package),patch.dict(os.environ,SLURM_JOB_ID='43' if mismatch=='job' else '42'):
                    with self.assertRaises(AssertionError):module.capture_one(worker,template,path,rid,60,60,9999999999)
                self.assertFalse(worker.calls);self.assertEqual(list((worker.root/'results').iterdir()),[])


if __name__=='__main__':unittest.main()
