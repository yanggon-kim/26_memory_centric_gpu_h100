"""CPU command/export fixtures. No profiler binary or GPU process is launched."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('profile_pair_candidate',Path(__file__).parent/'candidate/native_finite_pair.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class Profile(unittest.TestCase):
    def test_wraps_child_inside_owned_gpu_supervisor(self):
        session=dict(python='/frozen/python',frozen_source_root='/frozen/source',cuda_home='/cuda')
        command=['/frozen/python','/frozen/source/scripts/h200_session.py','--root','/case','--gpu',
            '--timeout','660','--','/frozen/python','/frozen/source/scripts/native_finite_actor.py',
            '--pair-config','/pair.json','--role','consumer','--gpu-uuid','GPU-a','--output','/case/runs/finite']
        result=module.eager_profile_command(command,session,Path('/case'))
        split=result.index('--')
        self.assertIn('--finite-completion',result[:split])
        self.assertEqual(result[split+1:split+3],['/cuda/bin/nsys','profile'])
        self.assertIn('--capture-range=cudaProfilerApi',result)
        self.assertIn('--capture-range-end=stop',result)
        actor=result.index('/frozen/source/scripts/h200_eager_native_capture.py')
        self.assertEqual(result[actor+1:],command[command.index('/frozen/source/scripts/native_finite_actor.py')+1:])
        self.assertEqual(command[command.index('--')+2],'/frozen/source/scripts/native_finite_actor.py')

    def test_wrong_child_or_delimiter_is_rejected(self):
        session=dict(python='/python',frozen_source_root='/source',cuda_home='/cuda')
        for command in (['/python','supervisor','--gpu','--','/python','wrong.py'],
                        ['/python','supervisor','--gpu','--','/python','/source/scripts/native_finite_actor.py','--']):
            with self.assertRaises(AssertionError):module.eager_profile_command(command,session,Path('/case'))

    def export(self,mode):
        directory=tempfile.TemporaryDirectory();self.addCleanup(directory.cleanup)
        root=Path(directory.name)
        for folder in ('profiles','results','logs'):(root/folder).mkdir()
        (root/'profiles/eager_worker.nsys-rep').write_bytes(b'closed fixture report')
        events=[]
        sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
        def write(path,data):Path(path).write_text(json.dumps(data))
        priority=NS(write=write,sha=sha)
        process=NS(pid=12345,returncode=None)
        def wait(timeout):
            self.assertEqual(timeout,180)
            events.append('wait')
            if mode=='timeout':raise subprocess.TimeoutExpired('fixture export',180)
            process.returncode=1 if mode=='nonzero' else 0
            return process.returncode
        process.wait=wait
        def start(command,**kwargs):
            self.assertTrue(kwargs['start_new_session'])
            self.assertEqual(command[:3],['/cuda/bin/nsys','export','--type=sqlite'])
            path=Path(next(arg.split('=',1)[1] for arg in command if arg.startswith('--output=')))
            connection=sqlite3.connect(path)
            for table in ('CUPTI_ACTIVITY_KIND_KERNEL','NVTX_EVENTS'):
                connection.execute('CREATE TABLE '+table+' (id INTEGER)')
                if mode!='empty':connection.execute('INSERT INTO '+table+' VALUES (1)')
            connection.commit();connection.close()
            events.append('start')
            return process
        def stop(value,**kwargs):
            self.assertIs(value,process);events.append('closed_group')
            process.returncode=process.returncode if process.returncode is not None else -15
            return dict(cleanup_complete=True,remaining_live_pids=[])
        group=NS(members=lambda pid:[],stop=stop)
        def execute():
            with patch.dict(sys.modules,{'h200_priority_campaign':priority,'h200_process_group':group}),patch.object(module.subprocess,'Popen',start):
                return module.export_eager_trace(root,dict(cuda_home='/cuda'),time.time()+250)
        return execute,root,events

    def test_success_exports_nonempty_without_kernel_qualification(self):
        execute,root,events=self.export('success');result=execute()
        self.assertEqual(events,['start','wait','closed_group'])
        self.assertEqual(result['status'],'nonempty_export_external_kernel_review_pending')
        self.assertFalse(result['actual_kernel_placement_qualified'])
        self.assertTrue(result['cleanup']['cleanup_complete'])
        self.assertEqual(result['log_sha256'],hashlib.sha256(b'').hexdigest())

    def test_empty_capture_is_failure_with_closed_group(self):
        execute,root,events=self.export('empty')
        with self.assertRaisesRegex(AssertionError,'empty CUDA/NVTX'):execute()
        self.assertEqual(events[-1],'closed_group')
        receipt=json.loads((root/'results/eager_worker_export.json').read_text())
        self.assertEqual(receipt['status'],'partial_or_failed')

    def test_timeout_closes_group_and_retains_receipt(self):
        execute,root,events=self.export('timeout')
        with self.assertRaises(subprocess.TimeoutExpired):execute()
        receipt=json.loads((root/'results/eager_worker_export.json').read_text())
        self.assertEqual(receipt['status'],'partial_or_failed')
        self.assertTrue(receipt['cleanup']['cleanup_complete'])
        self.assertEqual(events[-1],'closed_group')

    def test_nonzero_export_fails_even_with_nonempty_database(self):
        execute,root,events=self.export('nonzero')
        with self.assertRaisesRegex(AssertionError,'Nsight CPU export failed'):execute()
        self.assertEqual(events[-1],'closed_group')


if __name__=='__main__':unittest.main()
