"""CPU-only terminal, exact source/process and real archive rejection checks."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock,patch

import read_common as reader
sys.path.insert(0,str(reader.REPO/'scripts'))

class Provenance(unittest.TestCase):
    def test_parent_and_every_step_must_be_terminal(self):
        job=reader.JOB
        good='\n'.join(j+'|COMPLETED|0:0' for j in [job,job+'.batch',job+'.extern',job+'.0'])
        self.assertEqual(len(reader.terminal(good)),4)
        for bad in [good.replace('COMPLETED','RUNNING',1),good.replace(job+'.extern|COMPLETED|0:0',''),good+'\n'+job+'.1|RUNNING|0:0']:
            with self.assertRaises(AssertionError):reader.terminal(bad)
    def test_pending_or_query_timeout_precedes_any_run_reads(self):
        root=Mock();root.resolve.side_effect=RuntimeError('run input touched')
        with patch.object(reader.subprocess,'check_output',return_value=reader.JOB+'|PENDING|0:0\n'):
            with self.assertRaises(AssertionError):reader.begin(root,'model_clock')
        root.resolve.assert_not_called()
        with patch.object(reader.subprocess,'check_output',side_effect=reader.subprocess.TimeoutExpired('sacct',25)):
            with self.assertRaises(reader.subprocess.TimeoutExpired):reader.begin(root,'model_clock')
        root.resolve.assert_not_called()
    def test_declared_source_map_is_exact_and_identity_is_not_a_label(self):
        d=reader.load(reader.DECLARATION)
        self.assertEqual(len(reader.source_contract(d,d['numerical_files'])),333)
        files=dict(d['numerical_files']);files['scripts/foreign.py']='0'*64
        with self.assertRaises(AssertionError):reader.source_contract(d,files)
        for mutate in [lambda x:x.update(numerical_identity='wrong'),lambda x:x['orchestration_files'].pop(next(iter(x['orchestration_files'])))]:
            broken=copy.deepcopy(d);mutate(broken)
            with self.assertRaises(AssertionError):reader.source_contract(broken,d['numerical_files'])
    def process_fixture(self,root):
        def write(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
        entry='h200_model_prefill_clock.py';files={}
        for name in (entry,'h200_session.py','h200_startup_diagnostic.py'):
            text=('# Synthetic CPU fixture: '+name+'\n').encode()
            import hashlib
            digest=hashlib.sha256(text).hexdigest();files['scripts/'+name]=digest
            p=root/'environment/source_snapshots'/(digest+'.py');p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(text)
        session=dict(python='/CPUfixture/python',frozen_source_root='/CPUfixture/frozen',gpu_uuid='GPU-fixture',
            expected_hostname='CPUfixture',frozen_source_identity=reader.NUM)
        label='fixture';log=root/'logs/fixture.log';log.parent.mkdir();log.write_text('Synthetic CPU process fixture only\n')
        monitor=root/'results/monitors/fixture.jsonl';monitor.parent.mkdir(parents=True);monitor.write_text(json.dumps(dict(pids=[100],gpu_uuid='GPU-fixture',owned_ancestry={'100':True}))+'\n')
        cmd=[session['python'],session['frozen_source_root']+'/scripts/h200_startup_diagnostic.py','--entry',entry,'--','--gpu-uuid','GPU-fixture','--output',str(root/'runs/fixture')]
        process=dict(status='complete',exit_code=0,pid=100,source_freeze_identity=reader.NUM,
            actual_loaded_supervisor_source_sha256=files['scripts/h200_session.py'],script_sha256={Path(n).name:d for n,d in files.items()},
            allocation_verification=dict(job_id=reader.JOB,hostname='CPUfixture',state='RUNNING',effective_launch_cutoff_unix_s=1000),
            command=cmd,monitor=dict(source=str(monitor),failure=None),log_sha256=reader.sha(log))
        path=root/'results/processes/fixture.json';write(path,process)
        write(root/'results/idle_checks/fixture.json',dict(passed=True,required_idle_s=10))
        return dict(root=root,session=session,files=files,admission={'cutoff_unix_s':1000}),path,process,entry
    def test_actual_process_reader_requires_loaded_supervisor_all_sources_and_owned_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            ctx,path,data,entry=self.process_fixture(Path(temp))
            proc,proof=reader.process(ctx,'fixture',entry,data['command'])
            self.assertEqual(proc['pid'],100);self.assertIn('entry_snapshot',proof)
            for change in [lambda d:d.update(actual_loaded_supervisor_source_sha256='wrong'),
                           lambda d:d['command'].__setitem__(d['command'].index('--entry')+1,'controlled_vllm_experiments.py'),
                           lambda d:d['command'].__setitem__(1,'/foreign/h200_startup_diagnostic.py'),
                           lambda d:d['script_sha256'].pop('h200_session.py'),
                           lambda d:d['allocation_verification'].update(job_id='foreign'),
                           lambda d:d['allocation_verification'].update(hostname='foreign'),
                           lambda d:d.update(command=d['command']+['--external-profiler'])]:
                bad=copy.deepcopy(data);change(bad);path.write_text(json.dumps(bad))
                with self.assertRaises(AssertionError):reader.process(ctx,'fixture',entry,data['command'])
            path.write_text(json.dumps(data))
            Path(data['monitor']['source']).write_text(json.dumps(dict(pids=[100],gpu_uuid='GPU-fixture',owned_ancestry={'100':False}))+'\n')
            with self.assertRaises(AssertionError):reader.process(ctx,'fixture',entry,data['command'])
    def archive_fixture(self,base):
        root=base/'unit';(root/'results').mkdir(parents=True);raw=root/'raw.json';raw.write_text('{"fixture":true}\n')
        manifest=root/'results/archive_content_manifest_fixture.json'
        manifest.write_text(json.dumps(dict(files=[dict(path='raw.json',bytes=raw.stat().st_size,sha256=reader.sha(raw))])))
        archive=base/'unit.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            tar.add(raw,arcname='unit/raw.json');tar.add(manifest,arcname='unit/results/'+manifest.name)
        (root/'results/archive_transfer_fixture.json').write_text(json.dumps(dict(status='archive_transfer_verified',
            every_archive_member_verified=True,archive=str(archive),source_manifest=str(manifest),
            archive_sha256=reader.sha(archive),manifest_sha256=reader.sha(manifest))))
        previous=reader.module('fixture_strict',reader.HERE.parent/'pipeline_review_16726763/read_phase_provenance.py')
        helper=reader.module('fixture_archive',reader.HERE.parent/'allocation_closeout_16473859/review.py')
        previous.REPO=base;helper.REPO=base
        return root,previous,helper
    def test_real_archive_verifier_and_exact_local_member_map(self):
        with tempfile.TemporaryDirectory() as temp:
            root,previous,helper=self.archive_fixture(Path(temp))
            with patch.object(reader,'module',side_effect=[previous,helper]):
                proof,inputs=reader.seal(root)
            self.assertEqual(len(inputs),3);self.assertEqual(proof['members_verified'],2)
            (root/'extra.json').write_text('{}')
            with patch.object(reader,'module',side_effect=[previous,helper]),self.assertRaises(AssertionError):reader.seal(root)
    def test_changed_local_or_transferred_content_cannot_pass_receipt_only(self):
        for changed in ('local','archive'):
            with tempfile.TemporaryDirectory() as temp:
                root,previous,helper=self.archive_fixture(Path(temp))
                target=root/'raw.json' if changed=='local' else Path(temp)/'unit.tar.gz'
                target.write_bytes(target.read_bytes()+b'corrupted')
                with patch.object(reader,'module',side_effect=[previous,helper]),self.assertRaises(AssertionError):reader.seal(root)

if __name__=='__main__':unittest.main()
