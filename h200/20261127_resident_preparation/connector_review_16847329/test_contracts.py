"""CPU reader rejection tests; no live run inputs or GPU qualification."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import contracts as c

class Contracts(unittest.TestCase):
    def test_every_accounting_record_must_be_terminal(self):
        raw='\n'.join(name+'|COMPLETED|0:0' for name in (c.JOB,c.JOB+'.batch',c.JOB+'.extern',c.JOB+'.0'))
        self.assertEqual(len(c.terminal(raw)),4)
        for bad in (raw.replace('COMPLETED','PENDING',1),raw.rsplit('\n',1)[0],raw+'\n'+raw.splitlines()[0]):
            with self.assertRaises(AssertionError):c.terminal(bad)

    def test_pending_or_query_failure_precedes_run_reads(self):
        for response in (c.JOB+'|RUNNING|0:0',subprocess.TimeoutExpired('sacct',25)):
            with patch.object(c.subprocess,'check_output',side_effect=response if isinstance(response,Exception) else None,return_value=response),patch.object(c,'load') as read:
                with self.assertRaises((AssertionError,subprocess.TimeoutExpired)):c.begin(Path('/unused'))
                read.assert_not_called()

    def test_source_and_private_maps_are_exact(self):
        files={'scripts/f'+str(i)+'.py':'a'*64 for i in range(333)};private={str(i)+'.py':'b'*64 for i in range(10)}
        identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
        declaration=dict(numerical_files=files,numerical_identity=identity,orchestration_files=private)
        with patch.object(c,'NUM',identity):
            self.assertEqual(c.source_contract(declaration,files,private),files)
            with self.assertRaises(AssertionError):c.source_contract(declaration,dict(files,extra='c'),private)
            with self.assertRaises(AssertionError):c.source_contract(declaration,files,dict(private,extra='c'))

    def fixture(self,root):
        path=root/'results/monitors/one.jsonl';path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(gpu_uuid='GPU-one',pids=[123],owned_ancestry={'123':True}))+'\n')
        session=dict(monitor_spool_protocol='node_local_jsonl_v1',workspace='/tmp/owned',gpu_uuid='GPU-one')
        record=dict(label='one',status='complete',exit_code=0,monitor=dict(source=str(path),failure=None,
            publication=dict(protocol='node_local_jsonl_v1',status='closed_writer_bytes_verified',
                writer_stopped_before_copy=True,local_source='/tmp/owned/monitor_spool/local.jsonl',bytes=path.stat().st_size,sha256=c.sha(path))))
        return path,session,record

    def test_exact_closed_monitor_publication_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path,session,record=self.fixture(root)
            self.assertEqual(c.spool_contract(record,session,root)['samples'],1)
            for change in ({'status':'not_published_live_writer'},{'writer_stopped_before_copy':False},{'sha256':'wrong'},{'bytes':1},{'local_source':'/tmp/foreign/data'}):
                bad=copy.deepcopy(record);bad['monitor']['publication'].update(change)
                with self.assertRaises(AssertionError):c.spool_contract(bad,session,root)
            path.write_text('changed')
            with self.assertRaises(AssertionError):c.spool_contract(record,session,root)

    def test_rejected_process_cannot_pass_spool_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);_,session,record=self.fixture(root)
            record['status']='rejected'
            with self.assertRaises(AssertionError):c.spool_contract(record,session,root)

if __name__=='__main__':unittest.main()
