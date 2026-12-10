import copy
import datetime as dt
from pathlib import Path
import unittest
from unittest.mock import patch
import physical_common as C
from own_barrier import validate
from read_physical import complete_pairs

class Contracts(unittest.TestCase):
    def test_every_step_terminal_before_run_reads(self):
        terminal='\n'.join(f'{name}|COMPLETED|0:0' for name in (C.JOB,C.JOB+'.batch',C.JOB+'.extern',C.JOB+'.0'))
        self.assertEqual(len(C.terminal(terminal)),4)
        for bad in (terminal.replace('COMPLETED','RUNNING',1),terminal+'\n'+terminal.splitlines()[0],terminal.rsplit('\n',1)[0]):
            with self.assertRaises(AssertionError):C.terminal(bad)
        with patch.object(C.subprocess,'check_output',return_value=C.JOB+'|PENDING|0:0'),patch.object(C,'load',side_effect=AssertionError('must not read run')) as read:
            with self.assertRaises(AssertionError):C.begin(Path('/not-a-run'),'prefill_budget')
            read.assert_not_called()

    def fixture(self):
        record=dict(status='complete',pid=123,source_freeze_identity=C.NUM,
            allocation_verification=dict(job_id=C.JOB),started_utc='2026-12-10T00:00:00+00:00',elapsed_s=10.)
        start=int(dt.datetime.fromisoformat(record['started_utc']).timestamp()*1e9)
        expected={'a':(record,'sha-a'),'b':(dict(record,pid=124),'sha-b')}
        barrier=dict(status='verified_own_smoke_and_oracle_groups_stopped',protocol='independent_compiler_repair_prefill4096_v1',qualification=False,
            job_id=C.JOB,numerical_identity=C.NUM,gpu_uuid='GPU-owned',context=16384,observed_unix_ns=start+20*10**9,
            processes=[dict(path=p,sha256=d,pid=r['pid'],status=r['status']) for p,(r,d) in expected.items()])
        session=dict(gpu_uuid='GPU-owned',prefill_context=16384)
        captures=[dict(started_utc='2026-12-10T00:01:00+00:00')]
        return barrier,expected,session,captures

    def test_exact_own_barrier_accepts(self):self.assertTrue(validate(*self.fixture()))

    def test_wrong_protocol_uuid_context_and_source_rejected(self):
        barrier,expected,session,captures=self.fixture()
        for change in (dict(protocol='post_connector_serialized_prefill_v1'),dict(job_id='other'),
            dict(numerical_identity='old'),dict(gpu_uuid='other'),dict(context=8192),dict(qualification=True)):
            with self.assertRaises(AssertionError):validate(dict(barrier,**change),expected,session,captures)

    def test_process_duplicates_hash_changes_and_overlap_rejected(self):
        barrier,expected,session,captures=self.fixture()
        for mutate in (lambda b:b['processes'].pop(),lambda b:b['processes'].append(b['processes'][0]),
            lambda b:b['processes'][0].update(sha256='changed'),lambda b:b.update(observed_unix_ns=b['observed_unix_ns']-15*10**9),
            lambda b:b.update(observed_unix_ns=b['observed_unix_ns']+60*10**9)):
            bad=copy.deepcopy(barrier);mutate(bad)
            with self.assertRaises(AssertionError):validate(bad,expected,session,captures)

    def test_complete_three_pairs_required(self):
        rows=[dict(acquisition=a,condition=c) for a in range(3) for c in ('whole','chunk4096')]
        self.assertTrue(complete_pairs(rows));self.assertFalse(complete_pairs(rows[:-1]))
        for bad in (rows+[rows[0]],[dict(acquisition=3,condition='whole')], [dict(acquisition=0,condition='chunk256')]):
            with self.assertRaises(AssertionError):complete_pairs(bad)

    def test_exact_339_and_21_source_maps_required(self):
        declaration=C.load(C.DECLARATION.with_name('preparation_declaration.json'))
        actual=declaration['numerical_files'];private=declaration['orchestration_files']
        self.assertEqual(len(C.source_contract(declaration,actual,private)),339)
        missing=dict(private);missing.pop(next(iter(missing)))
        with self.assertRaises(AssertionError):C.source_contract(declaration,actual,missing)
