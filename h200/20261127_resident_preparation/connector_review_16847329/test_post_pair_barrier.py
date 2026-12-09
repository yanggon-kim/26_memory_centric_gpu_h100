"""CPU rejection checks for the distinct R42 post-pair physical reader."""
import copy
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import post_pair_barrier as b
import physical_common as common
import read_physical as physical

class PostPair(unittest.TestCase):
    def fixture(self):
        roles=dict(producer='GPU-p',consumer='GPU-c')
        expected={name:dict(path=name,sha256='a'*64,pid=100+i,status='complete',job_id=b.JOB,
            source_identity=b.NUM,finished_unix_ns=20) for i,name in enumerate(('core/proc.json','connector/proc.json'))}
        wait=dict(status='verified_post_connector_groups_stopped',protocol='post_connector_serialized_prefill_v1',
            job_id=b.JOB,numerical_identity=b.NUM,qualification=False,preceding_pair_uuids=['GPU-p','GPU-c'],
            observed_unix_ns=30,processes=[{k:v[k] for k in ('path','sha256','pid','status')} for v in expected.values()])
        return wait,expected,roles

    def test_current_post_pair_protocol_passes(self):
        w,e,r=self.fixture();self.assertTrue(b.validate(w,e,r,40))

    def test_wrong_protocol_identity_or_pair_rejected(self):
        w,e,r=self.fixture()
        for change in ({'protocol':'serialized_model_release_v1'},{'job_id':'16807382'},
            {'numerical_identity':'old'},{'preceding_pair_uuids':['GPU-c','GPU-p']},{'qualification':True}):
            bad=copy.deepcopy(w);bad.update(change)
            with self.assertRaises(AssertionError):b.validate(bad,e,r,40)

    def test_missing_duplicate_or_changed_process_set_rejected(self):
        w,e,r=self.fixture()
        for rows in (w['processes'][:1],w['processes']+[w['processes'][0]],
            [dict(w['processes'][0],sha256='bad'),w['processes'][1]]):
            bad=copy.deepcopy(w);bad['processes']=rows
            with self.assertRaises(AssertionError):b.validate(bad,e,r,40)

    def test_temporal_overlap_rejected(self):
        w,e,r=self.fixture()
        for change in ({'observed_unix_ns':40},{'observed_unix_ns':19},{'observed_unix_ns':0}):
            bad=copy.deepcopy(w);bad.update(change)
            with self.assertRaises(AssertionError):b.validate(bad,e,r,40)

    def test_wrong_record_source_or_job_rejected(self):
        w,e,r=self.fixture()
        for change in ({'job_id':'other'},{'source_identity':'old'},{'finished_unix_ns':31}):
            bad=copy.deepcopy(e);bad['core/proc.json'].update(change)
            with self.assertRaises(AssertionError):b.validate(w,bad,r,40)

    def test_six_distinct_arms_required(self):
        rows=[dict(acquisition=a,condition=c) for a in range(3) for c in physical.CONDITIONS]
        self.assertTrue(physical.complete_pairs(rows))
        self.assertFalse(physical.complete_pairs(rows[:-1]))
        with self.assertRaises(AssertionError):physical.complete_pairs(rows+[rows[0]])

    def test_partial_disposition_is_explicit_and_cannot_pass_complete_mode(self):
        outcome=dict(safe_to_archive=False,status='failed_or_partial',error='SystemExit(143)')
        process=dict(status='running',exit_code=-15,finished_utc='recorded')
        closure=dict(status='terminal_preempted_partial_closed_for_preservation',completed_physical_arms=5,
            planned_physical_arms=6,physical_comparison_qualified=False)
        self.assertTrue(common.disposition(outcome,process,True,closure))
        with self.assertRaises(AssertionError):common.disposition(outcome,process)
        for change in ({'safe_to_archive':True},{'error':'other'}):
            bad=dict(outcome,**change)
            with self.assertRaises(AssertionError):common.disposition(bad,process,True,closure)
        with self.assertRaises(AssertionError):common.disposition(outcome,dict(process,exit_code=0),True,closure)
        with self.assertRaises(AssertionError):common.disposition(outcome,process,True,None)

    def test_complete_disposition_retains_success_gates(self):
        self.assertTrue(common.disposition(dict(safe_to_archive=True),dict(status='controller_returned',exit_code=0)))
        for process in (dict(status='running',exit_code=0),dict(status='controller_returned',exit_code=-15)):
            with self.assertRaises(AssertionError):common.disposition(dict(safe_to_archive=True),process)

    def test_no_physical_reads_when_terminal_gate_refuses(self):
        with patch.object(common.C,'begin',side_effect=AssertionError('nonterminal')),patch.object(common,'load') as read:
            with self.assertRaises(AssertionError):common.begin(Path('/unused/post_connector_prefill/c16384_chunk1024'),'prefill_budget')
            read.assert_not_called()

if __name__=='__main__':unittest.main()
