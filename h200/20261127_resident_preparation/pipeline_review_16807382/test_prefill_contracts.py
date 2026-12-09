"""Physical evidence needs complete independent pairs and exact unretuned counters."""
import copy
from pathlib import Path
import unittest
from read_prefill_budget import complete_pairs,selected_command,PROTOCOL

class Physical(unittest.TestCase):
    def test_three_pairs_are_independent_and_partial_is_not_complete(self):
        rows=[dict(acquisition=a,condition=c) for a in range(3) for c in ('whole','chunk1024')]
        self.assertTrue(complete_pairs(rows));self.assertFalse(complete_pairs(rows[:-1]))
        with self.assertRaises(AssertionError):complete_pairs(rows+[rows[0]])
        for key,value in [('acquisition',True),('acquisition',3),('condition','chunk256')]:
            bad=copy.deepcopy(rows);bad[0][key]=value
            with self.assertRaises(AssertionError):complete_pairs(bad)
    def fixture(self):
        session=dict(python='/CPU/python',frozen_source_root='/CPU/frozen',cuda_home='/CPU/cuda',gpu_uuid='GPU-fixture')
        root=Path('/CPU/case');label='P4a_prefill_c16384_a0_chunk1024';cfg=str(root/'configs/fixture.json')
        command=['/CPU/cuda/bin/ncu','--replay-mode','app-range','--clock-control','none','--cache-control','none',
            '--nvtx','--nvtx-include','prefill_selected/','--metrics',
            'dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum',
            '--export',str(root/'profiles'/(label+'.ncu-rep')),'/CPU/python','/CPU/frozen/scripts/h200_startup_diagnostic.py','--entry','h200_prefill_budget_replay.py','--',
            '--config',cfg,'--gpu-uuid','GPU-fixture','--output',str(root/'runs'/label),'--acquisition','0',
            '--profile-condition','chunk1024','--external-profiler','--selected-condition-only']
        row=dict(capture_history_protocol=PROTOCOL,selected_condition_only=True,condition='chunk1024',acquisition=0)
        return {'command':command},row,session,root,label
    def test_exact_owned_range_command_does_not_change_clock_or_cache_settings(self):
        args=self.fixture();self.assertEqual(selected_command(*args),'/CPU/case/configs/fixture.json')
        for flag,value in [('--clock-control','base'),('--cache-control','all'),('--replay-mode','kernel'),
                           ('--gpu-uuid','GPU-foreign'),('--nvtx-include','decode/'),('--profile-condition','chunk256')]:
            proc,row,s,r,label=self.fixture();proc['command'][proc['command'].index(flag)+1]=value
            with self.assertRaises(AssertionError):selected_command(proc,row,s,r,label)
        proc,row,s,r,label=self.fixture();proc['command'].append('--full-conditions')
        with self.assertRaises(AssertionError):selected_command(proc,row,s,r,label)
    def test_legacy_history_or_wrong_selected_flag_is_not_relabelled(self):
        for change in [dict(capture_history_protocol='resident_prefill_selected_v1'),dict(selected_condition_only=False),dict(condition='chunk256')]:
            proc,row,s,r,label=self.fixture();row.update(change)
            with self.assertRaises(AssertionError):selected_command(proc,row,s,r,label)

if __name__=='__main__':unittest.main()
