import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent

def module(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
reader=module('clean_reader');pilot=module('pilot_prefill_reader')


class ReaderContracts(unittest.TestCase):
    def test_selected_profile_command_and_history(self):
        row=dict(capture_history_protocol='resident_prefill_selected_v1',selected_condition_only=True)
        command=['ncu','--profile-condition','chunk256','--external-profiler','--selected-condition-only']
        pilot.selected_command_gate(row,dict(command=command),'chunk256')
        for bad in (command[:-1],command+['--selected-condition-only'],command+['--full-conditions']):
            with self.assertRaises(AssertionError):pilot.selected_command_gate(row,dict(command=bad),'chunk256')

    def test_legacy_or_wrong_condition_cannot_be_pooled(self):
        row=dict(capture_history_protocol='resident_prefill_selected_v1',selected_condition_only=True)
        command=['ncu','--profile-condition','whole','--external-profiler','--selected-condition-only']
        with self.assertRaises(AssertionError):pilot.selected_command_gate(row,dict(command=command),'chunk256')
        row['capture_history_protocol']='resident_prefill_v2'
        with self.assertRaises(AssertionError):pilot.selected_command_gate(row,dict(command=command),'whole')

    def rows(self):
        return [dict(acquisition=a,treatment=t,step_ms=[20.0*{'idle':1,'memory100':1.1,'arithmetic50':1.2}[t]]*10) for a in range(3) for t in ('idle','memory100','arithmetic50')]

    def test_complete_three_arm_pairs(self):self.assertTrue(reader.pairs(self.rows()))
    def test_missing_arm_is_partial(self):self.assertFalse(reader.pairs(self.rows()[:-1]))
    def test_duplicates_and_extra_acquisition_rejected(self):
        rows=self.rows()
        with self.assertRaises(AssertionError):reader.pairs(rows+[rows[0]])
        rows[0]['acquisition']=3
        with self.assertRaises(AssertionError):reader.pairs(rows)

    def test_both_treatments_pair_by_independent_acquisition(self):
        summary=reader.summarize(self.rows())
        for treatment,ratio in [('memory100',1.1),('arithmetic50',1.2)]:
            self.assertAlmostEqual(summary[treatment]['geometric_mean_latency_ratio'],ratio)
            self.assertEqual(summary[treatment]['independent_acquisitions'],3)
            for bound in summary[treatment]['paired_log_t_95CI']:self.assertAlmostEqual(bound,ratio)

    def test_partial_trials_have_no_summary(self):
        rows=self.rows();rows[0]['step_ms'].pop()
        with self.assertRaises(AssertionError):reader.summarize(rows)

    def test_acquisition_variation_changes_uncertainty(self):
        rows=self.rows()
        for row in rows:
            if row['treatment']=='memory100':row['step_ms']=[20*(1+.1*row['acquisition'])]*10
        summary=reader.summarize(rows)['memory100']
        self.assertLess(summary['paired_log_t_95CI'][0],summary['geometric_mean_latency_ratio'])
        self.assertGreater(summary['paired_log_t_95CI'][1],summary['geometric_mean_latency_ratio'])

    def test_terminal_gate_precedes_measurement_reads(self):
        def reject(raw):raise AssertionError('live parent')
        with patch.object(reader,'helper',return_value=SimpleNamespace(terminal_rows=reject)),patch.object(reader.subprocess,'check_output',return_value='16710860|RUNNING|0:0\n'),patch.object(reader,'load',side_effect=RuntimeError('too early')):
            with self.assertRaisesRegex(AssertionError,'live parent'):reader.verify(Path('/unused'))
        with patch.object(pilot.subprocess,'check_output',return_value='16710860|RUNNING|0:0\n'),patch.object(pilot,'load',side_effect=RuntimeError('too early')):
            with self.assertRaises(AssertionError):pilot.verify(Path('/unused'),'competition')

    def test_clean_command_binds_device_context_and_no_profiler(self):
        session=dict(python='/python',frozen_source_root='/frozen',gpu_uuid='GPU-owned')
        root=Path('/pipeline/c16384');label='P2b_clean_a0_idle'
        cmd=['/python','/frozen/scripts/shoreline_competition_v3.py','--gpu-uuid','GPU-owned','--output',str(root/'runs'/label),'--decoder-sms','80','--config',str(root/'configs/qwen32b_eager_b1_c16384_t10_memory_settle_v3.json'),'--treatment','idle','--generated-tokens','64']
        reader.clean_command(dict(command=cmd),session,root,label,'idle')
        for bad in [['nsys','profile',*cmd],['/wrong',*cmd[1:]],cmd[:3]+['GPU-other']+cmd[4:]]:
            with self.assertRaises(AssertionError):reader.clean_command(dict(command=bad),session,root,label,'idle')

    def test_prefill_complete_acquisitions_require_all_six(self):
        rows=[dict(acquisition=a,condition=c) for a in range(3) for c in ('whole','chunk256')]
        self.assertTrue(pilot.complete_pairs(rows));self.assertFalse(pilot.complete_pairs(rows[:-1]))
        with self.assertRaises(AssertionError):pilot.complete_pairs(rows+[rows[0]])

    def test_numerical_epoch_mismatch_rejected(self):
        with self.assertRaises(AssertionError):pilot.verify_declaration(dict(numerical_identity='old',numerical_files={}),{})


if __name__=='__main__':unittest.main()
