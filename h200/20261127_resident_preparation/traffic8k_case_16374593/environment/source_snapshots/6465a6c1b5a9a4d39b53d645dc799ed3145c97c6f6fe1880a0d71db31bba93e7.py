"""CPU-only recovery branches; strict numerical validator is never weakened."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import h200_priority_campaign as campaign


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for name in ('results','logs','analysis'):(self.root/name).mkdir()
        self.devices=[{'uuid':'GPU-CPU-a'},{'uuid':'GPU-CPU-b'}]
        self.output=self.root/'results/P0_real_hf_kv.json'
        self.patches=[patch.object(campaign,'publish'),patch.object(campaign,'limitation')]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def run_case(self,cutoff=None):
        return campaign.prior_kv_or_fresh(self.root,Path('/CPU/prior.json'),{},self.devices,
            ['CPU-only-fixture'],cutoff or time.time()+1000)

    def generated(self,command,**kwargs):
        self.assertEqual(kwargs['timeout'],600);self.assertTrue(kwargs['check'])
        self.output.write_text(json.dumps({'devices':['GPU-CPU-a','GPU-CPU-b'],'monitor_failures':[]}))
        return subprocess.CompletedProcess(command,0)

    def test_eligible_prior_preserves_original_route_without_GPU_launch(self):
        proof={'new_pair_handoff_validated':False,'status':'prior_software_functional_validation_only'}
        with patch.object(campaign,'prior_kv_software_validation',return_value=proof),patch.object(campaign.subprocess,'run') as run:
            self.assertEqual(self.run_case(),proof);run.assert_not_called()

    def test_ineligible_prior_requires_full_fresh_validator_after_complete_process(self):
        with patch.object(campaign,'prior_kv_software_validation',side_effect=[AssertionError('changed source'),{'new_pair_handoff_validated':False}]) as validate,patch.object(campaign.subprocess,'run',side_effect=self.generated):
            checked=self.run_case()
        self.assertEqual(validate.call_args_list[1].args[0],self.output)
        self.assertEqual(validate.call_count,2);self.assertTrue(checked['new_pair_handoff_validated'])
        self.assertTrue((self.root/'results/P0_prior_KV_rejection.json').is_file())

    def test_insufficient_complete_bound_never_launches(self):
        with patch.object(campaign,'prior_kv_software_validation',side_effect=AssertionError('changed')),patch.object(campaign.subprocess,'run') as run:
            with self.assertRaisesRegex(AssertionError,'bound does not fit'):self.run_case(time.time()+659)
            run.assert_not_called()

    def test_exit_zero_cannot_override_failed_fresh_source_or_output_gate(self):
        with patch.object(campaign,'prior_kv_software_validation',side_effect=[AssertionError('old source'),AssertionError('fresh exact proof failed')]),patch.object(campaign.subprocess,'run',side_effect=self.generated):
            with self.assertRaisesRegex(AssertionError,'fresh exact proof failed'):self.run_case()
        self.assertTrue(self.output.is_file())

    def test_foreign_pair_and_monitor_failure_remain_rejected(self):
        for bad in ('pair','monitor'):
            def generated(command,**kwargs):
                d={'devices':['GPU-CPU-a','GPU-CPU-b'],'monitor_failures':[]}
                if bad=='pair':d['devices'][1]='GPU-foreign'
                else:d['monitor_failures']=['unverified ancestry']
                self.output.write_text(json.dumps(d))
            with self.subTest(bad=bad),patch.object(campaign,'prior_kv_software_validation',side_effect=AssertionError('old')),patch.object(campaign.subprocess,'run',side_effect=generated):
                with self.assertRaises(AssertionError):self.run_case()
            self.output.unlink()
            (self.root/'logs/P0_real_hf_kv.log').unlink()

    def test_failed_fresh_process_keeps_partial_output_and_propagates(self):
        def failed(command,**kwargs):
            self.output.write_text('{"CPU_partial":true}')
            raise subprocess.CalledProcessError(9,command)
        with patch.object(campaign,'prior_kv_software_validation',side_effect=AssertionError('old')),patch.object(campaign.subprocess,'run',side_effect=failed):
            with self.assertRaises(subprocess.CalledProcessError):self.run_case()
        self.assertTrue(self.output.is_file())

    def test_one_distinct_repair_root_and_no_arbitrary_path_suffix(self):
        now=dt.datetime(2026,11,28)
        old=campaign.coordinator_root('123',now=now);new=campaign.coordinator_root('123','repair1',now)
        self.assertNotEqual(old,new);self.assertEqual(new.name,'20261128_job123_priority_repair1')
        self.assertEqual(campaign.coordinator_root('123','repair2',now).name,'20261128_job123_priority_repair2')
        with self.assertRaises(AssertionError):campaign.coordinator_root('123','../../other')

    def test_actual_retained_certificate_still_rejects_changed_supervisor(self):
        p=campaign.PACKAGE/'h200/20261126_job16163464_priority/results/P0_real_hf_kv.json'
        d=campaign.load(p)
        self.assertNotEqual(campaign.sha(campaign.PACKAGE/'scripts/h200_session.py'),d['source_sha256']['h200_session.py'])
        with self.assertRaises(AssertionError):campaign.prior_kv_software_validation(p,{'model_revision':d['model_revision'],'config_sha256':d['model_config_sha256']})


if __name__=='__main__':unittest.main()
