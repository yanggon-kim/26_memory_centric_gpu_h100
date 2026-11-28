"""CPU guard tests for the observer that caused the earlier archive race."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h200_observe_live_case as observer


class Observe(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.repo=Path(self.tmp.name);self.prep=self.repo/'h200/preparation'
        (self.prep/'results').mkdir(parents=True)
        self.core=self.repo/'h200/20261128_job123_native_functional_c16384';self.core.mkdir()
        (self.core/'STATUS.json').write_text('{"status":"running"}')
        for name,value in (('REPO',self.repo),('PREPARATION',self.prep)):
            patcher=patch.object(observer,name,value);patcher.start();self.addCleanup(patcher.stop)

    def test_snapshot_only_writes_preparation_and_cannot_establish_liveness(self):
        original={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.core.rglob('*') if p.is_file()}
        result=observer.observe(self.core,'123');out=observer.persist(result)
        after={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.core.rglob('*') if p.is_file()}
        self.assertEqual(original,after)
        self.assertEqual(out.parent,self.prep/'results')
        self.assertFalse(result['scheduler_live_state_established'])
        self.assertFalse(result['experiment_root_modified'])
        self.assertEqual(result['files'][0]['recorded_status'],'running')

    def test_wrong_job_or_outside_root_rejected(self):
        for path,job in ((self.core,'124'),(self.prep,'123'),(self.core,'../123')):
            with self.assertRaises(AssertionError):observer.observe(path,job)

    def test_output_symlink_cannot_write_into_active_case(self):
        target=self.core/'case_manifest.json';target.write_text('original')
        (self.prep/'results/live_case_observation_123.json').symlink_to(target)
        with self.assertRaises(AssertionError):observer.persist(observer.observe(self.core,'123'))
        self.assertEqual(target.read_text(),'original')

    def test_input_symlink_and_symlinked_results_directory_rejected(self):
        status=self.core/'STATUS.json';status.unlink();status.symlink_to(self.prep/'missing')
        # Broken inputs are absent observations, never followed or overwritten.
        result=observer.observe(self.core,'123');self.assertFalse(result['files'][0]['observed'])
        status.unlink();outside=self.prep/'outside.json';outside.write_text('{}');status.symlink_to(outside)
        with self.assertRaises(AssertionError):observer.observe(self.core,'123')
        (self.prep/'results').rmdir();(self.prep/'results').symlink_to(self.core)
        with self.assertRaises(AssertionError):observer.persist(result)


if __name__=='__main__':unittest.main()
