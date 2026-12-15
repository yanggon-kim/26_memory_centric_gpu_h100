import copy
import importlib.util
from pathlib import Path
import unittest

import sys
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(HERE/'candidate'))
spec = importlib.util.spec_from_file_location('reference_device_repair', HERE/'candidate/h200_consumer_post_prompt_review.py')
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


class ReferenceDeviceTests(unittest.TestCase):
    def setUp(self):
        self.session = dict(slurm_job_id='17093091', expected_hostname='node', frozen_source_identity='epoch', gpu_uuid='consumer')
        self.source = {'hardware': {'uuid': 'consumer'}}
        self.hf = {'gpu_uuid': 'consumer'}
        self.pair = {'job_id': '17093091', 'hostname': 'node'}
        self.proof = dict(job_id='17093091', hostname='node', numerical_identity='epoch', allocated_GPU_UUIDs=['producer', 'consumer'])
        self.request = dict(reference_run='source', reference_run_sha256='sourcehash', HF_reference='hf', HF_reference_sha256='hfhash', reference_session='session', reference_session_sha256='sessionhash')
        self.reference = dict(source='source', source_sha256='sourcehash', HF_reference='hf', HF_reference_sha256='hfhash')
        outer = self

        class Inputs:
            def read(self, path, digest):
                assert (path, digest) == ('session', 'sessionhash')
                return outer.session

        self.inputs = Inputs()

    def check(self):
        return repair.reference_device(self.source, self.hf, self.pair, self.inputs, self.request, self.reference, self.proof)

    def test_correct_consumer_reference(self):
        self.assertTrue(self.check())

    def test_correct_producer_reference(self):
        self.session['gpu_uuid'] = self.source['hardware']['uuid'] = self.hf['gpu_uuid'] = 'producer'
        self.assertTrue(self.check())

    def test_wrong_session_provenance_rejected(self):
        for key in ('slurm_job_id', 'expected_hostname', 'frozen_source_identity', 'gpu_uuid'):
            with self.subTest(key=key):
                original = copy.deepcopy(self.session)
                self.session[key] = 'foreign'
                with self.assertRaises(AssertionError):
                    self.check()
                self.session = original

    def test_source_and_hf_disagreement_rejected(self):
        self.hf['gpu_uuid'] = 'producer'
        with self.assertRaises(AssertionError):
            self.check()

    def test_reference_path_or_digest_change_rejected(self):
        for key in self.reference:
            with self.subTest(key=key):
                original = copy.deepcopy(self.reference)
                self.reference[key] = 'changed'
                with self.assertRaises(AssertionError):
                    self.check()
                self.reference = original

    def test_reference_session_digest_change_rejected(self):
        self.request['reference_session_sha256'] = 'changed'
        with self.assertRaises(AssertionError):
            self.check()

    def test_exact_pinned_single_predicate_adapter(self):
        reader = repair.build(REPO/'scripts/h200_review_eager_worker_host.py')
        self.assertIn('_reference_device', reader.functional_inputs.__code__.co_names)
        self.assertEqual(reader.trial_metrics.__code__.co_filename, str(REPO/'scripts/h200_review_eager_worker_host.py'))
        self.assertEqual(reader.process_review.__code__.co_filename, str(REPO/'scripts/h200_review_eager_worker_host.py'))
        self.assertEqual(reader.pinned_clock.__code__.co_filename, str(REPO/'scripts/h200_review_eager_worker_host.py'))


if __name__ == '__main__':
    unittest.main()
