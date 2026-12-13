"""CPU artifact/PID handshake fixtures; synthetic samples are not GPU evidence."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('finite_completion_candidate', Path(__file__).parent/'candidate/h200_actor_completion.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Completion(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root/'results').mkdir()
        self.output = self.root/'runs/finite'
        self.session = dict(slurm_job_id='fixture', gpu_uuid='GPU-fixture', frozen_source_identity='source-fixture')
        self.spec_path, self.spec = module.create(self.root,'finite_fixture',self.session,
            self.output,time.time()+60,kind='native_eager_finite_v1')
        self.output.mkdir(parents=True)
        self.run = dict(status='functional_capture_complete_pair_review_pending',gpu_uuid='GPU-fixture',
            frozen_source_identity='source-fixture',protocol='native_distinct_finite_functional_v1',
            payload_proof=True,metadata_only=False,role='consumer',
            client=dict(requests={str(i):dict(status='complete') for i in range(2)}),
            post_client=dict(status='post_client_host_conditions_observed_GPU_validation_pending'),scheduler_rows=[{}])
        self.gate = dict(protocol='native_eager_client_and_drain_capture_v1',role='consumer',capture_count=1,
            active=False,range_active=False,errors=[],post_client_finish_completed=True,
            actor_returned_without_exception=True,hooks_restored=True,actor_pid=os.getpid(),
            observed_engine_settings=dict(enforce_eager=True,max_num_seqs=1,dtype='torch.bfloat16',quantization=None),
            actual_kernel_placement_qualified=False,clean_timing_qualified=False,serving_qualified=False,
            completed_unix_ns=time.time_ns())
        self.cleanup = dict(status='complete',distributed_initialized_after=False,errors=[])
        self.save()

    def save(self):
        for name,value in [('run.json',self.run),('eager_worker_capture_gate.json',self.gate),('cleanup.json',self.cleanup)]:
            (self.output/name).write_text(json.dumps(value))

    def ready(self):
        events = []
        with patch.dict(os.environ,{module.VARIABLE:str(self.spec_path)}),patch.object(module,'await_ack') as waiting:
            module.finite_complete(self.output,lambda:events.append('synchronized'))
            waiting.assert_called_once()
        self.assertEqual(events,['synchronized'])
        return module.load(self.spec['ready'])

    def sample(self):
        return dict(unix_ns=time.time_ns(),owned_ancestry={str(os.getpid()):True},process_identities={})

    def test_full_ready_ack_and_external_verify(self):
        ready = self.ready()
        sample = self.sample()
        self.assertEqual(module.inspect_ready(self.spec,sample,lambda pid:True,{os.getpid()}),ready)
        proof = module.acknowledge(self.spec_path,self.spec,ready,sample)
        sample.update(completion_actor_pid=os.getpid(),completion_actor_owned=True,
            completion_actor_start_ticks=ready['actor_start_ticks'],completion_ready_sha256=module.sha(self.spec['ready']))
        process = dict(actor_completion_required=True,monitor=dict(completion_boundary=proof),
            actor_completion_spec=str(self.spec_path),actor_completion_kind='native_eager_finite_v1',
            label='finite_fixture',command=['python','capture.py','--output',str(self.output)])
        self.assertEqual(module.verify(process,[sample],self.session),proof)

    def test_requires_positive_seen_actor(self):
        self.ready()
        self.assertIsNone(module.inspect_ready(self.spec,self.sample(),lambda pid:True,set()))

    def test_foreign_actor_rejected(self):
        self.ready()
        with self.assertRaises(AssertionError):
            module.inspect_ready(self.spec,self.sample(),lambda pid:False,{os.getpid()})

    def test_mutated_completed_artifact_rejected(self):
        self.ready()
        self.run['extra'] = 'changed after ready'
        self.save()
        with self.assertRaisesRegex(AssertionError,'completed output changed'):
            module.inspect_ready(self.spec,self.sample(),lambda pid:True,{os.getpid()})

    def test_failed_or_wrong_source_outputs_rejected(self):
        original = copy.deepcopy(self.run)
        for key,value in [('status','partial_or_failed'),('frozen_source_identity','wrong'),('payload_proof',False)]:
            self.run = dict(original,**{key:value});self.save()
            with self.assertRaises(AssertionError):module.finite_outputs(self.spec,os.getpid())

    def test_active_capture_or_wrong_actor_rejected(self):
        self.gate['active'] = True;self.save()
        with self.assertRaises(AssertionError):module.finite_outputs(self.spec,os.getpid())
        self.gate['active'] = False;self.save()
        with self.assertRaises(AssertionError):module.finite_outputs(self.spec,os.getpid()+1)

    def test_failed_owned_cleanup_rejected(self):
        self.cleanup['errors'] = ['shutdown failed'];self.save()
        with self.assertRaises(AssertionError):module.finite_outputs(self.spec,os.getpid())

    def test_legacy_artifact_lists_unchanged_and_unknown_kind_rejected(self):
        self.assertEqual(module.completion_files({}),module.FILES)
        self.assertEqual(module.completion_files(dict(kind='known_data_transport')),('run.json',))
        with self.assertRaises(AssertionError):module.completion_files(dict(kind='unknown'))


if __name__ == '__main__':unittest.main()
