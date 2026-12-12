"""Exercise actual capture main with CPU substitutes; no GPU evidence."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

target = Path(os.environ.get('CAPTURE_MODULE', str(Path(__file__).parent/'candidate/h200_eager_native_capture.py')))
spec = importlib.util.spec_from_file_location('capture_test_target', target)
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


class EntryPoint(unittest.TestCase):
    def scenario(self, mode):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root/'session.json'; session.write_text('{}')
            pair = root/'pair.json'
            pair.write_text(json.dumps(dict(protocol='native_distinct_finite_functional_v1',
                eager_worker_profile=capture.PROTOCOL, payload_proof=True,
                finite_completion_protocol='native_eager_finite_v1')))
            args = NS(pair_config=pair, role='consumer', gpu_uuid='fixture-UUID', output=root/'runs/finite')
            events = []
            inputs = dict(engine_settings=dict(enforce_eager=True,dtype='bfloat16',max_num_seqs=1),
                requests=[dict(prompt_token_ids=[i]*4096,expected_output_ids=[1]*64) for i in (1,2)])
            def persist(path, data):
                path.write_text(json.dumps(data))
            def guard(*unused):
                events.append('guard')
                if mode == 'guard': raise AssertionError('source rejected')
            offered = NS(capture=lambda *a, **k: events.append('client'))
            finishing = NS(finish=lambda *a, **k: events.append('drain'))
            def actor_main(arguments):
                events.append('actor')
                # This is the first real actor write that failed in R47.
                persist(arguments.output/'run.json', {'status':'fixture'})
                if mode == 'actor_failure': raise RuntimeError('fixture actor failed')
                offered.capture('consumer', object(), [1, 2])
                finishing.finish()
                return 7
            cuda = NS(profiler=NS(start=lambda:None,stop=lambda:None),
                nvtx=NS(range_push=lambda name:None,range_pop=lambda:None), synchronize=lambda:None)
            modules = dict(native_finite_actor=NS(frozen_guard=guard,main=actor_main,
                observed_eager_worker_settings=lambda engine:dict(enforce_eager=True)),
                native_actor_inputs=NS(validate=lambda *a:inputs),
                h200_session=NS(verify_allocation=lambda:dict(fixture=True)),
                software_decode_experiments=NS(dump=persist), torch=NS(cuda=cuda),
                native_offered_loop=offered,native_role_finish=finishing,
                h200_actor_completion=NS(finite_complete=lambda *a:events.append('complete')))
            if mode == 'existing': args.output.mkdir(parents=True)
            with patch.dict('sys.modules',modules), patch.dict(os.environ,
                    H200_SESSION_CONFIG=str(session),SLURM_JOB_ID='fixture'):
                if mode == 'guard':
                    with self.assertRaisesRegex(AssertionError,'source rejected'): capture.main(args)
                    self.assertFalse(args.output.exists()); self.assertNotIn('actor',events)
                elif mode == 'existing':
                    with self.assertRaises(FileExistsError): capture.main(args)
                    self.assertNotIn('actor',events)
                elif mode == 'actor_failure':
                    with self.assertRaisesRegex(RuntimeError,'fixture actor failed'): capture.main(args)
                    receipt=json.loads((args.output/'eager_worker_capture_gate.json').read_text())
                    self.assertFalse(receipt['actor_returned_without_exception'])
                    self.assertNotIn('complete',events)
                else:
                    self.assertEqual(capture.main(args),7)
                    self.assertTrue((args.output/'run.json').is_file())
                    self.assertEqual(events,['guard','actor','client','drain','complete'])

    def test_direct_entrypoint_creates_directory_before_actor_write(self): self.scenario('success')
    def test_source_rejection_leaves_no_output(self): self.scenario('guard')
    def test_existing_output_rejects_before_actor(self): self.scenario('existing')
    def test_actor_failure_retains_capture_receipt(self): self.scenario('actor_failure')


if __name__ == '__main__': unittest.main()
