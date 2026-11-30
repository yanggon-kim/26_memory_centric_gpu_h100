"""CPU adversarial contracts for the deferred classification repair."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]/'scripts'))
spec = importlib.util.spec_from_file_location('candidate_controlled', ROOT/'candidate/controlled_vllm_experiments.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from software_decode_experiments import digest


class Validation(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        outputs = [[3, 4]]
        trial = {'output_ids': outputs, 'output_sha256': digest(outputs),
                 'prefill_barrier': {'passed': True, 'request_count': 1,
                     'output_token_counts': {'rid': 1}, 'cache_hits': {'rid': 0},
                     'finished': {'rid': False}},
                 'decode_iterations': 1, 'timed_generated_tokens': 1,
                 'cuda_event_ms': 1., 'wall_ms': 1000., 'tokens_per_s': 1.}
        case = {'batch_size': 1, 'context_length': 1, 'generated_tokens': 2,
                'prompt_ids': [[2]], 'prompt_sha256': digest([[2]]),
                'output_digests_identical': True,
                'warmup_output_sha256': [digest(outputs)]*3,
                'trials': [copy.deepcopy(trial) for _ in range(3)]}
        self.run = {'status': 'complete', 'classification': 'measured-real-GPU-instrumented',
                    'baseline_comparison_eligible': False,
                    'experimental_scope': 'finite open-loop instrumented policy capture; CPU fixture',
                    'engine_client_class': 'InprocClient',
                    'engine_settings': {'async_scheduling': False, 'distributed_executor_backend': 'uni'},
                    'environment': {'VLLM_ENABLE_V1_MULTIPROCESSING': '0'},
                    'config': {'warmup_trials': 3, 'trials': 3}, 'mode': 'timing',
                    'selected_cases': [{k: case[k] for k in ('batch_size','context_length','generated_tokens')}],
                    'cases': [case]}
        rows = []
        for phase in ('warmup', 'functional'):
            for trial_number in range(3):
                for policy in ('whole_separate','chunked_separate','chunked_mixed'):
                    path = self.root/f'{phase}{trial_number}_{policy}.json'
                    record = {'classification': 'measured-real-GPU-instrumented',
                              'clean_serving_qualified': False,
                              'status': 'finite_trace_exact_outputs_and_composition_passed',
                              'trace': {'sha256': f'trace{trial_number}'}}
                    path.write_text(json.dumps(record))
                    rows.append({'phase': phase, 'trial': trial_number, 'policy': policy,
                                 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                 'status': record['status'], 'trace_sha256': record['trace']['sha256']})
        self.manifest = {'protocol': 'finite_open_loop_policy_v2',
                         'status': 'captured_pending_CPU_and_intrusion_review',
                         'quantitative_qualified': False, 'pilot': True, 'captures': rows}

    def write(self):
        (self.root/'run.json').write_text(json.dumps(self.run))
        (self.root/'serving_load.json').write_text(json.dumps(self.manifest))

    def test_explicit_instrumented_path_passes_but_default_rejects(self):
        self.write()
        self.assertEqual(module.validate_instrumented_serving(self.root), 1)
        with self.assertRaises(AssertionError): module.validate(self.root)

    def test_default_clean_path_stays_valid_and_instrumented_rejects_clean(self):
        self.run['classification'] = 'measured-real-GPU'
        self.write()
        self.assertEqual(module.validate(self.root), 1)
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_eligibility_or_quantitative_promotion(self):
        self.run['baseline_comparison_eligible'] = True
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)
        self.run['baseline_comparison_eligible'] = False
        self.manifest['quantitative_qualified'] = True
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_missing_and_duplicate_policy_trials(self):
        last = self.manifest['captures'].pop()
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)
        self.manifest['captures'].append(copy.deepcopy(self.manifest['captures'][0]))
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_modified_trace_bytes(self):
        Path(self.manifest['captures'][0]['path']).write_text('{}')
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_rejects_clean_label_even_with_matching_hash(self):
        row = self.manifest['captures'][0]; path = Path(row['path'])
        data = json.loads(path.read_text()); data['classification'] = 'measured-real-GPU'
        path.write_text(json.dumps(data)); row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write()
        with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)

    def test_shared_numerical_gates_still_reject_invalid_outputs_and_barrier(self):
        original = copy.deepcopy(self.run)
        for mutation in ('barrier', 'hash', 'shape', 'count', 'prompt', 'duration'):
            with self.subTest(mutation=mutation):
                self.run = copy.deepcopy(original); trial = self.run['cases'][0]['trials'][0]
                if mutation == 'barrier': trial['prefill_barrier']['cache_hits']['rid'] = 1
                elif mutation == 'hash': trial['output_sha256'] = 'bad'
                elif mutation == 'shape': trial['output_ids'] = [[3]]
                elif mutation == 'count': trial['timed_generated_tokens'] = 99
                elif mutation == 'prompt': self.run['cases'][0]['prompt_sha256'] = 'bad'
                else: trial['wall_ms'] = float('nan')
                self.write()
                with self.assertRaises(AssertionError): module.validate_instrumented_serving(self.root)


class ControllerAndAdapter(unittest.TestCase):
    def test_adapter_restores_hooks_after_exception_and_selects_explicit_validator(self):
        from unittest.mock import patch
        import types
        spec = importlib.util.spec_from_file_location('candidate_serving', ROOT/'candidate/h200_serving_load.py')
        adapter = importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
        original_trial, original_dump = module.run_trial, module.dump
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            def stopped(args, *, record_validator):
                self.assertIs(record_validator, module.validate_instrumented_serving)
                module.dump(args.output/'run.json', {'status':'running'})
                raise RuntimeError('CPU fixture early stop')
            with patch.dict(sys.modules, {'controlled_vllm_experiments': module}), patch.object(module, 'main', stopped):
                with self.assertRaisesRegex(RuntimeError, 'CPU fixture early stop'):
                    adapter.main(types.SimpleNamespace(output=output))
            record = json.loads((output/'run.json').read_text())
            self.assertEqual(record['classification'], 'measured-real-GPU-instrumented')
            self.assertFalse(record['baseline_comparison_eligible'])
            self.assertIs(module.run_trial, original_trial)
            self.assertIs(module.dump, original_dump)

    def test_controller_uses_live_paths_only_after_every_frozen_byte_check(self):
        import ast
        tree = ast.parse((ROOT/'candidate/h200_connector_continuation.py').read_text())
        function = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='serving_controller_command')
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder); (repo/'scripts').mkdir(); frozen = repo/'frozen'; frozen.mkdir()
            names = ('h200_connector_continuation.py','h200_priority_campaign.py',
                     'h200_spare_serving_followup.py','h200_session.py')
            for name in names:
                (repo/'scripts'/name).write_text(name); (frozen/name).write_text(name)
            receipts = []
            namespace = {'PACKAGE':repo, 'write':lambda path,value:receipts.append((path,value))}
            exec(compile(ast.Module(body=[function],type_ignores=[]),'<controller candidate>','exec'),namespace)
            session = {'python':'owned_python','frozen_source_identity':'NUM'}
            command = namespace['serving_controller_command'](session,frozen,repo/'run')
            self.assertEqual(command,[session['python'],repo/'scripts/h200_connector_continuation.py','--serving-worker',repo/'run/gpu0'])
            self.assertEqual(set(receipts[0][1]['live_paths_equal_frozen']),set(names))
            for name in names:
                with self.subTest(name=name):
                    (frozen/name).write_text('changed')
                    with self.assertRaisesRegex(AssertionError,'differs from frozen'):
                        namespace['serving_controller_command'](session,frozen,repo/'run')
                    (frozen/name).write_text(name)
            self.assertEqual(len(receipts),1)


class SpareServingRoute(unittest.TestCase):
    def setUp(self):
        import ast
        tree = ast.parse((ROOT/'candidate/h200_priority_campaign.py').read_text())
        functions = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('resident_flags','resident_worker')]
        self.namespace = {'Path':Path,'sha':lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()}
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<priority candidate>','exec'),self.namespace)

    def test_flag_is_forwarded_to_worker(self):
        import types
        args = types.SimpleNamespace(resident_first=True,spare_serving_first=True)
        self.assertIn('--spare-serving-first',self.namespace['resident_flags'](args))

    def test_serving_spare_requires_retained_core_and_uses_own_cutoff(self):
        from unittest.mock import patch
        import types
        with tempfile.TemporaryDirectory() as folder:
            review=Path(folder)/'review.json';review.write_text('CPU fixture')
            calls=[]
            worker=types.SimpleNamespace(settings={'published_core_gate':{'review':str(review),
                'review_sha256':hashlib.sha256(review.read_bytes()).hexdigest()}},
                hs=types.SimpleNamespace(verify_allocation=lambda:{'effective_launch_cutoff_unix_s':12345}))
            args=types.SimpleNamespace(spare_serving_first=True)
            resident=types.SimpleNamespace(verify_published_core=lambda p:calls.append(('verify',p)))
            serving=types.SimpleNamespace(capture=lambda w,c:('serving',w,c))
            with patch.dict(sys.modules,{'h200_resident_campaign':resident,'h200_spare_serving_followup':serving}):
                result=self.namespace['resident_worker'](worker,1,args)
                self.assertEqual(result,('serving',worker,12345));self.assertEqual(len(calls),1)
                review.write_text('changed')
                with self.assertRaises(AssertionError):self.namespace['resident_worker'](worker,1,args)

    def test_primary_retains_full_requested_curve(self):
        from unittest.mock import patch
        import types
        worker=object();args=types.SimpleNamespace(resident_conditioned=True,resident_batch=1,
            resident_context=16384,spare_serving_first=True)
        resident=types.SimpleNamespace(primary=lambda w,**kw:(w,kw))
        with patch.dict(sys.modules,{'h200_resident_campaign':resident}):
            result=self.namespace['resident_worker'](worker,0,args)
        self.assertEqual(result,(worker,{'conditioned':True,'batch':1,'context':16384}))

    def test_CLI_rejects_competing_spare_scopes_without_GPU_imports(self):
        import subprocess
        script=ROOT/'candidate/h200_priority_campaign.py'
        env=__import__('os').environ.copy();env['PYTHONPATH']=str(ROOT.parents[2]/'scripts')
        result=subprocess.run([sys.executable,'-B',str(script),'--core-first','--eager-first',
            '--resident-first','--spare-serving-first','--spare-traffic-first'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('select one spare-worker scope',result.stderr)


class LocalEntrypoint(unittest.TestCase):
    def test_runtime_failure_never_launches_coordinator(self):
        from unittest.mock import patch
        import datetime as dt
        import os
        import socket
        import types
        spec=importlib.util.spec_from_file_location('local_entry_candidate',ROOT/'candidate/h200_resident_local_entrypoint.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        args=['--core-first','--eager-first','--resident-first','--prior-kv-pilot','retained.json','--resident-context','16384','--resident-conditioned','--spare-serving-first']
        end=(dt.datetime.now().astimezone()+dt.timedelta(hours=2)).isoformat()
        state=f'JobState=RUNNING UserId=owner({os.getuid()}) NodeList={socket.gethostname().split(".")[0]} AllocTRES=cpu=16,gres/gpu:h200=2 EndTime={end}'
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);(repo/'h200').mkdir();calls=[]
            def fail(command,**kwargs):
                calls.append(command);return types.SimpleNamespace(returncode=1)
            with patch.object(entry,'PACKAGE',repo),patch.object(entry,'active_receipt',return_value={'status':'verified_CPU_fixture'}),patch.object(entry.subprocess,'check_output',return_value=state),patch.object(entry.subprocess,'run',side_effect=fail),patch.object(entry,'publish'),patch.object(entry,'limitation'),patch.dict(os.environ,{'SLURM_JOB_ID':'123','H200_LOCAL_RUNTIME_PYTHON':sys.executable}):
                with self.assertRaisesRegex(AssertionError,'runtime check failed'):entry.main(args)
            self.assertEqual(len(calls),1);self.assertIn('-c',calls[0])

    def test_entrypoint_refuses_bootstrap_and_worker_bypasses(self):
        spec=importlib.util.spec_from_file_location('local_entry_candidate',ROOT/'candidate/h200_resident_local_entrypoint.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        good=['--core-first','--eager-first','--resident-first','--prior-kv-pilot','retained.json']
        entry.validate_scope(good)
        for flag in ('--bootstrap','--worker','--session','--root'):
            with self.subTest(flag=flag),self.assertRaises(AssertionError):entry.validate_scope(good+[flag])


if __name__ == '__main__': unittest.main()
