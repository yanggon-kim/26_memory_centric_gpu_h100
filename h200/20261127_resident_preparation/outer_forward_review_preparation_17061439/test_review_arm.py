"""CPU review admission/reference fixtures; no real Slurm/archive/GPU review."""
import hashlib
import importlib.util
import json
import shutil
import sqlite3
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('terminal_arm_review_candidate',Path(__file__).with_name('review_arm.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


class Review(unittest.TestCase):
    def profiler_fixture(self):
        if hasattr(self,'_profiler'):return self._profiler
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root=Path(temporary.name);binary=root/'tool/nsys';binary.parent.mkdir();binary.write_bytes(b'explicit tool fixture')
        plan=dict(bundle_root=str(binary.parent),nsys_relative='nsys',nsys_sha256=sha(binary),version_stdout='2026fixture')
        planpath=root/'configs/h200_nsight_2026_cli.json';put(planpath,plan)
        binding=dict(protocol='nsight_cli_user_bundle_v1',job_id='123',hostname='owned',plan_sha256=sha(planpath),
            nsys=str(binary),nsys_sha256=sha(binary),version_stdout='2026fixture')
        session=dict(slurm_job_id='123',expected_hostname='owned',nsight_toolchain=binding)
        patched=patch.object(module,'REPO',root);patched.start();self.addCleanup(patched.stop)
        self._profiler=(str(binary),session);return self._profiler

    def test_explicit_profiler_binding_rejects_changed_binary(self):
        binary,session=self.profiler_fixture();self.assertEqual(module.profiler_binary(session),binary)
        Path(binary).write_bytes(b'changed')
        with self.assertRaises(AssertionError):module.profiler_binary(session)

    def test_no_implicit_profiler_fallback_in_R49_reader(self):
        with self.assertRaises(KeyError):module.profiler_binary(dict(cuda_home='/cuda'))

    def recovered_owner_fixture(self):
        fixture_module=module.module('cpu_owner_recovery_fixture',module.PREP/'outer_forward_owner_recovery_preparation_17061439/test_recovery.py')
        f=fixture_module.Recovery.fixture(self)
        fixture_module.Recovery.recover(self,f)
        code=f['prep']/'outer_forward_owner_recovery_preparation_17061439/recover_owner.py';code.parent.mkdir()
        shutil.copyfile(module.PREP/'outer_forward_owner_recovery_preparation_17061439/recover_owner.py',code)
        return f

    def owner_closure(self,f,seal):
        original=module.load(f['owner']/'results/outcome.json');admission=module.load(f['owner']/'environment/admission.json')
        declaration=module.load(f['declaration'])
        with patch.object(module,'PREP',f['prep']):
            return module.admit_owner_closure(f['owner'],f['parent'],original,admission,f['declaration'],'123',
                declaration['numerical_identity'],module.retained.Inputs(),seal,f['output']/'results/closure.json')

    def test_recovered_closure_retains_starting_status_and_requires_archive_callback(self):
        f=self.recovered_owner_fixture();before=sha(f['owner']/'results/outcome.json');sealed=[]
        effective,proof=self.owner_closure(f,lambda root:sealed.append(root))
        self.assertEqual(sealed,[f['output']]);self.assertEqual(effective['status'],'starting')
        self.assertIsNone(effective['final_publication_root'])
        self.assertEqual(proof['original_owner_status'],'starting')
        self.assertEqual(sha(f['owner']/'results/outcome.json'),before)

    def test_recovery_archive_failure_prevents_closure_admission(self):
        f=self.recovered_owner_fixture()
        def reject(root):raise AssertionError('fixture recovery archive unverified')
        with self.assertRaisesRegex(AssertionError,'archive unverified'):self.owner_closure(f,reject)

    def test_recovery_owner_binding_hash_cannot_be_substituted(self):
        f=self.recovered_owner_fixture();path=f['output']/'results/closure.json';data=module.load(path)
        data['source_owner_outcome_sha256']='changed';put(path,data)
        with self.assertRaises(AssertionError):self.owner_closure(f,lambda root:None)

    def preflight_fixture(self):
        from software_decode_experiments import digest
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        parent=Path(temporary.name);root=parent/'eager_worker_stock/references'
        configs=[];rows=[];requests=[];files={}
        for i,role in enumerate(('producer','consumer')):
            input_hash=hashlib.sha256(('fixture document'+str(i)).encode()).hexdigest()
            files['configs/workloads/h200_eager_document'+str(i)+'.json']=input_hash
            config=dict(eager_worker_input=dict(protocol='representative_text_v1',workload_sha256=input_hash))
            prompt=[[i+1]*4096];prompt_hash=digest(prompt)
            path=root/role/'runs/reference/run.json'
            put(path,dict(config=config,cases=[dict(prompt_ids=prompt,prompt_sha256=prompt_hash)],workload=dict(file_sha256=input_hash)))
            configs.append(config);rows.append(dict(prompt_ids=prompt,prompt_sha256=prompt_hash,encoded_tokens=5000,workload_sha256=input_hash))
            requests.append(dict(reference_run=str(path),reference_run_sha256=sha(path)))
        put(root/'eager_preflight_configs.json',configs)
        put(root/'eager_workload_preflight.json',dict(status='CPU_tokenized_distinct_complete_inputs',GPU_execution=False,
            CUDA_initialized=False,tokenizer_revision='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd',
            config_sha256=sha(root/'eager_preflight_configs.json'),rows=rows))
        return parent,dict(requests=requests),files

    def test_staged_preflight_binds_actual_prefixes_to_declared_input_hashes(self):
        parent,pair,files=self.preflight_fixture()
        result=module.reference_preflight(parent,pair,files,module.retained.Inputs())
        self.assertTrue(result['canonical_input_hashes_verified'])
        self.assertEqual(len(set(result['prompt_sha256'])),2)

    def test_changed_preflight_prefix_or_declared_input_hash_rejects(self):
        for mode in ('prefix','source_hash'):
            parent,pair,files=self.preflight_fixture()
            if mode=='prefix':
                path=parent/'eager_worker_stock/references/eager_workload_preflight.json'
                data=json.loads(path.read_text());data['rows'][0]['prompt_ids'][0][0]=77;put(path,data)
            else:files['configs/workloads/h200_eager_document0.json']='wrong'
            with self.assertRaises(AssertionError):module.reference_preflight(parent,pair,files,module.retained.Inputs())

    def export_fixture(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        base=Path(temporary.name)
        (base/'profiles').mkdir();(base/'logs').mkdir()
        report=base/'profiles/eager_worker.nsys-rep';report.write_bytes(b'fixture report')
        database=base/'profiles/eager_worker.sqlite'
        with sqlite3.connect(database) as db:
            for table in ('CUPTI_ACTIVITY_KIND_KERNEL','NVTX_EVENTS'):
                db.execute('CREATE TABLE '+table+' (id INTEGER)');db.execute('INSERT INTO '+table+' VALUES (1)')
        log=base/'logs/eager_worker_export.log';log.write_text('fixture export\n')
        value=dict(status='nonempty_export_external_kernel_review_pending',returncode=0,
            cleanup=dict(cleanup_complete=True,remaining_live_pids=[]),report=str(report),database=str(database),
            report_sha256=sha(report),database_sha256=sha(database),log_sha256=sha(log),
            command=[self.profiler_fixture()[0],'export','--type=sqlite','--output='+str(database),str(report)],
            table_counts=dict(CUPTI_ACTIVITY_KIND_KERNEL=1,NVTX_EVENTS=1))
        put(base/'results/eager_worker_export.json',value)
        return base,value

    def check_export(self,base,value):
        return module.export_contract(base,self.profiler_fixture()[1],value,module.retained.Inputs())

    def test_closed_export_receipt_matches_actual_sqlite_counts(self):
        base,value=self.export_fixture();result=self.check_export(base,value)
        self.assertEqual(result['table_counts'],value['table_counts'])
        self.assertEqual(result['database_sha256'],value['database_sha256'])

    def test_changed_export_report_or_log_rejects(self):
        base,value=self.export_fixture();report=Path(value['report']);raw=report.read_bytes();report.write_bytes(b'changed')
        with self.assertRaises(AssertionError):self.check_export(base,value)
        report.write_bytes(raw);(base/'logs/eager_worker_export.log').write_text('changed')
        with self.assertRaises(AssertionError):self.check_export(base,value)

    def test_partial_export_or_live_cleanup_rejects(self):
        for field,changed in [('status','partial_or_failed'),('returncode',1),('cleanup',dict(cleanup_complete=False,remaining_live_pids=[999]))]:
            base,value=self.export_fixture();value[field]=changed;put(base/'results/eager_worker_export.json',value)
            with self.assertRaises(AssertionError):self.check_export(base,value)

    def test_export_reported_counts_must_match_actual_tables(self):
        base,value=self.export_fixture();value['table_counts']['NVTX_EVENTS']=2;put(base/'results/eager_worker_export.json',value)
        with self.assertRaises(AssertionError):self.check_export(base,value)

    def test_live_accounting_prevents_all_run_input_reads(self):
        with patch.object(module.contracts.subprocess,'check_output',return_value='123|PENDING|0:0\n'),patch.object(module.retained,'Inputs') as reader:
            with self.assertRaises(AssertionError):module.review('/missing','/missing','123','/missing','green112')
            reader.assert_not_called()

    def test_terminal_wrong_root_rejected_before_input_reads(self):
        raw='\n'.join(name+'|COMPLETED|0:0' for name in ('123','123.batch','123.extern','123.0'))
        with patch.object(module.contracts.subprocess,'check_output',return_value=raw),patch.object(module.retained,'Inputs') as reader:
            with self.assertRaises(AssertionError):module.review('/wrong','/wrong','123','/missing','green112')
            reader.assert_not_called()

    def test_exact_profile_command_keeps_capture_scope_and_owned_uuid(self):
        session=dict(frozen_source_root='/frozen',cuda_home='/cuda',python='/python',gpu_uuid='GPU-a')
        binary,binding=self.profiler_fixture();session.update(binding)
        command=module.expected_profile(Path('/case'),session,Path('/pair.json'),'consumer')
        self.assertEqual(command[:2],[binary,'profile'])
        self.assertIn('--capture-range=cudaProfilerApi',command)
        self.assertIn('--cuda-graph-trace=node',command)
        self.assertEqual(command[-4:],['--gpu-uuid','GPU-a','--output','/case/runs/finite'])

    def fixture(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        parent=Path(temporary.name);base=parent/'eager_worker_stock/references/producer'
        session=dict(slurm_job_id='123',gpu_uuid='GPU-a',expected_hostname='host',python='/python',frozen_source_root='/frozen')
        config=dict(precision='BF16',seed=20261013,model_id='Qwen/Qwen2.5-32B-Instruct',
            model_revision='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd',
            config_sha256='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e',
            batch_sizes=[1],context_lengths=[4096],generated_tokens=64,warmup_trials=3,trials=3)
        ids=[list(range(64))]
        case=dict(batch_size=1,context_length=4096,generated_tokens=64,prompt_ids=[[1]*4096],
            warmup_output_ids=[ids]*3,output_digests_identical=True,
            trials=[dict(output_ids=ids,prefill_barrier=dict(passed=True),decode_iterations=63) for _ in range(3)])
        data=dict(status='complete',cases=[case],config=config,hardware=dict(uuid='GPU-a',name='H200',sm_count=132),
            versions=dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0'),
            engine_settings=dict(enforce_eager=True,max_num_seqs=1,dtype='bfloat16'),workload=dict(version='representative_text_v1'))
        source=base/'runs/reference/run.json';hf_path=base/'results/reference_HF.json';session_path=base/'session.json'
        put(source,data);put(session_path,session);put(base/'configs/reference.json',config)
        put(base/'results/current_process.json',dict(status='idle'))
        hf=dict(status='passed',dynamic_cache_gate_passed=True,source_sha256=sha(source),gpu_uuid='GPU-a',warmups=[{}]*3,trials=[{}]*3,
            static_cache_gate=dict(status='passed',passed=True,warmups=[{}]*3,trials=[{}]*3,adapter_sha256='adapter'))
        put(hf_path,hf)
        request=dict(reference_run=str(source),reference_run_sha256=sha(source),HF_reference=str(hf_path),
            HF_reference_sha256=sha(hf_path),reference_session=str(session_path),reference_session_sha256=sha(session_path))
        return NS(parent=parent,base=base,source=source,hf_path=hf_path,data=data,hf=hf,request=request)

    def check(self,f):
        return module.reference(f.request,f.parent,{'scripts/software_decode_experiments.py':'adapter'},'123',1000,module.retained.Inputs())

    def test_reference_metadata_and_exact_process_dispatch(self):
        f=self.fixture()
        with patch.object(module.contracts,'process_contract',return_value={'fixture':True}) as checked:
            session,data,proof=self.check(f)
            self.assertEqual(checked.call_count,2)
            source,hf=checked.call_args_list
            self.assertEqual(source.args[5:7],('finite_stock_reference','controlled_vllm_experiments.py'))
            self.assertEqual(hf.args[5:7],('finite_HF_reference','hf_full_reference.py'))
            self.assertEqual(source.args[-1],f.source.parent)
            self.assertEqual(hf.args[-1],f.hf_path)

    def test_wrong_full_output_shape_rejected_before_process_dispatch(self):
        f=self.fixture();f.data['cases'][0]['context_length']=1024;put(f.source,f.data)
        f.request['reference_run_sha256']=sha(f.source);f.hf['source_sha256']=sha(f.source);put(f.hf_path,f.hf);f.request['HF_reference_sha256']=sha(f.hf_path)
        with patch.object(module.contracts,'process_contract') as checked:
            with self.assertRaises(AssertionError):self.check(f)
            checked.assert_not_called()

    def test_weakened_static_gate_repetition_rejected(self):
        f=self.fixture();f.hf['static_cache_gate']['trials']=[{}]*2;put(f.hf_path,f.hf);f.request['HF_reference_sha256']=sha(f.hf_path)
        with patch.object(module.contracts,'process_contract') as checked:
            with self.assertRaises(AssertionError):self.check(f)
            checked.assert_not_called()

    def test_reference_from_outside_stock_cohort_rejected(self):
        f=self.fixture();f.request['reference_session']=str(f.parent/'elsewhere/session.json')
        with self.assertRaises(AssertionError):self.check(f)


if __name__=='__main__':unittest.main()
