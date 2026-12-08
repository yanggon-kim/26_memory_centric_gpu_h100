"""Synthetic CPU end-to-end review using real source, archive and process readers."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import read_common as common
import read_model_phase as reader
import test_model_phase_data as data_fixture

REAL_REPO=common.REPO

class SyntheticIntegration(unittest.TestCase):
    def write(self,p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d))
    def archive(self,root,base):
        files=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=common.sha(p)) for p in root.rglob('*') if p.is_file()]
        manifest=root/'results/archive_content_manifest_fixture.json';self.write(manifest,dict(files=files))
        archive=base/(root.name+'.tar.gz')
        with tarfile.open(archive,'w:gz') as tar:
            for row in files:tar.add(root/row['path'],arcname=root.name+'/'+row['path'])
            tar.add(manifest,arcname=root.name+'/'+str(manifest.relative_to(root)))
        self.write(root/'results/archive_transfer_fixture.json',dict(status='archive_transfer_verified',every_archive_member_verified=True,
            archive=str(archive),archive_sha256=common.sha(archive),source_manifest=str(manifest),manifest_sha256=common.sha(manifest)))
    def fixture(self,base):
        declaration=common.load(common.DECLARATION)
        for name,digest in declaration['numerical_files'].items():
            p=base/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REAL_REPO/name,p)
            assert common.sha(p)==digest
        private=base/'private';private.mkdir()
        for name,digest in declaration['orchestration_files'].items():
            shutil.copyfile(common.DECLARATION.parent.parent/name,private/name);assert common.sha(private/name)==digest
        declared=private/'results/activation.json';self.write(declared,declaration)
        pipeline=base/'h200'/('fixture_job'+common.JOB+'_paired_pipeline_model_clock')
        root=pipeline/'model_phase';parent=pipeline.with_name(pipeline.name[:-len('_model_clock')])
        session=dict(slurm_job_id=common.JOB,frozen_source_identity=common.NUM,gpu_uuid='GPU-CPU-fixture',
            python='/CPUfixture/python',frozen_source_root='/CPUfixture/frozen',expected_hostname='CPUfixture')
        self.write(root/'session.json',session)
        for name,digest in declaration['numerical_files'].items():
            if Path(name).parent==Path('scripts') and Path(name).suffix=='.py':
                p=root/'environment/source_snapshots'/(digest+'.py');p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(base/name,p)
        data,ledger,_,samples=data_fixture.ModelData().fixture()
        cfg=dict(model_id='Qwen/Qwen2.5-32B-Instruct',model_revision='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd',
            precision='BF16',seed=20261013,batch_sizes=[1],context_lengths=[16384],warmup_trials=3,trials=3,engine={})
        data.update(config=cfg,hardware={'uuid':session['gpu_uuid']},versions=dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0'))
        anchor=copy.deepcopy(data);anchor.pop('model_phase_protocol');anchor['baseline_comparison_eligible']=True
        for trial in anchor['cases'][0]['trials']:
            trial.pop('model_phase_protocol');trial.pop('model_prequeue_conditioning')
        cfg_path=root/'configs/fixture.json';self.write(cfg_path,cfg)
        source=root/'runs/stock_full64_smoke/run.json';self.write(source,anchor)
        hf=root/'results/stock_full64_smoke_hf.json'
        self.write(hf,dict(status='passed',gpu_uuid=session['gpu_uuid'],source_sha256=common.sha(source),dynamic_cache_gate_passed=True,
            warmups=[{}]*3,trials=[{}]*3,static_cache_gate=dict(status='passed',passed=True,warmups=[{}]*3,trials=[{}]*3,
                adapter_sha256=declaration['numerical_files']['scripts/software_decode_experiments.py'])))
        target=root/'runs/stock_model_phase_a0';self.write(target/'run.json',data)
        ledger.update(reference_run=str(source),reference_run_sha256=common.sha(source),strict_reference=str(hf),strict_reference_sha256=common.sha(hf),
            source_sha256={n:declaration['numerical_files']['scripts/'+n] for n in ('h200_model_prefill_clock.py','model_prefill_condition.py')})
        self.write(target/'model_prefill_clock.json',ledger)
        scripts=Path(session['frozen_source_root'])/'scripts';py=session['python'];uuid=session['gpu_uuid']
        commands=[('stock_full64_smoke',[py,str(scripts/'controlled_vllm_experiments.py'),'--config',str(cfg_path),'--gpu-uuid',uuid,'--output',str(source.parent),'--mode','timing','--generated-tokens','64']),
            ('stock_full64_smoke_hf',[py,str(scripts/'hf_full_reference.py'),'--source-run',str(source),'--gpu-uuid',uuid,'--output',str(hf)]),
            ('stock_model_phase_a0',[py,str(scripts/'h200_startup_diagnostic.py'),'--entry','h200_model_prefill_clock.py','--','--config',str(cfg_path),'--gpu-uuid',uuid,'--output',str(target),'--acquisition','0','--reference-run',str(source),'--strict-reference',str(hf)])]
        processes=[]
        for index,(label,command) in enumerate(commands):
            pid=100+index;log=root/'logs'/(label+'.log');log.parent.mkdir(exist_ok=True);log.write_text('Synthetic CPU fixture only\n')
            monitor=root/'results/monitors'/(label+'.jsonl');monitor.parent.mkdir(exist_ok=True)
            monitor.write_text(''.join(json.dumps(dict(s,gpu_uuid=uuid,pids=[pid],owned_ancestry={str(pid):True}))+'\n' for s in samples))
            process=dict(command=command,status='complete',exit_code=0,pid=pid,source_freeze_identity=common.NUM,
                actual_loaded_supervisor_source_sha256=declaration['numerical_files']['scripts/h200_session.py'],
                script_sha256={Path(n).name:d for n,d in declaration['numerical_files'].items() if Path(n).parent==Path('scripts') and Path(n).suffix=='.py'},
                allocation_verification=dict(job_id=common.JOB,hostname='CPUfixture',state='RUNNING',effective_launch_cutoff_unix_s=1000),
                monitor=dict(source=str(monitor),failure=None),log_sha256=common.sha(log))
            self.write(root/'results/processes'/(label+'.json'),process);processes.append(process)
            self.write(root/'results/idle_checks'/(label+'.json'),dict(passed=True,required_idle_s=10))
        from model_clock_case import phase_records
        from shoreline_campaign import clock_qualification
        service,submitted=phase_records(data,[[42]*64]);monitor=processes[-1]['monitor']['source']
        self.write(root/'results/model_phase_pilot.json',dict(status='stock_model_phase_pilot_clock_rejected',
            gpu_uuid=uuid,source_identity=common.NUM,process=processes[-1],run=str(target/'run.json'),run_sha256=common.sha(target/'run.json'),
            ledger=str(target/'model_prefill_clock.json'),ledger_sha256=common.sha(target/'model_prefill_clock.json'),
            service_clock=clock_qualification({'cases':[{'trials':service}]},monitor),submit_clock=clock_qualification({'cases':[{'trials':submitted}]},monitor),
            interior_clock_samples_per_trial={'service':[1]*3,'submission':[1]*3},producer_timing_qualified=False,serving_qualified=False))
        self.write(parent/'environment/admission.json',dict(job_id=common.JOB,numerical_source_identity=common.NUM,orchestration_files=declaration['orchestration_files'],
            uuid_roles=dict(model_clock=uuid,prefill_budget='GPU-other'),cutoff_unix_s=1000))
        self.write(parent/'results/worker_outcome.json',dict(children=[dict(kind='model_clock',root=str(pipeline),exit_code=0)],safe_to_archive=True,
            thermal_qualification=[dict(gpu_uuid=uuid,passed=True,blocked=None)]))
        thermal=parent/'environment/thermal_model_clock';self.write(thermal/'initial.json',dict(thermal_active=False))
        (thermal/'samples.jsonl').write_text(json.dumps(dict(gpu_uuid=uuid,thermal_active=False))+'\n')
        for owned in (parent,pipeline):
            self.write(owned/'results/publications/fixture.json',dict(status='completed',returncode=0,cleanup_complete=True,remaining_pids=[]))
        self.archive(pipeline,base);self.archive(parent,base)
        return root,declared
    def execute(self,base,root,declaration):
        previous=common.module('integration_strict',common.HERE.parent/'pipeline_review_16726763/read_phase_provenance.py')
        helper=common.module('integration_archive',common.HERE.parent/'allocation_closeout_16473859/review.py')
        previous.REPO=base;helper.REPO=base
        original=common.module
        def dispatch(name,path):
            if name=='R40_strict_seal':return previous
            if name=='R40_archive':return helper
            return original(name,path)
        raw='\n'.join(j+'|COMPLETED|0:0' for j in [common.JOB,common.JOB+'.batch',common.JOB+'.extern',common.JOB+'.0'])
        old_path=list(sys.path)
        try:
            with patch.object(common,'REPO',base),patch.object(common,'DECLARATION',declaration),patch.object(common,'module',side_effect=dispatch),patch.object(common.subprocess,'check_output',return_value=raw):
                return reader.review(root)
        finally:sys.path[:]=old_path
    def test_real_complete_wrapper_preserves_clock_failure_without_performance_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);root,declaration=self.fixture(base);result=self.execute(base,root,declaration)
            self.assertEqual(result['status'],'stock_model_phase_pilot_independently_reproduced')
            self.assertFalse(result['original_clock_gate_passed']);self.assertFalse(result['producer_timing_qualified'])
            self.assertEqual(result['independent_acquisitions'],1);self.assertEqual(len(result['rows']),6)
            self.assertTrue(result['source_process_and_archives_verified']);self.assertIsNone(result['primary_J_per_token'])
    def test_changed_local_data_fails_even_with_original_archive_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);root,declaration=self.fixture(base);(root/'runs/stock_model_phase_a0/run.json').write_text('{}')
            with self.assertRaises(AssertionError):self.execute(base,root,declaration)
    def test_unclosed_publisher_is_rejected_before_archive_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);root,declaration=self.fixture(base)
            parent=root.parent.with_name(root.parent.name[:-len('_model_clock')])
            p=parent/'results/publications/fixture.json';state=common.load(p);state['cleanup_complete']=False;self.write(p,state)
            with patch.object(common,'seal') as seal:
                with self.assertRaises(AssertionError):self.execute(base,root,declaration)
                seal.assert_not_called()

if __name__=='__main__':unittest.main()
