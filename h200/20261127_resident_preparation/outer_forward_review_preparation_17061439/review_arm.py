"""Read-only future eager arm review; terminal admission precedes run reads."""
import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path
import sys
import sqlite3
import traceback

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


contracts=module('eager_terminal_source_contracts',HERE/'contracts.py')
retained=module('retained_finite_payload_review',PREP/'native_finite_review_preparation_16374593/review_capture.py')
sha,load=contracts.sha,contracts.load


def profiler_binary(session):
    binding=session['nsight_toolchain']
    assert binding['protocol']=='nsight_cli_user_bundle_v1'
    assert binding['job_id']==session['slurm_job_id'] and binding['hostname']==session['expected_hostname']
    assert binding['plan_sha256']==sha(REPO/'configs/h200_nsight_2026_cli.json')
    plan=load(REPO/'configs/h200_nsight_2026_cli.json')
    binary=Path(plan['bundle_root'])/plan['nsys_relative']
    assert binding['nsys']==str(binary) and binding['nsys_sha256']==plan['nsys_sha256']==sha(binary)
    assert binding['version_stdout']==plan['version_stdout']
    return str(binary)


def expected_profile(base,session,pair_path,role):
    scripts=Path(session['frozen_source_root'])/'scripts'
    return list(map(str,[profiler_binary(session),'profile',
        '--sample=none','--cpuctxsw=none','--trace=cuda,nvtx','--cuda-graph-trace=node',
        '--capture-range=cudaProfilerApi','--capture-range-end=stop',
        '--output='+str(base/'profiles/eager_worker'),session['python'],scripts/'h200_eager_native_capture.py',
        '--pair-config',pair_path,'--role',role,'--gpu-uuid',session['gpu_uuid'],'--output',base/'runs/finite']))


def reference(request,parent,files,job,cutoff,inputs):
    from h200_priority_campaign import valid_tokens,strict_reference_record
    source=Path(request['reference_run']).resolve();hf_path=Path(request['HF_reference']).resolve()
    session_path=Path(request['reference_session']).resolve();base=session_path.parent
    assert base.is_relative_to(parent/'eager_worker_stock/references')
    assert source==base/'runs/reference/run.json' and hf_path==base/'results/reference_HF.json'
    data=inputs.checked(source,request['reference_run_sha256'])
    hf=inputs.checked(hf_path,request['HF_reference_sha256'])
    session=inputs.checked(session_path,request['reference_session_sha256'])
    assert valid_tokens(data) and strict_reference_record(hf,request['reference_run_sha256'])
    assert session['slurm_job_id']==job and data['hardware']['uuid']==hf['gpu_uuid']==session['gpu_uuid']
    assert 'H200' in data['hardware']['name'] and data['hardware']['sm_count']==132
    assert data['versions']==dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0')
    cfg=data['config'];assert cfg['precision']=='BF16' and cfg['seed']==20261013
    assert cfg['model_id']=='Qwen/Qwen2.5-32B-Instruct' and cfg['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert cfg['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
    assert not cfg.get('decode_conditioning') and cfg['batch_sizes']==[1] and cfg['context_lengths']==[4096]
    assert cfg['generated_tokens']==64 and cfg['warmup_trials']==cfg['trials']==3
    case=data['cases'][0]
    assert case['batch_size']==1 and case['context_length']==4096 and case['generated_tokens']==64
    assert len(case['prompt_ids'])==1 and len(case['prompt_ids'][0])==4096
    assert data['engine_settings']['enforce_eager'] is True and data['engine_settings']['max_num_seqs']==1
    assert data['engine_settings']['dtype']=='bfloat16' and data['engine_settings'].get('quantization') is None
    assert data['workload']['version']=='representative_text_v1'
    for gate in (hf,hf['static_cache_gate']):
        assert all(len(gate[kind])==3 for kind in ('warmups','trials'))
    assert hf['static_cache_gate']['adapter_sha256']==files['scripts/software_decode_experiments.py']
    config_path=base/'configs/reference.json';assert inputs.read(config_path)==cfg
    scripts=Path(session['frozen_source_root'])/'scripts';py=session['python']
    source_command=[py,scripts/'controlled_vllm_experiments.py','--config',config_path,
        '--gpu-uuid',session['gpu_uuid'],'--mode','timing','--generated-tokens','64','--output',source.parent]
    hf_command=[py,scripts/'hf_full_reference.py','--source-run',source,'--gpu-uuid',session['gpu_uuid'],'--output',hf_path]
    proofs=[]
    for label,entry,command,output in [('finite_stock_reference','controlled_vllm_experiments.py',source_command,source.parent),
            ('finite_HF_reference','hf_full_reference.py',hf_command,hf_path)]:
        proofs.append(contracts.process_contract(base,session,files,job,cutoff,label,entry,command,output))
    assert inputs.read(base/'results/current_process.json')['status']=='idle'
    return session,data,dict(source=str(source),source_sha256=sha(source),HF_reference=str(hf_path),
        HF_reference_sha256=sha(hf_path),processes=proofs)


def export_contract(base,session,profile,inputs):
    receipt=inputs.read(base/'results/eager_worker_export.json')
    assert receipt==profile and receipt['status']=='nonempty_export_external_kernel_review_pending'
    assert receipt['returncode']==0 and receipt['cleanup']['cleanup_complete'] is True
    assert not receipt['cleanup']['remaining_live_pids']
    report=base/'profiles/eager_worker.nsys-rep';database=base/'profiles/eager_worker.sqlite'
    assert receipt['report']==str(report) and receipt['database']==str(database)
    assert report.stat().st_size>0 and database.stat().st_size>0
    assert sha(report)==receipt['report_sha256'] and sha(database)==receipt['database_sha256']
    assert sha(base/'logs/eager_worker_export.log')==receipt['log_sha256']
    assert receipt['command']==[str(profiler_binary(session)),'export','--type=sqlite',
        '--output='+str(database),str(report)]
    db=sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)
    try:counts={table:db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
        for table in ('CUPTI_ACTIVITY_KIND_KERNEL','NVTX_EVENTS')}
    finally:db.close()
    assert counts==receipt['table_counts'] and all(count>0 for count in counts.values())
    return dict(report=str(report),report_sha256=sha(report),database=str(database),database_sha256=sha(database),table_counts=counts)


def reference_preflight(parent,pair,files,inputs):
    from software_decode_experiments import digest
    root=parent/'eager_worker_stock/references'
    preflight=inputs.read(root/'eager_workload_preflight.json')
    configs=inputs.read(root/'eager_preflight_configs.json')
    assert preflight['status']=='CPU_tokenized_distinct_complete_inputs'
    assert preflight['GPU_execution'] is False and preflight['CUDA_initialized'] is False
    assert preflight['tokenizer_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert preflight['config_sha256']==sha(root/'eager_preflight_configs.json')
    assert len(configs)==len(preflight['rows'])==len(pair['requests'])==2
    prompts=[]
    for index,(request,config,row) in enumerate(zip(pair['requests'],configs,preflight['rows'])):
        expected=files['configs/workloads/h200_eager_document'+str(index)+'.json']
        data=inputs.checked(request['reference_run'],request['reference_run_sha256'])
        assert data['config']==config
        prompt=data['cases'][0]['prompt_ids'];assert len(prompt)==1 and len(prompt[0])==4096
        assert prompt==row['prompt_ids'] and data['cases'][0]['prompt_sha256']==row['prompt_sha256']==digest(prompt)
        assert row['encoded_tokens']>=4096
        assert data['workload']['file_sha256']==row['workload_sha256']==config['eager_worker_input']['workload_sha256']==expected
        assert config['eager_worker_input']['protocol']=='representative_text_v1'
        prompts.append(prompt)
    assert prompts[0]!=prompts[1]
    return dict(preflight=str(root/'eager_workload_preflight.json'),sha256=sha(root/'eager_workload_preflight.json'),
        prompt_sha256=[row['prompt_sha256'] for row in preflight['rows']],canonical_input_hashes_verified=True)


def admit_owner_closure(owner,parent,original,admission,declaration_path,job,identity,inputs,seal,closure_path):
    required=('publication_evidence','closed_publisher_roots','final_publication_root')
    if all(key in original for key in required):
        assert closure_path is None, 'do not substitute recovered metadata for a final owner closure'
        return original,None
    assert closure_path is not None, 'owner closure incomplete; separately archived terminal reconstruction required'
    path=Path(closure_path).resolve();root=path.parent.parent
    assert root.is_relative_to(PREP) and path==root/'results/closure.json'
    seal(root)
    closure=inputs.read(path)
    assert closure['status']=='terminal_owner_closure_reconstructed_from_closed_publishers'
    assert closure['job_id']==job and closure['numerical_identity']==identity
    assert closure['original_owner']==str(owner) and closure['original_parent']==str(parent)
    assert closure['original_owner_status']==original['status']
    assert closure['source_declaration_sha256']==sha(declaration_path)
    assert closure['source_owner_outcome_sha256']==sha(owner/'results/outcome.json')
    assert closure['source_owner_admission_sha256']==sha(owner/'environment/admission.json')
    assert closure['source_publication_journal_sha256']==sha(owner/'results/publication_journal.json')
    assert closure['recovery_implementation_sha256']==sha(PREP/'outer_forward_owner_recovery_preparation_17061439/recover_owner.py')
    contracts.terminal('\n'.join('|'.join(row) for row in closure['terminal_accounting']),job)
    journal=inputs.read(owner/'results/publication_journal.json')
    assert journal['records']==closure['closed_publisher_roots']
    assert closure['scientific_qualified'] is False and closure['actual_decoder_kernel_restriction_qualified'] is False
    assert closure['final_publication_root'] is None
    assert Path(closure['publication_evidence']).resolve()==root/'publication_evidence'
    publisher_roots=[Path(record['root']).resolve() for record in closure['closed_publisher_roots']]
    assert publisher_roots and len(publisher_roots)==len(set(publisher_roots))
    assert publisher_roots==[owner.with_name(owner.name+'_publisher_'+str(index).zfill(3)) for index in range(1,len(publisher_roots)+1)]
    expected_sources={str(Path(declaration_path).resolve()),str(owner/'results/outcome.json'),
        str(owner/'environment/admission.json'),str(owner/'results/publication_journal.json')}
    for publisher_root in publisher_roots:
        expected_sources.update(str(publisher_root/relative) for relative in ('results/publication.json','logs/publication.log'))
    assert set(closure['source_input_sha256'])==expected_sources
    for source,digest in closure['source_input_sha256'].items():
        source=Path(source).resolve()
        assert source==Path(declaration_path).resolve() or source.is_relative_to(owner) or any(source.is_relative_to(p) for p in publisher_roots)
        assert sha(source)==digest
    effective=dict(original,**{key:closure[key] for key in required},publication_evidence_sha256=closure['publication_evidence_sha256'])
    return effective,dict(root=str(root),closure=str(path),sha256=sha(path),original_owner_status=original['status'],
        scope='Recovered administrative closure only. Original owner remains unchanged; all measurement gates still apply.')


def review(parent,owner,job,declaration_path,arm,closure_path=None):
    assert arm in ('stock','green132','green112')
    reviewers={str(path):sha(path) for path in (Path(__file__),HERE/'contracts.py',HERE/'semantic_launches.py',
        PREP/'native_finite_review_preparation_16374593/review_capture.py',
        PREP/'allocation_closeout_16473859/review.py',PREP/'pipeline_review_16726763/read_phase_provenance.py',
        PREP/'eager_kernel_review_preparation_16951498/read_kernels.py',
        PREP/'outer_forward_owner_recovery_preparation_17061439/recover_owner.py')}
    def admitted(accounting):
        parent_root,owner_root=Path(parent).resolve(),Path(owner).resolve()
        assert parent_root.parent==owner_root.parent==REPO/'h200'
        assert parent_root.name.endswith('_job'+job+'_native_functional_c4096_eagerref_finite_eager_workers')
        assert owner_root.name.endswith('_job'+job+'_eager_owner')
        inputs=retained.Inputs();declaration_path_resolved=Path(declaration_path).resolve()
        declaration=inputs.read(declaration_path_resolved)
        actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
            for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        private_root=declaration_path_resolved.parent.parent
        private={str(p.relative_to(private_root)):sha(p) for p in private_root.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
        identity=contracts.source_contract(declaration,actual,private)
        archive=module('eager_arm_strict_archive',PREP/'allocation_closeout_16473859/review.py')
        sealer=module('eager_arm_strict_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py')
        archives=[];sealed={}
        def seal(root):
            root=Path(root).resolve()
            proof,hashes=sealer.seal(root,archive);archives.append(proof);sealed.update(hashes)
        seal(parent_root);seal(owner_root)
        owner_outcome=inputs.read(owner_root/'results/outcome.json')
        admission=inputs.read(owner_root/'environment/admission.json')
        assert owner_outcome['job_id']==job and owner_outcome['numerical_identity']==identity
        assert admission['source_declaration_sha256']==sha(declaration_path_resolved)
        visibility=admission['visibility'];assert visibility['slurm_job_id']==job
        assert len(set(visibility['gpu_uuids']))==2
        assert inputs.read(parent_root/'environment/allocated_visibility.json')==visibility
        slurm=inputs.read(parent_root/'environment/slurm.json');cutoff=slurm['cutoff_unix_s']
        fields=dict(v.split('=',1) for v in slurm['state'].split() if '=' in v)
        assert fields['JobId']==job and fields['JobState']=='RUNNING'
        assert fields['UserId'].endswith('(3449576)')
        assert fields['NodeList']==visibility['hostname'].split('.')[0]
        assert 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
        owner_outcome,recovered_closure=admit_owner_closure(owner_root,parent_root,owner_outcome,admission,
            declaration_path_resolved,job,identity,inputs,seal,closure_path)
        bundle=Path(owner_outcome['publication_evidence']).resolve()
        if recovered_closure is None:
            assert bundle==owner_root.with_name(owner_root.name+'_publication_evidence');seal(bundle)
        else:assert bundle==Path(recovered_closure['root'])/'publication_evidence'
        evidence=inputs.checked(bundle/'results/evidence.json',owner_outcome['publication_evidence_sha256'])
        assert evidence['records']==owner_outcome['closed_publisher_roots']
        for row in evidence['files']:
            assert sha(bundle/row['copy'])==row['sha256']==sha(row['original'])
        roots=[Path(r['root']).resolve() for r in owner_outcome['closed_publisher_roots']]
        final=Path(owner_outcome['final_publication_root']).resolve() if owner_outcome['final_publication_root'] else None
        final_present=final is not None and final.exists()
        if final_present:roots.append(final)
        assert len(roots)==len(set(roots))
        publisher_issues=[]
        for root in roots:
            assert root.parent==owner_root.parent and root.name.startswith(owner_root.name+'_publisher_')
            seal(root);receipt=inputs.read(root/'results/publication.json')
            assert receipt['cleanup']['cleanup_complete'] is True and not receipt['cleanup']['remaining_live_pids']
            assert sha(root/'logs/publication.log')==receipt['log_sha256']
            if receipt['status']!='remote_verified_after_closed_publisher':
                publisher_issues.append(dict(root=str(root),status=receipt['status'],error=receipt.get('error')))
        case=parent_root/('eager_worker_'+arm);pair_path=case/'pair/finite_pair.json'
        pair=inputs.read(pair_path);digest=sha(pair_path)
        assert pair['finite_semantic_protocol']=='native_finite_eager_module_NVTX_v2_outer_forward'
        outcome=inputs.read(case/'results/outcome.json');supervision=inputs.read(case/'pair/results/finite_pair_supervision.json')
        assert outcome['status']==supervision['status']=='finite_pair_artifact_checks_passed_external_gates_pending'
        assert supervision['pair_sha256']==digest and outcome['eager_control']['arm']==arm
        assert pair['job_id']==job and pair['hostname']==visibility['hostname']
        assert pair['protocol']=='native_distinct_finite_functional_v1' and pair['payload_proof'] is True
        assert pair['eager_worker_profile']=='native_eager_client_and_drain_capture_v1'
        assert pair['finite_completion_protocol']=='native_eager_finite_v1'
        if arm=='stock':assert 'eager_decoder_allocation' not in pair
        else:assert pair['eager_decoder_allocation']==dict(protocol='native_eager_B1C4096_green_v1',requested_sm_count=132 if arm=='green132' else 112)
        publication=case.parent/(case.name+'_publication_receipts')/'publication.json'
        published=inputs.read(publication)
        assert published['status']=='remote_verified_after_closed_publisher' and published['returncode']==0
        assert published['cleanup']['cleanup_complete'] is True and not published['cleanup']['remaining_live_pids']
        sys.path.insert(0,str(REPO/'scripts'))
        from h200_actor_completion import verify as verify_completion
        from native_actor_inputs import validate
        from native_finite_review import review as artifact_review
        from h200_review_native_transport import check_trials
        component=inputs.checked(pair['component_review'],pair['component_review_sha256'])
        assert Path(pair['component_review']).resolve()==parent_root/'transport/results/native_component_CPU_review.json'
        assert component['status']=='known_data_transport_functional_review_passed' and not component['errors']
        assert component['job_id']==job and set(component['gpu_uuids'])==set(visibility['gpu_uuids'])
        components={}
        for row in component['roles']:
            for key in ('session','process','run','monitor'):inputs.checked(row[key],row[key+'_sha256']) if key!='monitor' else inputs.data(row[key])
            assert sha(row['monitor'])==row['monitor_sha256']
            base=parent_root/'transport'/row['role'];session=inputs.read(base/'session.json')
            expected=[session['python'],Path(session['frozen_source_root'])/'scripts/h200_native_transport_probe.py',
                '--pair-config',parent_root/'transport/pair.json','--role',row['role'],
                '--gpu-uuid',session['gpu_uuid'],'--output',base/'runs/component']
            contracts.process_contract(base,session,actual,job,cutoff,'native_known_data_transport',
                'h200_native_transport_probe.py',expected,base/'runs/component',verify_completion=verify_completion)
            components[row['role']]=inputs.read(base/'runs/component/run.json')
        check_trials(components['producer']['trials'],components['consumer']['trials'])
        reference_proofs=[reference(request,parent_root,actual,job,cutoff,inputs)[2] for request in pair['requests']]
        preflight_proof=reference_preflight(parent_root,pair,actual,inputs)
        descriptors={};runs={};role_proofs={};sessions={}
        for index,role in enumerate(('producer','consumer')):
            base=case/'pair'/role
            session,run=retained.actor(base,pair,inputs,{name:value for name,value in actual.items() if Path(name).suffix=='.py'})
            assert session['nsight_toolchain']==inputs.read(parent_root/'environment/nsight_toolchain.json')
            assert session['slurm_job_id']==job and session['frozen_source_identity']==identity
            assert session['gpu_uuid']==visibility['gpu_uuids'][index] and run['hardware']['sm_count']==132
            role_proofs[role]=contracts.process_contract(base,session,actual,job,cutoff,'native_distinct_finite',
                'h200_eager_native_capture.py',expected_profile(base,session,pair_path,role),base/'runs/finite',
                require_completion=True,verify_completion=verify_completion)
            assert sha(base/'runs/finite/run.json')==supervision['roles'][role]['run_sha256']
            assert sha(base/'results/processes/native_distinct_finite.json')==supervision['roles'][role]['process_sha256']
            assert run['optional_dependencies']==component['optional_dependencies']
            descriptors[role]=validate(pair,session,role,session['gpu_uuid'],job,pair['hostname']);runs[role]=run
            sessions[role]=session
        assert descriptors['producer']==descriptors['consumer']
        reproduced=artifact_review(runs['producer'],runs['consumer'],descriptors['producer']['requests'],digest)
        assert inputs.read(case/'pair/results/finite_pair_artifact_review.json')==reproduced
        from h200_connector_timeline import read as read_timeline
        kernel_reader=module('eager_arm_kernel_context_reader',PREP/'eager_kernel_review_preparation_16951498/read_kernels.py')
        profiles={}
        semantic_reader=module('r49_semantic_launch_review',HERE/'semantic_launches.py')
        for role in ('producer','consumer'):
            base=case/'pair'/role
            export=export_contract(base,sessions[role],supervision['profiles'][role],inputs)
            gate=inputs.read(base/'runs/finite/eager_worker_capture_gate.json')
            process=inputs.read(base/'results/processes/native_distinct_finite.json')
            assert gate['actor_pid']==process['monitor']['completion_boundary']['actor_pid']
            timeline=read_timeline(Path(export['database']),gate['actor_pid'],'eager_worker_client_and_drain:'+role)
            semantic=semantic_reader.read(base,sessions[role],pair,role,actual,inputs,timeline,
                normalized_requests=descriptors[role]['requests'])
            contexts=sorted({r.get('greenContextId') or 0 for r in timeline['selected_kernels']})
            profiles[role]=dict(semantic_launch_review=semantic,export=export,actor_pid=gate['actor_pid'],captured_green_context_ids=contexts,
                correlated_kernel_count=timeline['selected_launch_correlated_kernel_records'],
                unresolved_API_kernel_records=timeline['missing_or_ambiguous_API_kernel_records'],
                outside_capture_launch_rowids=timeline['outside_selected_launch_window_kernel_rowids'],
                foreign_kernel_globalPids=timeline['foreign_kernel_globalPids'],
                instrumented_kernel_active_union_ns=timeline['selected_kernel_active_union_ns'],
                actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False)
            if role=='consumer' and arm!='stock':
                green=inputs.read(base/'runs/finite/eager_decoder_green.json')
                assert green['gpu_uuid']==runs[role]['gpu_uuid']
                assert green['requested_sm_count']==pair['eager_decoder_allocation']['requested_sm_count']
                profiles[role]['worker_steps']=kernel_reader.read(Path(export['database']),gate['actor_pid'],runs[role],green)
            elif role=='producer' or arm=='stock':
                profiles[role]['all_observed_capture_kernels_full_context']=(contexts==[0] and
                    not timeline['missing_or_ambiguous_API_kernel_records'] and
                    not timeline['outside_selected_launch_window_kernel_rowids'] and not timeline['foreign_kernel_globalPids'])
        inputs.unchanged();assert all(sha(path)==value for path,value in sealed.items())
        assert all(sha(path)==value for path,value in reviewers.items()), 'reviewer source changed during review'
        return dict(status='terminal_functional_structural_and_module_observations_completeness_review_pending',job_id=job,arm=arm,
            numerical_identity=identity,terminal_accounting=accounting,archives=archives,reviewer_sha256=reviewers,
            owner_status=owner_outcome['status'],recovered_owner_closure=recovered_closure,parent_publisher_issues=publisher_issues,
            owner_final_publication_present=final_present,reference_proofs=reference_proofs,preflight_proof=preflight_proof,role_proofs=role_proofs,
            artifact_review=reproduced,profiles=profiles,input_sha256={**sealed,**inputs.hashes},inputs_unchanged=True,
            actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,serving_qualified=False,
            primary_J_per_token=None,
            scope='Terminal/source/strict archive/reference/component/payload/process/completion and closed Nsight structural review. Unmatched launches and context issues remain explicit. Decoder semantics/trace completeness and quantitative timing/serving admission remain separate. No clean step latency, producer penalty, goodput, capacity or energy qualification.')
    return contracts.terminal_before_read(job,admitted)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--owner',type=Path,required=True)
    parser.add_argument('--job',required=True);parser.add_argument('--declaration',type=Path,required=True)
    parser.add_argument('--arm',choices=('stock','green132','green112'),required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--closure-record',type=Path,help='Optional separately archived terminal reconstruction for an incomplete owner')
    args=parser.parse_args()
    output=args.output_root.resolve();assert output.is_relative_to(PREP) and not output.exists()
    try:result=review(args.parent,args.owner,args.job,args.declaration,args.arm,args.closure_record)
    except Exception as error:
        result=dict(status='terminal_review_rejected',error=repr(error),traceback=traceback.format_exc(),
            actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,serving_qualified=False)
    for folder in ('results','analysis'):(output/folder).mkdir(parents=True,exist_ok=False)
    (output/'results/review.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'analysis/report.md').write_text('# Terminal eager worker admission\n\n'+result['status']+'\n\n'+result.get('scope',result.get('error',''))+'\n\n'+
        'Owner status: '+str(result.get('owner_status','unadmitted'))+'. Parent publisher issues: '+str(len(result.get('parent_publisher_issues',[])))+'.\n')
    from h200_priority_campaign import limitation
    limitation(output,'eager_terminal_review',result.get('error','Actual decoder semantic/trace completeness and quantitative timing/serving admission remain pending; inspect all context and unmatched-launch fields'),
        'results/review.json and analysis/report.md',
        'Read-only terminal/source/strict archive/reference/component/payload/process/completion gates; no source run metadata rewritten',
        'Resolve the rejected gate or integrate actual source-bound Nsight/kernel review; clean timing, goodput and energy remain separate')
    print(json.dumps({key:result[key] for key in ('status','job_id','arm') if key in result}))
    raise SystemExit(result['status']=='terminal_review_rejected')
