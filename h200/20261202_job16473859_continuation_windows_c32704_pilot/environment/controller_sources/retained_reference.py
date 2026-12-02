"""Exact-scope HF output reuse; never transfers timing or rewrites HF evidence."""
import hashlib
import json
from pathlib import Path
import sys

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,sha,valid_tokens,strict_reference_record
from h200_review_native_model import verified_process
from controlled_vllm_experiments import validate
from h200_clock_conditioning_pilot import conditioning_gate


class OutputMismatch(AssertionError):pass


def signature(data):
    case=data['cases'][0];cfg=data['config'];engine=dict(data['engine_settings'])
    engine.pop('model')
    return dict(batch=case['batch_size'],context=case['context_length'],generated=case['generated_tokens'],
        prompt_ids=case['prompt_ids'],engine=engine,versions=data['versions'],sampling=data['sampling_policy'],
        config={key:cfg.get(key) for key in ('model_id','model_revision','config_sha256','precision','seed','maximum_cache_length','decode_conditioning')},
        hardware={key:data['hardware'][key] for key in ('name','driver','sm_count','compute_capability','total_memory_bytes','l2_bytes','power_limit_w')})


def asset_identity(session):
    receipt=load(session['locality_receipt'])
    assert sha(session['locality_receipt'])==session['locality_receipt_sha256']
    assert receipt['status']=='node_local_assets_verified'
    assert receipt['slurm_job_id']==session['slurm_job_id'] and receipt['hostname']==session['expected_hostname']
    assert all(receipt[key]['status']=='asset_extraction_verified' for key in ('runtime','model'))
    return receipt,dict(runtime=receipt['runtime']['archive_sha256'],model=receipt['model']['archive_sha256'],
                        revision=receipt['model_revision'],config_sha256=receipt['model_config_sha256'])


def original(root,tokens=2048):
    assert tokens in (2048,4096)
    root=Path(root).resolve();receipts=list((root/'results').glob('archive_transfer_*.json'))
    assert len(receipts)==1;receipt=receipts[0]
    transfer=load(receipt);assert transfer['status']=='archive_transfer_verified' and transfer['every_archive_member_verified']
    assert sha(transfer['source_manifest'])==transfer['manifest_sha256'],'sealed manifest changed'
    assert sha(transfer['archive'])==transfer['archive_sha256'],'archived reference changed'
    manifest=load(transfer['source_manifest']);files={row['path']:row['sha256'] for row in manifest['files']}
    pinned={}
    def check(path):
        path=Path(path).resolve();relative=str(path.relative_to(root))
        assert sha(path)==files[relative],'sealed reference input changed: '+relative
        pinned[str(path)]=files[relative];return load(path)
    session=check(root/'session.json');hfpath=root/'results'/f'P4b_eager{tokens}_pilot_hf.json';hf=check(hfpath)
    source=Path(hf['source_run']);data=check(source)
    assert strict_reference_record(hf,sha(source)) and validate(source.parent)==1
    assert (hf['batch'],hf['context'],hf['generated_tokens'],hf['precision'])==(1,4096,tokens,'BF16')
    assert data['config']['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert data['config']['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
    assert data['config']['seed']==20261013 and data['engine_settings']['enforce_eager'] is True
    assert 'H200' in data['hardware']['name'] and data['hardware']['sm_count']==132
    expected=hf['trials'][0]['output_ids']
    for arm in (hf,hf['static_cache_gate']):
        assert len(arm['warmups'])==len(arm['trials'])==3
        assert all(row['output_ids']==expected and len(row['output_ids'])==1 and len(row['output_ids'][0])==tokens for row in arm['warmups']+arm['trials'])
    assert hf['static_cache_gate']['maximum_cache_length']==4096+tokens
    assert valid_tokens(data,expected) and conditioning_gate(data,True,3)
    for label,entry in ((source.parent.name,'controlled_vllm_experiments.py'),(hfpath.stem,'hf_full_reference.py')):
        proof=verified_process(root,label,entry,session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):
            path=Path(proof[key]);assert sha(path)==files[str(path.relative_to(root))]
            pinned[str(path)]=sha(path)
    locality,assets=asset_identity(session)
    pinned[session['locality_receipt']]=sha(session['locality_receipt'])
    assert data['engine_settings']['model']==data['config']['model_path']==locality['model_path']
    return dict(root=str(root),session=session,generated_tokens=tokens,signature=signature(data),expected=expected,
        HF_reference=str(hfpath),HF_reference_sha256=sha(hfpath),original_source=str(source),
        original_source_sha256=sha(source),assets=assets,input_sha256=pinned,
        scope=f'Original full{tokens}dynamic/unchangedStaticCache token correctness only; no timing transfer.')


def admit(reference,current,session):
    """Eligibility excludes outputs; mismatching eligible outputs are a failure."""
    assert session['frozen_source_identity']==reference['session']['frozen_source_identity']
    assert signature(current)==reference['signature'],'numerical workload/engine/runtime/hardware signature differs'
    receipt,assets=asset_identity(session);assert assets==reference['assets']
    assert current['engine_settings']['model']==current['config']['model_path']==receipt['model_path']
    assert current['hardware']['uuid']==session['gpu_uuid']
    for path,digest in reference['input_sha256'].items():assert sha(path)==digest
    expected=reference['expected']
    if not valid_tokens(current,expected):raise OutputMismatch('Eligible current full outputs differ from retained full HF oracle; do not recapture for favorable correctness')
    case=current['cases'][0]
    if not all(row==expected for row in case['warmup_output_ids']):raise OutputMismatch('Current warmup outputs differ from retained full oracle')
    assert len(case['warmup_output_ids'])==3 and len(case['trials'])>=3
    assert conditioning_gate(current,True,len(case['trials']))
    return dict(status=f"exact_full{reference.get('generated_tokens',2048)}_retained_HF_output_agreement",
        original_HF_reference=reference['HF_reference'],original_HF_reference_sha256=reference['HF_reference_sha256'],
        original_source_sha256=reference['original_source_sha256'],original_gpu_uuid=reference['session']['gpu_uuid'],
        current_gpu_uuid=session['gpu_uuid'],frozen_source_identity=session['frozen_source_identity'],
        verified_asset_identity=assets,current_full_outputs_match=True,new_current_GPU_HF_execution=False,
        timing_transfer_authorized=False,scope='Unchanged full-shape/source/runtime/model HF proof and exact current full outputs. Original HF source hash is retained, never rebound or relabeled. Current timing/source/isolation/clocks and acquisition counts remain separate.')


def resumed_rows(reference,current_session,prior,reviewed):
    """Explicit same-device multi-allocation cohort; verify every retained row."""
    from shoreline_campaign import clock_qualification
    old=reference['session'];root=Path(reference['root'])
    assert current_session['gpu_uuid']==old['gpu_uuid']
    assert current_session['frozen_source_identity']==old['frozen_source_identity']
    assert reviewed['complete_acquisitions']==2 and reviewed['inputs_unchanged']
    for path,digest in reviewed['input_sha256'].items():assert sha(path)==digest
    assert [r['acquisition'] for r in prior['rows']]==[0,1]
    for row in prior['rows']:
        data=load(row['run']);case=data['cases'][0]
        assert row['gpu_uuid']==old['gpu_uuid'] and row['source_identity']==old['frozen_source_identity']
        assert sha(row['run'])==row['run_sha256'] and validate(Path(row['run']).parent)==1
        admit(reference,data,old)
        ticks=reference.get('generated_tokens',2048)-1
        assert len(case['trials'])==10 and all(t['decode_iterations']==ticks for t in case['trials'])
        assert row['step_ms']==[t['wall_ms']/ticks for t in case['trials']]
        assert row['tokens_s']==[t['tokens_per_s'] for t in case['trials']]
        proof=verified_process(root,Path(row['run']).parent.name,'controlled_vllm_experiments.py',old)
        assert Path(proof['process'])==Path(row['process'])
        clock=clock_qualification(data,proof['monitor'])
        assert clock==row['clock'] and clock['passed']
    return prior['rows']
