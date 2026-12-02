"""Read-only terminal review supporting exact-scope retained correctness proof."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import valid_tokens,strict_reference_record
from h200_review_native_model import verified_process
from controlled_vllm_experiments import validate
from h200_clock_conditioning_pilot import conditioning_gate
from shoreline_campaign import clock_qualification
from shoreline_statistics import hierarchical_interval

TERMINAL={'COMPLETED','FAILED','PREEMPTED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'}


def terminal(job):
    assert str(job).isdigit()
    text=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',str(job),
        '-o','JobIDRaw,State,ExitCode,End'],text=True)
    rows=[line.split('|') for line in text.splitlines() if line.split('|')[0]==str(job)]
    assert len(rows)==1 and rows[0][1].split()[0] in TERMINAL,'parent must be terminal before independent final review'
    return rows[0]


class Reader:
    def __init__(self):self.inputs={}
    def pin(self,path):
        path=Path(path).resolve();digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if str(path) in self.inputs:assert self.inputs[str(path)]==digest,'input changed'
        self.inputs[str(path)]=digest;return path
    def load(self,path):return json.loads(self.pin(path).read_text())
    def unchanged(self):
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in self.inputs.items())
    def process(self,root,label,entry,session):
        proof=verified_process(root,label,entry,session)
        for key in ('process','monitor','log','entry_snapshot','idle_check'):self.pin(proof[key])
        record=self.load(proof['process']);a=record['allocation_verification']
        assert a['job_id']==session['slurm_job_id'] and a['hostname']==session['expected_hostname'] and a['state']=='RUNNING'
        assert record['source_freeze_identity']==session['frozen_source_identity']
        assert str(Path(session['frozen_source_root'])/'scripts'/entry) in record['command']
        candidates=list((root/'environment').glob('source_freeze_'+session['frozen_source_identity'][:12]+'.json'))
        if not candidates:
            candidates=list((REPO/'h200').glob('*_job'+session['slurm_job_id']+'_native_functional*/gpu*/environment/source_freeze_'+session['frozen_source_identity'][:12]+'.json'))
        assert candidates,'frozen manifest required'
        manifest=self.load(candidates[0]);assert manifest['identity']==session['frozen_source_identity']
        assert hashlib.sha256(json.dumps(manifest['files'],sort_keys=True).encode()).hexdigest()==manifest['identity']
        assert all(manifest['files']['scripts/'+name]==digest for name,digest in record['script_sha256'].items())
        assert record['actual_loaded_supervisor_source_sha256']==record['script_sha256']['h200_session.py']
        if '--config' in record['command']:self.pin(record['command'][record['command'].index('--config')+1])
        for digest in set(record['script_sha256'].values()):
            assert hashlib.sha256(self.pin(root/'environment/source_snapshots'/(digest+'.py')).read_bytes()).hexdigest()==digest
        return record
    def assets(self,session):
        receipt=self.load(session['locality_receipt'])
        assert self.inputs[str(Path(session['locality_receipt']).resolve())]==session['locality_receipt_sha256']
        assert receipt['status']=='node_local_assets_verified' and receipt['slurm_job_id']==session['slurm_job_id']
        assert receipt['hostname']==session['expected_hostname']
        assert all(receipt[k]['status']=='asset_extraction_verified' for k in ('model','runtime'))
        return receipt


def signature(data):
    case=data['cases'][0];engine=dict(data['engine_settings']);engine.pop('model')
    return dict(shape=[case[k] for k in ('batch_size','context_length','generated_tokens')],
        prompt_ids=case['prompt_ids'],engine=engine,versions=data['versions'],sampling_policy=data['sampling_policy'],
        config={k:data['config'].get(k) for k in ('model_id','model_revision','config_sha256','precision','seed','maximum_cache_length','decode_conditioning')},
        hardware={k:data['hardware'][k] for k in ('name','driver','sm_count','compute_capability','total_memory_bytes','l2_bytes','power_limit_w')})


def workload(data,tokens):
    case=data['cases'][0];cfg=data['config'];engine=data['engine_settings']
    assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,4096,tokens)
    assert cfg['precision']=='BF16' and cfg['seed']==20261013
    assert cfg['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert cfg['config_sha256']=='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'
    assert engine['dtype']=='bfloat16' and engine['enforce_eager'] is True and engine['compilation_config']=={'mode':0}
    assert 'H200' in data['hardware']['name'] and data['hardware']['sm_count']==132


def full_hf(reader,root,source,label,session,tokens):
    hf=reader.load(root/'results'/(label+'_hf.json'))
    assert strict_reference_record(hf,hashlib.sha256(Path(source).read_bytes()).hexdigest())
    assert (hf['batch'],hf['context'],hf['generated_tokens'],hf['precision'])==(1,4096,tokens,'BF16')
    assert hf['gpu_uuid']==session['gpu_uuid'] and Path(hf['source_run'])==Path(source)
    expected=hf['trials'][0]['output_ids'];assert len(expected)==1 and len(expected[0])==tokens
    for arm in (hf,hf['static_cache_gate']):
        assert len(arm['warmups'])==len(arm['trials'])==3
        assert all(row['output_ids']==expected for row in arm['warmups']+arm['trials'])
    assert hf['static_cache_gate']['maximum_cache_length']==4096+tokens
    reader.process(root,label+'_hf','hf_full_reference.py',session)
    return expected


def retained_hf_origin(admission,tokens):
    """Bind retained oracle status and filename to the requested output length."""
    assert tokens in (2048,4096),'unsupported retained output length'
    assert admission['status']==f'exact_full{tokens}_retained_HF_output_agreement','retained output length mismatch'
    label=f'P4b_eager{tokens}_pilot'
    hf=Path(admission['original_HF_reference'])
    assert hf.name==label+'_hf.json' and hf.parent.name=='results','retained HF path mismatch'
    return hf,hf.parents[1],label


def review(root,job,tokens):
    terminal_row=terminal(job);root=root.resolve();r=Reader()
    session=r.load(root/'session.json');assert session['slurm_job_id']==str(job)
    outcome=r.load(root/'results/worker_outcome.json')
    if not outcome.get('complete_acquisition_set') or not outcome.get('qualified_timing_baseline'):
        return dict(status='retained_partial_or_unqualified',parent=terminal_row,outcome=outcome,qualified_timing_baseline=False)
    receipts=list((root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    archive=r.load(receipts[0]);assert archive['status']=='archive_transfer_verified' and archive['every_archive_member_verified']
    pilot_label=f'P4b_eager{tokens}_pilot';pilot=r.load(root/'results'/(pilot_label+'.json'))
    pilot_data=r.load(pilot['run']);assert validate(Path(pilot['run']).parent)==1
    workload(pilot_data,tokens)
    assert r.inputs[str(Path(pilot['run']).resolve())]==pilot['run_sha256']
    pilot_process=r.process(root,pilot_label,'controlled_vllm_experiments.py',session)
    current_assets=r.assets(session) if 'locality_receipt' in session else None
    assert current_assets is not None or tokens==512,'only historical512 regression may lack locality receipt'
    assert pilot_data['engine_settings']['model']==pilot_data['config']['model_path']
    if current_assets:assert pilot_data['config']['model_path']==current_assets['model_path']
    admission=r.load(root/'results/reference_admission.json') if (root/'results/reference_admission.json').exists() else {'status':'fresh_full_length_dualHF_passed'}
    origins={str(root):session};retained=False
    if admission['status'].endswith('_retained_HF_output_agreement'):
        hf_path,old,retained_label=retained_hf_origin(admission,tokens)
        old_session=r.load(old/'session.json');origins[str(old)]=old_session
        old_pilot=r.load(old/'results'/(retained_label+'.json'))
        old_data=r.load(old_pilot['run']);old_assets=r.assets(old_session)
        assert current_assets is not None
        assert old_session['frozen_source_identity']==session['frozen_source_identity']
        assert signature(old_data)==signature(pilot_data)
        for key in ('model','runtime'):assert old_assets[key]['archive_sha256']==current_assets[key]['archive_sha256']
        expected=full_hf(r,old,old_pilot['run'],retained_label,old_session,tokens)
        assert r.inputs[str(hf_path.resolve())]==admission['original_HF_reference_sha256']
        assert r.inputs[str(Path(old_pilot['run']).resolve())]==admission['original_source_sha256']
        assert admission['new_current_GPU_HF_execution'] is False and admission['timing_transfer_authorized'] is False
        retained=True
    else:
        assert admission['status']=='fresh_full_length_dualHF_passed'
        expected=full_hf(r,root,pilot['run'],pilot_label,session,tokens)
    assert valid_tokens(pilot_data,expected) and conditioning_gate(pilot_data,True,3)
    assert clock_qualification(pilot_data,pilot_process['monitor']['source'])==pilot['clock'] and pilot['clock']['passed']
    rows=outcome['rows'];assert len(rows)==3 and [row['acquisition'] for row in rows]==[0,1,2]
    ticks=tokens-1;settings=signature(pilot_data);origins_used=[]
    for row in rows:
        path=Path(row['run']);origin=path.parents[2];s=origins.get(str(origin));assert s is not None,'unapproved timing origin'
        assert s['gpu_uuid']==session['gpu_uuid'] and s['frozen_source_identity']==session['frozen_source_identity']
        data=r.load(path);case=data['cases'][0]
        workload(data,tokens)
        assert r.inputs[str(path.resolve())]==row['run_sha256'] and validate(path.parent)==1
        assert signature(data)==settings and data['hardware']['uuid']==session['gpu_uuid']==row['gpu_uuid']
        assert row['source_identity']==session['frozen_source_identity']
        assets=r.assets(s) if 'locality_receipt' in s else None
        model_path=assets['model_path'] if assets else pilot_data['config']['model_path']
        assert data['engine_settings']['model']==data['config']['model_path']==model_path
        assert valid_tokens(data,expected) and conditioning_gate(data,True,10)
        assert len(case['trials'])==10 and len(case['warmup_output_ids'])==3
        assert all(t['decode_iterations']==ticks and t['timed_generated_tokens']==ticks for t in case['trials'])
        proc=r.process(origin,path.parent.name,'controlled_vllm_experiments.py',s)
        assert Path(row['process'])==origin/'results/processes'/(path.parent.name+'.json')
        clock=clock_qualification(data,proc['monitor']['source']);assert clock==row['clock'] and clock['passed']
        assert row['step_ms']==[t['wall_ms']/ticks for t in case['trials']]
        assert row['gpu_event_step_ms']==[t['cuda_event_ms']/ticks for t in case['trials']]
        assert row['tokens_s']==[t['tokens_per_s'] for t in case['trials']]
        origins_used.append(s['slurm_job_id'])
    if any(value!=str(job) for value in origins_used):
        resume=outcome['resumed_same_device_cohort']
        assert retained and resume['original_root']==str(old) and resume['old_acquisitions']==[0,1]
        assert origins_used==[old_session['slurm_job_id'],old_session['slurm_job_id'],str(job)]
        assert resume['verified_model_runtime_relocation']==admission['verified_asset_identity']
    pooled={k:max(row['clock']['clocks'][k]['maximum'] for row in rows)/min(row['clock']['clocks'][k]['minimum'] for row in rows) for k in ('sm_clock_mhz','memory_clock_mhz')}
    assert pooled==outcome['pooled_clock_ratios'] and all(v<=1.05 for v in pooled.values())
    import numpy as np
    assert np.__version__=='2.2.6','use measurement NumPy2.2.6 for exact interval reproduction'
    interval=hierarchical_interval([row['step_ms'] for row in rows]);rate=hierarchical_interval([row['tokens_s'] for row in rows])
    assert interval==outcome['ms_per_tick'] and rate==outcome['tokens_per_s']
    r.unchanged()
    return dict(status='qualified_aggregate_conditioned_eager_baseline',parent=terminal_row,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),gpu_uuid=session['gpu_uuid'],source_identity=session['frozen_source_identity'],
        generated_tokens=tokens,independent_acquisitions=3,timed_trials=30,pure_decode_timed_tokens=30*ticks,
        aggregate_ms_per_tick=interval,tokens_per_s=rate,pooled_clock_ratios=pooled,
        retained_HF_correctness_only=retained,acquisition_job_ids=origins_used,input_sha256=r.inputs,inputs_unchanged=True,
        qualified_timing_baseline=True,primary_J_per_token=None,clean_physical_bandwidth_GB_s=None,
        scope='Aggregate conditioned fullGPU B1/C4096 eager. Same physical UUID/source/settings across any declared allocation boundary. No tails,injection,ordinaryserving,physicalBW,energy or crossshape ratio.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--job',required=True);parser.add_argument('--generated-tokens',type=int,choices=(512,2048,4096),required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation') and not args.output.resolve().is_relative_to(args.root.resolve())
    result=review(args.root,args.job,args.generated_tokens)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({k:v for k,v in result.items() if k not in ('input_sha256','outcome')})
