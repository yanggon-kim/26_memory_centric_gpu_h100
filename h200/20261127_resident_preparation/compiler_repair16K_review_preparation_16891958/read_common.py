"""R41 terminal/source/archive/owned-process contracts; observer outputs only."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
DECLARATION=HERE.parent/'request_identity_preparation_16775102/candidate/results/activation.json'
JOB='16807382'
NUM='61338fe1a04fb5d034916b9b66f00cd2933992dd63d808b338d97e188b4c10bb'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
KINDS={'model_clock':'model_phase','prefill_budget':'c16384_chunk1024'}

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def terminal(raw,job=JOB):
    rows=[line.split('|') for line in raw.splitlines() if line.strip()]
    assert len(rows)==4 and {r[0] for r in rows}=={job,job+'.batch',job+'.extern',job+'.0'}
    assert all(len(r)>=3 and r[1].split()[0].rstrip('+') in TERMINAL for r in rows)
    return rows

def source_contract(declaration,actual):
    files=declaration['numerical_files']
    assert len(files)==339 and files==actual
    assert declaration['numerical_identity']==NUM
    assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==NUM
    assert len(declaration['orchestration_files'])==28
    return files

def seal(root):
    # Reuse the unchanged strict archive/member-map implementation from R38.
    previous=module('R41_strict_seal',HERE.parent/'pipeline_review_16726763/read_phase_provenance.py')
    archive=module('R41_archive',HERE.parent/'allocation_closeout_16473859/review.py')
    return previous.seal(root,archive)

def begin(root,kind):
    # No run, declaration or archive input may be read before live terminal accounting.
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    accounting=terminal(raw)
    assert kind in KINDS
    root=root.resolve();pipeline=root.parent
    assert root.is_relative_to(REPO/'h200') and root.name==KINDS[kind]
    assert pipeline.name.endswith('_job'+JOB+'_paired_pipeline_'+kind)
    parent=pipeline.with_name(pipeline.name[:-len('_'+kind)])
    for owned in (parent,pipeline):
        receipts=list(owned.rglob('results/publications/*.json'))
        assert receipts,'publisher cleanup evidence missing'
        for receipt in receipts:
            state=load(receipt)
            assert state['status']=='completed' and state['returncode']==0
            assert state['cleanup_complete'] is True and not state['remaining_pids']
        handoff=owned.with_name(owned.name+'_archive_handoff')
        for receipt in handoff.glob('results/publications/*.json'):
            state=load(receipt)
            assert state['status']=='completed' and state['returncode']==0 and state['cleanup_complete'] is True and not state['remaining_pids']
    run_archive,inputs=seal(pipeline);parent_archive,parent_inputs=seal(parent);inputs.update(parent_inputs)
    declaration=load(DECLARATION);declaration_sha=sha(DECLARATION)
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    files=source_contract(declaration,actual)
    for name,digest in declaration['orchestration_files'].items():
        path=(DECLARATION.parent.parent/name).resolve()
        assert path.is_relative_to(DECLARATION.parent.parent.resolve()) and sha(path)==digest
    session=load(root/'session.json')
    assert session['slurm_job_id']==JOB and session['frozen_source_identity']==NUM
    admission=load(parent/'environment/admission.json');uuid=session['gpu_uuid']
    assert admission['job_id']==JOB and admission['numerical_source_identity']==NUM
    assert admission['orchestration_files']==declaration['orchestration_files']
    assert admission['uuid_roles'][kind]==uuid and len(set(admission['uuid_roles'].values()))==2
    outcome=load(parent/'results/worker_outcome.json')
    children=[r for r in outcome['children'] if r['kind']==kind]
    assert len(children)==1 and children[0]['exit_code']==0 and Path(children[0]['root']).resolve()==pipeline
    thermal=[r for r in outcome['thermal_qualification'] if r['gpu_uuid']==uuid]
    assert len(thermal)==1 and thermal[0]['passed'] is True and thermal[0]['blocked'] is None
    assert outcome['safe_to_archive'] is True
    guard=parent/'environment'/('thermal_'+kind)
    assert not load(guard/'initial.json')['thermal_active'] and not (guard/'blocked.json').exists()
    samples=[json.loads(line) for line in (guard/'samples.jsonl').read_text().splitlines()]
    assert samples and all(r['gpu_uuid']==uuid and not r['thermal_active'] for r in samples)
    sys.path.insert(0,str(REPO/'scripts'))
    return dict(root=root,pipeline=pipeline,parent=parent,session=session,files=files,
        admission=admission,
        input_sha256=inputs,declaration_sha256=declaration_sha,
        archives=[run_archive,parent_archive],accounting=accounting,thermal=thermal[0])

def process(ctx,label,entry,expected_command=None,gpu=True):
    root,session,files=ctx['root'],ctx['session'],ctx['files']
    p=root/'results/processes'/(label+'.json');d=load(p)
    assert d['status']=='complete' and d['exit_code']==0
    assert type(d['pid']) is int and d['pid']>0
    assert d['source_freeze_identity']==NUM
    allocation=d['allocation_verification']
    assert allocation['job_id']==JOB and allocation['hostname']==session['expected_hostname'] and allocation['state']=='RUNNING'
    assert 0<allocation['effective_launch_cutoff_unix_s']<=ctx['admission']['cutoff_unix_s']
    scripts={Path(name).name:digest for name,digest in files.items()
        if Path(name).parent==Path('scripts') and Path(name).suffix=='.py'}
    assert d['script_sha256']==scripts
    assert d['actual_loaded_supervisor_source_sha256']==files['scripts/h200_session.py']
    for name,digest in scripts.items():
        assert sha(root/'environment/source_snapshots'/(digest+'.py'))==digest
    if expected_command is not None:assert d['command']==list(map(str,expected_command))
    if gpu:
        assert d['monitor']['source']==str(root/'results/monitors'/(label+'.jsonl'))
        command=d['command'];entry_path=str(Path(session['frozen_source_root'])/'scripts'/entry)
        if entry in ('h200_model_prefill_clock.py','h200_prefill_budget_replay.py','h200_prefill_budget4096_replay.py'):
            wrapper=str(Path(session['frozen_source_root'])/'scripts/h200_startup_diagnostic.py')
            assert command.count(wrapper)==1 and command.count('--entry')==1
            assert command[command.index('--entry')+1]==entry and command[command.index('--entry')+2]=='--'
            assert command.count(entry_path)==0
        else:
            assert command.count(entry_path)==1
        assert command.count('--gpu-uuid')==1
        assert command[command.index('--gpu-uuid')+1]==session['gpu_uuid']
        assert command.count('--output')==1
        target=root/'results'/(label+'.json') if entry=='hf_full_reference.py' else root/'runs'/label
        assert command[command.index('--output')+1]==str(target)
        from h200_review_native_model import verified_process
        proof=verified_process(root,label,entry,session)
    else:
        log=root/'logs'/(label+'.log');assert sha(log)==d['log_sha256']
        proof=dict(process=str(p),process_sha256=sha(p),log=str(log),log_sha256=sha(log))
    return d,proof

def reference(ctx,label,entry):
    from h200_priority_campaign import valid_tokens,strict_reference_record
    root=ctx['root'];path=root/'runs'/label/'run.json';data=load(path)
    assert valid_tokens(data) and data['hardware']['uuid']==ctx['session']['gpu_uuid']
    assert data['versions']==dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0')
    cfg=data['config'];assert cfg['model_id']=='Qwen/Qwen2.5-32B-Instruct'
    assert cfg['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert cfg['precision']=='BF16' and cfg['seed']==20261013 and not cfg.get('decode_conditioning')
    hf=root/'results'/(label+'_hf.json');certificate=load(hf)
    assert strict_reference_record(certificate,sha(path)) and certificate['gpu_uuid']==ctx['session']['gpu_uuid']
    assert all(len(arm[kind])==3 for arm in (certificate,certificate['static_cache_gate']) for kind in ('warmups','trials'))
    source_process,source_proof=process(ctx,label,entry)
    hf_process,hf_proof=process(ctx,label+'_hf','hf_full_reference.py')
    py=ctx['session']['python'];scripts=Path(ctx['session']['frozen_source_root'])/'scripts'
    command=source_process['command'];assert command.count('--config')==1
    config_path=Path(command[command.index('--config')+1])
    assert config_path.parent==root/'configs' and load(config_path)==cfg
    expected=[py,str(scripts/entry),'--config',str(config_path),'--gpu-uuid',ctx['session']['gpu_uuid'],'--output',str(path.parent)]
    expected+=['--mode','timing','--generated-tokens','64'] if entry=='controlled_vllm_experiments.py' else ['--acquisition','0','--pilot']
    assert command==expected
    assert hf_process['command']==[py,str(scripts/'hf_full_reference.py'),'--source-run',str(path),
        '--gpu-uuid',ctx['session']['gpu_uuid'],'--output',str(hf)]
    assert certificate['static_cache_gate']['adapter_sha256']==hf_process['script_sha256']['software_decode_experiments.py']
    assert source_process['pid']!=hf_process['pid']
    return data,dict(reference=str(hf),reference_sha256=sha(hf),source=str(path),source_sha256=sha(path),
        provenance=[source_proof,hf_proof],PIDs=[source_process['pid'],hf_process['pid']])

def finish(ctx,result):
    assert all(sha(path)==digest for path,digest in ctx['input_sha256'].items()),'sealed inputs changed'
    assert sha(DECLARATION)==ctx['declaration_sha256']
    result.update(job_id=JOB,numerical_identity=NUM,gpu_uuid=ctx['session']['gpu_uuid'],
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),terminal_Slurm_verified=True,
        source_process_and_archives_verified=True,archives=ctx['archives'],accounting=ctx['accounting'],
        input_sha256=ctx['input_sha256'],declaration_sha256=ctx['declaration_sha256'],
        producer_timing_qualified=False,serving_qualified=False,physical_HBM_bandwidth_GB_s=None,primary_J_per_token=None,
        reviewer_sha256={str(p.relative_to(HERE.parent)):sha(p) for p in
            [HERE/'read_common.py',HERE.parent/'pipeline_review_16726763/read_phase_provenance.py',
             HERE.parent/'allocation_closeout_16473859/review.py',*sorted(HERE.glob('read_*.py'))]})
    return result
