"""R43 read-only terminal/source/archive and closed-monitor process gates."""
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
JOB='UNASSIGNED'
NUM='707cc6c7d6c8269ff656121063e408646cdf1884d93dbd2958a60df569ce9a4e'
DECLARATION=PREP/'compiler_serialization16K_preparation_16891958/candidate/results/activation.json'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def terminal(raw):
    rows=[line.split('|') for line in raw.splitlines() if line.strip()]
    assert len(rows)==4 and {r[0] for r in rows}=={JOB,JOB+'.batch',JOB+'.extern',JOB+'.0'}
    assert all(len(r)>=3 and r[1].split()[0].rstrip('+') in TERMINAL for r in rows)
    return rows

def source_contract(declaration,actual,private):
    assert len(actual)==339 and actual==declaration['numerical_files']
    assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==declaration['numerical_identity']==NUM
    assert len(private)==21 and private==declaration['orchestration_files']
    return actual

legacy=module('R43_unchanged_process_contracts',HERE/'read_common.py')
legacy.NUM=NUM;legacy.JOB=JOB
spool=module('R43_unchanged_spool_contract',PREP/'connector_review_16847329/contracts.py').spool_contract
_process=legacy.process
def process(ctx,label,entry,expected_command=None,gpu=True):
    record,proof=_process(ctx,label,entry,expected_command,gpu)
    if gpu:proof['closed_monitor_publication']=spool(record,ctx['session'],ctx['root'])
    return record,proof
legacy.process=process
reference=legacy.reference

def begin(root,kind):
    # Refuse before any run/declaration read while the parent or a step is live.
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    accounting=terminal(raw)
    root=root.resolve();assert kind in ('prefill_budget','compiler_origin')
    role=next((r for r in ('compilerOrigin','prefill16K4096') if root.name.endswith('_compiler4096_'+r)),None)
    assert role and root.parent==REPO/'h200'
    assert (role=='compilerOrigin')==(kind=='compiler_origin')
    parent=root.with_name(root.name[:-len('_'+role)])
    assert parent.name.endswith('_job'+JOB+'_compiler4096')
    for owned in (parent,root):
        receipts=list(owned.rglob('results/publications/*.json'));assert receipts
        for p in receipts:
            receipt=load(p)
            assert receipt['status']=='completed' and receipt['returncode']==0 and receipt['cleanup_complete'] and not receipt['remaining_pids']
    seal=module('R43_strict_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py').seal
    archive=module('R43_strict_archive',PREP/'allocation_closeout_16473859/review.py')
    parent_archive,inputs=seal(parent,archive);case_archive,case_inputs=seal(root,archive);inputs.update(case_inputs)
    declaration=load(DECLARATION)
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    private={name:sha(DECLARATION.parent.parent/name) for name in declaration['orchestration_files']}
    files=source_contract(declaration,actual,private)
    session=load(root/'session.json');admission=load(parent/'environment/admission.json')
    assert admission['job_id']==JOB and admission['numerical_source_identity']==NUM
    assert admission['orchestration_files']==private and admission['monitor_spool_protocol']=='node_local_jsonl_v1'
    assert admission['contexts']==dict(compilerOrigin=1024,prefill16K4096=16384)
    assert set(admission['uuid_roles'])=={'compilerOrigin','prefill16K4096'} and len(set(admission['uuid_roles'].values()))==2
    assert session['slurm_job_id']==JOB and session['frozen_source_identity']==NUM
    assert session['gpu_uuid']==admission['uuid_roles'][role] and session['prefill_context']==admission['contexts'][role]
    assert session['protocol']=='independent_compiler_repair_prefill4096_v1' and session['monitor_spool_protocol']=='node_local_jsonl_v1'
    outcome=load(parent/'results/worker_outcome.json')
    assert outcome['safe_to_archive'] is True
    matches=[v for v in outcome['children'] if v['kind']==role]
    assert len(matches)==1 and matches[0]['exit_code']==0 and Path(matches[0]['root'])==root
    thermal=[v for v in outcome['thermal_qualification'] if v['gpu_uuid']==session['gpu_uuid']]
    assert len(thermal)==1 and thermal[0]['passed'] is True and thermal[0]['blocked'] is None
    guard=parent/'environment'/('thermal_'+role)
    assert not load(guard/'initial.json')['thermal_active'] and not (guard/'blocked.json').exists()
    samples=[json.loads(v) for v in (guard/'samples.jsonl').read_text().splitlines()]
    assert samples and all(v['gpu_uuid']==session['gpu_uuid'] and not v['thermal_active'] for v in samples)
    sys.path.insert(0,str(REPO/'scripts'))
    return dict(root=root,parent=parent,session=session,admission=admission,files=files,role=role,
        input_sha256=inputs,archives=[parent_archive,case_archive],accounting=accounting,
        declaration_sha256=sha(DECLARATION),thermal=thermal[0])

def finish(ctx,result):
    assert all(sha(p)==d for p,d in ctx['input_sha256'].items()),'sealed inputs changed'
    assert sha(DECLARATION)==ctx['declaration_sha256']
    result.update(job_id=JOB,numerical_identity=NUM,gpu_uuid=ctx['session']['gpu_uuid'],
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),terminal_Slurm_verified=True,
        source_process_and_archives_verified=True,archives=ctx['archives'],accounting=ctx['accounting'],
        input_sha256=ctx['input_sha256'],declaration_sha256=ctx['declaration_sha256'],
        producer_timing_qualified=False,serving_qualified=False,physical_HBM_bandwidth_GB_s=None,primary_J_per_token=None,
        reviewer_sha256={str(p):sha(p) for p in [Path(__file__),HERE/'own_barrier.py',HERE/'read_physical.py',HERE/'read_compiler.py',
            HERE/'read_common.py',PREP/'connector_review_16847329/contracts.py']})
    return result
