"""R42 observer contracts. No scheduler queries or run writes at import."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
JOB='16847329'
NUM='722b34ce60a2cf199e8228737aefdd074f43058eef97e2d154e7e9d4c58c33c9'
DECLARATION=HERE.parent/'connector32K_preparation_16807382/candidate/results/activation.json'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def terminal(raw):
    rows=[line.split('|') for line in raw.splitlines() if line.strip()]
    assert len(rows)==4 and {r[0] for r in rows}=={JOB,JOB+'.batch',JOB+'.extern',JOB+'.0'}
    assert all(len(r)>=3 and r[1].split()[0].rstrip('+') in TERMINAL for r in rows)
    return rows

def source_contract(declaration,actual,private):
    files=declaration['numerical_files']
    assert len(files)==333 and files==actual
    assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==declaration['numerical_identity']==NUM
    assert len(private)==10 and private==declaration['orchestration_files']
    return files

def spool_contract(record,session,root):
    assert session['monitor_spool_protocol']=='node_local_jsonl_v1'
    assert record['status']=='complete' and record['exit_code']==0
    monitor=record['monitor'];assert monitor['failure'] is None
    path=Path(monitor['source'])
    assert path==root/'results/monitors'/(record['label']+'.jsonl')
    publication=monitor['publication']
    assert publication['protocol']=='node_local_jsonl_v1'
    assert publication['status']=='closed_writer_bytes_verified' and publication['writer_stopped_before_copy'] is True
    assert Path(publication['local_source']).is_relative_to(Path(session['workspace'])/'monitor_spool')
    assert path.is_file() and not path.is_symlink()
    assert path.stat().st_size==publication['bytes']>0 and sha(path)==publication['sha256']
    samples=[json.loads(s) for s in path.read_text().splitlines()]
    assert samples and any(s['pids'] for s in samples)
    assert all(s['gpu_uuid']==session['gpu_uuid'] and not s.get('rejection')
        and all(v is True for v in s['owned_ancestry'].values()) for s in samples)
    return dict(path=str(path),sha256=sha(path),samples=len(samples),publication=publication)

def begin(parent):
    # Live terminal accounting must precede any run or source-declaration reads.
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    accounting=terminal(raw)
    parent=parent.resolve()
    assert parent.parent==REPO/'h200' and parent.name.endswith('_job'+JOB+'_connector32K')
    receipts=list(parent.rglob('results/publications/*.json'));assert receipts
    for path in receipts:
        p=load(path)
        assert p['status']=='completed' and p['returncode']==0
        assert p['cleanup_complete'] is True and not p['remaining_pids']
    archive=module('R42_strict_archive',HERE.parent/'allocation_closeout_16473859/review.py')
    seal=module('R42_seal',HERE.parent/'pipeline_review_16726763/read_phase_provenance.py').seal
    archive_proof,inputs=seal(parent,archive)
    declaration=load(DECLARATION)
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    private={name:sha(DECLARATION.parent.parent/name) for name in declaration['orchestration_files']}
    files=source_contract(declaration,actual,private)
    admission=load(parent/'environment/admission.json')
    assert admission['job_id']==JOB and admission['numerical_source_identity']==NUM
    assert admission['orchestration_files']==private and admission['monitor_spool_protocol']=='node_local_jsonl_v1'
    assert admission['context']==32704 and admission['generated_tokens']==64
    assert set(admission['uuid_roles'])=={'producer','consumer'} and len(set(admission['uuid_roles'].values()))==2
    return dict(parent=parent,accounting=accounting,files=files,admission=admission,
        archive=archive_proof,input_sha256=inputs,declaration_sha256=sha(DECLARATION))
