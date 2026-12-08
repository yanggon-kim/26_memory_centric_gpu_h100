"""CPU-only reviewer preparation; never edit queued source or active run roots."""
import ast
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())

def frozen():
    declaration=load(PREP/'producer_model_clock_preparation_16726763/candidate/results/activation.json')
    actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches')
        for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert actual==declaration['numerical_files']
    assert hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()==declaration['numerical_identity']
    private=PREP/'producer_model_clock_preparation_16726763/candidate'
    assert all(sha(private/name)==digest for name,digest in declaration['orchestration_files'].items())
    return declaration['numerical_identity']

def main():
    before=frozen();log=HERE/'results/CPU_checks.log'
    command=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    with log.open('w') as f:result=subprocess.run(command,cwd=REPO,stdout=f,stderr=subprocess.STDOUT)
    raw=log.read_text();count=re.search(r'Ran (\d+) tests?',raw)
    assert result.returncode==0 and count and raw.rstrip().endswith('OK'),raw[-5000:]
    for p in HERE.glob('*.py'):ast.parse(p.read_text())
    assert frozen()==before
    record=dict(status='CPU_review_preparation_passed_actual_GPU_review_pending',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        tests=int(count.group(1)),GPU_execution=False,actual_run_inputs_reviewed=False,job_id='16751742',numerical_identity=before,
        queued_numerical_and_private_sources_unchanged=True,command=command,log_sha256=sha(log),
        reviewer_sources={p.name:sha(p) for p in HERE.glob('*.py')},
        scope='Synthetic model-data and real source/process/archive contract tests plus complete model-review wrapper fixture. Physical reader has exactcommand/pair/history contracts, not actual GPU/NCU validation. Terminal parent/allsteps, stopped publishers and sealed complete local/archive maps remain mandatory. No numerical source edits, Git writes, new job or GPU execution.')
    (HERE/'results/preparation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('status','tests','GPU_execution','actual_run_inputs_reviewed')}))

if __name__=='__main__':main()
