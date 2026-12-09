"""Run actual R42 CPU integration contracts and freeze source declarations; no GPU."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    results=HERE/'results';results.mkdir(exist_ok=True)
    command=[sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_*.py','-v']
    log=results/'CPU_checks.log'
    with log.open('w') as stream:result=subprocess.run(command,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
    raw=log.read_text();match=re.search(r'Ran (\d+) tests?',raw)
    assert result.returncode==0 and match and raw.rstrip().endswith('OK'),raw[-4000:]
    for p in HERE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    subprocess.run(['bash','-n',str(HERE/'paired_pipeline.sbatch.sh')],check=True)
    files={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    private={p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.sh')}
    declaration=dict(numerical_identity=identity,numerical_files=files,orchestration_files=private,
        previous_identity='61338fe1a04fb5d034916b9b66f00cd2933992dd63d808b338d97e188b4c10bb',
        previous_source_preserved='h200/20261127_resident_preparation/source_epoch_preservation_6133_16807382',GPU_execution=False)
    (results/'activation.json').write_text(json.dumps(declaration,indent=2)+'\n')
    (results/'CPU_checks.json').write_text(json.dumps(dict(status='passed',tests=int(match.group(1)),command=command,log_sha256=sha(log),
        numerical_identity=identity,orchestration_files=private,GPU_execution=False,syntax_checks_passed=True,
        scope='Fresh32Kgraph/full64functional and instrumented connector admission, explicit monitor spool storage, original ownership/isolation/actor/thermal gates, no priming retry; conditional fresh16Kwhole/chunk1024physical follow-up after stopped paired groups; no actual GPU qualification'),indent=2)+'\n')
    print(json.dumps(dict(status='passed',tests=int(match.group(1)),numerical_identity=identity,numerical_files=len(files),private_files=len(private))))

if __name__=='__main__':main()
