"""Run draft R45 CPU integration contracts and freeze source declarations; no GPU."""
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
    assert sys.argv[1:]==['--prepare-only'], 'No activation or submission before actual terminal R44 closeout'
    results=HERE/'results';results.mkdir(exist_ok=True)
    bootstrap=('import sys, pathlib, unittest; sys.path.insert(0, '+repr(str(HERE))+'); '
        'import h200_compiler_artifacts as artifact; '
        'assert pathlib.Path(artifact.__file__).resolve()==pathlib.Path('+repr(str(HERE/'h200_compiler_artifacts.py'))+').resolve(); '
        'suite=unittest.defaultTestLoader.discover('+repr(str(HERE))+', pattern="test_*.py"); '
        'result=unittest.TextTestRunner(verbosity=2).run(suite); sys.exit(0 if result.wasSuccessful() else 1)')
    command=[sys.executable,'-B','-c',bootstrap]
    log=results/'CPU_checks.log'
    with log.open('w') as stream:result=subprocess.run(command,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
    raw=log.read_text();match=re.search(r'Ran (\d+) tests?',raw)
    assert result.returncode==0 and match and raw.rstrip().endswith('OK'),raw[-4000:]
    for p in HERE.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    subprocess.run(['bash','-n',str(HERE/'paired_pipeline.sbatch.sh')],check=True)
    files={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    base_identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    assert base_identity=='eba571c5f24509eb989148c5be79250556a2d5100a33560155a6880a6e8abf6e'
    for name in ('h200_compiler_artifacts.py','h200_compiler_provenance_pilot.py'):
        files['scripts/'+name]=sha(HERE/name)
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    private={p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.sh')}
    declaration=dict(numerical_identity=identity,numerical_files=files,orchestration_files=private,
        previous_identity=base_identity, activated=False, submission_enabled=False,
        previous_source_preserved='h200/20261127_resident_preparation/source_epoch_preservation_eba5_16891958',GPU_execution=False)
    (results/'preparation_declaration.json').write_text(json.dumps(declaration,indent=2)+'\n')
    (results/'CPU_preparation_checks.json').write_text(json.dumps(dict(status='passed',tests=int(match.group(1)),command=command,log_sha256=sha(log),
        numerical_identity=identity,orchestration_files=private,GPU_execution=False,syntax_checks_passed=True,
        scope='Bounded compiler-origin repair pilot and16Kwhole/chunk4096three-pair traffic on disjoint GPUs; fresh full64dualHF, closed local monitors and own stopped-group barrier. CPU gates only; actual staged-runtime/compiler propagation/metadata and GPU correctness/counters pending.'),indent=2)+'\n')
    print(json.dumps(dict(status='passed',tests=int(match.group(1)),numerical_identity=identity,numerical_files=len(files),private_files=len(private))))

if __name__=='__main__':main()
