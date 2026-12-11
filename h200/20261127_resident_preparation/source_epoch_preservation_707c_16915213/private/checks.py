"""CPU/source integration gates for the R45 compiler serialization repair."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent.parent
BASE='eba571c5f24509eb989148c5be79250556a2d5100a33560155a6880a6e8abf6e'
TARGET='707cc6c7d6c8269ff656121063e408646cdf1884d93dbd2958a60df569ce9a4e'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def identity(files):return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
def main():
    assert sys.argv[1:] in (['--prepare-only'],['--activate-after-closeout'])
    activate=sys.argv[1:]==['--activate-after-closeout']
    results=HERE/'results';results.mkdir(exist_ok=True)
    files={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert len(files)==339 and identity(files) in (BASE,TARGET)
    proposed=dict(files)
    for name in ('h200_compiler_artifacts.py','h200_compiler_provenance_pilot.py'):proposed['scripts/'+name]=sha(HERE/name)
    assert identity(proposed)==TARGET
    if activate:
        assert files==proposed
        closed=load(PREP/'allocation_closeout_16891958/results/closeout.json')
        final=load(PREP/'results/R44_final_handoff.json')
        assert closed['status']=='reviewed_closed' and closed['all_eight_archives_verified'] and closed['source_epoch_sealed']
        assert final['status']=='R44_reviewed_closed_archived_remote_verified' and final['strict_archive_count']==9
        raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16891958','-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[v.split('|') for v in raw.splitlines() if v.strip()]
        assert len(rows)==4 and {v[0] for v in rows}=={'16891958','16891958.batch','16891958.extern','16891958.0'}
        assert all(v[1:3]==['COMPLETED','0:0'] for v in rows)
        assert not subprocess.check_output(['timeout','25s','squeue','-h','-u','jkim4112','-o','%i|%T'],text=True).strip()
    bootstrap=('import sys,pathlib,unittest;sys.path.insert(0,'+repr(str(HERE))+');'
        'import h200_compiler_artifacts as artifact;'
        'assert pathlib.Path(artifact.__file__).resolve()==pathlib.Path('+repr(str(HERE/'h200_compiler_artifacts.py'))+').resolve();'
        'suite=unittest.defaultTestLoader.discover('+repr(str(HERE))+',pattern="test_*.py");'
        'result=unittest.TextTestRunner(verbosity=2).run(suite);sys.exit(0 if result.wasSuccessful() else 1)')
    command=[sys.executable,'-B','-c',bootstrap]
    log=results/('CPU_checks.log' if activate else 'CPU_preparation_checks.log')
    with log.open('w') as stream:result=subprocess.run(command,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
    raw=log.read_text();match=re.search(r'Ran (\d+) tests?',raw)
    assert result.returncode==0 and match and int(match.group(1))>=16 and raw.rstrip().endswith('OK'),raw[-4000:]
    for path in HERE.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    subprocess.run(['bash','-n',str(HERE/'paired_pipeline.sbatch.sh')],check=True)
    private={p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.sh')}
    assert len(private)==21
    declaration=dict(numerical_identity=TARGET,numerical_files=proposed,orchestration_files=private,
        previous_identity=BASE,previous_source_preserved='h200/20261127_resident_preparation/source_epoch_preservation_eba5_16891958',
        activated=activate,GPU_execution=False)
    checks=dict(status='passed',tests=int(match.group(1)),command=command,log_sha256=sha(log),
        numerical_identity=TARGET,orchestration_files=private,GPU_execution=False,syntax_checks_passed=True,
        activated=activate,scope='CPU/source gates only: Path-safe compiler ledger and16Kwhole/chunk4096 fresh physical cohort; GPU qualification pending.')
    (results/('activation.json' if activate else 'preparation_declaration.json')).write_text(json.dumps(declaration,indent=2)+'\n')
    (results/('CPU_checks.json' if activate else 'CPU_preparation_checks.json')).write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(dict(status='passed',tests=int(match.group(1)),numerical_identity=TARGET,numerical_files=len(proposed),private_files=len(private),activated=activate)))

if __name__=='__main__':main()
