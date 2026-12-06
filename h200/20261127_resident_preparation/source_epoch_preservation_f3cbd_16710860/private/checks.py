"""Record bounded CPU regressions and pin every numerical/orchestration byte."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    results = HERE / 'results'; results.mkdir(exist_ok=True)
    (HERE / 'analysis').mkdir(exist_ok=True)
    suites = [(str(HERE), 'test_*.py'), ('scripts', 'test_h200_competition_lifecycle.py'),
              ('scripts', 'test_h200_prefill*.py'), ('scripts', 'test_h200_competition_thread_probe.py'), ('scripts', 'test_h200_ncu_read.py')]
    records = []
    for index, (folder, pattern) in enumerate(suites):
        command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', folder, '-p', pattern, '-v']
        path = results / ('CPU_suite' + str(index) + '.log')
        with path.open('w') as stream:
            result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
        raw = path.read_text(); match = re.search(r'Ran (\d+) tests?', raw)
        assert result.returncode == 0 and match and raw.rstrip().endswith('OK'), raw[-4000:]
        records.append(dict(command=command, tests=int(match.group(1)), log=str(path.relative_to(REPO)),
                            log_sha256=digest(path), returncode=result.returncode))
    for path in list(HERE.glob('*.py')) + [REPO/'scripts'/name for name in
            ('competition_lifecycle.py', 'competition_worker.py', 'competition_partition.py',
             'shoreline_competition_v3.py', 'h200_serving_load.py')]:
        ast.parse(path.read_text(), filename=str(path))
    subprocess.run(['bash', '-n', str(HERE/'paired_pipeline.sbatch.sh')], check=True)
    files = {str(p.relative_to(REPO)): digest(p) for folder in ('scripts','configs','patches')
             for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    private = {p.name: digest(p) for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.sh')}
    (results/'activation.json').write_text(json.dumps(dict(numerical_identity=identity,
        numerical_files=files, orchestration_files=private,
        previous_identity='14424e93249c66c64d581a01df9a46548ca77123de4b6c2ef957e7ddb6384023',
        previous_source_preserved='h200/20261127_resident_preparation/source_epoch_preservation_14424_16698221',
        GPU_execution=False), indent=2)+'\n')
    (results/'CPU_checks.json').write_text(json.dumps(dict(status='passed', tests=sum(r['tests'] for r in records),
        suites=records, numerical_identity=identity, orchestration_files=private,
        GPU_execution=False, syntax_checks_passed=True,
        scope='CPU regressions only; actual GPU placement, overlap, clocks, outputs and timing remain pending.'), indent=2)+'\n')
    print(json.dumps(dict(status='passed', tests=sum(r['tests'] for r in records),
                         numerical_identity=identity, numerical_files=len(files))))


if __name__ == '__main__': main()
