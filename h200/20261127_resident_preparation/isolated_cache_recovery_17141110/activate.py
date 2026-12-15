"""Activate only the tested private lifecycle repair after terminal exact seals."""
from pathlib import Path
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PRIVATE = HERE / 'candidate'


def load(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    attempt = HERE / 'results/activation_attempt.json'
    declaration_path = PRIVATE / 'results/activation.json'
    assert not attempt.exists() and not declaration_path.exists(), 'inspect any recorded partial activation'
    with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert subprocess.check_output(['git', '--no-optional-locks', 'branch', '--show-current'], text=True).strip() == 'codex/h200-phase01'
        raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17141110', '-o', 'JobIDRaw,State,ExitCode'], text=True)
        rows = [line.split('|') for line in raw.splitlines() if line.strip()]
        assert len(rows) == 4 and {r[0] for r in rows} == {'17141110', '17141110.batch', '17141110.extern', '17141110.0'}
        assert all(r[1:] == ['COMPLETED', '0:0'] for r in rows)
        assert not subprocess.check_output(['timeout', '25s', 'squeue', '-h', '-u', 'jkim4112', '-o', '%i|%j|%T'], text=True).strip()
        pull = load(HERE / 'results/safe_ff_pull.json')
        assert pull['status'] == 'completed' and pull['returncode'] == 0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ['7843c845', 'f2bc4f90', '139c2a37bf88c157fe8f9868998395d90a1eaecc']:
            subprocess.run(['git', '--no-optional-locks', 'merge-base', '--is-ancestor', ancestor, 'HEAD'], check=True)
        proofs = load(PREP / 'terminal_archive_preparation_17141110/results/archives.json')['proofs']
        assert len(proofs) == len({p['root'] for p in proofs}) == 28
        def module(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value
        sealer = module('repair_activation_sealer', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
        checker = module('repair_activation_reader', PREP / 'allocation_closeout_16473859/review.py')
        for proof in proofs:
            actual, _ = sealer.seal((REPO / proof['root']).resolve(), checker)
            assert actual == proof
            print(json.dumps(dict(strict_seal_verified=proof['root'])),flush=True)
        closed = load(PREP / 'allocation_closeout_17141110/results/terminal_accounting.json')
        assert closed['cases'][0]['capture_complete'] and not closed['cases'][1]['capture_complete']
        accepted_path=PREP/'physical_review_17141110_budget1024/results/review.json'
        accepted=load(accepted_path)
        assert accepted['status']=='independent1K_physical_prefill_totals_reproduced' and accepted['inputs_unchanged']
        assert sha(accepted_path)=='a76376b74d77daa68a870f9836f4bfdea835cb271e36f0ffee426967dd7d5728'
        proposal = load(HERE / 'results/source_proposal.json')
        assert proposal['status'] == 'reviewed_CPU_proposal_not_activated' and proposal['CPU_tests'] == 20
        assert proposal['canonical_numerical_changes'] == []
        for name, digest in proposal['CPU_logs'].items():
            assert sha(HERE / 'logs' / name) == digest
            assert '\nOK\n' in (HERE / 'logs' / name).read_text()
        actual = {str(p.relative_to(REPO)): sha(p) for folder in ['scripts', 'configs', 'patches']
                  for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
        identity = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
        assert len(actual) == 353 and actual == proposal['numerical_files'] and identity == proposal['numerical_identity']
        private = {str(p.relative_to(PRIVATE)): sha(p) for p in PRIVATE.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix in ('.py', '.sh')}
        assert len(private) == 6 and private == proposal['orchestration_files']
        subprocess.run(['bash', '-n', PRIVATE / 'single_pipeline.sbatch.sh'], check=True)
        state = dict(status='activation_started_no_GPU', preceding_job='17141110', numerical_identity=identity,
                     strict_archives_verified=28, numerical_file_count=353, private_file_count=6,
                     canonical_numerical_changes=[], CPU_checks=20, GPU_execution=False,
                     started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        with attempt.open('x') as stream: json.dump(state, stream, indent=2)
        declaration = dict(status='activated_for_future_submission', preceding_job='17141110', numerical_files=actual,
                           numerical_identity=identity, orchestration_files=private, activation_script_sha256=sha(__file__),
                           source_proposal_sha256=sha(HERE / 'results/source_proposal.json'),
                           node_asset_plan='h200/20261129_locality_launch_preparation/results/node_asset_plan.json',
                           node_asset_plan_sha256='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380',
                           activated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        declaration_path.parent.mkdir(exist_ok=False)
        declaration_path.write_text(json.dumps(declaration, indent=2) + '\n')
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
        for key in ['SLURM_JOB_ID', 'H200_SESSION_CONFIG', 'PYTHONPATH', 'PYTHONHOME']:
            environment.pop(key, None)
        r = subprocess.run(['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python', '-B',
                            PRIVATE / 'allocation_entrypoint.py', '--verify-source-only'], env=environment,
                           capture_output=True, text=True, timeout=90)
        (HERE / 'logs/activated_source_only.log').write_text(r.stdout + r.stderr)
        assert r.returncode == 0 and json.loads(r.stdout)['numerical_identity'] == identity
        state.update(status='activated_exact_source_verified_no_GPU_not_submitted', source_only_verification_returncode=0)
        attempt.write_text(json.dumps(state, indent=2) + '\n')
        print(json.dumps(state))


if __name__ == '__main__': main()
