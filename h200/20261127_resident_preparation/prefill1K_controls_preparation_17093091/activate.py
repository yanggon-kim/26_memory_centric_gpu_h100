"""Promote four pinned1Kcontext extensions after the closed353source handback."""
from pathlib import Path
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PRIVATE = HERE / 'candidate'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def numerical():
    return {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
            for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}


def main():
    assert not sys.argv[1:]
    attempt = HERE / 'results/activation_attempt.json'
    declaration_path = PRIVATE / 'results/activation.json'
    assert not attempt.exists() and not declaration_path.exists(), 'Preserve any partial activation; inspect rather than repeat'
    with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert subprocess.check_output(['git', '--no-optional-locks', 'branch', '--show-current'], text=True).strip() == 'codex/h200-phase01'
        raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17093091', '-o', 'JobIDRaw,State,ExitCode'], text=True)
        rows = [line.split('|') for line in raw.splitlines() if line.strip()]
        assert {row[0] for row in rows} == {'17093091', '17093091.batch', '17093091.extern', '17093091.0'}
        assert len(rows) == 4 and all(row[1:] == ['COMPLETED', '0:0'] for row in rows)
        queue = subprocess.check_output(['timeout', '25s', 'squeue', '-h', '-u', 'jkim4112', '-o', '%i|%j|%T'], text=True)
        assert not queue.strip(), 'Preserve any existing active or queued job'
        pull = load(HERE / 'results/safe_ff_pull_v2.json')
        assert pull['status'] == 'completed' and pull['returncode'] == 0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845', 'f2bc4f90', '1f72c68acfaaca63c523db4377b47c0bbb9e1f7f'):
            subprocess.run(['git', '--no-optional-locks', 'merge-base', '--is-ancestor', ancestor, 'HEAD'], check=True)
        proofs = load(PREP / 'allocation_closeout_17093091/results/underlying_archives.json')['proofs']
        proofs += load(PREP / 'final_seals_17093091/results/seals.json')['proofs']
        proofs += load(HERE / 'results/preceding_metadata_seals.json')['proofs']
        assert len(proofs) == len({p['root'] for p in proofs}) == 31
        sealer = module('physical_activation_exact_sealer', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
        checker = module('physical_activation_archive_reader', PREP / 'allocation_closeout_16473859/review.py')
        for proof in proofs:
            observed, _ = sealer.seal((REPO / proof['root']).resolve(), checker)
            assert observed == proof
        old = load(PREP / 'source_epoch_preservation_aa7f_17093091/results/activation.json')
        assert numerical() == old['numerical_files'] and len(old['numerical_files']) == 353
        proposal = load(HERE / 'results/source_proposal.json')
        assert proposal['status'] == 'reviewed_CPU_proposal_not_activated' and proposal['CPU_tests'] == 11
        assert proposal['CPU_log_sha256'] == sha(HERE / 'logs/CPU_all.log')
        private = {str(p.relative_to(PRIVATE)): sha(p) for p in PRIVATE.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix in ('.py', '.sh')}
        assert len(private) == 6 and private == proposal['orchestration_files']
        proposed = proposal['numerical_files']
        identity = hashlib.sha256(json.dumps(proposed, sort_keys=True).encode()).hexdigest()
        assert len(proposed) == 353 and identity == proposal['proposed_numerical_identity']
        changed = {name for name in proposed if proposed[name] != old['numerical_files'][name]}
        assert len(changed) == 4 and changed == set(proposal['numerical_changes'])
        for name in changed:
            assert sha(HERE / 'numerical' / Path(name).name) == proposed[name]
            assert sha(REPO / name) == proposal['numerical_changes'][name]['old']
        subprocess.run(['bash', '-n', PRIVATE / 'paired_pipeline.sbatch.sh'], check=True)
        state = dict(status='activation_started_no_GPU', preceding_job='17093091', numerical_identity=identity,
                     strict_archives_verified=31, changed_files=sorted(changed), CPU_checks=11,
                     GPU_execution=False, submission_attempted=False, started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        with attempt.open('x') as stream:
            json.dump(state, stream, indent=2)
            stream.write('\n')
        try:
            for name in changed:
                shutil.copyfile(HERE / 'numerical' / Path(name).name, REPO / name)
            assert numerical() == proposed
            declaration = dict(status='activated_for_future_submission', preceding_job='17093091',
                numerical_files=proposed, numerical_identity=identity, orchestration_files=private,
                activation_script_sha256=sha(__file__), source_proposal_sha256=sha(HERE / 'results/source_proposal.json'),
                node_asset_plan='h200/20261129_locality_launch_preparation/results/node_asset_plan.json',
                node_asset_plan_sha256='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380',
                activated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
            declaration_path.parent.mkdir(exist_ok=False)
            declaration_path.write_text(json.dumps(declaration, indent=2) + '\n')
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
            for name in ('SLURM_JOB_ID', 'H200_SESSION_CONFIG', 'PYTHONPATH', 'PYTHONHOME'):
                environment.pop(name, None)
            result = subprocess.run(['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python', '-B',
                str(PRIVATE / 'allocation_entrypoint.py'), '--verify-source-only'], env=environment,
                capture_output=True, text=True, timeout=90)
            (HERE / 'logs/activated_source_only.log').write_text(result.stdout + result.stderr)
            assert result.returncode == 0 and json.loads(result.stdout)['numerical_identity'] == identity
            state.update(status='activated_exact_source_verified_no_GPU_not_submitted', numerical_file_count=353,
                         private_file_count=6, source_only_verification_returncode=0)
        except BaseException as error:
            state.update(status='partial_activation_preserved_no_submission', error=repr(error), traceback=traceback.format_exc())
            raise
        finally:
            attempt.write_text(json.dumps(state, indent=2) + '\n')
        print(json.dumps(state))


if __name__ == '__main__':
    main()
