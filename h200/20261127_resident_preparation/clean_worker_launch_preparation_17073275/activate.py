"""Promote the pinned clean-worker proposal after terminal review and safe pull."""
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
OWNER = PREP / 'owner_integration_preparation_17073275'
PRIVATE = OWNER / 'private'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def save(p, value):
    Path(p).write_text(json.dumps(value, indent=2) + '\n')


def module(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def numerical():
    return {str(p.relative_to(REPO)): sha(p)
            for folder in ('scripts', 'configs', 'patches')
            for p in (REPO / folder).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}


def main():
    assert not sys.argv[1:]
    attempt = HERE / 'results/activation_attempt.json'
    declaration_path = PRIVATE / 'results/activation.json'
    assert not attempt.exists() and not declaration_path.exists()
    with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert subprocess.check_output(['git', '--no-optional-locks', 'branch', '--show-current'], text=True).strip() == 'codex/h200-phase01'
        contracts = module('clean_activation_terminal', PREP / 'outer_forward_review_preparation_17061439/contracts.py')
        raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17073275', '-o', 'JobIDRaw,State,ExitCode'], text=True)
        assert all(r[1] == 'COMPLETED' and r[2] == '0:0' for r in contracts.terminal(raw, '17073275'))
        queue = subprocess.check_output(['timeout', '25s', 'squeue', '-h', '-u', 'jkim4112', '-o', '%i|%j|%T'], text=True)
        assert not queue.strip(), 'Preserve any active or queued job'
        pull = load(HERE / 'results/safe_ff_pull.json')
        assert pull['status'] == 'completed' and pull['returncode'] == 0
        assert pull['cleanup_complete'] and not pull['remaining_pids']
        closed = load(PREP / 'allocation_closeout_17073275/results/closeout.json')
        assert closed['terminal_semantic_reviews_complete'] and closed['physical_external_review_complete']
        assert closed['source_epoch_sealed'] and closed['underlying_strict_archive_count'] == 30
        final = load(HERE / 'results/preceding_closeout_seal.json')
        assert final['strict_archive_count'] == 31
        sealer = module('clean_activation_sealer', PREP / 'pipeline_review_16726763/read_phase_provenance.py')
        checker = module('clean_activation_checker', PREP / 'allocation_closeout_16473859/review.py')
        proofs = load(PREP / 'allocation_closeout_17073275/results/underlying_archives.json')['proofs'] + [final['closeout_proof']]
        assert len(proofs) == 31 and len({p['root'] for p in proofs}) == 31
        for proof in proofs:
            actual, _ = sealer.seal((REPO / proof['root']).resolve(), checker)
            assert actual == proof
        for ancestor in ('7843c845', 'f2bc4f90', final['comparison_remote_commit']):
            subprocess.run(['git', '--no-optional-locks', 'merge-base', '--is-ancestor', ancestor, 'HEAD'], check=True)
        old = load(PREP / 'outer_forward_launch_preparation_17061439/candidate/results/activation.json')
        assert numerical() == old['numerical_files'] and len(old['numerical_files']) == 345
        preview = load(OWNER / 'results/source_preview.json')
        readiness = load(OWNER / 'results/readiness.json')
        assert sha(OWNER / 'results/source_preview.json') == readiness['input_sha256']['results/source_preview.json']
        assert readiness['CPU_checks'] == 16 and preview['returncode'] == 0
        assert preview['pending_source_unchanged'] and preview['temporary_shadow_removed']
        proposed = preview['numerical_sha256']
        assert len(proposed) == 353
        identity = hashlib.sha256(json.dumps(proposed, sort_keys=True).encode()).hexdigest()
        assert identity == preview['proposed_identity'] == readiness['proposed_identity']
        sources = {str(Path('scripts') / Path(p).name): Path(p) for p in preview['source_sha256']}
        changed = {p for p in set(proposed) | set(old['numerical_files']) if proposed.get(p) != old['numerical_files'].get(p)}
        assert len(changed) == 10 and changed == set(sources)
        for relative, source in sources.items():
            assert sha(source) == preview['source_sha256'][str(source)] == proposed[relative]
        private = {str(p.relative_to(PRIVATE)): sha(p) for p in PRIVATE.rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.sh')}
        assert len(private) == 5 and private == preview['private_sha256']
        subprocess.run(['bash', '-n', PRIVATE / 'paired_pipeline.sbatch.sh'], check=True)
        state = dict(status='activation_started_no_GPU', preceding_job='17073275',
                     numerical_identity=identity, changed_files=sorted(changed),
                     strict_archives_verified=31, GPU_execution=False, submission_attempted=False,
                     started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        with attempt.open('x') as f:
            json.dump(state, f, indent=2)
            f.write('\n')
        try:
            for relative, source in sources.items():
                shutil.copyfile(source, REPO / relative)
            assert numerical() == proposed
            declaration = dict(status='activated_for_future_submission', preceding_job='17073275',
                numerical_files=proposed, numerical_identity=identity, orchestration_files=private,
                activation_script_sha256=sha(__file__),
                node_asset_plan='h200/20261129_locality_launch_preparation/results/node_asset_plan.json',
                node_asset_plan_sha256='8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380',
                preceding_closeout_sha256=sha(PREP / 'allocation_closeout_17073275/results/closeout.json'),
                activated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
            declaration_path.parent.mkdir(exist_ok=False)
            save(declaration_path, declaration)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                       H200_LOCAL_ASSET_PLAN=str(REPO / declaration['node_asset_plan']))
            for key in ('SLURM_JOB_ID', 'H200_SESSION_CONFIG', 'PYTHONPATH', 'PYTHONHOME'):
                env.pop(key, None)
            result = subprocess.run(['/storage/scratch1/6/jkim4112/envs/h200_priority_20261125/bin/python',
                '-B', str(PRIVATE / 'allocation_entrypoint.py'), '--verify-source-only'],
                env=env, capture_output=True, text=True, timeout=90)
            (HERE / 'logs/activated_source_only.log').write_text(result.stdout + result.stderr)
            assert result.returncode == 0
            assert json.loads(result.stdout)['numerical_identity'] == identity
            state.update(status='activated_exact_source_verified_no_GPU_not_submitted',
                         numerical_file_count=353, private_file_count=5, source_only_verification_returncode=0)
        except BaseException as error:
            state.update(status='partial_activation_preserved_no_submission', error=repr(error), traceback=traceback.format_exc())
            raise
        finally:
            save(attempt, state)
        print(json.dumps(state))


if __name__ == '__main__':
    main()
