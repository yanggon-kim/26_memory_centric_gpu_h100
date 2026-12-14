"""One sequential two-H200 physical-control submission with published-source gates."""
from pathlib import Path
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PRIVATE = HERE / 'candidate'
TARGET = '7f25c1bd412a3797312db9b7035281a1c1963086cb05e0fbbede160c25969750'


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    Path(p).write_text(json.dumps(value, indent=2) + '\n')


def main():
    assert sys.argv[1:] in ([], ['--check-only'])
    with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        attempt = HERE / 'results/submission_attempt.json'
        assert not attempt.exists(), 'Recorded/uncertain attempt: inspect scheduler, never duplicate'
        assert subprocess.check_output(['git', '--no-optional-locks', 'branch', '--show-current'], text=True).strip() == 'codex/h200-phase01'
        raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17093091', '-o', 'JobIDRaw,State,ExitCode'], text=True)
        rows = [r.split('|') for r in raw.splitlines() if r.strip()]
        assert len(rows) == 4 and {r[0] for r in rows} == {'17093091', '17093091.batch', '17093091.extern', '17093091.0'}
        assert all(r[1] == 'COMPLETED' and r[2] == '0:0' for r in rows)
        closed = load(PREP / 'allocation_closeout_17093091/results/comparison_review.json')
        assert len(closed['terminal_functional_reviews']) == 3
        assert all(row['status'] == 'terminal_353_source_functional_module_and_launch_observations_reviewed' for row in closed['terminal_functional_reviews'])
        assert closed['pilot_capture_complete_correct_after_explicit_reader_correction'] is True
        assert closed['pilot_clock_gate'] is False and closed['fixed_cohort_launched'] is False
        assert closed['strict_underlying_archive_count'] == 23
        final = load(HERE / 'results/preceding_closeout_seal.json')
        metadata = load(HERE / 'results/preceding_metadata_seals.json')
        assert final['count'] == 5 and metadata['count'] == 3
        assert any(row['root'].endswith('allocation_closeout_17093091') for row in final['proofs'])
        pull = load(HERE / 'results/safe_ff_pull_v2.json')
        assert pull['status'] == 'completed' and pull['returncode'] == 0 and pull['cleanup_complete'] and not pull['remaining_pids']
        for ancestor in ('7843c845', 'f2bc4f90', '1f72c68acfaaca63c523db4377b47c0bbb9e1f7f'):
            subprocess.run(['git', '--no-optional-locks', 'merge-base', '--is-ancestor', ancestor, 'HEAD'], check=True)
        queue = subprocess.check_output(['timeout', '25s', 'squeue', '-h', '-u', 'jkim4112', '-o', '%i|%j|%T'], text=True)
        assert not queue.strip(), 'Preserve existing active/queued jobs'
        declaration_path = PRIVATE / 'results/activation.json'
        declaration = load(declaration_path)
        assert declaration['status'] == 'activated_for_future_submission' and declaration['preceding_job'] == '17093091'
        assert declaration['numerical_identity'] == TARGET
        assert load(HERE / 'results/activation_attempt.json')['status'] == 'activated_exact_source_verified_no_GPU_not_submitted'
        actual = {str(p.relative_to(REPO)): sha(p) for folder in ('scripts', 'configs', 'patches')
                  for p in (REPO / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
                  and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
        assert len(actual) == 353 and actual == declaration['numerical_files']
        assert hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest() == TARGET
        private = {str(p.relative_to(PRIVATE)): sha(p) for p in PRIVATE.rglob('*') if p.is_file()
                   and '__pycache__' not in p.parts and p.suffix in ('.py', '.sh')}
        assert len(private) == 6 and private == declaration['orchestration_files']
        assert not subprocess.check_output(['git', '--no-optional-locks', 'diff', '--cached', '--name-only'], text=True).strip()
        commit = subprocess.check_output(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], text=True).strip()
        remote = subprocess.check_output(['git', '--no-optional-locks', 'ls-remote', 'origin', 'refs/heads/codex/h200-phase01'], text=True, timeout=25).split()[0]
        assert commit == remote, 'Publish source before submission'
        paths = [*actual, *[str((PRIVATE / p).relative_to(REPO)) for p in private],
                 str(declaration_path.relative_to(REPO)), str(Path(__file__).relative_to(REPO)),
                 str((HERE / 'activate.py').relative_to(REPO))]
        data = subprocess.check_output(['git', '--no-optional-locks', 'cat-file', '--batch'],
            input=''.join('HEAD:' + p + '\n' for p in paths).encode())
        offset = 0
        for p in paths:
            end = data.index(b'\n', offset)
            header = data[offset:end].split()
            assert len(header) == 3 and header[1] == b'blob', 'Unpublished source: ' + p
            size = int(header[2]); start = end + 1
            assert hashlib.sha256(data[start:start + size]).hexdigest() == sha(REPO / p)
            assert data[start + size:start + size + 1] == b'\n'
            offset = start + size + 1
        assert offset == len(data)
        assets = REPO / declaration['node_asset_plan']
        assert sha(assets) == declaration['node_asset_plan_sha256'] == '8a4e0f95d39a288a4d4a4d15ddfcdd83e77138dd809c6565cba1ae6fade0e380'
        batch = PRIVATE / 'paired_pipeline.sbatch.sh'
        subprocess.run(['bash', '-n', batch], check=True)
        command = ['sbatch', '--parsable', '--export=ALL,H200_LOCAL_ASSET_PLAN=' + str(assets),
                   str(batch), '--preceding-job', '17093091']
        record = dict(status='attempt_started_do_not_duplicate', command=command,
            source_commit=commit, numerical_identity=TARGET, preceding_job='17093091',
            previous_terminal=raw, user_queue_before=queue, requested_GPUs=2,
            time_max='02:00:00', time_min='01:30:00',
            started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            scope='Two independent1Kphysical-prefill controls: GPU0whole/chunk1024and GPU1whole/chunk4096, each3fresh paired acquisitions with full64dualHF and verified selected replay/history/prefix/source/isolation/thermal/closed-monitor gates. Budgets may yield one-step null controls. Actual deadline and20minute reserve govern. PhysicalDRAM/L2counts only; cleanTTFT/BW/serving/energy and the clock-rejected two-worker comparison remain unresolved. No4/8GPU or optionalTP work.')
        if sys.argv[1:] == ['--check-only']:
            print(json.dumps(dict(record, status='all_submission_guards_passed_no_submission')))
            return
        with attempt.open('x') as f:
            json.dump(record, f, indent=2); f.write('\n')
        try:
            result = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=60)
        except BaseException as error:
            record.update(status='submission_uncertain_do_not_duplicate', error=repr(error))
            save(attempt, record)
            raise
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        save(attempt, record)
        assert result.returncode == 0, 'Inspect scheduler before any retry'
        job = result.stdout.strip().split(';')[0]
        assert job.isdigit()
        record.update(status='submitted', job_id=job, submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(attempt, record); save(HERE / 'results/submission.json', record)
        path = PREP / 'results/campaign_progress.json'
        m = load(path)
        assert '17093091' in m['closed_job_ids']
        m['previous_allocation_manifest_state'] = {k: v for k, v in m.items() if k.startswith('current_')}
        for key in list(m):
            if key.startswith('current_'):
                m[key] = None
        m.update(updated_utc=record['submitted_utc'], current_job_id=job, next_job_id=job,
            current_job_state='PENDING', current_state='PENDING', next_job_state='PENDING',
            current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION', current_allocation_active=False,
            current_allocation_running=False, current_allocated_gpu_count=0, current_requested_GPU_count=2,
            current_requested_time_max='02:00:00', current_requested_time_min='01:30:00',
            current_GPU_UUIDs=[], current_gpu_uuids=[], current_uuid_roles={}, current_children=[],
            observer_current_children=[], current_source_frozen=True, current_submitted_source_commit=commit,
            current_source_identity_expected=TARGET, current_submission=str((HERE / 'results/submission.json').relative_to(REPO)),
            current_launch_preparation=str(PRIVATE.relative_to(REPO)), current_stage='queued_no_measurements',
            current_scope=record['scope'], next_numerical_source_identity=TARGET,
            next_scheduler_poll_interval_s=300,
            next_exact_command="timeout 25s squeue -h -j " + job + " -o '%i|%T|%l|%Q|%M|%R'",
            next_required_action='Observe this single job every300s; inventory actual allocatedUUIDs/deadline/source/runtime; review each independent three-pair physical cohort, preserve null and partial results, publish and strictly archive before another job. No duplicate submissions.')
        m['next_command'] = m['next_exact_command']
        m['R52_preparation'] = dict(root=str(HERE.relative_to(REPO)), source_commit=commit,
            numerical_identity=TARGET, job_id=job, submitted=True, GPU_execution=False)
        save(path, m)
        print(json.dumps(record))


if __name__ == '__main__':
    main()
