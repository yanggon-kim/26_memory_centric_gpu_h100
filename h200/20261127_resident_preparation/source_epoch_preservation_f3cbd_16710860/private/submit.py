"""One sequential submission after terminal, reviewed R36; uncertain attempts never retry."""
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())


def load(path): return json.loads(path.read_text())
def save(path, data): path.write_text(json.dumps(data, indent=2) + '\n')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def previous_closeout_gate(closeout):
    assert closeout['status'] == 'reviewed_closed' and closeout['job_id'] == '16698221'
    assert closeout['qualified_4K_contention'] is True
    assert closeout['qualified_32K_prefill'] is False
    assert closeout['source_epoch_sealed'] is True
    assert closeout['all_six_archives_verified'] is True
    proofs = closeout['verified_run_archives'] + closeout['completed_unit_archives']
    assert len(proofs) == 6 and len({p['root'] for p in proofs}) == 6
    return proofs


def previous_accounting_gate(raw):
    rows=[r.split('|') for r in raw.splitlines() if r.strip()]
    assert {r[0] for r in rows}>={'16698221','16698221.batch','16698221.extern','16698221.0'}
    terminal={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
    assert all((r[0]=='16698221' or r[0].startswith('16698221.')) and r[1].split()[0].rstrip('+') in terminal for r in rows)
    parent=[r for r in rows if r[0]=='16698221']
    assert len(parent)==1 and parent[0][1:3]==['PREEMPTED','0:0']


def main():
    with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        attempt = HERE / 'results/submission_attempt.json'
        assert not attempt.exists(), 'recorded/uncertain attempt: inspect Slurm; never duplicate'
        assert subprocess.check_output(['git', '--no-optional-locks', 'branch', '--show-current'], text=True).strip() == 'codex/h200-phase01'
        raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '16698221',
                                       '-o', 'JobIDRaw,State,ExitCode'], text=True)
        previous_accounting_gate(raw)
        rows = [r.split('|') for r in raw.splitlines() if r.split('|')[0] == '16698221']
        assert len(rows) == 1 and rows[0][1:3] == ['PREEMPTED', '0:0']
        closeout = load(REPO / 'h200/20261127_resident_preparation/allocation_closeout_16698221/results/closeout.json')
        assert closeout['job_id'] == '16698221' and closeout['status'] == 'reviewed_closed'
        proofs = previous_closeout_gate(closeout)
        for record in closeout['reviews'].values():
            assert digest(REPO / record['path']) == record['sha256']
        for proof in proofs:
            assert digest(Path(proof['archive'])) == proof['archive_sha256']
        handoff = load(REPO / 'h200/20261127_resident_preparation/results/R36_final_handoff.json')
        pulled = load(REPO / 'h200/20261127_resident_preparation/results/R36_safe_ff_pull.json')
        assert pulled['status']=='completed' and pulled['returncode']==0 and pulled['cleanup_complete']
        assert handoff['status'] == 'R36_closeout_archived_and_receipt_published'
        assert handoff['closeout_archive']['source_root'].endswith('allocation_closeout_16698221')
        assert digest(Path(handoff['closeout_archive']['archive'])) == handoff['closeout_archive']['archive_sha256']
        subprocess.run(['git', '--no-optional-locks', 'merge-base', '--is-ancestor',
                        handoff['remote_commit'], 'HEAD'], check=True)
        queue = subprocess.check_output(['timeout', '25s', 'squeue', '-h', '-u', 'jkim4112', '-o', '%i|%j|%T'], text=True)
        assert not queue.strip(), 'preserve existing allocation/job; no overlapping submission'
        activation = load(HERE / 'results/activation.json')
        actual = {str(p.relative_to(REPO)): digest(p)
                  for name in ('scripts', 'configs', 'patches') for p in (REPO/name).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts
                  and p.suffix in ('.py', '.sh', '.cu', '.json', '.txt', '.patch')}
        assert actual == activation['numerical_files']
        assert hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest() == activation['numerical_identity']
        checks = load(HERE / 'results/CPU_checks.json')
        assert checks['status'] == 'passed' and checks['GPU_execution'] is False
        assert checks['tests'] >= 66, 'original, publication and preceding-closeout CPU suites required'
        for name, expected in activation['orchestration_files'].items():
            assert digest(HERE/name) == expected
        for ancestor in ('7843c845', 'f2bc4f90'):
            subprocess.run(['git', '--no-optional-locks', 'merge-base', '--is-ancestor', ancestor, 'HEAD'], check=True)
        commit = subprocess.check_output(['git', '--no-optional-locks', 'rev-parse', 'HEAD'], text=True).strip()
        remote = subprocess.check_output(['git', '--no-optional-locks', 'ls-remote', 'origin',
                                         'refs/heads/codex/h200-phase01'], text=True, timeout=25).split()[0]
        assert remote == commit, 'publish complete reviewed source first'
        batch = HERE / 'paired_pipeline.sbatch.sh'
        subprocess.run(['bash', '-n', str(batch)], check=True)
        assets = REPO / 'h200/20261129_locality_launch_preparation/results/node_asset_plan.json'
        command = ['sbatch', '--parsable', '--export=ALL,H200_LOCAL_ASSET_PLAN=' + str(assets),
                   str(batch), '--preceding-job', '16698221']
        record = dict(status='attempt_started_do_not_duplicate', command=command,
            source_commit=commit, numerical_identity=activation['numerical_identity'],
            started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            previous_terminal=raw, user_queue_before=queue, requested_GPUs=2,
            time_max='02:00:00', time_min='02:00:00', preemption_possible_after_first_hour=True)
        if sys.argv[1:] == ['--check-only']:
            print(json.dumps(dict(record, status='all_submission_guards_passed_no_submission')))
            return
        assert not sys.argv[1:]
        with attempt.open('x') as stream: json.dump(record, stream, indent=2)
        try:
            result = subprocess.run(command, cwd=REPO, text=True, capture_output=True, timeout=60)
        except BaseException as error:
            record.update(status='submission_uncertain_do_not_duplicate', error=repr(error))
            save(attempt, record); raise
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        save(attempt, record); assert result.returncode == 0, 'inspect Slurm before any retry'
        job = result.stdout.strip().split(';')[0]; assert job.isdigit()
        record.update(status='submitted', job_id=job, submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(HERE / 'results/submission.json', record)
        path = REPO / 'h200/20261127_resident_preparation/results/campaign_progress.json'; data = load(path)
        data['previous_allocation_manifest_state'] = {k:v for k,v in data.items() if k.startswith('current_')}
        for key in list(data):
            if key.startswith('current_'): data[key] = None
        data.update(current_children=[], observer_current_children=[], current_uuid_roles={}, current_source_frozen=False)
        for key in ('current_allocation_start', 'current_allocation_end', 'current_launch_cutoff',
                    'current_first_preemption_eligible', 'current_node', 'current_actual_end',
                    'current_hardware_inventory', 'current_start_utc', 'current_expected_end_utc'):
            data[key] = None
        data.update(updated_utc=record['submitted_utc'], current_job_id=job, next_job_id=job,
            current_job_state='PENDING', current_state='PENDING', next_job_state='PENDING',
            current_observed_state='SUBMITTED_PENDING_LIVE_OBSERVATION',
            current_allocation_active=False, current_allocation_running=False,
            current_allocated_gpu_count=0, current_requested_GPU_count=2,
            current_GPU_UUIDs=[], current_gpu_uuids=[], current_UUID_roles_verified=False,
            current_allocation_UUIDs_verified=False, current_stage='queued_no_measurements',
            current_requested_time_max='02:00:00', current_requested_time_min='02:00:00',
            current_submitted_source_commit=commit, current_frozen_numerical_source_identity=None,
            next_numerical_source_identity=activation['numerical_identity'],
            current_submission=str((HERE/'results/submission.json').relative_to(REPO)),
            current_results='h200/*_job' + job + '_paired_pipeline',
            current_parent_results=None, current_queue_watcher=None,
            current_expected_root='h200/*_job'+job+'_paired_pipeline',
            current_bootstrap='h200/*_job'+job+'_locality_stage',
            current_scope='Parent-owned GPU0 eager80SM16K only; reuse qualified4K; idle/memory100/arithmetic50nominal50%duty pilots and clean3x3x10; GPU1 optimized32704 whole/chunk256 selected-condition-only resident_prefill_selected_v1 physical-prefill3acq; no legacy32Kpooling. Journal intermediate arms; publish completed comparisons with tracked900second process groups. Wait all pipelines, thermal writers and publishers before archives. No clock-rejected producer/serving retry, no crossUUID pooling; step latency distinct from end-to-end goodput.',
            next_exact_command="timeout 25s squeue -h -j " + job + " -o '%i|%T|%l|%Q|%M|%R'",
            next_command="timeout 25s squeue -h -j " + job + " -o '%i|%T|%l|%Q|%M|%R'",
            next_command_scope='Five-minute observation of exactly this submittedjob; no duplicate or overlapping launch',
            next_command_context='Preserve queued source; five-minute visible watcher; inspect actual pair/deadline onRUNNING.')
        for key in ('current_case_roots','current_additional_case','current_allocation_observer',
                    'current_terminal_evidence','current_results_disposition','current_results_root',
                    'current_allocation_node','current_scheduled_allocation_end','current_actual_end'):
            data[key]=None
        data.update(current_phase='R37 queued:16K arithmetic50contention and distinct selected-condition-only32Kphysicalprefill',
                    current_source_identity_expected=activation['numerical_identity'],
                    current_source_identity=None,current_source_frozen_verified=False,
                    current_frozen_source_identity=None,current_allocation_GPU_UUIDs=[],
                    current_UUID_roles=None,current_launch_preparation=str(HERE.relative_to(REPO)))
        save(path, data)
        print(json.dumps(record))


if __name__ == '__main__': main()
