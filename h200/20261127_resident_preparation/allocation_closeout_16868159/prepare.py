"""Account R43 exactly once after independent complete-cohort reviews."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
JOB = '16868159'


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB,
        '-o', 'JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'], text=True,
        env=dict(os.environ, TZ='UTC'))
    rows = [v.split('|') for v in raw.splitlines() if v.strip()]
    assert len(rows) == 4 and {r[0] for r in rows} == {JOB, JOB+'.batch', JOB+'.extern', JOB+'.0'}
    assert all(r[1:3] == ['COMPLETED', '0:0'] for r in rows)
    parent = REPO / 'h200/20261209_job16868159_physical_first'
    outcome = load(parent / 'results/worker_outcome.json')
    assert outcome['safe_to_archive'] and all(r['exit_code'] == 0 for r in outcome['children'])
    assert len(outcome['thermal_qualification']) == 2 and all(r['passed'] and r['blocked'] is None for r in outcome['thermal_qualification'])
    publishers = {}
    for root in (parent, parent.with_name(parent.name+'_prefill16K'), parent.with_name(parent.name+'_prefill32K')):
        receipts = list(root.rglob('results/publications/*.json'))
        assert receipts
        for p in receipts:
            r = load(p)
            assert r['status'] == 'completed' and r['returncode'] == 0 and r['cleanup_complete'] and not r['remaining_pids']
            publishers[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    live = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = proc.joinpath('cmdline').read_bytes().decode().split('\0')
            if any(Path(v).name in {'checkpoint_h200.py', 'archive_h200.py', 'archive_h200_priority.py', 'archive_priority.py'} for v in args[1:] if v and not v.startswith('-')):
                live.append(int(proc.name))
        except (OSError, UnicodeError):
            pass
    assert not live, live
    review = PREP / 'physical_review_16868159'
    summary = load(review / 'results/physical_summary.json')
    assert summary['status'] == 'two_complete_physical_comparisons_independently_reviewed'
    archives = {}
    proofs = {}
    for label, context in (('16K', 16384), ('32K', 32704)):
        p = review / 'results' / ('physical'+label+'_review.json')
        r = load(p)
        assert r['context'] == context and r['complete_physical_prefill_totals_reproduced']
        assert r['terminal_Slurm_verified'] and r['source_process_and_archives_verified']
        assert len(r['results']) == 6
        proofs[str(p.relative_to(REPO))] = hashlib.sha256(p.read_bytes()).hexdigest()
        for archive in r['archives']:
            archives[archive['archive']] = archive
    assert len(archives) == 3
    preserved = load(PREP / 'source_epoch_preservation_3dde_16868159/results/preservation.json')
    assert preserved['numerical_files'] == 333 and preserved['private_files'] == 11
    manifest = PREP / 'results/campaign_progress.json'
    campaign = load(manifest)
    assert JOB not in campaign['closed_job_ids']
    elapsed = int(next(r for r in rows if r[0] == JOB)[5])
    hours = elapsed * 2 / 3600
    old_hours = campaign['closed_allocated_gpu_hours']
    for folder in ('results', 'analysis'):
        (HERE / folder).mkdir(exist_ok=False)
    write(HERE / 'results/manifest_before.json', campaign)
    result = dict(status='two_complete_physical_cohorts_reviewed_pending_unit_archives', job_id=JOB,
        observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), raw_accounting=raw,
        parent_elapsed_s=elapsed, allocation_gpu_hours=hours, publishers=publishers,
        local_campaign_writers=live, independent_review_sha256=proofs, archives=list(archives.values()),
        source_preserved=True, completed_contexts=[16384, 32704], captures_per_context=6,
        physical_comparisons_qualified=True, clean_TTFT_qualified=False, bandwidth_qualified=False,
        producer_penalty_qualified=False, serving_qualified=False, primary_energy_qualified=False,
        full_campaign_complete=False, previous_GPU_hours=old_hours, total_GPU_hours=old_hours+hours,
        next_command='/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16868159/archive_units.py')
    write(HERE / 'results/closeout.json', result)
    campaign['closed_job_ids'].append(JOB)
    campaign['closed_allocated_gpu_hours'] = old_hours + hours
    campaign.update(updated_utc=result['observed_utc'], latest_closed_job_id=JOB, last_closed_job_id=JOB,
        last_closed_outcome='COMPLETED; independently qualified16K/32K whole/chunk1024 physical three-pair cohorts',
        last_closed_results=str(parent.relative_to(REPO)), last_closed_evidence=str((HERE/'results/closeout.json').relative_to(REPO)),
        current_job_state='COMPLETED', current_state='COMPLETED', current_observed_state='TERMINAL_ALL_FOUR',
        current_job_observed_state='COMPLETED', current_stage=result['status'], current_allocation_active=False,
        current_allocation_running=False, current_allocated_gpu_count=0, current_queue_reason=None,
        current_queue_priority=None, current_queue_watcher_status='exited_after_terminal_accounting',
        current_comparison_disposition='Both six-arm physical comparisons independently qualified',
        current_terminal_evidence=str((HERE/'results/closeout.json').relative_to(REPO)),
        current_scheduler_verified_utc=result['observed_utc'], current_accounting_state='COMPLETED',
        next_command=result['next_command'], next_exact_command=result['next_command'],
        next_required_action='Publish and seal source/review/watcher, finish closeout, safe ff-only pull; prepare bounded compiler-attribution pilot and independent eligible chunk4096 case before next sequential reservation.',
        R43_closed_evidence=result)
    for family in campaign['families']:
        if family['id'] == 'P4a':
            family['R43_complete_chunk1024'] = dict(contexts=[16384,32704], qualified_physical=True,
                clean_TTFT=False, bandwidth=False, captures=12, review=str(review.relative_to(REPO)))
    # Keep the existing rough whole-campaign estimate; never turn captures into serving completion.
    for key in ('progress_estimate', 'overall_progress_estimate'):
        campaign[key].update(updated_utc=result['observed_utc'], basis='R43 adds two complete physical contrasts; full P4a attribution/TTFT and serving families remain unfinished. Estimate remains approximate.')
    manifest.write_text(json.dumps(campaign, indent=2)+'\n')
    (HERE/'analysis/report.md').write_text((review/'analysis/terminal_report.md').read_text() +
        f'\nAllocation: {elapsed}s, {hours:.9f} allocated GPU-hours, counted once. '
        'All parent/step records completed0:0. Source, review and watcher unit archives remain to be sealed.\n')
    print(json.dumps(dict(closed_jobs=len(campaign['closed_job_ids']), GPU_hours=campaign['closed_allocated_gpu_hours'], elapsed_s=elapsed)))


if __name__ == '__main__':
    main()
