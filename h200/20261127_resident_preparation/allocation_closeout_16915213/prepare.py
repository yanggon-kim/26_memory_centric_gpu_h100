"""Account R45 once from terminal accounting and independent scoped reviews."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
JOB = '16915213'


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB,
        '-o', 'JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'], text=True,
        env=dict(os.environ, TZ='UTC'))
    rows = [line.split('|') for line in raw.splitlines() if line.strip()]
    assert len(rows) == 4 and {r[0] for r in rows} == {JOB, JOB+'.batch', JOB+'.extern', JOB+'.0'}
    assert all(r[1:3] == ['COMPLETED', '0:0'] for r in rows)
    parent = REPO / 'h200/20261210_job16915213_compiler4096'
    outcome = load(parent / 'results/worker_outcome.json')
    assert outcome['status'] == 'independent_cases_partial_or_failed'
    assert outcome['safe_to_archive'] is True
    assert {r['kind']: r['exit_code'] for r in outcome['children']} == dict(compilerOrigin=1, prefill16K4096=0)
    assert len(outcome['thermal_qualification']) == 2
    assert all(r['passed'] and r['blocked'] is None for r in outcome['thermal_qualification'])
    publishers = {}
    for root in (parent, parent.with_name(parent.name+'_compilerOrigin'),
                 parent.with_name(parent.name+'_prefill16K4096')):
        receipts = list(root.rglob('results/publications/*.json'))
        assert receipts
        for path in receipts:
            r = load(path)
            assert r['status'] == 'completed' and r['returncode'] == 0
            assert r['cleanup_complete'] and not r['remaining_pids']
            publishers[str(path)] = sha(path)
    live = []
    watcher = []
    watcher_path = PREP / 'queue_watch_16915213/watch.py'
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = proc.joinpath('cmdline').read_bytes().decode().split('\0')
            if any(Path(v).name in {'checkpoint_h200.py', 'archive_h200.py',
                'archive_h200_priority.py', 'archive_priority.py'}
                for v in args[1:] if v and not v.startswith('-')):
                live.append(int(proc.name))
            if any(v == str(watcher_path) for v in args[1:]):
                watcher.append(int(proc.name))
        except (OSError, UnicodeError):
            pass
    assert not live and not watcher, (live, watcher)
    review = PREP / 'compiler_repair16K_review_preparation_16891958'
    physical_path = review / 'results/physical16K4096_review.json'
    summary_path = review / 'results/physical_summary.json'
    failure_path = PREP / 'compiler_partial_review_16915213/results/compiler_failure_review.json'
    physical, summary, failure = map(load, (physical_path, summary_path, failure_path))
    assert physical['context'] == summary['context'] == 16384
    assert physical['complete_physical_prefill_totals_reproduced'] and len(physical['results']) == 6
    assert physical['terminal_Slurm_verified'] and physical['source_process_and_archives_verified']
    assert summary['status'] == 'complete_physical_comparison_independently_reviewed'
    assert summary['review_sha256'] == sha(physical_path)
    assert failure['status'] == 'terminal_compiler_SIGSEGV_independently_reproduced'
    assert failure['completed_trials'] == 0 and failure['origin_capture_qualified'] is False
    assert failure['terminal_parent_and_steps_verified'] and failure['source_and_strict_archives_verified']
    assert len(failure['partial_exports']) == 1184
    archives = {p['archive']: p for r in (physical, failure) for p in r['archives']}
    assert len(archives) == 3
    preserved_root = PREP / 'source_epoch_preservation_707c_16915213'
    preserved = load(preserved_root / 'results/preservation.json')
    assert preserved['numerical_files'] == 339 and preserved['private_files'] == 21
    assert preserved['numerical_identity'] == physical['numerical_identity'] == failure['numerical_identity']
    for row in preserved['records']:
        assert sha(preserved_root / row['preserved']) == row['sha256']
    next_prep = PREP / 'live_observations_16915213'
    manifest = PREP / 'results/campaign_progress.json'
    campaign = load(manifest)
    assert JOB not in campaign['closed_job_ids'] and len(campaign['closed_job_ids']) == 44
    parent_row = next(r for r in rows if r[0] == JOB)
    elapsed = int(parent_row[5])
    hours = elapsed * 2 / 3600
    old_hours = campaign['closed_allocated_gpu_hours']
    for folder in ('results', 'analysis'):
        (HERE / folder).mkdir(exist_ok=False)
    write(HERE / 'results/manifest_before.json', campaign)
    proofs = {str(p.relative_to(REPO)): sha(p) for p in (physical_path, summary_path, failure_path)}
    result = dict(status='physical_review_and_compiler_failure_audited_pending_unit_archives',
        job_id=JOB, observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        raw_accounting=raw, accounting_timezone='UTC', parent_elapsed_s=elapsed,
        allocation_gpu_hours=hours, previous_GPU_hours=old_hours,
        total_GPU_hours=old_hours+hours, parent_case_disposition=outcome,
        publishers=publishers, local_campaign_writers=live, watcher_pids=watcher,
        numerical_identity=physical['numerical_identity'],
        uuid_roles=load(parent/'environment/admission.json')['uuid_roles'],
        independent_review_sha256=proofs, archives=list(archives.values()),
        source_preserved=True, source_epoch_sealed=False, completed_contexts=[16384],
        captures_per_context=6, chunk_budget=4096, physical_comparisons_qualified=True,
        compiler_origin_qualified=False, compiler_failure_verified=True,
        compiler_completed_trials=0, compiler_partial_export_files=1184,
        clean_TTFT_qualified=False, bandwidth_qualified=False,
        semantic_attribution_qualified=False, producer_penalty_qualified=False,
        serving_qualified=False, primary_energy_qualified=False,
        full_campaign_complete=False, next_preparation=str(next_prep.relative_to(REPO)),
        next_command='/usr/bin/python3 -B '+str((HERE/'publish.py').relative_to(REPO)))
    write(HERE / 'results/closeout.json', result)
    campaign['closed_job_ids'].append(JOB)
    campaign['closed_allocated_gpu_hours'] = old_hours + hours
    campaign.update(updated_utc=result['observed_utc'], latest_closed_job_id=JOB,
        last_closed_job_id=JOB, last_closed_outcome='COMPLETED parent; 16K4096physical comparison independently qualified; compiler native SIGSEGV before trials',
        last_closed_results=str(parent.relative_to(REPO)),
        last_closed_evidence=str((HERE/'results/closeout.json').relative_to(REPO)),
        current_job_state='COMPLETED', current_state='COMPLETED',
        current_observed_state='TERMINAL_ALL_FOUR', current_job_observed_state='COMPLETED',
        current_stage=result['status'], current_allocation_active=False,
        current_allocation_running=False, current_allocated_gpu_count=0,
        current_queue_reason=None, current_queue_priority=None,
        current_queue_watcher_status='exited_after_terminal_accounting',
        current_comparison_disposition='16Kwhole/chunk4096physical accepted; compiler native SIGSEGV failed; distinct diagnostic proposed',
        current_terminal_evidence=str((HERE/'results/closeout.json').relative_to(REPO)),
        current_scheduler_verified_utc=result['observed_utc'], current_accounting_state='COMPLETED',
        next_command=result['next_command'], next_exact_command=result['next_command'],
        next_required_action='Publish and strictly seal original source, scoped reviews, observer and watcher; safe ff-only pull; version a distinct bounded cache-serialization diagnostic paired with next eligible independent physical case before one sequential submission.',
        R45_closed_evidence=result)
    for family in campaign['families']:
        if family['id'] == 'P4a':
            family['R45_complete_chunk4096'] = dict(contexts=[16384], captures=6,
                qualified_physical=True, clean_TTFT=False, bandwidth=False,
                review=str(physical_path.relative_to(REPO)))
            family['R45_compiler_origin'] = dict(qualified=False, completed_trials=0,
                failure='Native SIGSEGV; cause unresolved',
                audit=str(failure_path.relative_to(REPO)), repair_CPU_tests=None,
                repair_activated=False, next_preparation=str(next_prep.relative_to(REPO)))
    # Preserve every unfinished family and the existing rough coverage estimate.
    campaign['progress_percentage_interpretation'] = 'Approximate qualified scientific subcase coverage; R45 adds 16Kchunk4096 physical counts. Not runtime, capture count or fraction of fully completed families. Full campaign remains unfinished.'
    manifest.write_text(json.dumps(campaign, indent=2)+'\n')
    totals = summary['per_condition_median_bytes']
    ratios = [r['DRAM_total_bytes'] for r in summary['paired_chunk_over_whole_ratios']]
    report = ['# R45 allocation closeout', '',
        f"The16K whole/chunk4096 physical comparison passed independent review: median DRAM totals whole {totals['whole']['DRAM_total_bytes']/1e9:.6f}GB, chunk4096 {totals['chunk4096']['DRAM_total_bytes']/1e9:.6f}GB; paired ratios {min(ratios):.9f}–{max(ratios):.9f}.", '',
        'The selected interval is complete input prefill plus first selected token. No clean TTFT, achieved bandwidth, serving or energy conclusion.', '',
        'Compiler native process failed with SIGSEGV(-11) before completed trials. Cause unresolved; preceding AOT warning is not causal proof.1184partial text exports were recovered after failed PIDs exited. Strict failure audit retains this unqualified label.', '',
        f'All four Slurm records completed; parent elapsed {elapsed}s, allocated GPU-hours {hours:.9f}, counted once. Both thermal guards passed. Source339+21 preserved; completed-unit sealing pending.', '',
        'Branch codex/h200-phase01. Full campaign active; all unfinished families retained,4/8GPU rows deferred.', '',
        'Next: `'+result['next_command']+'`.', '']
    (HERE / 'analysis/report.md').write_text('\n'.join(report))
    print(json.dumps({k: result[k] for k in ('status', 'allocation_gpu_hours', 'total_GPU_hours')}))


if __name__ == '__main__':
    main()
