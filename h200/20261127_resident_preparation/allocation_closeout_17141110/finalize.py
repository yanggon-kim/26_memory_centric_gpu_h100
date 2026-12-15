"""Finalize terminal metadata before publication and strict archival."""
import datetime
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
PARENT = REPO / 'h200/20261214_job17141110_prefill1K_controls'

def read(p):
    return json.loads(p.read_text())

def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2) + '\n')

raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17141110',
                               '-o', 'JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'], text=True)
rows = [r.split('|') for r in raw.splitlines() if r.strip()]
assert len(rows) == 4 and {r[0] for r in rows} == {'17141110', '17141110.batch', '17141110.extern', '17141110.0'}
assert all(r[1:3] == ['COMPLETED', '0:0'] for r in rows)
outcome = read(PARENT / 'results/outcome.json')
assert all(r['cleanup']['cleanup_complete'] and not r['cleanup']['remaining_live_pids']
           for r in outcome['children_cleanup'])
publishers = sorted(PARENT.parent.glob(PARENT.name + '*/results/publication.json'))
assert len(publishers) == 17
for path in publishers:
    d = read(path)
    assert d['status'] == 'remote_verified_after_closed_publisher' and d['returncode'] == 0
    assert d['cleanup']['cleanup_complete'] and not d['cleanup']['remaining_live_pids']
assert not list(PARENT.rglob('archive_transfer_*.json')), 'already sealed'
manifest = []
for budget in (1024, 4096):
    case = PARENT.with_name(PARENT.name + '_budget' + str(budget))
    assert not list(case.rglob('archive_transfer_*.json')), 'already sealed'
    traffic = read(case / 'results/prefill_traffic.json')
    arms = [{k: r.get(k) for k in ('acquisition', 'condition', 'status', 'report_sha256')}
            for r in traffic['records']]
    passed = sum(r['status'] == 'physical_capture_passed_pending_external_review' for r in arms)
    assert passed == (6 if budget == 1024 else 4)
    row = dict(budget=budget, root=str(case.relative_to(REPO)), recorded_arms=arms,
               passed_controller_arms=passed, registered_arms=6,
               capture_complete=budget == 1024, independent_review_complete=False,
               status='complete_capture_pending_external_review' if budget == 1024 else 'partial_compiler_failure',
               ordinary_latency=None, bandwidth_GB_s=None, primary_J_per_token=None)
    manifest.append(row)
    write(case / 'results/case_manifest.json', row)
    note = ('\n## Terminal allocation closeout\n\nAll four Slurm rows COMPLETED0:0; '
            'the allocation was not preempted. Controller-passed physical arms: ' + str(passed) + '/6. '
            'Independent terminal/source/replay/counter/monitor/archive review remains pending. '
            'Instrumented/JIT-affected durations do not establish clean TTFT, bandwidth, serving or energy. ')
    if budget == 4096:
        note += ('Acquisition2 whole failed with `nvcc fatal: Host compiler targets unsupported OS` '
                 'during FlashInfer sampling-extension compilation; no NCU report. Preserve two prior pairs. '
                 'Exact compiler failure cause is unresolved; require a distinct bounded compiler/cache pilot '
                 'before recovery, no unchanged retry or crossUUID pooling. ')
    note += ('Evidence and resume: ../../20261127_resident_preparation/allocation_observer_17141110/'
             'analysis/report.md and results/counter_failure_diagnosis.json.\n')
    report = case / 'analysis/report.md'
    assert '## Terminal allocation closeout' not in report.read_text(), 'already finalized'
    with report.open('a') as stream:
        stream.write(note)
duration = int(next(r[5] for r in rows if r[0] == '17141110'))
summary = dict(job_id='17141110', status='terminal_one_complete_capture_one_partial_pending_review',
               observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               terminal_accounting=rows, elapsed_s=duration, allocated_gpu_hours=duration * 2 / 3600,
               preempted=False, cases=manifest, independent_review_complete=False,
               closed_publisher_count=len(publishers), last_parent_remote_commit='5e68f73b89d8480917a8ec832e5ab044ef1db596')
write(HERE / 'results/terminal_accounting.json', summary)
write(PARENT / 'results/case_manifest.json', summary)
write(PARENT / 'STATUS.json', summary)
with (PARENT / 'analysis/report.md').open('a') as stream:
    stream.write('\n## Terminal allocation closeout\n\n1948s, two GPUs (1.082222GPUh), no preemption. '
                 'Budget1024:6/6arms captured; budget4096:4validarms then third-whole compiler failure. '
                 'Exit0 is administrative closure, not scientific acceptance. See results/case_manifest.json '
                 'and the independent observer limitation report. Review and strict archive checks remain pending.\n')
(HERE / 'analysis').mkdir(exist_ok=True)
(HERE / 'analysis/report.md').write_text('# Job17141110 terminal closeout\n\n'
    'The job closed normally after1948s (1.082222allocatedGPUh). Budget1024 completed three '
    'whole/chunk pairs with fresh strict full64 reference. Budget4096 retained two pairs; '
    'third-whole NVCC host-compiler rejection produced no counter report. Neither result is '
    'independently accepted yet. All17 publishers closed and verified remote pushes. '
    'Terminal metadata is finalized before publication/archive. Preserve source7f25 and private6; '
    'next: publish closed evidence, strictly seal every input, then run the prepared budget1024 reader.\n')
print(json.dumps(dict(status=summary['status'], elapsed_s=duration,
                      allocated_gpu_hours=summary['allocated_gpu_hours'], publishers=len(publishers)), indent=2))
