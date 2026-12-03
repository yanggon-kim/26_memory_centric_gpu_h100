"""Terminal R31 accounting and independent archive verification; originals are read only."""
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = next(p for p in ROOT.parents if (p / '.git').is_dir())
JOB = '16530714'
HELPER = REPO / 'h200/20261127_resident_preparation/allocation_closeout_16473859/review.py'
spec = importlib.util.spec_from_file_location('closed_archive_reader', HELPER)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
reader.JOB = JOB


def main():
    result = subprocess.run(
        ['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB, '-o',
         'JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],
        env={**os.environ, 'TZ': 'UTC'}, capture_output=True, text=True, check=True)
    actual = reader.accounting(result.stdout)
    assert actual['terminal_state'] == 'COMPLETED' and actual['exit_code'] == '0:0'
    roots = [REPO / 'h200' / ('20261203_job' + JOB + '_' + suffix)
             for suffix in ('native_functional_c16384', 'conditioned_producer_pilot',
                            'conditioned_producer')]
    archives = [reader.verify_archive(root) for root in roots]
    functional = json.loads((roots[0] / 'results/worker_outcome.json').read_text())
    pilot = json.loads((roots[1] / 'results/producer_timing_CPU_review.json').read_text())
    parent = json.loads((roots[2] / 'results/worker_outcome.json').read_text())
    assert functional['status'] == 'functional_prerequisites_passed'
    assert pilot['status'] == 'pilot_partial_or_rejected'
    assert pilot['capture_complete_and_correct'] is True
    assert pilot['clock_gate_passed'] is False and pilot['errors'] == []
    assert parent['status'] == 'blocked_conditioned_pilot_gate'
    assert parent['performance_qualified'] is False and parent['safe_to_archive_parent']
    assert all(row['passed'] for row in parent['thermal_qualification'])
    assert not any(row['name'] == 'quant' for row in parent['stages'])
    record = dict(actual, reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                  verified_archives=archives, helper_source=str(HELPER.relative_to(REPO)),
                  helper_sha256=reader.digest(HELPER), functional_status=functional['status'],
                  pilot_status=pilot['status'], capture_complete_and_correct=True,
                  pooled_clock_ratios_by_UUID=pilot['pooled_clock_ratios_by_UUID'],
                  stock_before_after_drift_ratio=pilot['same_GPU_stock_before_after_drift_ratio'],
                  thermal_qualification=parent['thermal_qualification'],
                  performance_qualified=False, original_run_metadata_changed=False,
                  campaign_GPU_hours_updated=False,
                  scientific_scope='Fresh functional checks passed; conditioned pilot clock rejected. '
                  'No producer penalty, clean decoder time, serving, bandwidth or energy qualification.')
    for name in ('results', 'analysis'):
        (ROOT / name).mkdir(exist_ok=True)
    (ROOT / 'results/final_slurm_accounting.psv').write_text(result.stdout)
    (ROOT / 'results/closeout.json').write_text(json.dumps(record, indent=2) + '\n')
    (ROOT / 'analysis/report.md').write_text(
        '# R31 terminal allocation and rejected producer pilot\n\n'
        'Slurm COMPLETED 0:0 after ' + str(actual['elapsed_s']) + ' seconds ('
        + str(actual['allocated_gpu_hours']) + ' allocated GPU-hours). The controller ended '
        'after rejecting the pilot, before the first preemption eligibility time; this was '
        'not a lost allocation or a qualified scientific comparison.\n\n'
        'Fresh B1/C16384/full64 optimized reference passed dynamic and unchanged StaticCache '
        'checks. Synthetic transport and real-KV model functional checks passed. The repaired '
        'initial lifecycle records allowed all four timing roles to launch. All outputs were '
        'complete and correct and stock before/after drift was 1.001747930043354.\n\n'
        'Producer SM clocks were 1080–1980 MHz in stock-before, 810–1980 in native producer, '
        'and 1095–1980 in stock-after. The consumer stayed at 1980 MHz and memory clocks '
        'were 3201 MHz. Both thermal guards passed. The original 5% clock gate rejects '
        'the producer comparison; the underlying excursions remain unresolved. The fixed '
        '1-second/256-MiB prequeue conditioning treatment did not repair this gate. No '
        '3×10 expansion ran, and no favorable resampling, sensor rescaling or system change '
        'was made. Raw timings and all failures remain under their original labels.\n\n'
        'All three original evidence archives were independently rehashed and every tar '
        'member checked against its pinned manifest; see results/closeout.json. Original '
        'sealed roots were read only. Account the allocation exactly once. Qualified '
        'coverage stays 29%. Resume with an independent eligible full-GPU traffic or '
        'scheduling case after safe source review; no unchanged producer-pilot retry. '
        'Ordinary producer penalty, detailed connector attribution, clean decoder timing, '
        'end-to-end goodput, physical bandwidth and primary energy remain unresolved.\n')
    print(json.dumps(dict(status='terminal_archives_and_accounting_verified', **actual,
                          archives_verified=len(archives))))


if __name__ == '__main__':
    main()
