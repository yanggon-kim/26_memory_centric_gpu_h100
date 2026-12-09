"""Verify actual partial R41 disposition, terminal accounting and strict immutable archives."""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
JOB = '16807382'

def main(args):
    raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', JOB,
        '--format=JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'],
        text=True, env=dict(os.environ, TZ='UTC'))
    rows = [line.split('|') for line in raw.splitlines() if line.strip()]
    assert {r[0] for r in rows} == {JOB, JOB+'.batch', JOB+'.extern', JOB+'.0'}
    assert all(r[1:3] == ['COMPLETED', '0:0'] for r in rows)
    parent = next(r for r in rows if r[0] == JOB)
    root = args.parent_root.resolve()
    assert root.is_relative_to(REPO/'h200') and root.name.endswith('_job16807382_paired_pipeline')
    roots = [root, root.with_name(root.name+'_model_clock'),
        root.with_name(root.name+'_prefill_budget')]
    outcome = json.loads((root/'results/worker_outcome.json').read_text())
    assert outcome['safe_to_archive'] is True
    assert outcome['status'] == 'independent_cases_finished_pending_external_review'
    assert {c['kind']: c['exit_code'] for c in outcome['children']} == {'model_clock': 0, 'prefill_budget': 0}
    assert outcome['performance_qualified'] is False and outcome['serving_qualified'] is False
    assert len(outcome['thermal_qualification']) == 2
    assert all(c['passed'] and c['blocked'] is None for c in outcome['thermal_qualification'])
    receipts = {}
    for owned in roots + [p.with_name(p.name+'_archive_handoff') for p in roots]:
        for p in owned.glob('**/publications/*.json'):
            data = json.loads(p.read_text())
            assert data['status'] == 'completed' and data['returncode'] == 0, str(p)
            assert data['cleanup_complete'] and not data['remaining_pids'], str(p)
            receipts[str(p.relative_to(REPO))] = dict(status=data['status'],
                sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert receipts
    live = []
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if proc.stat().st_uid != os.getuid(): continue
            argv = proc.joinpath('cmdline').read_bytes().decode().split('\0')
            actual = [Path(a).name for a in argv[1:] if a and not a.startswith('-')]
            if any(a in {'checkpoint_h200.py', 'archive_h200.py', 'archive_priority.py', 'archive_h200_priority.py'} for a in actual):
                live.append(dict(pid=int(proc.name), argv=argv))
        except (OSError, UnicodeError): continue
    assert not live, live
    helper = HERE.parent/'allocation_closeout_16473859/review.py'
    spec = importlib.util.spec_from_file_location('R41_archive_check', helper)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    archives = [module.verify_archive(p) for p in roots]
    result = dict(status='terminal_partial_disposition_archives_verified', checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        job_id=JOB, raw_accounting=raw, parent_elapsed_s=int(parent[5]),
        allocation_gpu_hours=int(parent[5])*2/3600, accounting_basis='Exact parent elapsed, two allocated GPUs, counted once',
        publishers=receipts, local_campaign_writers=live, outcome=outcome, archives=archives,
        scope='Terminal and preservation gate only; scientific qualification remains independent')
    (HERE/'results').mkdir(exist_ok=True)
    with (HERE/'results/partial_terminal_check.json').open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps(dict(status=result['status'], archives=len(archives), allocation_gpu_hours=result['allocation_gpu_hours'])))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-root',type=Path,required=True)
    main(parser.parse_args())
