"""Publish only this terminal allocation and its observer evidence."""
import datetime
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
accounting = json.loads((HERE / 'results/terminal_accounting.json').read_text())
assert accounting['elapsed_s'] == 1451 and not Path('/proc/1975768').exists()
raw = subprocess.check_output(['timeout', '25s', 'sacct', '-n', '-P', '-j', '17172525',
                               '-o', 'JobIDRaw,State,ExitCode'], text=True)
rows = [r.split('|') for r in raw.splitlines() if r.strip()]
assert len(rows) == 4 and all(r[1:] == ['COMPLETED', '0:0'] for r in rows)
assert not subprocess.check_output(['git', '--no-optional-locks', 'diff', '--cached', '--name-only'], text=True).strip()
manifest = PREP / 'results/campaign_progress.json'
with (REPO / '.git/h200_checkpoint.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    d = json.loads(manifest.read_text())
    assert d['current_job_id'] == '17172525' and '17172525' not in d['closed_job_ids']
    d['closed_job_ids'].append('17172525')
    d['closed_allocated_gpu_hours'] += accounting['allocated_gpu_hours']
    d.update(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             current_job_state='COMPLETED', current_observed_state='COMPLETED',
             current_allocation_active=False, current_allocation_running=False,
             current_allocated_gpu_count=0, latest_closed_job_id='17172525',
             last_closed_job_id='17172525', current_scope='Terminal: all six1Kwhole/chunk4096physical arms captured; isolated sampling compile passed; independent review pending',
             next_required_action='Strictly seal finalized terminal run/publisher/observer roots, independently review all six budget4096 arms. Then resume eligible two-H200 producer/consumer work at a safe source boundary; all cleanTTFT/BW/serving/energy claims remain unresolved.',
             R54_closeout=dict(root=str(HERE.relative_to(REPO)), elapsed_s=1451,
                              allocated_gpu_hours=accounting['allocated_gpu_hours'],
                              complete_capture_budget4096=True, compiler_preflight_passed=True,
                              independent_review_complete=False, terminal_archive_complete=False))
    manifest.write_text(json.dumps(d, indent=2) + '\n')
    subprocess.run(['git', 'add', '--', str(manifest.relative_to(REPO))], check=True)
parent = REPO / 'h200/20261215_job17172525_prefill1K_controls'
roots = sorted(p for p in parent.parent.glob('*job17172525_*') if p.is_dir())
roots += [HERE, PREP / 'queue_watch_17172525']
assert len(roots) == len(set(roots)) == 17
assert all(not list((p / 'results').glob('archive_transfer_*.json')) for p in roots)
receipt_root = PREP / 'closeout_publication_17172525'
(receipt_root / 'results').mkdir(parents=True, exist_ok=False)
(receipt_root / 'logs').mkdir()
spec = importlib.util.spec_from_file_location('closed_allocation_publisher',
    PREP / 'compiler_prefill4096_preparation_16868159/candidate/publication.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
command = ['/usr/bin/python3', '-B', str(REPO / 'scripts/checkpoint_h200.py')]
for root in roots:
    command += ['--root', str(root)]
command += ['--message', 'H200 job17172525: complete1K4096physical capture, isolated compiler preflight and terminal evidence', '--push']
with (receipt_root / 'logs/closeout.log').open('x') as stream:
    import contextlib
    import os
    saved = os.dup(1)
    try:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        result = helper.run_tree(command, receipt_root / 'results/closeout.json', timeout_s=600, grace_s=5)
    finally:
        os.dup2(saved, 1)
        os.close(saved)
print(json.dumps(result, indent=2))
