"""Snapshot active case records without writing to parent-owned run roots."""
import datetime
import fcntl
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
BASE = REPO / 'h200/20261214_job17141110_prefill1K_controls'
now = datetime.datetime.now(datetime.timezone.utc)
rows = []
for budget in (1024, 4096):
    case = BASE.with_name(BASE.name + '_budget' + str(budget))
    current = json.loads((case / 'results/current_process.json').read_text())
    row = dict(budget=budget, current={k: current.get(k) for k in
               ('label', 'pid', 'status', 'started_utc')}, arms=[])
    traffic = case / 'results/prefill_traffic.json'
    if traffic.exists():
        data = json.loads(traffic.read_text())
        row['traffic_status'] = data.get('status')
        row['arms'] = [{k: arm.get(k) for k in
                       ('acquisition', 'condition', 'status', 'report_sha256')}
                      for arm in data.get('records', [])]
    outcome = case / 'results/worker_outcome.json'
    if outcome.exists():
        data = json.loads(outcome.read_text())
        row['outcome'] = {k: data.get(k) for k in ('status', 'error', 'thermal_block')}
    rows.append(row)
pending = HERE / 'results/pending_JIT_limitation.txt'
flushed = False
if pending.exists():
    try:
        with (REPO / '.git/h200_checkpoint.lock').open('a') as checkpoint:
            fcntl.flock(checkpoint, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (REPO / '.git/h200_limitations.lock').open('a') as limitations:
                fcntl.flock(limitations, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (REPO / 'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
                    stream.write(pending.read_text())
                pending.unlink()
                flushed = True
    except BlockingIOError:
        pass
snapshot = dict(observed_utc=now.isoformat(), cases=rows,
                pending_central_limitation=pending.exists(), flushed_central_limitation=flushed,
                external_review_complete=False,
                scope='Live observation only; no writes to active run roots or qualification from status.')
target = HERE / 'results' / ('progress_' + now.strftime('%Y%m%dT%H%M%S%f') + '.json')
target.write_text(json.dumps(snapshot, indent=2) + '\n')
print(json.dumps(snapshot, indent=2))
