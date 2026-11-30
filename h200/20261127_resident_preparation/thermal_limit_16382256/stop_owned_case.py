"""Stop only the owned consumer numerical process after confirmed thermal slowdown.

Never signal a publisher/controller or change a system setting. If between
cases, observe the same owner for at most120seconds and stop its next numerical
child before allowing a contaminated timing expansion.
"""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import time

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
ROOT=REPO/'h200/20261130_job16382256_metadata_first_windows_c32704'
EVIDENCE=HERE.parent/'allocation_inventory_16382256/results/thermal_power_20261130_1621.txt'
assert os.environ['SLURM_JOB_ID']=='16382256' and os.getuid()==3449576
assert re.search(r'^\s*SW Thermal Slowdown\s*:\s*Active\s*$',EVIDENCE.read_text(),re.M)
session=json.loads((ROOT/'session.json').read_text())
assert session['slurm_job_id']=='16382256' and session['gpu_uuid']=='GPU-cba985b1-0b75-03c5-7640-ca4ca78eb21b'
result=dict(status='observing_owned_consumer',job_id='16382256',step_id=os.environ.get('SLURM_STEP_ID'),
    thermal_evidence=str(EVIDENCE),thermal_evidence_sha256=hashlib.sha256(EVIDENCE.read_bytes()).hexdigest(),
    reason='Confirmed91C and activeSWthermal slowdown; timing comparison is not admitted. Preserve functional evidence and stop current numerical case only.')
deadline=time.monotonic()+120
while time.monotonic()<deadline:
    if (ROOT/'results/worker_outcome.json').exists():
        result['status']='owner_already_terminal';break
    try:
        current=json.loads((ROOT/'results/current_process.json').read_text());pid=current.get('pid')
        label=current.get('label','')
        if not pid or not label.startswith('window_c32704_'):
            time.sleep(1);continue
        proc=Path('/proc')/str(pid)
        assert proc.stat().st_uid==os.getuid()
        args=(proc/'cmdline').read_bytes().split(b'\0')
        assert any(value.endswith(b'/shoreline_decode.py') for value in args)
        assert str(ROOT/'runs'/label).encode() in args
        environment=dict(part.split(b'=',1) for part in (proc/'environ').read_bytes().split(b'\0') if b'=' in part)
        assert environment.get(b'SLURM_JOB_ID')==b'16382256'
        assert os.getpgid(pid)==pid,'refuse to signal a shared process group'
        result.update(status='SIGTERM_sent_to_owned_numerical_group',pid=pid,label=label,
            numerical_command=[value.decode(errors='replace') for value in args if value],
            observed_current_process=current)
        os.killpg(pid,signal.SIGTERM);break
    except (FileNotFoundError,ProcessLookupError,json.JSONDecodeError):time.sleep(1)
else:result['status']='no_owned_numerical_process_observed_within_bound'
result['recorded_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
(HERE/'results/stop_record.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('observed_current_process','numerical_command')}))
