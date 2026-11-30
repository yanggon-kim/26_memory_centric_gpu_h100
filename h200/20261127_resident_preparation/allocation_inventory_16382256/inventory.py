"""Read-only allocated-device and staging inventory; never initializes CUDA."""
import csv
import datetime as dt
import io
import json
import os
from pathlib import Path
import socket
import subprocess

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
UUIDS=['GPU-95273902-ad4a-5479-c5fc-31de7a57855e','GPU-cba985b1-0b75-03c5-7640-ca4ca78eb21b']
assert os.environ['SLURM_JOB_ID']=='16382256' and os.getuid()==3449576
assert socket.gethostname().split('.')[0]=='atl1-1-02-012-23-0'
os.environ['CUDA_VISIBLE_DEVICES']=','.join(UUIDS)


def command(args):
    result=subprocess.run(args,capture_output=True,text=True,timeout=25)
    return dict(command=args,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)


query=command(['nvidia-smi','--id='+','.join(UUIDS),
    '--query-gpu=uuid,name,driver_version,memory.total,memory.free,clocks.sm,clocks.mem,power.limit,mig.mode.current',
    '--format=csv,noheader,nounits'])
assert query['returncode']==0
rows=list(csv.reader(io.StringIO(query['stdout'])))
assert {row[0].strip() for row in rows}==set(UUIDS)
stagers=[]
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:
        if proc.stat().st_uid!=os.getuid():continue
        arguments=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
        if 'h200_locality_bootstrap.py' not in arguments:continue
        env=dict(part.split(b'=',1) for part in (proc/'environ').read_bytes().split(b'\0') if b'=' in part)
        if env.get(b'SLURM_JOB_ID')!=b'16382256':continue
        stagers.append(dict(pid=int(proc.name),arguments=arguments,
            stat=(proc/'stat').read_text(),io=(proc/'io').read_text()))
    except (FileNotFoundError,PermissionError,ProcessLookupError):continue
result=dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id='16382256',
    step_id=os.environ.get('SLURM_STEP_ID'),hostname=socket.gethostname(),allocated_devices=query,
    topology=command(['nvidia-smi','topo','-m']),
    driver_params=Path('/proc/driver/nvidia/params').read_text(),staging_processes=stagers,
    scope='Read-only NVML/proc inventory inside existing allocation. No CUDA initialization, GPU kernels, system changes or performance qualification. CUDA SMcount and actual counter permissions remain subject to supervised probes.')
(HERE/'results/live_inventory.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
