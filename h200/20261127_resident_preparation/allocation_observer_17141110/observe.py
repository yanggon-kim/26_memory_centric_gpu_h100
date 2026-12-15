"""Read-only allocation startup observation; writes only to observer root."""
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent
def capture(command, name, timeout=30):
    r = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    d = dict(observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             command=command, returncode=r.returncode, stdout=r.stdout, stderr=r.stderr)
    p = ROOT / 'logs' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    assert not p.exists(), p
    p.write_text(json.dumps(d, indent=2) + '\n')
    return d

slurm = capture(['timeout', '25s', 'scontrol', 'show', 'job', '17141110', '-o'], 'slurm.json')
fields = dict(x.split('=', 1) for x in slurm['stdout'].split() if '=' in x)
assert slurm['returncode'] == 0 and fields['JobState'] == 'RUNNING'
assert fields['UserId'] == 'jkim4112(3449576)'
node = fields['NodeList']
remote = """python3 -B - <<'REMOTE'
import subprocess,json,pathlib,datetime
print(datetime.datetime.now(datetime.timezone.utc).isoformat())
p=pathlib.Path('/tmp/h200_native_visibility_17141110_3449576.json')
d=json.loads(p.read_text());assert d['slurm_job_id']=='17141110' and len(d['gpu_uuids'])==2
print('VISIBILITY',json.dumps(d))
print('DRIVER_PARAMS',pathlib.Path('/proc/driver/nvidia/params').read_text())
for cmd in [['nvidia-smi','topo','-m'],['nvidia-smi','--id='+','.join(d['gpu_uuids']),'--query-gpu=uuid,name,driver_version,memory.total,memory.free,temperature.gpu,clocks.sm,clocks.mem','--format=csv']]:
 r=subprocess.run(cmd,text=True,capture_output=True,timeout=10);print(json.dumps(dict(command=cmd,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)))
REMOTE"""
inventory = capture(['timeout','25s','ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',node,remote], 'early_inventory.json')
print(json.dumps(inventory, indent=2))
