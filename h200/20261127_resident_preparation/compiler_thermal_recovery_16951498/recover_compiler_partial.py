"""Recover bounded text after the failed native process and worker have exited.

Observer output only; never repairs or changes parent-owned run metadata.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
assert socket.gethostname().split('.')[0] == 'atl1-1-02-012-2-0'
dead_pids = [1130235, 1131121]
for pid in dead_pids:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        continue
    raise AssertionError(f'Failed worker or native process still exists: {pid}')
processes = subprocess.check_output(
    ['ps', '-u', '3449576', '-o', 'pid,ppid,pgid,stat,etimes,comm'], text=True)
assert not any(int(line.split()[2]) in dead_pids
    for line in processes.splitlines()[1:] if line.strip())
applications = subprocess.check_output(['nvidia-smi',
    '--query-compute-apps=gpu_uuid,pid,used_gpu_memory', '--format=csv,noheader'], text=True)
assert 'GPU-6c751aff-a53b-6222-33cd-81a3567beb4f' not in applications
case = REPO / 'h200/20261211_job16951498_compiler4096_compilerOrigin'
record = json.loads((case / 'results/processes/compiler_origin_native.json').read_text())
assert record['status'] == 'failed' and record['exit_code'] == -15
assert record['pid'] == dead_pids[1]
stop_path=REPO/'h200/20261211_job16951498_compiler4096/environment/thermal_compilerOrigin/stopped_1131121.json'
stop=json.loads(stop_path.read_text())
assert stop['pid']==record['pid'] and stop['signal']=='SIGTERM'
assert stop['reason']['reason']=='thermal_active_during_case'
assert stop['reason']['sample']['thermal_active'] is True
source = REPO / 'scripts/h200_compiler_artifacts.py'
digest = hashlib.sha256(source.read_bytes()).hexdigest()
assert record['script_sha256']['h200_compiler_artifacts.py'] == digest
sys.path.insert(0, str(source.parent))
from h200_compiler_artifacts import export_artifacts

work = Path('/tmp/h200_independent_3449576_16951498_0/compiler_origin_compiler_origin_native')
(HERE / 'raw').mkdir(exist_ok=True)
result = export_artifacts({k: work / k for k in
    ('debug', 'vllm_cache', 'inductor_cache', 'triton_cache')},
    HERE / 'raw/compiler_partial_artifacts')
assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
receipt = dict(status='failed_process_partial_text_recovered_not_qualified',
    observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    job_id='16951498', failed_pids_verified_absent=dead_pids,
    process_snapshot=processes, gpu_compute_applications=applications,
    native_exit_code=-15, completed_trials=0, export_helper_sha256=digest,
    artifacts=result, parent_owned_files_modified=False, thermal_stop=stop, thermal_stop_sha256=hashlib.sha256(stop_path.read_bytes()).hexdigest(),
    semantic_associations_verified=False, clean_timing_qualified=False,
    serving_qualified=False, cause='Parent thermal guard sent SIGTERM after thermal_active true,86C,reason32; no intrinsic compiler failure inferred.')
with (HERE / 'results/compiler_partial_recovery.json').open('x') as stream:
    json.dump(receipt, stream, indent=2)
    stream.write('\n')
print(json.dumps(dict(status=receipt['status'], copied_bytes=result['copied_bytes'],
    copied_files=sum(r.get('disposition') == 'copied' for r in result['rows']),
    complete_export=result['complete_export'], maps=len(result['mapping_files']))))
