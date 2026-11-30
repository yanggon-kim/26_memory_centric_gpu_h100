"""Versioned orchestration-path repair; numerical entrypoints stay frozen."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[2]
EXPECTED_NUM = '225d881f1a3fafa7720963e63079e064286a9721820172a913044cc29ee0a10e'


def run(arguments, timeout=30):
    return subprocess.run(list(map(str, arguments)), cwd=REPOSITORY,
                          capture_output=True, text=True, check=True,
                          timeout=timeout).stdout.strip()


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    session_path = ROOT / 'session.json'
    session = json.loads(session_path.read_text())
    assert os.getuid() == 3449576
    assert os.environ['SLURM_JOB_ID'] == session['slurm_job_id'] == '16364945'
    assert socket.gethostname() == session['expected_hostname']
    assert session['gpu_uuid'] == 'GPU-3f473dd6-9110-6695-28bd-4f6c73dbb46d'
    old_path = REPOSITORY / 'h200/20261130_job16364945_native_functional_c16384_eagerref_continuation/gpu0/session.json'
    old = json.loads(old_path.read_text())
    assert old['frozen_source_identity'] == EXPECTED_NUM
    checked = {}
    for name in ('h200_connector_continuation.py', 'h200_priority_campaign.py',
                 'h200_spare_serving_followup.py', 'h200_session.py',
                 'h200_serving_load.py', 'hf_full_reference.py'):
        live = (REPOSITORY / 'scripts' / name).read_bytes()
        frozen = (Path(old['frozen_source_root']) / 'scripts' / name).read_bytes()
        assert live == frozen, name
        checked[name] = hashlib.sha256(live).hexdigest()
    state = run(['scontrol', 'show', 'job', '-o', session['slurm_job_id']])
    assert 'JobState=RUNNING' in state and '(3449576)' in state and 'gres/gpu:h200=2' in state
    fields = dict(item.split('=', 1) for item in state.split() if '=' in item)
    cutoff = dt.datetime.fromisoformat(session['launch_cutoff'])
    end = dt.datetime.fromisoformat(fields['EndTime'])
    if end.tzinfo is None:
        end = end.replace(tzinfo=cutoff.tzinfo)
    available = min(cutoff.timestamp(), end.timestamp() - 900) - dt.datetime.now(dt.timezone.utc).timestamp()
    assert available >= 1320, 'complete setup/inventory/producer/HF/publication budget does not fit'
    pids = run(['nvidia-smi', '--id=' + session['gpu_uuid'],
                '--query-compute-apps=pid', '--format=csv,noheader,nounits'])
    assert not pids, 'allocated GPU0 must be idle before a separate cohort'
    os.environ.update(H200_SESSION_CONFIG=str(session_path),
                      CUDA_HOME=session['cuda_home'], CUDA_INSTALL_PATH=session['cuda_home'],
                      PYTHONNOUSERSITE='1', OMP_NUM_THREADS='4', MAX_JOBS='4',
                      TORCHINDUCTOR_COMPILE_THREADS='4')
    os.environ['PATH'] = session['cuda_home'] + '/bin:' + os.environ['PATH']
    quota = json.loads(run([sys.executable, '-B', REPOSITORY / 'scripts/h200_quota_guard.py',
                           '--output', '/tmp/h200_serving_path_repair_quota_16364945.json']))
    session['source_commit'] = run(['git', '--no-optional-locks', 'rev-parse', 'HEAD'])
    write(session_path, session)
    run([sys.executable, '-B', REPOSITORY / 'scripts/freeze_shoreline.py',
         '--session', session_path, '--activate'], timeout=120)
    session = json.loads(session_path.read_text())
    assert session['frozen_source_identity'] == EXPECTED_NUM
    write(ROOT / 'environment/controller_path_admission.json', {
        'checked_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'controller_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'live_controller_sources_equal_frozen': checked, 'source_identity': EXPECTED_NUM,
        'source_commit': session['source_commit'], 'available_s': available,
        'required_setup_and_capture_budget_s': 1320, 'gpu_pids_before_launch': [],
        'quota': quota, 'slurm_state': state,
        'scope': 'Live repository paths for unchanged orchestration only; original660s producer/240s HF and all frozen numerical/correctness/isolation gates retained.'})
    # Python imports resolve reporting/configuration to the repository. Worker
    # executes GPU producers and references from session.frozen_source_root.
    sys.path.insert(0, str(REPOSITORY / 'scripts'))
    from h200_connector_continuation import serving_worker
    serving_worker(ROOT)


if __name__ == '__main__':
    main()
