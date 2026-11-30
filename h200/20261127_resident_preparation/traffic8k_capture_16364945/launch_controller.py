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
    assert session['gpu_uuid'] == 'GPU-a84242f4-d510-9ef0-e0ed-68009f99d212'
    old_path = REPOSITORY / 'h200/20261130_job16364945_native_functional_c16384_eagerref_continuation/gpu1/session.json'
    old = json.loads(old_path.read_text())
    assert old['frozen_source_identity'] == EXPECTED_NUM
    checked = {}
    for name in ('h200_connector_continuation.py', 'h200_priority_campaign.py',
                 'h200_spare_serving_followup.py', 'h200_session.py',
                 'h200_serving_load.py', 'hf_full_reference.py',
                 'h200_resident_campaign.py', 'h200_resident_sweep.py',
                 'h200_clock_conditioning_pilot.py', 'shoreline_decode.py',
                 'shoreline_replay.py', 'shoreline_evidence.py', 'h200_ncu_read.py'):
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
    assert available >= 780, 'complete setup/inventory/producer/HF/publication budget does not fit'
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
        'minimum_staged_curve_admission_s': 780, 'gpu_pids_before_launch': [],
        'quota': quota, 'slurm_state': state,
        'scope': 'One8Kphysical-counter acquisition only. Live-path orchestration equals frozen code; all numerical/replay commands frozen. Exact full64HF reference is correctness only; no ordinary timing,3acquisition or bandwidth qualification.'})
    # Python imports resolve reporting/configuration to the repository. Worker
    # executes GPU producers and references from session.frozen_source_root.
    sys.path.insert(0, str(REPOSITORY / 'scripts'))
    from h200_priority_campaign import Worker, publish, limitation
    worker = Worker(ROOT, session_path)
    try:
        from h200_priority_campaign import strict_reference_record, valid_tokens, load, sha
        source_root = REPOSITORY/'h200/20261130_job16364945_native_functional_c16384_eagerref_continuation/gpu1'
        source_path = source_root/'runs/P5c_graph_8k_pilot_v1/run.json'
        hf_path = source_root/'results/P5c_graph_8k_pilot_v1_hf.json'
        source, hf = load(source_path), load(hf_path)
        assert strict_reference_record(hf, sha(source_path))
        assert source['hardware']['uuid'] == hf['gpu_uuid'] == worker.uuid
        source_process = load(source_root/'results/processes/P5c_graph_8k_pilot_v1.json')
        assert source_process['status'] == 'complete' and not source_process['monitor']['failure']
        assert source_process['source_freeze_identity'] == EXPECTED_NUM
        expected = source['cases'][0]
        assert (expected['batch_size'],expected['context_length'],expected['generated_tokens']) == (1,8192,64)
        assert valid_tokens(source) and not source['config'].get('decode_conditioning')
        write(ROOT/'results/reference_admission.json', {'source':str(source_path),'source_sha256':sha(source_path),
            'HF':str(hf_path),'HF_sha256':sha(hf_path),'scope':'Exact outputs/source/UUID only; ordinary8Kclock gate remains rejected. No timing denominator transferred.'})
        worker.expected = expected['trials'][0]['output_ids']
        execute = worker.execute
        def bounded_execute(label, command, gpu=True, timeout=900, **kwargs):
            return execute(label, command, gpu=gpu, timeout=min(timeout,600 if gpu else 120), **kwargs)
        worker.execute = bounded_execute
        result = worker.traffic(engine='graph',context=8192,batch=1,acquisitions=[0],reference_case=expected,include_l2=True,conditioned=False)
        write(ROOT / 'results/worker_outcome.json', result)
    except BaseException as error:
        write(ROOT / 'results/worker_outcome.json', dict(status='failed', error=repr(error)))
        limitation(ROOT, 'traffic8k_bounded_capture', repr(error), 'results/worker_outcome.json', 'Existing versioned numerical controller with actual per-stage budget/source/UUID/isolation gates', 'Preserve partial evidence; no threshold until all3acquisitions and7placement proofs pass')
        raise
    finally:
        publish(ROOT, 'H200 R22 bounded8K physical traffic: preserve actual capture disposition')


if __name__ == '__main__':
    main()
