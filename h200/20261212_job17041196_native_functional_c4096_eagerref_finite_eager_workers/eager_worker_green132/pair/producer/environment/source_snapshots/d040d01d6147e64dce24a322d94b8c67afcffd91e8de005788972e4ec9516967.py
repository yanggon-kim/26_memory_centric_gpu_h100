"""Unactivated fixed3-process native clock diagnostic, not producer timing."""
import hashlib
from pathlib import Path
import time

SOURCE_AT_IMPORT = Path(__file__).read_bytes()
ENTRY = 'h200_producer_compute_phase.py'
TOTAL_BOUND_S = 1080


def run(worker):
    from h200_priority_campaign import load, write, sha, limitation
    from h200_producer_compute_phase import configuration, complete_rows, PROTOCOL
    assert sha(worker.script/Path(__file__).name) == hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()
    assert worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time() >= TOTAL_BOUND_S
    rows = []
    result = dict(status='partial', protocol=PROTOCOL, captures=rows, native_memory_control=None,
                  GPU_controller_invoked=True, producer_timing_qualified=False,
                  serving_qualified=False, primary_J_per_token=None,
                  scope='Three independent native processes; each idle/memory/GEMM arm has3warmups and3pilot observations. Synthetic stimulus and instrumented clocks only; no3x10performance, full-model, physical-HBM, architecture or serving qualification.')
    try:
        label = 'producer_compute_memory_control'; output = worker.root/'runs'/label
        proc = worker.execute(label, [worker.py, worker.script/'shoreline_native.py',
            '--gpu-uuid', worker.uuid, '--output', output, '--acquisition', '0',
            '--fraction', '1.0', '--pilot', '--profile-case', 'stream_512mib'], timeout=240)
        path = output/'run.json'
        result['native_memory_control'] = dict(run=str(path), process=proc,
            scope='Fresh known-byte correctness control only; no native latency/BW/energy qualification.')
        assert proc['status'] == 'complete'
        native = load(path)
        assert native['status'] == 'complete' and native['hardware']['uuid'] == worker.uuid
        assert native['policy']['warmups'] == 3 and native['policy']['trials'] == 10 and native['policy']['seed'] == 20261013
        for name in ('shoreline_native.py', 'shoreline_kernels.py', 'shoreline_green.py'):
            assert native['source_sha256'][name] == sha(worker.script/name)
        assert len(native['cases']) == 1
        control = native['cases'][0]
        assert control['id'] == 'stream_512mib' and control['correctness'] == 'passed'
        assert control['metadata']['pattern'] == 'stream' and control['metadata']['footprint_bytes'] == 512*1024**2
        assert len(control['trials']) == 10 and all(t['gpu_event_ms'] > 0 for t in control['trials'])
        result['native_memory_control'].update(run_sha256=sha(path), correctness_passed=True)
        write(worker.root/'results/producer_compute_phase_pilot.json', result)
        for acquisition in range(3):
            available = worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
            assert available >= (3-acquisition)*240+120, 'complete remaining pilot bound does not fit'
            label = 'producer_compute_phase_a'+str(acquisition)
            output = worker.root/'runs'/label
            proc = worker.execute(label, [worker.py, worker.script/ENTRY,
                '--gpu-uuid', worker.uuid, '--acquisition', str(acquisition),
                '--output', output], timeout=240)
            path = output/'run.json'; data = load(path)
            assert proc['status'] == 'complete'
            assert data['status'] == 'synthetic_pilot_complete_pending_independent_review'
            assert data['protocol'] == PROTOCOL and data['configuration'] == configuration()
            assert data['acquisition'] == acquisition and data['gpu_uuid'] == worker.uuid
            assert data['numerical_identity'] == worker.settings['frozen_source_identity']
            assert data['source_sha256'] == sha(worker.script/ENTRY)
            assert not data.get('sampler_error') and data['clock_samples']
            assert all(r['gpu_uuid'] == worker.uuid and not r['thermal_active'] for r in data['clock_samples'])
            assert complete_rows(data['rows'], acquisition)
            assert data['model_loaded'] is False and data['producer_timing_qualified'] is False
            rows.append(dict(acquisition=acquisition, run=str(path), run_sha256=sha(path),
                             process=proc, source_identity=data['numerical_identity'],
                             gpu_uuid=worker.uuid, qualification=False))
            write(worker.root/'results/producer_compute_phase_pilot.json', result)
        result['status'] = 'fixed_native_phase_pilot_captured_pending_independent_review'
    except BaseException as error:
        result.update(status='failed_or_partial', error=repr(error))
        limitation(worker.root, 'producer_compute_phase_pilot', repr(error),
                   'results/producer_compute_phase_pilot.json; runs; logs',
                   'One fixed3process pilot, unchanged full-output/clock gates for any later model comparison; no driver/power/clock settings',
                   'Inspect all retained phase endpoints, actual host gaps, sensor errors and sampler/supervisor provenance before a distinct model pilot. Never count synthetic clocks as a qualified producer ratio.')
        raise
    finally:
        write(worker.root/'results/producer_compute_phase_pilot.json', result)
    return result
