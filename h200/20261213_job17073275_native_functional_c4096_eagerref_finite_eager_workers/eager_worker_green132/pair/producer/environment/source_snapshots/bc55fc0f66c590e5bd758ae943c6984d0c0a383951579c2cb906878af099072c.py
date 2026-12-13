"""Unactivated, synthetic clock-phase pilot; never model or serving timing."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import threading
import time

SOURCE_AT_IMPORT = Path(__file__).read_bytes()
PROTOCOL = 'synthetic_producer_clock_phase_v1'
SECONDS = 1.0
GAP_S = .025
WARMUPS = 3
TRIALS = 3
PROCESS_LIMIT_S = 240
GEMM_SHAPE = (16384, 5120, 5120)
MEMORY_BYTES = 256 * 1024**2
ORDERS = (('idle', 'memory', 'gemm'), ('gemm', 'idle', 'memory'),
          ('memory', 'gemm', 'idle'))


def order(acquisition):
    assert type(acquisition) is int and acquisition in range(3)
    return ORDERS[acquisition]


def admit(session, proof, uuid, job, hostname, root, output, now):
    assert session and session['gpu_uuid'] == uuid and uuid.startswith('GPU-')
    assert session['slurm_job_id'] == job == proof['job_id']
    assert session['expected_hostname'] == hostname == proof['hostname']
    assert proof['state'] == 'RUNNING' and session['frozen_source_identity']
    assert Path(root).is_absolute() and Path(output).is_absolute()
    base = Path(root).resolve()/'runs'; target = Path(output).resolve()
    assert target != base and target.is_relative_to(base)
    cutoff = min(dt.datetime.fromisoformat(session['launch_cutoff']).timestamp(),
                 proof['effective_launch_cutoff_unix_s'])
    assert cutoff-now >= PROCESS_LIMIT_S+30, 'complete bounded pilot does not fit'
    return cutoff


def configuration():
    return dict(protocol=PROTOCOL, seed=20261013, seconds=SECONDS, gap_s=GAP_S,
                warmups=WARMUPS, trials=TRIALS, gemm_shape=list(GEMM_SHAPE),
                gemm_dtype='bfloat16', gemm_fill='ones', memory_bytes=MEMORY_BYTES,
                sample_period_s=.025, process_limit_s=PROCESS_LIMIT_S)


def complete_rows(rows, acquisition):
    assert all(type(r['trial']) is int and type(r['warmup']) is bool for r in rows)
    expected = [(arm, i, i < WARMUPS) for arm in order(acquisition)
                for i in range(WARMUPS+TRIALS)]
    actual = [(r['arm'], r['trial'], r['warmup']) for r in rows]
    assert actual == expected[:len(actual)] and len(actual) <= len(expected)
    return actual == expected and all(r['status'] == 'complete' for r in rows)


def sample(nv, handle, uuid):
    started = time.time_ns()
    reasons = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
    thermal = int(nv.nvmlClocksThrottleReasonSwThermalSlowdown |
                  nv.nvmlClocksThrottleReasonHwThermalSlowdown)
    row = dict(query_start_unix_ns=started,
                gpu_uuid=uuid, sm_clock_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                memory_clock_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM),
                raw_power_mw=nv.nvmlDeviceGetPowerUsage(handle),
                raw_power_limit_mw=nv.nvmlDeviceGetPowerManagementLimit(handle),
                temperature_c=nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
                clock_event_reasons=reasons, thermal_active=bool(reasons & thermal))
    row['query_end_unix_ns'] = time.time_ns()
    assert row['sm_clock_mhz'] > 0 and row['memory_clock_mhz'] > 0
    assert row['raw_power_mw'] >= 0 and row['raw_power_limit_mw'] > 0
    return row


class Sampler:
    def __init__(self, nv, handle, uuid):
        self.nv, self.handle, self.uuid = nv, handle, uuid
        self.rows = []; self.error = None; self.lock = threading.Lock()
        self.stop = threading.Event(); self.thread = None

    def run(self):
        while not self.stop.is_set():
            try:
                row = sample(self.nv, self.handle, self.uuid)
                with self.lock: self.rows.append(row)
                if row['thermal_active']: raise RuntimeError('thermal slowdown observed')
            except BaseException as error:
                self.error = repr(error); return
            self.stop.wait(.025)

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start()

    def snapshot(self):
        with self.lock: return list(self.rows)

    def check(self):
        assert self.error is None, 'clock sampler failed: '+str(self.error)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)
            assert not self.thread.is_alive(), 'sampler still active; do not seal'


def main(args):
    # These guards deliberately prevent private/unactivated or login-node use.
    assert os.environ.get('H200_SESSION_CONFIG'), 'owned frozen session required'
    import h200_session as hs
    session = hs.SESSION
    proof = hs.verify_allocation()
    assert proof is not None
    cutoff = admit(session, proof, args.gpu_uuid, os.environ.get('SLURM_JOB_ID'),
                   socket.gethostname(), hs.DEFAULT_ROOT, args.output, time.time())
    frozen = Path(session['frozen_source_root'])/'scripts'/Path(__file__).name
    assert Path(__file__).resolve() == frozen.resolve(), 'source activation required'
    assert hashlib.sha256(SOURCE_AT_IMPORT).digest() == hashlib.sha256(frozen.read_bytes()).digest()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu_uuid
    order(args.acquisition)
    args.output.mkdir(parents=True, exist_ok=False)
    from software_decode_experiments import dump
    ledger = dict(status='starting', protocol=PROTOCOL, classification='instrumented synthetic clock-phase pilot',
                  GPU_execution=True, model_loaded=False, acquisition=args.acquisition,
                  gpu_uuid=args.gpu_uuid, numerical_identity=session['frozen_source_identity'],
                  configuration=configuration(), allocation=proof, rows=[], clock_samples=[],
                  source_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
                  producer_timing_qualified=False, serving_qualified=False, primary_J_per_token=None,
                  scope='Synthetic private-buffer memory and one BF16 projection-shaped GEMM only; no full model working set, decoder placement, clean latency, physical HBM, architecture or serving inference. Original producer clock and full64 HF gates remain unchanged.')
    dump(args.output/'run.json', ledger)
    sampler = None; nv = None; initialized = False
    deadline = min(cutoff, time.time()+PROCESS_LIMIT_S)
    def interrupted(number, frame): raise SystemExit(128+number)
    for number in (signal.SIGTERM, signal.SIGINT): signal.signal(number, interrupted)
    try:
        import pynvml as nv
        nv.nvmlInit(); initialized = True
        from gpu_target import select, verify_cuda, describe
        handle, _ = select(nv, args.gpu_uuid)
        assert nv.nvmlDeviceGetMemoryInfo(handle).free >= 4*1024**3
        initial = sample(nv, handle, args.gpu_uuid)
        assert not initial['thermal_active']
        import torch
        verify_cuda(torch, args.gpu_uuid)
        assert torch.cuda.device_count() == 1
        torch.manual_seed(20261013)
        ledger.update(hardware=describe(nv, handle, torch), versions=dict(torch=torch.__version__, cuda_runtime=torch.version.cuda))
        ledger['reason_bits'] = dict(software_power_cap=int(nv.nvmlClocksThrottleReasonSwPowerCap),
                                    software_thermal=int(nv.nvmlClocksThrottleReasonSwThermalSlowdown),
                                    hardware_thermal=int(nv.nvmlClocksThrottleReasonHwThermalSlowdown))
        from decode_precondition import create
        memory = create(torch, dict(protocol='memory_settle_v3', seconds=SECONDS,
                                    buffer_bytes=MEMORY_BYTES, scope='conditioned_decode_only'))
        m, k, n = GEMM_SHAPE
        a = torch.ones((m, k), dtype=torch.bfloat16, device='cuda')
        b = torch.ones((k, n), dtype=torch.bfloat16, device='cuda')
        c = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        torch.mm(a, b, out=c); torch.cuda.synchronize()
        ledger['gemm_tensor_bytes'] = sum(t.numel()*t.element_size() for t in (a, b, c))
        assert ledger['gemm_tensor_bytes'] <= 512*1024**2
        sampler = Sampler(nv, handle, args.gpu_uuid); sampler.start()
        for arm in order(args.acquisition):
            for trial in range(WARMUPS+TRIALS):
                assert deadline-time.time() >= 5, 'bounded process deadline reached'
                sampler.check()
                row = dict(arm=arm, trial=trial, warmup=trial < WARMUPS, status='started')
                ledger['rows'].append(row); dump(args.output/'run.json', ledger)
                row['before'] = sample(nv, handle, args.gpu_uuid)
                assert not row['before']['thermal_active'], 'thermal slowdown before stimulus'
                assert deadline-time.time() >= 5, 'deadline reached during host preparation'
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                row['stimulus_start_unix_ns'] = time.time_ns(); started = time.perf_counter()
                begin.record(); iterations = 0
                if arm == 'memory':
                    receipt = memory()
                    receipt.update(underlying_protocol=receipt['protocol'],
                        protocol='synthetic_private_memory_clock_v1',
                        original_scope_description=receipt['scope'],
                        scope='Native clock diagnostic only; no model or prefill barrier. Fixed private-buffer memory workload; no physical-HBM, model-performance or serving claim.')
                    row['memory_receipt'] = receipt
                elif arm == 'idle': time.sleep(SECONDS)
                else:
                    while time.perf_counter()-started < SECONDS:
                        for _ in range(16): torch.mm(a, b, out=c)
                        torch.cuda.current_stream().synchronize(); iterations += 16
                        assert iterations <= 32768, 'GEMM launch bound exceeded'
                end.record(); torch.cuda.current_stream().synchronize()
                row['stimulus_end_unix_ns'] = time.time_ns()
                row.update(stream_elapsed_ms=begin.elapsed_time(end), wall_elapsed_ms=1000*(time.perf_counter()-started), gemm_iterations=iterations)
                row['after'] = sample(nv, handle, args.gpu_uuid)
                row['gap_start_unix_ns'] = time.time_ns(); time.sleep(GAP_S)
                row['gap_end_unix_ns'] = time.time_ns(); row['after_gap'] = sample(nv, handle, args.gpu_uuid)
                assert all(not row[name]['thermal_active'] for name in ('before', 'after', 'after_gap'))
                # Verification is after all selected phase endpoints, not inside them.
                if arm == 'gemm':
                    row['gemm_verification'] = dict(expected_value=k, shape=[m, n],
                        dtype=str(c.dtype), all_equal=bool(torch.all(c == k).item()),
                        observed_min=float(c.min().item()), observed_max=float(c.max().item()),
                        first_values=c.flatten()[:16].cpu().tolist(), after_selected_endpoints=True)
                    assert c.dtype == torch.bfloat16 and row['gemm_verification']['all_equal']
                sampler.check(); row['status'] = 'complete'
                ledger['clock_samples'] = sampler.snapshot(); dump(args.output/'run.json', ledger)
        assert complete_rows(ledger['rows'], args.acquisition)
        ledger['status'] = 'synthetic_pilot_complete_pending_independent_review'
    except BaseException as error:
        ledger.update(status='failed_or_partial', error=repr(error)); raise
    finally:
        try:
            if sampler:
                sampler.close(); ledger['clock_samples'] = sampler.snapshot()
                ledger['sampler_error'] = sampler.error
                if sampler.error:
                    ledger['status'] = 'failed_or_partial'
                    ledger.setdefault('error', sampler.error)
            dump(args.output/'run.json', ledger)
        finally:
            if initialized: nv.nvmlShutdown()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--acquisition', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
