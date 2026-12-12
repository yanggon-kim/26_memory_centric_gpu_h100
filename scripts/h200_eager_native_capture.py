"""Inactive intrusive finite-pair capture. Frozen promotion required before GPU use."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

PROTOCOL = 'native_eager_client_and_drain_capture_v1'


def scope(pair, inputs):
    assert pair['protocol'] == 'native_distinct_finite_functional_v1'
    assert pair.get('eager_worker_profile') == PROTOCOL
    assert pair['payload_proof'] is True
    settings = inputs['engine_settings']
    assert settings['enforce_eager'] is True and settings['dtype'] == 'bfloat16'
    assert type(settings['max_num_seqs']) is int and settings['max_num_seqs'] == 1
    rows = inputs['requests']
    assert len(rows) == 2
    assert all(len(r['prompt_token_ids']) == 4096 and len(r['expected_output_ids']) == 64 for r in rows)
    assert len({tuple(r['prompt_token_ids']) for r in rows}) == 2


class Capture:
    """Keep capture open from client entry through owned post-client drain.

    No device synchronization at entry: native receive work can wait for its
    peer and a global synchronize here could deadlock both roles.
    """
    def __init__(self, cuda, role):
        self.cuda = cuda
        self.role = role
        self.started = self.pushed = False
        self.count = 0
        self.errors = []
        self.observed = None
        self.finish_completed = False

    def start(self, observed):
        assert self.count == 0 and not self.started
        self.observed = observed
        self.cuda.profiler.start()
        self.started = True
        self.count += 1
        self.cuda.nvtx.range_push('eager_worker_client_and_drain:' + self.role)
        self.pushed = True

    def close(self):
        # Attempt both independently; failure must not strand profiler teardown.
        if self.pushed:
            try:
                self.cuda.nvtx.range_pop()
            except BaseException as error:
                self.errors.append(dict(operation='range_pop', error=repr(error)))
            finally:
                self.pushed = False
        if self.started:
            try:
                self.cuda.profiler.stop()
            except BaseException as error:
                self.errors.append(dict(operation='profiler_stop', error=repr(error)))
            finally:
                self.started = False

    def summary(self):
        return dict(protocol=PROTOCOL, role=self.role, actor_pid=os.getpid(),
            capture_count=self.count, active=self.started, range_active=self.pushed,
            errors=self.errors, observed_engine_settings=self.observed,
            post_client_finish_completed=self.finish_completed,
            actual_kernel_placement_qualified=False, clean_timing_qualified=False,
            serving_qualified=False, primary_J_per_token=None,
            scope='Intrusive real-KV client and drain capture. Includes hashing, transport and host observers. Actual decoder and helper grants require independent kernel review. No clean latency or goodput admission.')


def run_wrapped(args, actor, offered, finishing, cuda, observed, persist):
    original_capture, original_finish = offered.capture, finishing.finish
    gate = Capture(cuda, args.role)
    actor_error = None

    def capture(role, engine, requests, *rest, **kwargs):
        assert role == args.role
        assert len(requests) == 2
        gate.start(observed(engine))
        return original_capture(role, engine, requests, *rest, **kwargs)

    def finish(*positional, **kwargs):
        assert gate.started and gate.count == 1
        try:
            value = original_finish(*positional, **kwargs)
            gate.finish_completed = True
            return value
        finally:
            gate.close()

    offered.capture, finishing.finish = capture, finish
    try:
        return_value = actor.main(args)
    except BaseException as error:
        actor_error = error
        raise
    finally:
        # actor.main has now run its own engine/transport cleanup, including on
        # a client exception before finish. Never preempt that owned cleanup.
        gate.close()
        offered.capture, finishing.finish = original_capture, original_finish
        receipt = gate.summary()
        receipt['actor_returned_without_exception'] = actor_error is None
        receipt['hooks_restored'] = True
        receipt['completed_unix_ns'] = time.time_ns()
        try:
            persist(args.output / 'eager_worker_capture_gate.json', receipt)
        except BaseException:
            if actor_error is None:
                raise
            sys.stderr.write('Failed to preserve eager capture receipt after actor failure\n')
    assert not gate.errors and gate.count == 1 and gate.finish_completed
    return return_value


def main(args):
    # All live/source/input checks precede any GPU import or initialization.
    import native_finite_actor as actor
    from native_actor_inputs import validate
    import h200_session
    from software_decode_experiments import dump
    session = json.loads(Path(os.environ['H200_SESSION_CONFIG']).read_text())
    actor.frozen_guard(__file__, session)
    payload = args.pair_config.read_bytes()
    pair = json.loads(payload)
    inputs = validate(pair, session, args.role, args.gpu_uuid,
        os.environ['SLURM_JOB_ID'], socket.gethostname())
    scope(pair, inputs)
    assert pair.get('finite_completion_protocol') == 'native_eager_finite_v1'
    assert h200_session.verify_allocation() is not None
    # Direct actor.main invocation bypasses the actor CLI directory admission.
    # Preserve exclusive output ownership after all source/input/allocation gates.
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID')
    # Actual device/UUID verification occurs again in the unchanged actor before
    # model construction. Importing torch here performs no explicit CUDA call.
    import torch
    import native_offered_loop as offered
    import native_role_finish as finishing
    result = run_wrapped(args, actor, offered, finishing, torch.cuda,
        actor.observed_eager_worker_settings, dump)
    from h200_actor_completion import finite_complete
    finite_complete(args.output, torch.cuda.synchronize)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair-config', type=Path, required=True)
    parser.add_argument('--role', choices=('producer', 'consumer'), required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
