"""Inline into the frozen completion module; no GPU operations on import."""


def finite_outputs(spec, actor_pid=None):
    assert spec['kind'] == 'native_eager_finite_v1'
    output = Path(spec['output'])
    run = load(output / 'run.json')
    gate = load(output / 'eager_worker_capture_gate.json')
    cleanup = load(output / 'cleanup.json')
    assert run['status'] == 'functional_capture_complete_pair_review_pending'
    assert run['gpu_uuid'] == spec['gpu_uuid']
    assert run['frozen_source_identity'] == spec['source_identity']
    assert run['protocol'] == 'native_distinct_finite_functional_v1'
    assert run['payload_proof'] is True and run['metadata_only'] is False
    assert not run.get('cleanup_errors')
    assert gate['protocol'] == 'native_eager_client_and_drain_capture_v1'
    assert gate['role'] == run['role'] and gate['role'] in ('producer', 'consumer')
    assert gate['capture_count'] == 1 and not gate['active'] and not gate['range_active']
    assert not gate['errors'] and gate['post_client_finish_completed'] is True
    assert gate['actor_returned_without_exception'] is True
    assert gate['hooks_restored'] is True
    assert type(gate['actor_pid']) is int and gate['actor_pid'] > 1
    if actor_pid is not None:
        assert gate['actor_pid'] == actor_pid
    settings = gate['observed_engine_settings']
    assert settings['enforce_eager'] is True and settings['max_num_seqs'] == 1
    assert settings['dtype'] in ('torch.bfloat16', 'bfloat16') and settings['quantization'] is None
    assert gate['actual_kernel_placement_qualified'] is False
    assert gate['clean_timing_qualified'] is False and gate['serving_qualified'] is False
    assert cleanup['status'] == 'complete' and cleanup['distributed_initialized_after'] is False
    assert not cleanup['errors']
    requests = run['client']['requests']
    assert len(requests) == 2 and all(r['status'] == 'complete' for r in requests.values())
    assert run['post_client']['status'] == 'post_client_host_conditions_observed_GPU_validation_pending'
    assert run['scheduler_rows']
    stamp = gate['completed_unix_ns']
    assert type(stamp) is int and stamp > 0
    # Functional payload/reference agreement remains the paired reviewer's job.
    return stamp


def finite_complete(output, synchronize):
    spec = load(checked_path(os.environ[VARIABLE]))
    assert spec['protocol'] == PROTOCOL and spec['kind'] == 'native_eager_finite_v1'
    assert str(Path(output).resolve()) == spec['output']
    completed = finite_outputs(spec, os.getpid())
    started = time.time_ns()
    assert completed <= started
    synchronize()
    ended = time.time_ns()
    ready = dict(bindings(spec), actor_pid=os.getpid(),
        actor_start_ticks=live_identity(os.getpid())['start_ticks'],
        synchronize_started_unix_ns=started, synchronize_returned_unix_ns=ended,
        files={name:sha(Path(output)/name) for name in completion_files(spec)})
    atomic_new(checked_path(spec['ready']), ready)
    await_ack(spec, ready)
