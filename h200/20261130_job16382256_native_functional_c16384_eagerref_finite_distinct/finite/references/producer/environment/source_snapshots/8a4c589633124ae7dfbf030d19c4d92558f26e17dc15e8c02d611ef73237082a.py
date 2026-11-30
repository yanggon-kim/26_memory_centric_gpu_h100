"""Prospective post-client host checks; never qualify GPU transfer or latency."""
import time
import traceback
from native_offered_loop import request_contracts


def finish(role,native,requests,prompt,expected,layer_names,channel,request_ledger,
           start_monotonic_ns,timeout_s,save,send_observer=None,pool_observer=None,clock=time):
    assert role in ('producer','consumer') and layer_names and len(layer_names)==len(set(layer_names))
    assert all(type(name) is str and name and '#' not in name for name in layer_names)
    assert requests and len(requests)==len({row['id'] for row in requests})
    contracts=request_contracts(requests,prompt,expected)
    wanted={rid:{rid+'#'+name for name in layer_names} for rid in contracts}
    state=dict(status='post_client_checks_pending',role=role,offered_count=len(requests),
        consumer_completions={},requests={},cleanup=None,actual_GPU_validation=False,
        transfer_drain_qualified=False,performance_qualified=False,
        scope='Post-client host/API conditions only. Actual backend/source/UUID/stream/payload/output/reference/isolation/clock/intrusion and energy validation remains external. No clean decoder-step latency, physical bytes or deployment acceptance.')
    def elapsed():return (clock.monotonic_ns()-start_monotonic_ns)/1e9
    save(state)
    try:
        while True:
            assert elapsed()<timeout_s, 'post-client checks exceeded original offered-trace deadline'
            for rid,contract in contracts.items():
                if rid in state['consumer_completions']:continue
                value=channel.completion(rid)
                if value is not None:
                    state['consumer_completions'][rid]=dict(value)
                    assert value['request_id']==rid and value['output_ids']==contract['expected'], 'consumer completion/reference mismatch retained'
            observed=request_ledger.snapshot();state['request_ledger']=observed
            assert not observed['observer_errors'], 'request observer errors retained'
            assert set(observed['requests'])==set(contracts)
            if role=='producer':
                assert send_observer is not None
                send=send_observer.snapshot();state['send_observer']=send
                assert set(send['expected_tensor_ids'])==set().union(*wanted.values())
                assert not send['errors'], 'native send errors retained'
                ready=send['mechanical_send_conditions_satisfied']
                for rid,ids in wanted.items():
                    actual=observed['requests'][rid]['sent'];state['requests'][rid]=dict(sent_tensor_ids=[r['tensor_id'] for r in actual])
                    assert len(actual)==len(ids) and {r['tensor_id'] for r in actual}==ids
            else:
                ready=observed['in_flight_API_calls']==0
                for rid,ids in wanted.items():
                    row=observed['requests'][rid];received=[r['tensor_id'] for r in row['received']]
                    completed=row['native_receive_completions']
                    state['requests'][rid]=dict(received_tensor_ids=received,native_completion_ids=completed)
                    ready=ready and len(received)==len(ids) and set(received)==ids and len(completed)==len(ids) and set(completed)==ids
            if ready and len(state['consumer_completions'])==len(contracts):break
            save(state);clock.sleep(.001)
        if role=='consumer':
            # Explicit trailing native lifecycle call; not part of the client
            # token timings. Never free arbitrary pool addresses by hand.
            state['cleanup']=dict(host_start_monotonic_ns=clock.monotonic_ns(),status='running')
            native.get_finished(set(contracts),layer_names)
            state['cleanup'].update(host_end_monotonic_ns=clock.monotonic_ns(),status='complete')
        state['native_buffers']=dict(receive_store_entries=len(native.recv_store),
            allocated_host_tensor_blocks=len(native.pool.allocated_blocks),
            configured_pinned_host_pool_bytes=native.pool.max_block_size,
            retained_send_completion_requests=len(native.send_request_id_to_tensor_ids),
            retained_receive_completion_requests=len(native.recv_request_id_to_tensor_ids))
        assert not native.recv_store and not native.pool.allocated_blocks, 'native receive buffers remain after owned-request completion'
        if pool_observer is not None:
            pool=pool_observer.snapshot();state['host_pool_observer']=pool
            assert not pool['observer_errors'] and not pool['anomalies'] and pool['live_generation_count']==0 and pool['in_flight_API_calls']==0
            assert all(event['resolved_request_id'] in contracts for event in pool['events']), 'unresolved host-pool ownership retained'
        state.update(status='post_client_host_conditions_observed_GPU_validation_pending',observation_end_s=elapsed())
        return state
    except BaseException as error:
        state.update(status='post_client_partial_or_failed',error=repr(error),traceback=traceback.format_exc(),observation_end_s=elapsed())
        raise
    finally:save(state)
