"""Prospective finite 1P1D client loop; caller supplies a qualified native pair.

This module does not construct engines, install hooks, validate payloads, launch
GPU jobs or qualify timing. A future controller must pin/verify those pieces.
"""
import hashlib
import json
import math
import time
import traceback


def request_contracts(requests,prompt,expected):
    explicit=any('prompt_token_ids' in row or 'expected_output_ids' in row for row in requests)
    result={}
    for row in requests:
        if explicit:
            assert 'prompt_token_ids' in row and 'expected_output_ids' in row, 'every request needs its own complete input/reference contract'
            tokens=list(row['prompt_token_ids']);wanted=list(row['expected_output_ids'])
        else:tokens=list(prompt);wanted=list(expected)
        assert tokens and len(wanted)>=2
        assert all(type(value) is int and value>=0 for value in tokens+wanted)
        encoded=json.dumps(dict(prompt_token_ids=tokens,expected_output_ids=wanted),sort_keys=True,separators=(',',':')).encode()
        result[row['id']]=dict(prompt=tokens,expected=wanted,sha256=hashlib.sha256(encoded).hexdigest())
    return result


def capture(role, engine, requests, prompt, expected, sampling_factory, channel,
            start_monotonic_ns, timeout_s, save, clock=time, observe=None):
    """Offer producer requests on original arrivals; consume real handoff keys.

    channel publishes actual producer first-token observations and consumer
    completions. Its ready() must be nonblocking. Caller retains/drains native
    transfers before teardown; producer loop completion is NOT transfer drain.
    The two processes must share a verified host/monotonic clock domain.
    """
    assert role in ('producer','consumer')
    assert requests and len({r['id'] for r in requests})==len(requests)
    contracts=request_contracts(requests,prompt,expected)
    assert type(start_monotonic_ns) is int and start_monotonic_ns>0
    assert math.isfinite(timeout_s) and timeout_s>0
    assert not engine.has_unfinished_requests()
    offered=[r['offered_s'] for r in requests]
    assert all(math.isfinite(v) and v>=0 for v in offered)
    assert offered==sorted(offered)
    records={r['id']:dict(id=r['id'],offered_s=r['offered_s'],admitted_s=None,
        output_ids=[],token_observed_s=[],status='not_submitted',
        prompt_tokens=len(contracts[r['id']]['prompt']),generated_tokens=len(contracts[r['id']]['expected']),
        input_reference_sha256=contracts[r['id']]['sha256']) for r in requests}
    ledger=dict(role=role,status='running',requests=records,steps=[],
        classification='prospective instrumented client; actual backend validation required',
        quantitative_qualified=False,clean_timing_qualified=False,
        primary_J_per_token=None,transfer_drain_verified=False,
        scope='Original arrivals and offered denominator retained; producer first token, consumer outputs, engine call spans and end-to-end token gaps are separate. Native ownership/payload/drain/source/UUID/isolation/clock gates are external. No steady-state capacity or clean decoder latency claim.')
    def elapsed():return (clock.monotonic_ns()-start_monotonic_ns)/1e9
    next_flush=0.
    step_limit=3*sum(len(c['prompt'])+len(c['expected']) for c in contracts.values())+1024
    save(ledger)
    try:
        while any(r['status']!='complete' for r in records.values()):
            now=elapsed()
            if now>=timeout_s:raise TimeoutError('declared original offered-trace deadline')
            if now<0:
                clock.sleep(.001);continue
            for rid,record in records.items():
                if record['admitted_s'] is not None:continue
                prompt=contracts[rid]['prompt'];expected=contracts[rid]['expected']
                if role=='producer':
                    if record['offered_s']>now:continue
                    tokens=prompt;count=1
                else:
                    first=channel.ready(rid)
                    if first is None:continue
                    # Preserve received evidence before checking identity/time.
                    record['producer_first']=dict(first)
                    assert first['request_id']==rid and first['token_id']==expected[0]
                    assert math.isfinite(first['visible_s']) and record['offered_s']<=first['visible_s']<=now
                    record['output_ids']=[first['token_id']]
                    record['token_observed_s']=[first['visible_s']]
                    tokens=prompt+[first['token_id']];count=len(expected)-1
                record['admitted_s']=elapsed();record['status']='admitting'
                internal=engine.add_request(rid,{'prompt_token_ids':tokens},sampling_factory(count))
                assert internal==rid, 'native transport request key changed'
                record['status']='submitted'
            if not engine.has_unfinished_requests():
                assert not any(r['status']=='submitted' for r in records.values()), 'engine lost admitted request'
                clock.sleep(.001);continue
            before=elapsed();outputs=engine.step();visible=elapsed()
            row=dict(start_s=before,outputs_visible_s=visible,
                engine_call_host_ms=(visible-before)*1000,
                output_request_ids=[],offered_not_admitted=sum(
                    r['admitted_s'] is None and r['offered_s']<=visible for r in records.values()))
            if observe is not None:row['scheduler_observation']=observe()
            ledger['steps'].append(row)
            assert len(ledger['steps'])<=step_limit, 'bounded scheduler calls exceeded'
            for result in outputs:
                rid=result.request_id;row['output_request_ids'].append(rid)
                assert rid in records and records[rid]['status']=='submitted', 'unexpected or repeated completed output'
                expected=contracts[rid]['expected']
                record=records[rid];assert len(result.outputs)==1
                ids=list(result.outputs[0].token_ids)
                # Preserve wrong/partial output IDs before rejecting anything.
                record['last_backend_output_ids']=ids
                canonical=ids if role=='producer' else [expected[0]]+ids
                previous=record['output_ids']
                assert canonical[:len(previous)]==previous and len(canonical)==len(previous)+1
                previous.append(canonical[-1]);record['token_observed_s'].append(visible)
                assert previous==expected[:len(previous)], 'canonical greedy output differs'
                assert not record['token_observed_s'][:-1] or visible>=record['token_observed_s'][-2]
                if role=='producer':
                    assert result.finished and len(previous)==1 and result.outputs[0].finish_reason=='length'
                    first=dict(request_id=rid,token_id=previous[0],visible_s=visible)
                    channel.put_first(rid,first)
                    record['first_publication_return_s']=elapsed()
                if result.finished:
                    assert result.outputs[0].finish_reason=='length'
                    assert len(previous)==(1 if role=='producer' else len(expected))
                    record.update(status='complete',finished_s=visible,
                        ttft_s=record['token_observed_s'][0]-record['offered_s'],
                        inter_token_s=[b-a for a,b in zip(record['token_observed_s'],record['token_observed_s'][1:])])
                    if role=='consumer':channel.put_complete(rid,dict(request_id=rid,output_ids=list(previous),finished_s=visible))
                else:assert role=='consumer' and len(previous)<len(expected)
            if elapsed()>=next_flush:
                save(ledger);next_flush=elapsed()+1.
        assert not engine.has_unfinished_requests()
        ledger['status']='client_outputs_complete_native_drain_and_GPU_gates_pending'
        return ledger
    except BaseException as error:
        ledger.update(status='partial_or_failed',error_type=type(error).__name__,
            error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        ledger['observation_end_s']=elapsed()
        ledger['offered_count']=len(records)
        ledger['completed_count']=sum(r['status']=='complete' for r in records.values())
        ledger['unfinished_ids']=[rid for rid,r in records.items() if r['status']!='complete']
        save(ledger)
