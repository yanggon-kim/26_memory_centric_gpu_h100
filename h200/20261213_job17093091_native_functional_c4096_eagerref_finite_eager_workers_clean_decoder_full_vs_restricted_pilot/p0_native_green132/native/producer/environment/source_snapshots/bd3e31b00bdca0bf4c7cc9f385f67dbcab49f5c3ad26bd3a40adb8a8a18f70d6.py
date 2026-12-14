"""Prospective one-seat eager host-call calibration, never serving goodput.

No model construction, CUDA events, tensor reads, hooks on timed requests, added
synchronization, file IPC, profiler, Slurm or publication. Caller must establish
same-allocation exact full64 references, real KV functional/source/placement
proof, owned isolation and clock gates. Every claim remains externally gated.
"""
import time
import hashlib
from pathlib import Path

SOURCE_AT_IMPORT=Path(__file__).read_bytes()

PROTOCOL='native_eager_B1C4096_host_step_calibration_v1'


def run_one(engine, scheduler, sampling, *, role, rid, prompt, expected,
            warmup, deadline_unix_s, persist, clock=time, observer_factory=None, producer_first=None):
    """Measure host engine calls; keep first handoff and62post-prompt calls apart.

    Timed request bookkeeping and output checks occur outside each primary call
    interval. Whole-request host elapsed includes that bookkeeping. This routine
    has no offered trace, request queue, seat sweep or deployment goodput claim.
    Caller must bound the process lifetime: the deadline is checked between calls
    and cannot interrupt a blocked engine call.
    """
    from native_finite_actor import observed_eager_worker_settings
    assert role in ('stock','producer','consumer') and isinstance(rid,str) and rid
    assert len(prompt)==4096 and len(expected)==64
    assert all(type(v) is int and v>=0 for v in prompt+expected)
    assert type(warmup) is bool and callable(persist)
    assert warmup or observer_factory is None, 'timed requests cannot install observers'
    settings=observed_eager_worker_settings(engine)
    assert type(engine.engine_core).__name__=='InprocClient'
    core=engine.engine_core.engine_core
    assert core.scheduler is scheduler and core.batch_queue is None
    assert not core.async_scheduling and not core.use_spec_decode
    if role=='consumer':
        assert isinstance(producer_first,dict) and producer_first['request_id']==rid
        assert type(producer_first['first_token']) is int and producer_first['first_token']==expected[0]
        assert type(producer_first['producer_step_return_unix_ns']) is int and 0<producer_first['producer_step_return_unix_ns']<=clock.time_ns()
    else:assert producer_first is None
    assert not engine.has_unfinished_requests(), 'one-seat calibration requires an empty engine'
    count=63 if role=='consumer' else 1
    assert sampling.max_tokens==count and sampling.temperature==0
    assert sampling.repetition_penalty==1.0 and sampling.ignore_eos is True
    assert sampling.detokenize is False and sampling.seed==20261013
    assert sampling.output_kind.name=='CUMULATIVE'
    tokens=list(prompt)+[producer_first['first_token']] if role=='consumer' else list(prompt)
    row=dict(protocol=PROTOCOL,role=role,request_id=rid,warmup=warmup,
        actual_loaded_timing_adaptor_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest(),
        producer_first_observation=dict(producer_first) if producer_first is not None else None,
        observed_engine_settings=settings,prompt_tokens=4096,canonical_generated_tokens=64,
        expected_role_outputs=count,status='preparing',steps=[],output_ids=[],active_call=None,
        observer_present=observer_factory is not None,
        clean_timing_qualified=False,decoder_GPU_event_ms=None,
        serving_qualified=False,end_to_end_goodput=None,primary_J_per_token=None,
        scope='Per-call host elapsed only. First consumer handoff query is separate from62subsequent post-prompt calls. Whole-request host elapsed includes CPU bookkeeping; no GPU-event, offered-load, serving, drain or energy admission.')
    observer=None
    previous_cached=0
    persist(row)
    try:
        assert clock.time()<deadline_unix_s
        if observer_factory is not None:observer=observer_factory(engine)
        row['submit_unix_ns']=clock.time_ns();began=clock.perf_counter_ns()
        assert engine.add_request(rid,{'prompt_token_ids':tokens},sampling)==rid
        request=scheduler.requests[rid]
        while engine.has_unfinished_requests():
            assert clock.time()<deadline_unix_s, 'declared calibration deadline'
            computed_before=request.num_computed_tokens
            before_unix=clock.time_ns()
            row['active_call']=dict(index=len(row['steps']),start_unix_ns=before_unix,computed_before=computed_before)
            before=clock.perf_counter_ns()
            batch=engine.step()
            after=clock.perf_counter_ns();after_unix=clock.time_ns()
            row['active_call']=None
            interval=dict(start_unix_ns=before_unix,end_unix_ns=after_unix,
                host_elapsed_ns=after-before,computed_before=computed_before,
                computed_after=request.num_computed_tokens,
                returned_requests=[dict(request_id=r.request_id,
                    output_ids=[list(item.token_ids) for item in r.outputs],
                    num_cached_tokens=r.num_cached_tokens,finished=r.finished,
                    finish_reasons=[item.finish_reason for item in r.outputs]) for r in batch])
            row['steps'].append(interval)
            assert type(interval['host_elapsed_ns']) is int and interval['host_elapsed_ns']>0
            assert len(batch)==1 and batch[0].request_id==rid and len(batch[0].outputs)==1
            result=batch[0];actual=list(result.outputs[0].token_ids)
            row['output_ids']=actual
            index=len(row['steps'])-1
            assert index<count and len(actual)==index+1, 'one output per synchronous call required'
            wanted=expected[1:index+2] if role=='consumer' else expected[:1]
            assert actual==wanted, 'exact fixed reference output differs; observed IDs retained'
            cached=result.num_cached_tokens
            assert type(cached) is int and cached==(4096 if role=='consumer' else 0)
            before_count=interval['computed_before'];after_count=interval['computed_after']
            assert type(before_count) is int and type(after_count) is int
            assert before_count==(0 if index==0 else 4096+index)
            assert after_count==(4096+index+1 if role=='consumer' else 4096)
            logical_queries=after_count-before_count-(cached-previous_cached)
            assert logical_queries==(1 if role=='consumer' else 4096)
            previous_cached=cached
            interval.update(logical_input_queries=logical_queries,
                phase=('handoff_first_query' if index==0 else 'post_prompt_decode') if role=='consumer' else 'prefill_and_first_token')
            if observer is not None:interval['warmup_scheduler_rows_observed']=len(observer.rows)
        row['submit_to_final_call_return_host_ns']=after-began
        row['final_call_return_unix_ns']=after_unix
        row['engine_request_preemptions']=request.num_preemptions
        assert request.num_preemptions==0 and len(row['steps'])==count
        assert result.finished and result.outputs[0].finish_reason=='length' and len(actual)==count
        row['first_handoff_call_host_ms']=(row['steps'][0]['host_elapsed_ns']/1e6 if role=='consumer' else None)
        row['post_prompt_decode_call_host_ms']=[s['host_elapsed_ns']/1e6 for s in row['steps'] if s['phase']=='post_prompt_decode']
        assert len(row['post_prompt_decode_call_host_ms'])==(62 if role=='consumer' else 0)
        row['status']='exact_outputs_and_logical_queries_passed_external_gates_pending'
        return row
    except BaseException as error:
        row.update(status='partial_or_failed',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        try:
            if observer is not None:
                observer.close();row['warmup_observer_closed']=True
        except BaseException as error:
            row.update(status='cleanup_failed',cleanup_error=repr(error))
            raise
        finally:persist(row)
