"""Unactivated stock-only same-engine prefill conditioning candidate.

This module performs real model work and requires a fresh owned-GPU reference.
It is not a clock setting or a clean producer/serving measurement. No connector
role is admitted. Integration, source freeze and a bounded GPU pilot are pending.
"""
import copy
import hashlib
import json
import time

CONFIG = dict(protocol='same_engine_full_prompt_prequeue_v2', seed=20261013,
              generated_tokens=1, prefix_caching=False, role='stock',
              context=16384, max_engine_steps=1)


def prime(engine, sampling, prompt_ids, expected_first_token, request_id,
          synchronize, hardware_sampler, *, effective_settings, role, clock=time.time_ns,
          observe=None):
    """Drain one separate whole-prompt request before a target's timing window.

    All checks fail closed. A failed request stays available to the owned-engine
    supervisor for cleanup; this helper does not hide an error or retry it.
    """
    assert role == 'stock', 'connector-enabled conditioning needs its own paired protocol'
    assert effective_settings['enable_prefix_caching'] is False
    assert effective_settings['enforce_eager'] is False
    assert effective_settings['tensor_parallel_size'] == 1
    assert effective_settings['dtype'] == 'bfloat16'
    assert effective_settings['async_scheduling'] is False
    assert not effective_settings.get('kv_transfer_config')
    assert type(prompt_ids) is list and len(prompt_ids) == CONFIG['context']
    assert all(type(t) is int and t >= 0 for t in prompt_ids)
    assert type(expected_first_token) is int and expected_first_token >= 0
    assert isinstance(request_id,str) and request_id
    assert not engine.has_unfinished_requests(), 'prior request must be drained'
    params=copy.deepcopy(sampling)
    assert params.temperature == 0 and params.repetition_penalty == 1.0
    assert params.ignore_eos is True and params.detokenize is False
    assert params.seed == CONFIG['seed'] and params.max_tokens == 64
    params.max_tokens=1
    before=hardware_sampler(); started=clock()
    internal=engine.add_request(request_id,{'prompt_token_ids':list(prompt_ids)},params)
    raw=dict(request_id=request_id, internal_request_id=internal,
        expected_first_token=expected_first_token, prompt_tokens=len(prompt_ids),
        started_unix_ns=started, hardware_before=before, status='identity_validation')
    # Buffer identity evidence before any rejection. The caller retains this same
    # object on failure; no file I/O occurs between conditioning and its target.
    if observe is not None: observe(raw)
    assert isinstance(internal,str) and internal, 'missing internal request ID'
    processor=engine.output_processor
    state=processor.request_states.get(internal)
    linked=list(processor.external_req_ids.get(request_id,[]))
    identity=dict(internal_request_id=internal, external_request_id=request_id,
        state_external_request_id=getattr(state,'external_req_id',None),
        external_to_internal_ids=linked)
    raw['request_identity']=identity
    assert state is not None and identity['state_external_request_id']==request_id
    assert linked==[internal], 'external ID must identify exactly this one request'
    outputs=engine.step()
    synchronize()
    ended=clock(); after=hardware_sampler()
    raw.update(completed_unix_ns=ended,hardware_after=after,
        unfinished_after=engine.has_unfinished_requests(),
        internal_state_present_after=internal in processor.request_states,
        external_to_internal_ids_after=list(processor.external_req_ids.get(request_id,[])),
        outputs=[dict(request_id=o.request_id,finished=o.finished,num_cached_tokens=o.num_cached_tokens,
            prompt_token_ids=list(o.prompt_token_ids),
            selected_outputs=[dict(token_ids=list(item.token_ids),finish_reason=item.finish_reason) for item in o.outputs])
            for o in outputs])
    assert raw['internal_state_present_after'] is False and raw['external_to_internal_ids_after']==[]
    assert not engine.has_unfinished_requests(), 'whole one-token prefill must drain in one step'
    assert len(outputs)==1 and outputs[0].request_id==request_id
    output=outputs[0]
    assert output.finished and output.num_cached_tokens==0
    assert list(output.prompt_token_ids)==prompt_ids
    assert len(output.outputs)==1
    item=output.outputs[0]
    assert list(item.token_ids)==[expected_first_token] and item.finish_reason=='length'
    assert ended > started
    raw['status']='complete'
    return dict(protocol=CONFIG['protocol'], request_id=request_id, internal_request_id=internal,
        request_identity=identity,internal_state_present_after=False,external_to_internal_ids_after=[],
        prompt_tokens=len(prompt_ids), prompt_sha256=hashlib.sha256(json.dumps([prompt_ids]).encode()).hexdigest(),
        first_selected_token_ids=list(item.token_ids), finished=True, cached_tokens=0, engine_steps=1,
        started_unix_ns=started, completed_unix_ns=ended, hardware_before=before, hardware_after=after,
        classification='instrumented full-model conditioning request outside target timing',
        model_timing_qualified=False, serving_qualified=False, primary_J_per_token=None,
        scope='Same engine, full16384-token prompt, one greedy token, no prefix/KV reuse or transfer. Changes cache and thermal history and offered time. Stock-only bounded pilot; no ordinary producer/HTTP/SLO/energy inference. Target full64 dual-HF correctness, raw clock/isolation gates and independent review remain mandatory.')
