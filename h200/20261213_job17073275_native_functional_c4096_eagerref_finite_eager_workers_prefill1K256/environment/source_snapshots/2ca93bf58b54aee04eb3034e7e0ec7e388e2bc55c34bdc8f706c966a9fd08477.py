"""Review finite intrusive pair artifacts; never promote host spans to GPU time."""
import copy


def validate_queries(rows, role, rid, context, generated_tokens):
    assert generated_tokens>=2 and context>0
    assert rows and all(not row['any_preempted_request'] for row in rows)
    queries=[query for row in rows for query in row['requests'] if query['request_id']==rid]
    assert len(queries)==(1 if role=='producer' else generated_tokens-1)
    if role=='producer':
        assert queries[0]['computed_tokens_before_step']==0
        assert queries[0]['scheduled_input_queries']==queries[0]['original_prompt_tokens']==context
    else:
        assert [query['computed_tokens_before_step'] for query in queries]==list(range(context,context+generated_tokens-1))
        assert all(query['scheduled_input_queries']==1 and query['original_prompt_tokens']==context+1 for query in queries)
        assert sum(query['prompt_input_queries'] for query in queries)==1
        assert sum(query['post_prompt_input_queries'] for query in queries)==generated_tokens-2


def review(producer, consumer, requests, descriptor_sha256):
    from h200_native_pd_contract import phase_contract, validate_layers
    assert requests and len(requests)==len({row['id'] for row in requests})
    ids={row['id'] for row in requests}
    for role,value in [('producer',producer),('consumer',consumer)]:
        assert value['role']==role and value['pair_sha256']==descriptor_sha256
        assert value['status']=='functional_capture_complete_pair_review_pending' and not value.get('cleanup_errors')
        assert value['client']['completed_count']==value['client']['offered_count']==len(requests)
        assert not value['client']['unfinished_ids'] and set(value['client']['requests'])==ids
        assert value['post_client']['status']=='post_client_host_conditions_observed_GPU_validation_pending'
        assert not value['request_ledger']['observer_errors']
        assert value['request_ledger']['in_flight_API_calls']==0 and set(value['request_ledger']['requests'])==ids
        assert value['post_client']['native_buffers']['receive_store_entries']==0
        assert value['post_client']['native_buffers']['allocated_host_tensor_blocks']==0
    assert producer['gpu_uuid']!=consumer['gpu_uuid']
    assert producer['frozen_source_identity']==consumer['frozen_source_identity']
    assert producer['versions']==consumer['versions']
    sends=producer['post_client']['send_observer']
    assert sends['mechanical_send_conditions_satisfied'] and not sends['errors']
    success=set(sends['successful_return_ids']); callbacks=set(sends['callback_ids'])
    assert success==callbacks==set(sends['expected_tensor_ids'])
    result={}
    for request in requests:
        rid=request['id'];prompt=request['prompt_token_ids'];expected=request['expected_output_ids']
        source=copy.deepcopy(producer['request_ledger']['requests'][rid])
        target=consumer['request_ledger']['requests'][rid]
        for value,role in [(producer,'producer'),(consumer,'consumer')]:
            client=value['client']['requests'][rid]
            assert client['offered_s']==request['offered_s'] and client['status']=='complete'
            assert client['output_ids']==(expected[:1] if role=='producer' else expected)
            assert len(client['token_observed_s'])==len(client['output_ids'])
            assert all(b>=a for a,b in zip(client['token_observed_s'],client['token_observed_s'][1:]))
            # Preserve original global preemption flags, filter only queries.
            rows=[dict(row,requests=[q for q in row['requests'] if q['request_id']==rid]) for row in value['scheduler_rows']]
            validate_queries(rows,role,rid,context=len(prompt),generated_tokens=len(expected))
        assert producer['client']['requests'][rid]['token_observed_s'][0]==consumer['client']['requests'][rid]['token_observed_s'][0]
        for tensor in source['sent']:
            assert tensor['tensor_id'] in success and tensor['tensor_id'] in callbacks
            tensor['completed']=True
        received={row['tensor_id']:row for row in target['received']}
        assert len(received)==len(target['received'])==64
        assert set(target['native_receive_completions'])==set(received) and len(target['native_receive_completions'])==64
        for tensor in target['injected']:
            original=received[tensor['tensor_id']]
            assert all(tensor[key]==original[key] for key in ('shape','sha256','dtype','nbytes'))
        byte_count=phase_contract(prompt,expected[0],len(expected))['analytical_requested_KV_tensor_bytes']
        result[rid]=validate_layers(source['sent'],target['injected'],rid,byte_count)
    return dict(status='finite_pair_artifact_checks_passed_external_gates_pending',requests=result,
        performance_qualified=False,transfer_drain_qualified=False,clean_decoder_GPU_step_ms=None,
        primary_J_per_token=None,physical_link_or_HBM_bytes=None,
        scope='Intrusive functional artifact agreement only. Caller must separately verify monitor/allocation/source/reference hashes and real backend execution. Host engine-call spans and end-to-end gaps are not clean GPU step latency. No throughput/capacity, clock, intrusion or energy admission.')
