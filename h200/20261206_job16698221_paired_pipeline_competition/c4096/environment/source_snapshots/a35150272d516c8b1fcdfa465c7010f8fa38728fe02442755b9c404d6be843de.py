"""Future metadata-only artifact checks; never fabricate an injected hash proof."""
import math
from native_finite_review import validate_queries


def review(producer,consumer,requests,descriptor_sha256,admission):
    assert admission['status']=='same_source_pair_functional_certificate_CPU_admitted'
    assert not admission['GPU_metadata_mode_validated'] and not admission['performance_qualified']
    assert requests and len(requests)==len({r['id'] for r in requests})
    ids={r['id'] for r in requests}
    for role,value in (('producer',producer),('consumer',consumer)):
        assert value['role']==role and value['pair_sha256']==descriptor_sha256
        assert value['status']=='functional_capture_complete_pair_review_pending'
        assert value['metadata_only'] is True and value['payload_proof'] is False
        assert value['frozen_source_identity']==admission['source_identity']
        assert value['effective_native_transport']==admission['expected_native_transport_by_role'][role]
        assert not value.get('cleanup_errors') and not value['request_ledger']['observer_errors']
        assert value['client']['completed_count']==value['client']['offered_count']==len(requests)
        assert not value['client']['unfinished_ids'] and set(value['client']['requests'])==ids
        assert value['post_client']['status']=='post_client_host_conditions_observed_GPU_validation_pending'
        assert value['request_ledger']['in_flight_API_calls']==0 and set(value['request_ledger']['requests'])==ids
        assert value['post_client']['native_buffers']['receive_store_entries']==0
        assert value['post_client']['native_buffers']['allocated_host_tensor_blocks']==0
    assert producer['gpu_uuid']!=consumer['gpu_uuid'] and producer['versions']==consumer['versions']
    send=producer['post_client']['send_observer']
    assert send['mechanical_send_conditions_satisfied'] and not send['errors']
    success=set(send['successful_return_ids']);callbacks=set(send['callback_ids'])
    assert success==callbacks==set(send['expected_tensor_ids'])
    result={}
    for request in requests:
        rid=request['id'];expected=request['expected_output_ids'];prompt=request['prompt_token_ids']
        for value,role in ((producer,'producer'),(consumer,'consumer')):
            client=value['client']['requests'][rid]
            assert client['status']=='complete' and client['offered_s']==request['offered_s']
            assert client['output_ids']==(expected[:1] if role=='producer' else expected)
            times=client['token_observed_s'];assert len(times)==len(client['output_ids'])
            assert all(math.isfinite(t) and t>=request['offered_s'] for t in times)
            assert times==sorted(times)
            rows=[dict(row,requests=[q for q in row['requests'] if q['request_id']==rid]) for row in value['scheduler_rows']]
            validate_queries(rows,role,rid,len(prompt),len(expected))
        assert producer['client']['requests'][rid]['token_observed_s'][0]==consumer['client']['requests'][rid]['token_observed_s'][0]
        source=producer['request_ledger']['requests'][rid];target=consumer['request_ledger']['requests'][rid]
        assert source['payload_proof'] is False and target['payload_proof'] is False
        assert not target['injected'],'metadata control must not claim an injected payload observation'
        sent=source['sent'];received=target['received']
        assert len(sent)==len(received)==64
        def index(rows):
            result={}
            for row in rows:
                assert 'sha256' not in row,'intrusive hash observation in metadata control'
                layer=row['layer_index'];assert type(layer) is int and layer in range(64) and layer not in result
                assert row['tensor_id'].startswith(rid+'#') and row['dtype']=='torch.bfloat16'
                assert row['shape']==[2,math.ceil(len(prompt)/16),16,8,128], 'pinned dense-model packed KV layout required'
                assert row['contiguous'] is True and math.prod(row['shape'])*2==row['nbytes']>0
                result[layer]=row
            assert len({row['tensor_id'] for row in rows})==64
            return result
        a,b=index(sent),index(received)
        assert {row['tensor_id'] for row in sent}<=success
        assert len(target['native_receive_completions'])==64
        assert set(target['native_receive_completions'])=={row['tensor_id'] for row in received}
        for layer in range(64):
            assert all(a[layer][key]==b[layer][key] for key in ('tensor_id','dtype','shape','nbytes','contiguous'))
        from h200_native_pd_contract import phase_contract
        bytes_expected=phase_contract(prompt,expected[0],len(expected))['analytical_requested_KV_tensor_bytes']
        assert sum(row['nbytes'] for row in sent)==bytes_expected
        result[rid]=dict(packed_layers=64,requested_tensor_bytes=bytes_expected,
                        source_receive_metadata_agree=True,injected_payload_proof_in_this_run=False)
    return dict(status='metadata_artifact_checks_passed_external_gates_pending',requests=result,
        performance_qualified=False,GPU_metadata_mode_validated=False,transfer_drain_qualified=False,
        clean_decoder_GPU_step_ms=None,primary_J_per_token=None,physical_link_or_HBM_bytes=None,
        scope='Metadata geometry/identifiers, exact outputs and query phases only. Prior intrusive proof is separately bound by certificate. Actual GPU/source/ownership/cleanup, timing intrusion/clocks, steady-state goodput and energy remain external.')
