"""CPU admission for a future metadata-only native pilot; never qualify timing."""
import hashlib
import json
from pathlib import Path


PROTOCOL='native_metadata_control_v1'


def checked(path,digest):
    value=Path(path).read_bytes()
    assert hashlib.sha256(value).hexdigest()==digest,'functional evidence changed'
    return json.loads(value)


def validate(pair,session,inputs):
    """Require actual intrusive proof on this exact source, pair and job.

    New source identities deliberately require a new functional capture. A
    certificate does not prove that removing hash/copy operations is race-free.
    That remains the first metadata-only GPU pilot's external correctness gate.
    """
    assert pair['payload_proof'] is False and pair['metadata_control_protocol']==PROTOCOL
    certificate=checked(pair['functional_external_review'],pair['functional_external_review_sha256'])
    assert certificate['status']=='external_functional_review_passed'
    assert certificate['actual_supervised_GPU_capture_verified'] is True and certificate['inputs_unchanged'] is True
    assert certificate['job_id']==pair['job_id']==session['slurm_job_id']
    assert certificate['performance_qualified'] is False and certificate['clean_decoder_GPU_step_ms'] is None
    source_path=Path(pair['functional_pair']).resolve()
    def bound(path):
        path=Path(path).resolve()
        return checked(path,certificate['input_sha256'][str(path)])
    original=bound(source_path)
    assert original['payload_proof'] is True and original['protocol']==pair['protocol']
    assert original['job_id']==pair['job_id'] and original['hostname']==pair['hostname']==session['expected_hostname']
    assert {r:v['gpu_uuid'] for r,v in original['roles'].items()}=={r:v['gpu_uuid'] for r,v in pair['roles'].items()}
    from native_actor_inputs import validate as validate_inputs
    prior_inputs={};transport={}
    for role in ('producer','consumer'):
        base=source_path.parent/role
        previous_session=bound(base/'session.json');run=bound(base/'runs/finite/run.json')
        assert previous_session['frozen_source_identity']==run['frozen_source_identity']==session['frozen_source_identity']
        assert run['gpu_uuid']==previous_session['gpu_uuid']==pair['roles'][role]['gpu_uuid']
        assert run['status']=='functional_capture_complete_pair_review_pending'
        assert run['versions']==inputs['versions'] and not run.get('cleanup_errors')
        prior_inputs[role]=validate_inputs(original,previous_session,role,run['gpu_uuid'],pair['job_id'],pair['hostname'])
        transport[role]=run['effective_native_transport']
    assert prior_inputs['producer']==prior_inputs['consumer']
    prior=prior_inputs['producer']
    assert prior['engine_settings']==inputs['engine_settings'] and prior['versions']==inputs['versions']
    signatures=lambda rows: [(tuple(r['prompt_token_ids']),tuple(r['expected_output_ids'])) for r in rows]
    assert signatures(prior['requests'])==signatures(inputs['requests'])
    return dict(status='same_source_pair_functional_certificate_CPU_admitted',
        functional_external_review=pair['functional_external_review'],
        functional_external_review_sha256=pair['functional_external_review_sha256'],
        source_identity=session['frozen_source_identity'],job_id=pair['job_id'],
        expected_native_transport_by_role=transport,payload_proof_in_this_run=False,
        GPU_metadata_mode_validated=False,performance_qualified=False,clean_decoder_GPU_step_ms=None,
        scope='Prior same-job/source/UUID-pair intrusive proof only. Metadata-only outputs, phases, actual transfer, owned cleanup, intrusion/clock/GPU-event timing and goodput require new independent validation.')
