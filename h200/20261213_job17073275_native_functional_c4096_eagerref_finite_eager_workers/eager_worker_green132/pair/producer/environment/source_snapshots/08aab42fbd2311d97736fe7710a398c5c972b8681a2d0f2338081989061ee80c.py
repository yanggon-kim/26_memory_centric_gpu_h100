"""Prospective native actor input gates; caller must verify live allocation."""
import hashlib
import json
import math
from pathlib import Path

MODEL='Qwen/Qwen2.5-32B-Instruct'
REVISION='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
CONFIG='9c6772f138ef9e5b3d1c18f2c87e451bbc01f5f1a4eabb36f9bf4f53829b903e'


def checked(path,digest):
    data=Path(path).read_bytes();assert hashlib.sha256(data).hexdigest()==digest
    return json.loads(data)


def validate(pair,session,role,uuid,job,hostname):
    from h200_native_pd_contract import request_id
    from h200_priority_campaign import valid_tokens,strict_reference_record
    assert pair['protocol']=='native_distinct_finite_functional_v1'
    assert role in ('producer','consumer') and set(pair['roles'])=={'producer','consumer'}
    assert pair['job_id']==session['slurm_job_id']==job
    assert pair['hostname']==session['expected_hostname']==hostname and pair['host']=='127.0.0.1'
    assert pair['roles'][role]['gpu_uuid']==session['gpu_uuid']==uuid
    uuids={value['gpu_uuid'] for value in pair['roles'].values()};assert len(uuids)==2
    component=checked(pair['component_review'],pair['component_review_sha256'])
    assert component['status']=='known_data_transport_functional_review_passed' and component['job_id']==job
    assert set(component['gpu_uuids'])==uuids
    requests=pair['requests'];assert len(requests)>=2
    assert all(math.isfinite(row['offered_s']) and row['offered_s']>=0 for row in requests)
    assert [row['offered_s'] for row in requests]==sorted(row['offered_s'] for row in requests)
    settings=None;versions=None;result=[];refs=[]
    for index,row in enumerate(requests):
        rid=request_id(pair['request_prefix']+'_'+str(index),pair['host'],pair['roles']['producer']['port'],pair['host'],pair['roles']['consumer']['port'])
        assert row['id']==rid
        reference=checked(row['reference_run'],row['reference_run_sha256'])
        hf=checked(row['HF_reference'],row['HF_reference_sha256'])
        reference_session=checked(row['reference_session'],row['reference_session_sha256'])
        assert reference_session['slurm_job_id']==job and reference_session['expected_hostname']==hostname
        assert reference_session['gpu_uuid'] in uuids and reference_session['frozen_source_identity']==session['frozen_source_identity']
        assert valid_tokens(reference) and strict_reference_record(hf,row['reference_run_sha256'])
        config=reference['config'];assert config['model_id']==MODEL and config['model_revision']==REVISION
        assert config['config_sha256']==CONFIG and config['seed']==20261013 and config['precision']=='BF16'
        case=reference['cases'][0];assert case['batch_size']==1
        prompt=case['prompt_ids'][0];expected=case['trials'][0]['output_ids'][0]
        assert prompt and len(prompt)==case['context_length'] and len(expected)==case['generated_tokens'] and len(expected)>=2
        assert all(type(value) is int and value>=0 for value in prompt+expected)
        current=reference['engine_settings'];assert current['dtype']=='bfloat16'
        assert current.get('tensor_parallel_size',1)==current.get('pipeline_parallel_size',1)==1
        assert len(prompt)+len(expected)<=current['max_model_len']<=32768
        if settings is None:settings=current;versions=reference['versions']
        else:assert current==settings and reference['versions']==versions, 'all supplied references must use identical actor settings/runtime'
        result.append(dict(id=rid,offered_s=row['offered_s'],prompt_token_ids=prompt,expected_output_ids=expected))
        refs.append(dict(id=rid,reference_run=row['reference_run'],reference_run_sha256=row['reference_run_sha256'],HF_reference=row['HF_reference'],HF_reference_sha256=row['HF_reference_sha256']))
    assert len({tuple(row['prompt_token_ids']) for row in result})>=2, 'distinct input controls required before concurrent routing claims'
    return dict(requests=result,engine_settings=settings,versions=versions,component=component,references=refs,
        classification='functional input/certificate checks only; live process/isolation/payload/drain and numerical comparison gates remain external',performance_qualified=False)
