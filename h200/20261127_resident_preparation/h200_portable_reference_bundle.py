"""CPU-only binding of sealed offered requests to full-output references.

No GPU execution or serving acceptance. This prospective adapter is outside the
current frozen numerical tree. Every original offered request remains required.
"""
import hashlib
import json
from pathlib import Path

from h200_portable_reference_plan import plan, digest
from h200_full_reference_contract import read_reference


def bundle(trace_path, references):
    trace_path=Path(trace_path).resolve()
    raw=trace_path.read_bytes()
    trace=json.loads(raw)
    work=plan([trace_path])
    expected_keys={row['input_contract_sha256'] for row in work['items']}
    assert type(references) is list
    keys=[row['input_contract_sha256'] for row in references]
    assert len(keys)==len(set(keys)), 'duplicate reference input contract'
    assert set(keys)==expected_keys, 'missing or unoffered reference input contract'
    indexed={row['input_contract_sha256']:row for row in references}
    checked=[];outputs={};source_identity=None;versions=None
    for item in work['items']:
        key=item['input_contract_sha256'];entry=indexed[key]
        review=read_reference(item['contract'],entry['source_run'],entry['source_sha256'],
            entry['strict_HF_reference'],entry['strict_HF_sha256'])
        assert review['input_contract_sha256']==key
        # Each read independently rechecks complete source/default HF/unchanged
        # StaticCache outputs and original supervised process/member hashes.
        # Mixed numerical source/runtime bundles cannot silently share a label.
        if source_identity is None:
            source_identity=review['source_identity'];versions=review['source_versions']
        assert review['source_identity']==source_identity, 'mixed numerical source identities'
        assert review['source_versions']==versions, 'mixed source runtimes'
        result=review['expected_output_ids']
        assert type(result) is list and len(result)==item['contract']['max_tokens']
        assert all(type(t) is int and 0<=t<trace['model']['vocab_size'] for t in result)
        for occurrence in item['occurrences']:
            rid=occurrence['request_id']
            assert rid not in outputs
            outputs[rid]=list(result)
        checked.append({'input_contract_sha256':key,'review':review,
            'review_sha256':digest(review)})
    assert set(outputs)=={q['id'] for q in trace['requests']}
    assert hashlib.sha256(trace_path.read_bytes()).hexdigest()==hashlib.sha256(raw).hexdigest(), 'trace changed during reference review'
    result={'version':'H200_portable_full_reference_bundle_v1',
        'classification':'Read-only full-output/input binding; no serving or performance qualification',
        'trace':str(trace_path),'trace_file_sha256':hashlib.sha256(raw).hexdigest(),
        'trace_sha256':trace['sha256'],'AMD_trace_sha256':trace['AMD_trace_sha256'],
        'split':trace['split'],'offered_requests':len(trace['requests']),
        'warmup_requests':trace['warmup_requests'],'references':checked,
        'expected_outputs':outputs,'source_identity':source_identity,
        'source_versions':versions,'GPU_execution':False,
        'serving_qualified':False,'performance_qualified':False,
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'All original full requests including warmups are bound to recomputed strict full-output certificates. Future owned GPU controller must verify current model/runtime/source/settings, scheduler and exact reference inputs; no timing reuse, capacity or clean GPU latency is established.'}
    result['sha256']=digest(result)
    return result
