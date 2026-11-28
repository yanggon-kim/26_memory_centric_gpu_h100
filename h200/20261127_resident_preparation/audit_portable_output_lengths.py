"""CPU-only reproduction of portable-input lengths versus capture limits."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from h200_portable_serving_trace import make_trace,validate,generator


def audit():
    rows=[]
    for workload in sorted(generator()['WORKLOADS']):
        for seed in (101,102):
            trace=make_trace(workload,'poisson',1.,30,seed,'development')
            validate(trace)
            requests=trace['requests']
            rows.append({'workload':workload,'seed':seed,'split':'development',
                'arrival':'poisson','rate':1.,'requests':30,
                'trace_sha256':trace['sha256'],'AMD_trace_sha256':trace['AMD_trace_sha256'],
                'content_sha256':trace['content_sha256'],
                'max_output_tokens':max(q['max_tokens'] for q in requests),
                'min_output_tokens':min(q['max_tokens'] for q in requests),
                'exceeds_original_4096_cap':[{'request_id':q['id'],'prompt_tokens':len(q['prompt_ids']),
                    'output_tokens':q['max_tokens']} for q in requests if q['max_tokens']>4096],
                'exceeds_proposed_5120_cap':sum(q['max_tokens']>5120 for q in requests),
                'exceeds_model_positions':sum(len(q['prompt_ids'])+q['max_tokens']>32768 for q in requests)})
    scripts=Path(__file__).resolve().parents[2]/'scripts'
    return {'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'classification':'CPU-only deterministic input/capture-compatibility audit; no GPU measurements',
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_sha256':{name:hashlib.sha256((scripts/name).read_bytes()).hexdigest() for name in
            ('h200_amd_trace_source.py','h200_portable_serving_trace.py','controlled_vllm_experiments.py','hf_full_reference.py')},
        'rows':rows,'rates_are_capacity_claims':False,'GPU_execution':False,
        'scope':'Development seed inputs only; request generation preserved exactly. A larger output limit requires versioned integration and actual full-length source/default dynamic/unchanged StaticCache gates. No token shortening, model support or successful long-output execution is established.'}


if __name__=='__main__':
    path=Path(sys.argv[1]);value=audit()
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps({'trace_count':len(value['rows']),'affected':[{'workload':r['workload'],'seed':r['seed'],
        'requests_above4096':len(r['exceeds_original_4096_cap']),'max_output':r['max_output_tokens']} for r in value['rows'] if r['exceeds_original_4096_cap']]}))
