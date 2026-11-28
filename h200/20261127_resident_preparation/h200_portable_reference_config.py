"""CPU-only full portable-request config construction, without GPU launch.

Prospective: canonical input integration must be promoted at a terminal boundary
before this config can be executed. Full independent references remain required.
"""
import copy
import hashlib
import json
from pathlib import Path
from h200_portable_prompt_contract import portable_prompts
from h200_portable_serving_trace import validate


def build(template,trace_path,request_id):
    path=Path(trace_path).resolve();raw=path.read_bytes();trace=json.loads(raw);validate(trace)
    selected=[q for q in trace['requests'] if q['id']==request_id]
    assert len(selected)==1, 'exactly one original offered request required'
    request=selected[0];context=len(request['prompt_ids']);count=request['max_tokens']
    assert 2<=count<=5120 and context+count<=trace['model']['max_positions']
    assert template['precision']=='BF16' and template['seed']==20261013
    assert (template['model_id'],template['model_revision'])==(trace['model']['id'],trace['model']['revision'])
    assert not template.get('workload_file') and not template.get('decode_conditioning')
    assert template.get('engine',{}).get('enforce_eager',False) is False, 'optimized full-device source required'
    assert not template.get('engine',{}).get('compilation_config'), 'no inherited eager compilation override'
    config=copy.deepcopy(template)
    # This historical field hashes the old template, not the new materialized config.
    config.pop('config_sha256',None)
    config.update(batch_sizes=[1],context_lengths=[context],generated_tokens=count,
        maximum_cache_length=context+count,warmup_trials=3,trials=3,
        stage='portable_full_reference_only',portable_trace_file=str(path),
        portable_trace_file_sha256=hashlib.sha256(raw).hexdigest(),portable_request_id=request_id)
    config['engine'].update(max_model_len=context+count,max_num_seqs=1,
        max_num_batched_tokens=max(8192,context),enforce_eager=False)
    prompts,selection=portable_prompts(config,1,context,count)
    assert prompts==[request['prompt_ids']]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==config['portable_trace_file_sha256']
    return config,{'classification':'CPU-only exact reference-input configuration; no capture or correctness evidence',
        'selection':selection,'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_generated_tokens_argument':str(count),'full_prompt_tokens':context,'full_output_tokens':count,
        'source_warmups':3,'source_trials':3,'HF_warmups_per_route':3,'HF_trials_per_route':3,
        'GPU_execution':False,'reference_qualified':False,
        'remaining':'Promote reviewed full-input integration at a terminal boundary; fresh allocated UUID/source/ownership gates and bounded actual source/default dynamic/unchanged StaticCache captures, then read_reference provenance review. No timing or portable serving acceptance from this config.'}
