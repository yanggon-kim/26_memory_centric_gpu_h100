"""Unactivated stock full-model phase-matching pilot; all timing instrumented."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

PROTOCOL='stock_model_prefill_clock_v1'


def source_reference(reference,certificate,reference_sha,gpu_uuid,config):
    from h200_priority_campaign import valid_tokens,strict_reference_record
    assert valid_tokens(reference) and strict_reference_record(certificate,reference_sha)
    assert reference['hardware']['uuid']==gpu_uuid
    assert certificate['gpu_uuid']==gpu_uuid
    assert len(reference['cases'])==1
    case=reference['cases'][0]
    assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,16384,64)
    assert reference['config']['seed']==config['seed']==20261013
    for key in ('model_id','model_revision','precision'):
        assert reference['config'][key]==config[key]
    assert reference['config']['model_id']=='Qwen/Qwen2.5-32B-Instruct'
    assert reference['config']['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
    assert reference['config']['precision']=='BF16'
    assert not reference['config'].get('decode_conditioning') and not config.get('decode_conditioning')
    assert config['batch_sizes']==[1] and config['context_lengths']==[16384]
    assert config['warmup_trials']==3 and config['trials']==3
    assert config['engine']==reference['config']['engine']
    assert len(case['prompt_ids'])==1 and len(case['prompt_ids'][0])==16384
    assert all(len(t['output_ids'])==1 and len(t['output_ids'][0])==64 for t in case['trials'])
    return case


def conditioned_trial(original,engine,prompts,sampling,prefix,torch,output_dir,*,
                      expected_prompt,expected_output,settings,hardware_sampler,
                      prime_fn,target_fn,records):
    assert prompts==[expected_prompt] and len(expected_output)==64
    raw=[]
    record=dict(prefix=prefix,status='conditioning_started',raw_conditioning=raw)
    records.append(record)
    try:
        receipt=prime_fn(engine,sampling,prompts[0],expected_output[0],prefix+'_phase_prime',
            torch.cuda.synchronize,hardware_sampler,effective_settings=settings,role='stock',observe=raw.append)
        receipt_return=time.time_ns()
        result=target_fn(original,engine,prompts,sampling,prefix,torch,output_dir,16384,True,capture=False)
        assert result['output_ids']==[expected_output], 'target full64 differs from fresh dual-HF reference'
        prefill=result['prefill_and_first_token']
        assert receipt['completed_unix_ns']<=receipt_return<=prefill['submit_start_unix_ns']
        result['model_prequeue_conditioning']=receipt
        result['model_phase_protocol']=PROTOCOL
        record.update(status='complete',conditioning=receipt,
            conditioning_return_unix_ns=receipt_return,
            conditioning_to_target_submit_ns=prefill['submit_start_unix_ns']-receipt['completed_unix_ns'],
            result=copy.deepcopy(result))
        return result
    except BaseException as error:
        record.update(status='failed_or_partial',error=repr(error),traceback=traceback.format_exc())
        raise


def main(args):
    from h200_priority_campaign import load,sha,write
    import controlled_vllm_experiments as baseline
    from h200_prefill_resident import prefill_trial
    from model_prefill_condition import prime
    cfg=load(args.config);reference=load(args.reference_run)
    case=source_reference(reference,load(args.strict_reference),sha(Path(args.reference_run)),args.gpu_uuid,cfg)
    assert args.mode=='timing' and args.generated_tokens==64
    assert not args.external_profiler and not args.collect_worker_metadata
    assert args.acquisition in (0,1,2)
    os.environ['H200_PREFILL_UUID']=args.gpu_uuid
    records=[]
    ledger=dict(status='running',protocol=PROTOCOL,acquisition=args.acquisition,
        reference_run=str(Path(args.reference_run).resolve()),reference_run_sha256=sha(Path(args.reference_run)),
        strict_reference=str(Path(args.strict_reference).resolve()),strict_reference_sha256=sha(Path(args.strict_reference)),
        records=records,classification='instrumented full-model conditioning pilot',
        producer_timing_qualified=False,serving_qualified=False,primary_J_per_token=None,
        source_sha256={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('model_prefill_condition.py'))},
        scope='Stock only. One separate whole16384-token/one-token request before each full64 target. Cache/thermal history conditioned; no ordinary producer/HTTP/SLO result. Fresh full64 dynamic/StaticCache reference and unchanged5% clock/isolation gates remain mandatory.')
    write(args.output/'model_prefill_clock.json',ledger)
    original=baseline.run_trial
    def trial(engine,prompts,sampling,prefix,torch,output_dir,*pos,**kw):
        assert not pos or all(v is None for v in pos)
        assert not kw.get('profile_capture') and kw.get('observer') is None
        import pynvml as nv
        from gpu_target import describe
        handle=nv.nvmlDeviceGetHandleByUUID(args.gpu_uuid)
        actual=load(args.output/'run.json')
        assert actual['versions']==reference['versions']
        assert actual['engine_settings']==reference['engine_settings']
        try:
            return conditioned_trial(original,engine,prompts,sampling,prefix,torch,output_dir,
                expected_prompt=case['prompt_ids'][0],expected_output=case['trials'][0]['output_ids'][0],
                settings=actual['engine_settings'],hardware_sampler=lambda:describe(nv,handle,torch),
                prime_fn=prime,target_fn=prefill_trial,records=records)
        finally: write(args.output/'model_prefill_clock.json',ledger)
    baseline.run_trial=trial
    try:
        baseline.main(args)
        assert len(records)==6 and all(r['status']=='complete' for r in records)
        data=load(args.output/'run.json')
        data.update(classification='measured-real-GPU-instrumented',baseline_comparison_eligible=False,
                    model_phase_protocol=PROTOCOL,producer_timing_qualified=False,serving_qualified=False)
        write(args.output/'run.json',data)
        ledger['status']='full_model_phase_pilot_captured_pending_independent_review'
    except BaseException as error:
        ledger.update(status='failed_or_partial',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        baseline.run_trial=original
        write(args.output/'model_prefill_clock.json',ledger)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','gpu-uuid','reference-run','strict-reference'):p.add_argument('--'+name,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--acquisition',type=int,required=True)
    p.add_argument('--mode',choices=['timing'],default='timing');p.add_argument('--generated-tokens',type=int,default=64)
    p.add_argument('--external-profiler',action='store_true');p.add_argument('--collect-worker-metadata',action='store_true')
    p.add_argument('--batch',type=int);p.add_argument('--context',type=int)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);main(a)
