#!/usr/bin/env python3
"""Single-process vLLM decode measured after an experimentally checked prefill barrier."""
import argparse
import atexit
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback
from software_decode_experiments import Sensor, digest, dump


def validate(path):
    data = json.loads((Path(path)/'run.json').read_text())
    assert data['classification'] == 'measured-real-GPU'
    return _validate_common(data)


def validate_instrumented_serving(path):
    """Validate serial correctness without promoting instrumented serving."""
    path = Path(path)
    data = json.loads((path/'run.json').read_text())
    assert data['classification'] == 'measured-real-GPU-instrumented'
    assert data['baseline_comparison_eligible'] is False
    assert data['experimental_scope'].startswith('finite open-loop instrumented policy capture')
    manifest = json.loads((path/'serving_load.json').read_text())
    assert manifest['protocol'] == 'finite_open_loop_policy_v2'
    assert manifest['status'] == 'captured_pending_CPU_and_intrusion_review'
    assert manifest['quantitative_qualified'] is False
    assert type(manifest['pilot']) is bool
    rows = manifest['captures']
    count = 18 if manifest['pilot'] else 39
    assert len(rows) == count
    expected = {(phase, trial, policy)
                for phase, number in [('warmup', 3),
                    ('functional' if manifest['pilot'] else 'judging', 3 if manifest['pilot'] else 10)]
                for trial in range(number)
                for policy in ('whole_separate', 'chunked_separate', 'chunked_mixed')}
    assert {(r['phase'], r['trial'], r['policy']) for r in rows} == expected
    assert all(r['status'] == 'finite_trace_exact_outputs_and_composition_passed' for r in rows)
    for row in rows:
        source = Path(row['path'])
        assert source.resolve().parent == path.resolve(), 'capture outside its own run root'
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row['sha256']
        capture = json.loads(source.read_text())
        assert capture['classification'] == 'measured-real-GPU-instrumented'
        assert capture['clean_serving_qualified'] is False
        assert capture['status'] == row['status']
        assert capture['trace']['sha256'] == row['trace_sha256']
    return _validate_common(data)


def _validate_common(data):
    assert data['status'] == 'complete'
    assert data['engine_client_class'] == 'InprocClient'
    assert data['engine_settings']['async_scheduling'] is False
    assert data['engine_settings']['distributed_executor_backend'] == 'uni'
    assert data['environment']['VLLM_ENABLE_V1_MULTIPROCESSING'] == '0'
    assert data['config']['warmup_trials'] >= 3 and data['config']['trials'] >= 3
    selected={(c['batch_size'],c['context_length'],c['generated_tokens']) for c in data['selected_cases']}
    actual={(c['batch_size'],c['context_length'],c['generated_tokens']) for c in data['cases']}
    assert selected and actual==selected and len(data['cases'])==len(selected), 'selected case identities/count differ'
    for case in data['cases']:
        assert len(case['trials']) == data['config']['trials']
        assert len(case['prompt_ids']) == case['batch_size'] and all(len(row) == case['context_length'] for row in case['prompt_ids'])
        assert case['output_digests_identical'] == (len(set(case['warmup_output_sha256']) | {t['output_sha256'] for t in case['trials']}) == 1)
        assert case['output_digests_identical'], 'warmup/trial greedy output IDs differ'
        assert case['prompt_sha256'] == digest(case['prompt_ids'])
        for trial in case['trials']:
            count, batch = case['generated_tokens'], case['batch_size']
            assert trial['prefill_barrier']['passed'] and trial['prefill_barrier']['request_count'] == batch
            assert all(v == 1 for v in trial['prefill_barrier']['output_token_counts'].values())
            assert all(v == 0 for v in trial['prefill_barrier']['cache_hits'].values())
            assert not any(trial['prefill_barrier']['finished'].values())
            assert trial['decode_iterations'] == count-1
            assert trial['timed_generated_tokens'] == batch*(count-1)
            assert len(trial['output_ids']) == batch and all(len(ids)==count for ids in trial['output_ids'])
            assert trial['output_sha256'] == digest(trial['output_ids'])
            for key in ['cuda_event_ms', 'wall_ms', 'tokens_per_s']:
                assert math.isfinite(trial[key]) and trial[key]>0
            assert math.isclose(trial['tokens_per_s'], batch*(count-1)/(trial['wall_ms']/1000))
            if data['mode'] == 'energy' and trial['telemetry']['joules_per_token'] != 'NA':
                sensor = trial['telemetry']
                assert sensor['window_s'] >= 5 and sensor['counter_j'] > 0
                assert sensor['counter_power_relative_difference'] <= sensor['counter_power_agreement_threshold']
                assert math.isclose(sensor['joules_per_token'], sensor['counter_j']/trial['timed_generated_tokens'])
    return len(data['cases'])


if __name__ == '__main__' and '--validate' in __import__('sys').argv:
    p=argparse.ArgumentParser()
    p.add_argument('--validate',required=True)
    a=p.parse_args()
    try:
        print(f'Validated {validate(a.validate)} controlled vLLM cases')
    except (OSError,ValueError,KeyError,AssertionError) as error:
        p.exit(1,f'INVALID CONTROLLED VLLM: {error}\n')
    raise SystemExit(0)


def selected_raw_score_ids(config):
    """Explicit bounded diagnostics; never change the ordinary sampler."""
    ids = config.get('diagnostic_selected_token_logits')
    if ids is None:
        return None
    assert isinstance(ids, list) and 1 <= len(ids) <= 16
    assert all(type(token) is int and token >= 0 for token in ids)
    assert len(set(ids)) == len(ids)
    assert config.get('diagnostic_logprobs') is None
    assert 'logprobs_mode' not in config.get('engine', {})
    return list(ids)


def selected_raw_score_records(sampling, completed, external):
    ids = sampling.logprob_token_ids
    assert ids and len(set(external)) == len(external)
    rows = []
    for rid in external:
        output = completed[rid].outputs[0]
        assert len(output.logprobs) == len(output.token_ids)
        steps = []
        for token, values in zip(output.token_ids, output.logprobs):
            assert all(wanted in values for wanted in ids) and token in values
            steps.append({str(k): dict(score=float(v.logprob), library_rank=v.rank)
                for k, v in values.items()})
        rows.append(steps)
    return dict(score_semantics='raw_logits', requested_token_ids=list(ids),
        per_request_per_step=rows,
        all_finite=all(math.isfinite(v['score']) for request in rows for step in request for v in step.values()),
        clean_timing_qualified=False)


def run_trial(engine, prompts, sampling, prefix, torch, output_dir, sensor=None,
              profile_capture=False, observer=None, hardware_sampler=None):
    assert not engine.has_unfinished_requests(), 'previous requests not drained'
    external = [f'{prefix}_{i}' for i in range(len(prompts))]
    internal = [engine.add_request(rid, {'prompt_token_ids': ids}, sampling)
                for rid,ids in zip(external,prompts)]
    torch.cuda.nvtx.range_push('prefill')
    first = engine.step()
    torch.cuda.nvtx.range_pop()
    barrier = {'request_count':len(first),
               'output_token_counts':{o.request_id:len(o.outputs[0].token_ids) for o in first},
               'cache_hits':{o.request_id:o.num_cached_tokens for o in first},
               'finished':{o.request_id:o.finished for o in first}}
    barrier['passed'] = (len(first)==len(prompts) and set(barrier['output_token_counts'])==set(external)
                         and all(c==1 for c in barrier['output_token_counts'].values())
                         and all(c==0 for c in barrier['cache_hits'].values())
                         and not any(barrier['finished'].values()))
    if not barrier['passed']:
        dump(output_dir/'prefill_barrier_failure.json', {'requested_ids':external,'internal_ids':internal,'barrier':barrier})
    assert barrier['passed'], 'all-request one-token prefill barrier failed; see prefill_barrier_failure.json'
    torch.cuda.synchronize()
    conditioning=engine._h200_predecode_condition() if hasattr(engine,'_h200_predecode_condition') else None
    if observer:
        observer(prefix,0)
    if profile_capture:
        torch.cuda.profiler.start()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    if sensor:
        sensor.start()
        before=sensor.read()
    completed={}
    iterations=0
    hardware_before = hardware_sampler() if hardware_sampler else None
    selected_full=profile_capture and getattr(engine,'_h200_calibration_full_range',False)
    torch.cuda.nvtx.range_push('calibration_decode_selected' if selected_full else 'decode')
    wall_start_unix_ns=time.time_ns()
    start=time.perf_counter()
    a.record()
    while engine.has_unfinished_requests():
        if profile_capture:
            torch.cuda.nvtx.range_push(f'decode_step_{iterations}')
        outputs=engine.step()
        if profile_capture:
            torch.cuda.nvtx.range_pop()
        iterations+=1
        assert outputs and iterations<=sampling.max_tokens-1, 'empty/extra decode scheduler tick'
        # Full cumulative outputs must contain exactly one additional token per tick.
        assert len(outputs)==len(prompts) and {o.request_id for o in outputs}==set(external)
        assert all(len(o.outputs[0].token_ids)==iterations+1 for o in outputs), 'decode did not progress one token per request'
        for output in outputs:
            if output.finished:
                completed[output.request_id]=output
        if observer and engine.has_unfinished_requests():
            observer(prefix,iterations)
    b.record()
    torch.cuda.synchronize()
    end=time.perf_counter()
    wall_end_unix_ns=time.time_ns()
    hardware_after = hardware_sampler() if hardware_sampler else None
    torch.cuda.nvtx.range_pop()
    if profile_capture:
        # Range profilers can intentionally terminate at ProfilerStop. Preserve
        # the original native output before replay/termination, outside timing.
        native_ids=[list(completed[rid].outputs[0].token_ids) for rid in external]
        dump(output_dir/'profile_interval_output.json',{'output_ids':native_ids,
             'output_sha256':digest(native_ids),'decode_iterations':iterations,
             'timed_generated_tokens':len(prompts)*iterations,'prefix':prefix,
             'prompt_sha256':digest(prompts),'prefill_barrier':barrier,
             'wall_start_unix_ns':wall_start_unix_ns,'wall_end_unix_ns':wall_end_unix_ns,
             'hardware_before':hardware_before,'hardware_after':hardware_after,
             'post_prefill_conditioning':conditioning,
             'full_decode_calibration':selected_full,
             'scope':'native completed decode interval before profiler stop/replay; correctness only'})
        torch.cuda.profiler.stop()
    telemetry=None
    if sensor:
        after=sensor.read()
        telemetry=sensor.finish(start,end,before,after,len(prompts)*(sampling.max_tokens-1),5)
    assert iterations==sampling.max_tokens-1 and set(completed)==set(external)
    ids=[list(completed[rid].outputs[0].token_ids) for rid in external]
    assert all(completed[rid].outputs[0].finish_reason=='length' for rid in external)
    assert all(completed[rid].prompt_token_ids==prompt for rid,prompt in zip(external,prompts))
    result={'prefill_barrier':barrier,'request_ids':external,'internal_request_ids':internal,
            'decode_iterations':iterations,'timed_generated_tokens':len(prompts)*iterations,
            'cuda_event_ms':a.elapsed_time(b),'wall_ms':(end-start)*1000,
            'tokens_per_s':len(prompts)*iterations/(end-start),'output_ids':ids,'output_sha256':digest(ids)}
    result.update(wall_start_unix_ns=wall_start_unix_ns,wall_end_unix_ns=wall_end_unix_ns,
                  hardware_before=hardware_before,hardware_after=hardware_after)
    if telemetry:
        result['telemetry']=telemetry
    if conditioning:result['post_prefill_conditioning']=conditioning
    if getattr(sampling,'logprob_token_ids',None) is not None:
        result['diagnostic_selected_token_logits']=selected_raw_score_records(sampling,completed,external)
    elif getattr(sampling,'logprobs',None) is not None:
        result['diagnostic_logprobs']=[[
            {str(k):{'logprob':float(v.logprob),'rank':v.rank} for k,v in step.items()}
            for step in completed[rid].outputs[0].logprobs] for rid in external]
    return result


def cleanup_owned_engine(engine, output_dir):
    """Release this standalone runner's engine/groups after measurement or failure."""
    import torch.distributed as distributed
    errors=[]
    try:
        # InprocClient -> EngineCore.shutdown also invokes official distributed cleanup.
        engine.engine_core.shutdown()
    except Exception:
        errors.append({'stage':'engine shutdown','traceback':traceback.format_exc()})
    if distributed.is_initialized():
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            errors.append({'stage':'remaining owned process groups','traceback':traceback.format_exc()})
    dump(output_dir/'cleanup.json',{'status':'failed' if errors else 'complete','errors':errors,
                                   'distributed_initialized_after':distributed.is_initialized(),
                                   'scope':'owned standalone in-process engine; outside all measured windows'})


def main(args, *, record_validator=None):
    config=json.loads(Path(args.config).read_text())
    assert config['warmup_trials']>=3 and config['trials']>=3
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',
                      VLLM_ENABLE_V1_MULTIPROCESSING='0')
    if args.external_profiler:
        os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    if args.collect_worker_metadata:
        assert args.external_profiler, 'worker snapshots require a separate instrumented run'
        os.environ['VLLM_ALLOW_INSECURE_SERIALIZATION']='1'
    import pynvml as nvml
    nvml.nvmlInit()
    from gpu_target import select,verify_cuda,describe
    handle,physical=select(nvml,args.gpu_uuid)
    hardware={'uuid':args.gpu_uuid,'physical_nvml_index':physical,'driver':nvml.nvmlSystemGetDriverVersion(),
              'name':nvml.nvmlDeviceGetName(handle),'graphics_processes':[p.pid for p in nvml.nvmlDeviceGetGraphicsRunningProcesses(handle)],
              'preflight_scope':'startup_exclusivity_snapshot; no runtime exclusivity guarantee'}
    import torch
    verify_cuda(torch,args.gpu_uuid)
    hardware.update(describe(nvml,handle,torch))
    import vllm
    from vllm.sampling_params import RequestOutputKind
    from vllm_identity import verify as verify_vllm
    vllm_identity=verify_vllm(vllm)
    path=Path(config['model_path'])
    assert path.is_dir() and path.name==config['model_revision']
    settings={'model':str(path),'dtype':'bfloat16','seed':config['seed'],'generation_config':'vllm',
              'enable_prefix_caching':False,'enable_chunked_prefill':True,'disable_log_stats':False,
              'async_scheduling':False,'distributed_executor_backend':'uni','tensor_parallel_size':1,
              'max_model_len':8192,'max_num_seqs':8,'max_num_batched_tokens':32768,
              'gpu_memory_utilization':0.70,'enforce_eager':False}
    allowed={'max_model_len','max_num_seqs','max_num_batched_tokens','gpu_memory_utilization',
             'enforce_eager','compilation_config'}
    assert set(config.get('engine',{}))<=allowed
    settings.update(config.get('engine',{}))
    selected_score_ids=selected_raw_score_ids(config)
    if selected_score_ids is not None:
        settings['logprobs_mode']='raw_logits'
    data={'status':'running','classification':'measured-real-GPU','mode':args.mode,'config':config,
          'hardware':hardware,'engine_settings':settings,'cases':[],
          'external_instrumentation':args.external_profiler,'baseline_comparison_eligible':not args.external_profiler,
          'versions':{'vllm':vllm.__version__,'torch':torch.__version__,'cuda_runtime':torch.version.cuda},
          'vllm_identity':vllm_identity,
          'environment':{k:os.environ.get(k,'unset') for k in ['CUDA_HOME','CUDA_VISIBLE_DEVICES','VLLM_ENABLE_V1_MULTIPROCESSING','VLLM_WORKER_MULTIPROC_METHOD','TORCHINDUCTOR_COMPILE_THREADS','MAX_JOBS','OMP_NUM_THREADS']},
          'timing_scope':'single-process GPU decode after all-request one-token prefill barrier; first token excluded',
          'cuda_event_scope':'same-process CUDA-event elapsed decode interval including launch gaps; synchronized wall reported separately',
          'backend_policy':'default optimized vLLM graph/attention kernels; actual engine log preserved externally',
          'sampling_policy':{'temperature':0,'repetition_penalty':1.0,'ignore_eos':True,'detokenize':False,'output_kind':'CUMULATIVE'}}
    if selected_score_ids is not None:
        data['baseline_comparison_eligible']=False
        data['diagnostic_scope']='selected-token raw logits; correctness diagnostic only, not ordinary timing'
        data['diagnostic_selected_token_logits']=dict(requested_token_ids=selected_score_ids,score_semantics='raw_logits',clean_timing_qualified=False)
    data['script_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in Path(__file__).resolve().parent.glob('*.py')}
    dump(args.output/'run.json',data)
    assert not torch.distributed.is_initialized(), 'runner requires ownership of newly initialized process groups'
    llm=vllm.LLM(**settings)
    engine=llm.llm_engine
    if selected_score_ids is not None:
        observed_score_mode=engine.vllm_config.model_config.logprobs_mode
        assert observed_score_mode=='raw_logits', 'actual engine score mode differs'
        data['diagnostic_selected_token_logits']['observed_score_mode']=observed_score_mode
    engine._h200_calibration_full_range=config.get('calibration_whole_decode_range',False)
    if config.get('decode_conditioning'):
        from decode_precondition import create
        engine._h200_predecode_condition=create(torch,config['decode_conditioning'])
    cleanup_callback=lambda: cleanup_owned_engine(engine,args.output)
    atexit.register(cleanup_callback)
    data['engine_client_class']=type(engine.engine_core).__name__
    data['executor_class']=type(engine.model_executor).__name__ if hasattr(engine,'model_executor') else 'unavailable'
    assert data['engine_client_class']=='InprocClient' and hasattr(engine,'model_executor'), 'engine not in process'
    observer=None
    if args.external_profiler and settings['enforce_eager']:
        from h200_worker_metadata import install_layer_ranges
        data['profile_layer_ranges']=llm.collective_rpc(install_layer_ranges)[0]
    if args.collect_worker_metadata:
        from h200_worker_metadata import describe_worker,snapshot_worker
        dump(args.output/'worker_metadata.json',llm.collective_rpc(describe_worker)[0])
        snapshots=[]
        def observer(prefix,step):
            snapshots.append({'trial':prefix,'decode_step':step,
                              'worker':llm.collective_rpc(snapshot_worker)[0]})
            dump(args.output/'request_kv_snapshots.json',snapshots)
    props=torch.cuda.get_device_properties(0)
    data['hardware'].update(sm_count=props.multi_processor_count,compute_capability=list(torch.cuda.get_device_capability()))
    count=args.generated_tokens or (1024 if args.mode=='energy' else 64)
    assert 2<=count<=4096
    sampling=vllm.SamplingParams(temperature=0,repetition_penalty=1.0,ignore_eos=True,detokenize=False,
                                 max_tokens=count,seed=config['seed'],output_kind=RequestOutputKind.CUMULATIVE,
                                 logprobs=len(selected_score_ids) if selected_score_ids is not None else config.get('diagnostic_logprobs'),
                                 logprob_token_ids=selected_score_ids)
    if config.get('diagnostic_logprobs'):
        data['baseline_comparison_eligible']=False
        data['diagnostic_scope']='top-token logprobs requested; correctness diagnostic, not ordinary timing'
    pairs=config.get('energy_cases',[[1,1024]]) if args.mode=='energy' else [[b,c] for b in config['batch_sizes'] for c in config['context_lengths']]
    pairs=[[b,c] for b,c in pairs if (args.batch is None or b==args.batch) and (args.context is None or c==args.context)]
    assert pairs,'no selected cases'
    data['selected_cases']=[{'batch_size':batch,'context_length':context,'generated_tokens':count} for batch,context in pairs]
    data['selection_scope']='explicit materialized stage; selected cases are the completion contract'
    data['requested_case_filters']={'batch':args.batch,'context':args.context,'generated_tokens':args.generated_tokens}
    dump(args.output/'run.json',data)
    vocabulary=json.loads((path/'config.json').read_text())['vocab_size']
    workload=None
    if config.get('workload_file'):
        workload_path=Path(__file__).resolve().parents[1]/config['workload_file']
        workload_bytes=workload_path.read_bytes()
        workload=json.loads(workload_bytes)
        assert workload['version']=='representative_text_v1' and len(workload['texts'])>=max(b for b,_ in pairs)
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_fast=True)
        encoded=[tokenizer.encode(text,add_special_tokens=False) for text in workload['texts']]
        data['workload']={'version':workload['version'],'file':config['workload_file'],
                          'file_sha256':hashlib.sha256(workload_bytes).hexdigest(),
                          'tokenizer_revision':config['model_revision'],'add_special_tokens':False,
                          'full_token_lengths':[len(ids) for ids in encoded],
                          'selection':'first B texts, then first C tokens; reject short texts'}
        dump(args.output/'run.json',data)
    for batch,context in pairs:
        assert context+count<=settings['max_model_len'] and batch<=settings['max_num_seqs']
        if workload:
            assert all(len(ids)>=context for ids in encoded[:batch]), 'versioned text shorter than selected context'
            prompts=[ids[:context] for ids in encoded[:batch]]
        else:
            generator=torch.Generator().manual_seed(config['seed'])
            prompts=torch.randint(0,vocabulary,(batch,context),generator=generator).tolist()
        case={'batch_size':batch,'context_length':context,'generated_tokens':count,
              'prompt_ids':prompts,'prompt_sha256':digest(prompts),'trials':[],
              'workload_version':workload['version'] if workload else 'seeded_synthetic_uniform_ids',
              'hardware_before':describe(nvml,handle,torch),'warmup_output_ids':[]}
        data['cases'].append(case)
        dump(args.output/'run.json',data)
        warmup=[]
        for trial in range(config['warmup_trials']):
            reference=run_trial(engine,prompts,sampling,f'B{batch}C{context}_warmup{trial}',torch,args.output)
            warmup.append(reference['output_sha256'])
            case['warmup_output_ids'].append(reference['output_ids'])
            if selected_score_ids is not None:
                case.setdefault('warmup_selected_token_logits',[]).append(reference['diagnostic_selected_token_logits'])
            if config.get('decode_conditioning'):
                case.setdefault('warmup_conditioning_receipts',[]).append(reference.get('post_prefill_conditioning'))
            case['warmup_output_sha256']=list(warmup)
            dump(args.output/'run.json',data)
        if args.collect_worker_metadata:
            from h200_worker_metadata import install_attention_observer,read_attention_observer
            data['observed_attention_modules']=llm.collective_rpc(install_attention_observer)[0]
        for trial in range(config['trials']):
            sensor=Sensor(nvml,handle,0.02) if args.mode=='energy' else None
            case['trials'].append(run_trial(engine,prompts,sampling,f'B{batch}C{context}_measured{trial}',torch,args.output,sensor,
                                           profile_capture=args.external_profiler and trial==0,observer=observer if trial==0 else None,
                                           hardware_sampler=lambda:describe(nvml,handle,torch)))
            dump(args.output/'run.json',data)
            if args.collect_worker_metadata and trial==0:
                dump(args.output/'attention_observations.json',llm.collective_rpc(read_attention_observer)[0])
        case['warmup_output_sha256']=warmup
        case['output_digests_identical']=len(set(warmup)|{t['output_sha256'] for t in case['trials']})==1
        case['determinism_note']='identical output tokens' if case['output_digests_identical'] else 'output token differences preserved; numerical equivalence requires follow-up'
        case['hardware_after']=describe(nvml,handle,torch)
        dump(args.output/'run.json',data)
        assert case['output_digests_identical'], 'same-shape greedy outputs differ across warmups/trials'
        print(f'controlled vLLM B={batch} C={context}: {[round(t["wall_ms"],2) for t in case["trials"]]} ms',flush=True)
    data['status']='complete'
    dump(args.output/'run.json',data)
    validator = validate if record_validator is None else record_validator
    print(f'Validated {validator(args.output)} controlled vLLM cases',flush=True)
    cleanup_callback()
    atexit.unregister(cleanup_callback)
    nvml.nvmlShutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--mode',choices=['timing','energy'],required=True)
    p.add_argument('--external-profiler',action='store_true',help='exclude all process timings from ordinary baseline comparison')
    p.add_argument('--collect-worker-metadata',action='store_true',help='instrumented-only request/page and backend snapshots')
    p.add_argument('--batch',type=int)
    p.add_argument('--context',type=int)
    p.add_argument('--generated-tokens',type=int,help='default64 timing,1024 energy; explicit longer energy window if needed')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        main(args)
    except Exception as error:
        if (args.output/'run.json').exists():
            data=json.loads((args.output/'run.json').read_text())
            data['status']='failed'
            dump(args.output/'run.json',data)
        dump(args.output/'failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()})
        raise
