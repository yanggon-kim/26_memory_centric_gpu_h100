"""Independent compiler-export and request/tick proof; no semantic timing claim."""
import argparse
import json
from pathlib import Path
import sqlite3
from physical_common import HERE, NUM, begin, finish, load, sha, process


def ticks_match(rows, expected):
    prefixes=[f'B1C1024_{phase}{i}' for phase in ('warmup','measured') for i in range(3)]
    assert len(rows)==384 and len(expected)==1 and len(expected[0])==64
    for index,row in enumerate(rows):
        prefix=prefixes[index//64];tick=index%64
        assert row['prefix']==prefix and row['tick']==tick
        assert row['phase']==('prefill' if tick==0 else 'decode')
        assert row['range']==f'compiler_origin:{prefix}:tick{tick}'
        assert row['request_ids']==[prefix+'_0'] and row['output_ids']==[expected[0][:tick+1]]
        assert type(row['started_unix_ns']) is int and row['started_unix_ns']<=row['finished_unix_ns']
    return True


def artifacts_match(output, metadata):
    artifacts=metadata['artifacts'];assert artifacts['complete_export'] is True
    assert artifacts['limits']==dict(files=10000,text_bytes=256*1024**2)
    assert artifacts['nonempty_mapping_exported'] is True
    copied=0;maps=[]
    for row in artifacts['rows']:
        assert row['disposition'] in ('copied','binary_not_copied_no_tensor_export')
        if row['disposition']!='copied':continue
        path=output/'compiler_artifacts'/row['preserved']
        assert path.resolve().is_relative_to((output/'compiler_artifacts').resolve())
        assert path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
        copied+=row['bytes']
        if path.name=='inductor_provenance_tracking_node_mappings.json':
            value=load(path)
            maps.append(dict(path=row['preserved'],keys=sorted(value),
                nonempty_fields=[k for k,v in value.items() if k!='version' and bool(v)]))
    assert copied==artifacts['copied_bytes']<=256*1024**2 and len(artifacts['rows'])<=10000
    assert maps==artifacts['mapping_files'] and any(m['nonempty_fields'] for m in maps)
    return dict(copied_bytes=copied,mapping_files=maps,semantic_associations_verified=False)


def review(root):
    ctx=begin(root,'compiler_origin');root=ctx['root'];session=ctx['session']
    from h200_priority_campaign import valid_tokens,strict_reference_record
    from h200_compiler_artifacts import compilation_settings,actual_settings
    from controlled_vllm_experiments import validate
    from h200_connector_timeline import read
    from h200_scope_index import ScopeIndex
    api_proc,api_proof=process(ctx,'compiler_config_api',None,
        [session['python'],Path(session['frozen_source_root'])/'scripts/h200_compiler_config_probe.py',
         '--output',root/'results/compiler_config_api.json'],gpu=False)
    api=load(root/'results/compiler_config_api.json')
    assert api['status']=='CPU_inductor_config_accepted_no_compilation_or_GPU'
    assert api['GPU_execution'] is False and api['CUDA_initialized_before_or_after'] is False
    assert api['settings_restored'] and api['source_sha256']==ctx['files']['scripts/h200_compiler_config_probe.py']
    expected=None;executions=[];native=None
    for label in ('compiler_origin_native','compiler_origin_nsys'):
        output=root/'runs'/label;data=load(output/'run.json');assert validate(output)==1
        assert valid_tokens(data,expected)
        expected=data['cases'][0]['trials'][0]['output_ids']
        if native is None:native=data
        assert data['hardware']['uuid']==session['gpu_uuid']
        assert data['versions']==dict(torch='2.11.0+cu130',vllm='0.22.1',cuda_runtime='13.0')
        cfg=data['config'];assert cfg['model_id']=='Qwen/Qwen2.5-32B-Instruct'
        assert cfg['model_revision']=='5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd'
        assert cfg['precision']=='BF16' and cfg['seed']==20261013
        assert cfg['warmup_trials']==cfg['trials']==3 and cfg['batch_sizes']==[1] and cfg['context_lengths']==[1024]
        assert data['classification']=='measured-real-GPU-instrumented' and data['baseline_comparison_eligible'] is False
        meta=load(output/'compiler_origin.json')
        assert meta['status']=='compiler_artifacts_captured_pending_origin_and_launch_review'
        assert meta['protocol']=='optimized_compiler_origin_pilot_v1'
        assert meta['compile_cache_policy']['VLLM_DISABLE_COMPILE_CACHE']=='1'
        assert meta['compile_cache_policy']['VLLM_USE_AOT_COMPILE']=='1'
        assert meta['source_identity']==NUM and meta['gpu_uuid']==session['gpu_uuid']
        assert meta['source_sha256']==ctx['files']['scripts/h200_compiler_provenance_pilot.py']
        assert meta['budget_guard_stopped'] and not meta['budget_errors']
        assert meta['semantic_associations_verified'] is False and meta['clean_timing_qualified'] is False
        work=Path(session['workspace'])/('compiler_origin_'+label)
        requested=compilation_settings(work/'debug',work/'vllm_cache')
        assert cfg['engine']['compilation_config']==meta['requested_compilation']==requested
        assert actual_settings(meta['actual_compilation'],requested) and meta['actual_compilation']['mode']==3
        assert ticks_match(meta['ticks'],expected)
        artifact_proof=artifacts_match(output,meta)
        proc=load(root/'results/processes'/(label+'.json'))
        config_path=Path(proc['command'][proc['command'].index('--config')+1])
        base_cfg=load(config_path);original_cfg=dict(cfg,engine=dict(cfg['engine']))
        original_cfg['engine'].pop('compilation_config');assert original_cfg==base_cfg
        command=[session['python'],Path(session['frozen_source_root'])/'scripts/h200_compiler_provenance_pilot.py',
            '--config',config_path,'--gpu-uuid',session['gpu_uuid'],'--output',output]
        if label.endswith('_nsys'):
            command=[Path(session['cuda_home'])/'bin/nsys','profile','--sample=none','--cpuctxsw=none',
                '--trace=cuda,nvtx','--cuda-graph-trace=node','--capture-range=cudaProfilerApi',
                '--capture-range-end=stop','--output='+str(root/'profiles/compiler_origin_nsys')]+command+['--external-profiler']
        proc,proof=process(ctx,label,'h200_compiler_provenance_pilot.py',command)
        samples=[json.loads(line) for line in Path(proc['monitor']['source']).read_text().splitlines()]
        assert any(meta['actor_pid'] in row['pids'] for row in samples)
        executions.append(dict(label=label,source_sha256=sha(output/'run.json'),process_proof=proof,
            artifact_proof=artifact_proof,actor_pid=meta['actor_pid'],tick_records=len(meta['ticks'])))
    hf=root/'results/compiler_origin_native_hf.json';certificate=load(hf)
    assert strict_reference_record(certificate,sha(root/'runs/compiler_origin_native/run.json'))
    assert certificate['gpu_uuid']==session['gpu_uuid']
    assert all(len(arm[kind])==3 for arm in (certificate,certificate['static_cache_gate']) for kind in ('warmups','trials'))
    hf_proc,hf_proof=process(ctx,'compiler_origin_native_hf','hf_full_reference.py',
        [session['python'],Path(session['frozen_source_root'])/'scripts/hf_full_reference.py',
         '--source-run',root/'runs/compiler_origin_native/run.json','--gpu-uuid',session['gpu_uuid'],'--output',hf])
    assert certificate['static_cache_gate']['adapter_sha256']==hf_proc['script_sha256']['software_decode_experiments.py']
    output=root/'runs/compiler_origin_nsys';selected=load(output/'selected_full64.json')
    assert selected['actor_pid']==executions[-1]['actor_pid'] and selected['synchronized_after_every_tick'] is True
    assert selected['prefix']=='B1C1024_measured0' and selected['request_range']=='compiler_origin_request/B1C1024_measured0'
    assert selected['output_ids']==expected
    assert selected['ticks']==load(output/'compiler_origin.json')['ticks'][3*64:4*64]
    report=root/'profiles/compiler_origin_nsys.nsys-rep';dbpath=report.with_suffix('.sqlite')
    _,export_proof=process(ctx,'compiler_origin_nsys_export',None,
        [Path(session['cuda_home'])/'bin/nsys','export','--type=sqlite','--output='+str(dbpath),report],gpu=False)
    timeline=read(dbpath,selected['actor_pid'],selected['request_range'])
    assert timeline['selected_launch_correlated_kernel_records']>0
    db=sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    try:
        strings={r['id']:r['value'] for r in db.execute('select id,value from StringIds')}
        ranges=[];labels={t['range'] for t in selected['ticks']}
        for raw in db.execute('select * from NVTX_EVENTS'):
            row=dict(raw);label=row.get('text') or strings.get(row.get('textId'))
            if label not in labels:continue
            assert row['end'] is not None and row['end']>=row['start']
            row['label']=label;ranges.append(row)
        assert len(ranges)==64 and {r['label'] for r in ranges}==labels
        index=ScopeIndex(ranges);linked=[];unmatched=[]
        for kernel in timeline['selected_kernels']:
            scopes=index.containing(kernel['launch_API'])
            if len(scopes)==1:linked.append(dict(kernel_rowid=kernel['event_rowid'],tick_range=scopes[0]['label']))
            else:unmatched.append(kernel['event_rowid'])
    finally:db.close()
    result=dict(status='compiler_origin_exports_and_synchronized_ticks_independently_verified',
        executions=executions,CPU_preflight=api_proof,strict_HF=hf_proof,SQLite_export=export_proof,
        timeline=timeline,launch_to_tick=linked,unmatched_tick_kernel_rowids=unmatched,
        semantic_associations_verified=False,generated_external_origin_associations_verified=False,
        ordinary_latency=None,bandwidth_GB_s=None,primary_J_per_token=None,
        scope='Full64exact-output compiler maps and synchronized request/tick launch coverage only. Origin-to-kernel/semantic categories, fused/unmatched work and independent intrusion calibration remain unresolved. One acquisition, no clean timing or producer/serving qualification.')
    result=finish(ctx,result);result['reviewer_sha256'][str(Path(__file__))]=sha(Path(__file__))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert args.output.resolve().is_relative_to(HERE/'results')
    result=review(args.root)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(result['status'])
