"""Independent16Kwhole/chunk1024physical totals; no latency/BW join."""
import argparse
import json
from pathlib import Path
from read_common import HERE,NUM,begin,finish,load,sha,process,reference,seal
from read_startup import barrier,unix_ns

CONDITIONS=('whole','chunk1024')
PROTOCOL='resident_prefill_budget_selected_v1'

def complete_pairs(rows):
    assert all(type(r['acquisition']) is int and r['acquisition'] in range(3) and r['condition'] in CONDITIONS for r in rows)
    pairs=[(r['acquisition'],r['condition']) for r in rows]
    assert len(pairs)==len(set(pairs))
    return set(pairs)=={(a,c) for a in range(3) for c in CONDITIONS}

def selected_command(process_row,row,session,root,label):
    assert row['capture_history_protocol']==PROTOCOL and row['selected_condition_only'] is True
    assert row['condition'] in CONDITIONS and type(row['acquisition']) is int and row['acquisition'] in range(3)
    scripts=Path(session['frozen_source_root'])/'scripts';condition=row['condition']
    cfg=process_row['command'][process_row['command'].index('--config')+1]
    assert Path(cfg).parent==root/'configs'
    command=[Path(session['cuda_home'])/'bin/ncu','--replay-mode','app-range','--clock-control','none',
        '--cache-control','none','--nvtx','--nvtx-include','prefill_selected/',
        '--metrics','dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum',
        '--export',root/'profiles'/(label+'.ncu-rep'),session['python'],scripts/'h200_startup_diagnostic.py','--entry','h200_prefill_budget_replay.py','--',
        '--config',cfg,'--gpu-uuid',session['gpu_uuid'],'--output',root/'runs'/label,
        '--acquisition',str(row['acquisition']),'--profile-condition',condition,'--external-profiler','--selected-condition-only']
    assert process_row['command']==list(map(str,command))
    return cfg

def review(root):
    ctx=begin(root,'prefill_budget');root=ctx['root'];session=ctx['session']
    from h200_priority_campaign import valid_tokens
    from h200_prefill_budget_replay_review import qualify
    from h200_review_functional_pilots import prefix_coverage
    from h200_ncu_read import parse_csv,resolve_report
    prefix='P4a_prefill_c16384'
    anchor,ref=reference(ctx,prefix+'_smoke','h200_prefill_budget_resident.py')
    case=anchor['cases'][0]
    assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,16384,64)
    assert anchor['engine_settings']['enforce_eager'] is False and not anchor['engine_settings']['enable_prefix_caching']
    smoke=load(Path(ref['source']).parent/'prefill_resident.json')
    assert smoke['status']=='complete' and smoke['protocol']=='resident_prefill_budget_v1'
    assert smoke['selected_condition_only'] is False and set(smoke['conditions'])==set(CONDITIONS)
    for condition,arm in smoke['conditions'].items():
        assert arm['status']=='complete' and len(arm['warmups'])==len(arm['trials'])==3
        assert arm['budget']==(16384 if condition=='whole' else 1024) and arm['whole']==(condition=='whole')
        for trial in arm['warmups']+arm['trials']:
            assert trial['output_ids']==case['trials'][0]['output_ids'] and trial['decode_iterations']==63 and trial['prefill_barrier']['passed']
            assert prefix_coverage(trial['prefill_and_first_token'],16384)
    recorded=load(root/'results/prefill_traffic.json');rows=recorded['records']
    complete=complete_pairs(rows);results=[];PIDs=[]
    # A positive physical review must establish the declared serialization,
    # including the sibling model case's strict sealed inputs.
    model_pipeline=ctx['parent'].with_name(ctx['parent'].name+'_model_clock')
    model_archive,model_inputs=seal(model_pipeline)
    ctx['archives'].append(model_archive);ctx['input_sha256'].update(model_inputs)
    model_root=model_pipeline/'model_phase'
    release_path=model_root/'results/model_startup_release.json'
    release=load(release_path);wait=load(root/'results/profiler_startup_barrier.json')
    assert Path(wait['release_path']).resolve()==release_path and wait['release_sha256']==sha(release_path)
    model_rows=[load(p) for p in sorted((model_root/'results/processes').glob('*.json')) if load(p).get('pid')]
    for item in model_rows:
        assert item['status'] in ('complete','failed','timeout','rejected') and item['source_freeze_identity']==NUM
    capture_rows=[load(root/'results/processes'/(prefix+'_a'+str(r['acquisition'])+'_'+r['condition']+'.json')) for r in rows]
    assert capture_rows
    first=min(capture_rows,key=lambda r:unix_ns(r['started_utc']))
    assert barrier(wait,release,first,model_rows,ctx['admission']['uuid_roles'])
    for row in rows:
        assert row['status']=='physical_capture_passed_pending_external_review'
        assert row['gpu_uuid']==session['gpu_uuid'] and row['source_identity']==NUM
        acquisition,condition=row['acquisition'],row['condition'];label=prefix+'_a'+str(acquisition)+'_'+condition
        output=root/'runs'/label
        proc=load(root/'results/processes'/(label+'.json'))
        cfg=selected_command(proc,row,session,root,label);assert load(cfg)==anchor['config']
        proc,proof=process(ctx,label,'h200_prefill_budget_replay.py',proc['command'])
        assert row['producer']==proc
        report=resolve_report(root/'profiles'/(label+'.ncu-rep'))
        assert Path(row['report'])==report and sha(report)==row['report_sha256']
        import_command=[Path(session['cuda_home'])/'bin/ncu','--import',report,'--page','raw','--print-units','base','--csv']
        imported,import_proof=process(ctx,label+'_import',None,import_command,gpu=False)
        values=parse_csv((root/'logs'/(label+'_import.log')).read_text(),include_l2=True)
        assert values==row['ranges'] and len(values)==1
        for metrics in values.values():
            assert metrics['dram__bytes_read.sum']>0 and metrics['dram__bytes_write.sum']>=0
            assert metrics['lts__t_bytes.sum']>0 and metrics['gpu__time_duration.sum']>0
        replay=qualify(output,anchor,condition,session['gpu_uuid']);assert replay==row['replays'] and replay['passed']
        for replay_proof in replay['passes']:
            native=load(replay_proof['native']);manifest=load(replay_proof['manifest'])
            assert native['versions']==anchor['versions'] and valid_tokens(native,case['trials'][0]['output_ids'])
            assert native['prefill_protocol']['version']==PROTOCOL
            arm=manifest['conditions'][condition]
            for trial in arm['warmups']+arm['trials']:
                p=trial['prefill_and_first_token'];assert prefix_coverage(p,16384)
                assert p['token_budget']==(16384 if condition=='whole' else 1024) and p['whole']==(condition=='whole')
                assert trial['output_ids']==case['trials'][0]['output_ids'] and trial['decode_iterations']==63
        samples=[json.loads(line) for line in Path(proc['monitor']['source']).read_text().splitlines()]
        clocks={k:dict(minimum=min(s[k] for s in samples),maximum=max(s[k] for s in samples)) for k in ('sm_clock_mhz','memory_clock_mhz')}
        PIDs.append(proc['pid'])
        results.append(dict(acquisition=acquisition,condition=condition,ranges=values,replays=replay,
            process_provenance=proof,import_provenance=import_proof,raw_process_clocks=clocks,
            ordinary_latency=None,bandwidth_GB_s=None,primary_J_per_token=None))
    assert len(PIDs)==len(set(PIDs)) and recorded['physical_comparison_complete']==complete
    result=dict(status='physical_prefill_records_independently_reproduced',context=16384,results=results,
        complete_physical_prefill_totals_reproduced=complete,strict_reference=ref,conditions=list(CONDITIONS),
        capture_history_protocol=PROTOCOL,
        serialized_startup_verified=True,
        scope='Instrumented startup-diagnostic cohort: complete16Kinput-prefill plus first selected token physical DRAM/L2 totals. Serialization requires supplemental startup audit. Three independent acquisitions/arm for complete comparison; app replay passes are not acquisitions. Distinctwhole/chunk1024selected history, with all clocks retained. No ordinaryTTFT, cleanlatency, achieved/causalBW, sustainablegoodput or primaryenergy. No crossUUID/source/history pooling.')
    return finish(ctx,result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert a.output.resolve().is_relative_to(HERE/'results')
    result=review(a.root)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','complete_physical_prefill_totals_reproduced')}))
