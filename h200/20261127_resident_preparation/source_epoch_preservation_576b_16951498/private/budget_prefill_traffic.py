"""Owned context-specific prefill physical traffic; clean timing and bandwidth remain separate."""
import time
from pathlib import Path
from h200_priority_campaign import config,load,write,sha,valid_tokens,publish,limitation,strict_reference_record
from publication import journal
from h200_prefill_budget4096_replay_review import qualify
from h200_ncu_read import parse_csv,resolve_report

CONDITIONS=('whole','chunk4096')

def counter_command(worker,cfg,output,report,acquisition,condition):
    assert condition in CONDITIONS and acquisition in range(3)
    return [worker.cuda/'bin/ncu','--replay-mode','app-range','--clock-control','none',
        '--cache-control','none','--nvtx','--nvtx-include','prefill_selected/',
        '--metrics','dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum',
        '--export',report,worker.py,worker.script/'h200_startup_diagnostic.py','--entry','h200_prefill_budget4096_replay.py','--','--config',cfg,
        '--gpu-uuid',worker.uuid,'--output',output,'--acquisition',str(acquisition),
        '--profile-condition',condition,'--external-profiler','--selected-condition-only']


def available(worker):return worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()


def capture(worker,context):
    assert context == 32704
    root=worker.root;cfg=config(root,'graph',context,3,1)
    assert available(worker)>=1800+60
    label='P4a_prefill_c'+str(context)+'_smoke';output=root/'runs'/label
    proc=worker.execute(label,[worker.py,worker.script/'h200_prefill_budget4096_resident.py','--config',cfg,
        '--gpu-uuid',worker.uuid,'--output',output,'--acquisition','0','--pilot'],timeout=420)
    source=output/'run.json';manifest=output/'prefill_resident.json'
    assert proc['status']=='complete' and valid_tokens(load(source)) and load(manifest)['status']=='complete'
    assert available(worker)>=660+600+120, 'fresh strict reference and first counter arm do not fit'
    hf=root/'results'/(label+'_hf.json')
    reference=worker.execute(label+'_hf',[worker.py,worker.script/'hf_full_reference.py',
        '--source-run',source,'--gpu-uuid',worker.uuid,'--output',hf],timeout=660)
    assert reference['status']=='complete' and strict_reference_record(load(hf),sha(source)), 'Fresh full64 strict reference failed' 
    expected=load(source)
    write(root/'results/prefill_smoke.json',dict(status='strict_full64_smoke_passed',run=str(source),sha256=sha(source),ordinary_latency_qualified=False))
    journal(root,'H200 context-specific physical prefill: preserve fresh whole/chunk4096 smoke and full64 reference')
    # Both fresh smoke/reference arms can progress independently. Profiling
    # begins only after the other worker has stopped its numerical process.
    from startup_barrier import await_own_reference_release
    await_own_reference_release(worker)
    records=[];observed=[]
    for acquisition in range(3):
        for condition in CONDITIONS:
            # A complete arm and closeout buffer must fit. App replay passes are
            # retained inside an arm and never counted as independent acquisitions.
            estimate=max(600,max(observed,default=0)*1.5+120)
            if available(worker)<estimate+180+120:
                write(root/'results/prefill_traffic.json',dict(status='partial_budget',records=records,physical_comparison_complete=False,ordinary_latency=None,bandwidth_GB_s=None))
                limitation(root,'P4a_physical_budget','Next complete physical-prefill arm does not fit protected budget','results/prefill_traffic.json','Preserve every completed arm and app replay, no repetition-count trimming','Resume incomplete acquisition only in a fresh identified same-source cohort; no crossUUID pooling')
                journal(root,'H200 context-specific prefill traffic: publish partial budget disposition')
                return dict(status='prefill_physical_partial_budget',performance_qualified=False)
            label='P4a_prefill_c'+str(context)+'_a'+str(acquisition)+'_'+condition
            target=root/'runs'/label;report=root/'profiles'/(label+'.ncu-rep')
            began=time.monotonic()
            produced=worker.execute(label,counter_command(worker,cfg,target,report,acquisition,condition),timeout=min(900,int(estimate)))
            observed.append(time.monotonic()-began)
            replay=qualify(target,expected,condition,worker.uuid)
            values={};error=None;actual_report=None
            try:
                actual_report=resolve_report(report)
                imported=worker.execute(label+'_import',[worker.cuda/'bin/ncu','--import',actual_report,'--page','raw','--print-units','base','--csv'],gpu=False,timeout=180)
                assert imported['status']=='complete'
                values=parse_csv((root/'logs'/(label+'_import.log')).read_text(),include_l2=True)
            except (OSError,ValueError,AssertionError) as failure:error=repr(failure)
            passed=produced['status']=='complete' and replay['passed'] and len(values)==1 and all(row.get('dram__bytes_read.sum',0)>0 and row.get('dram__bytes_write.sum',-1)>=0 and row.get('lts__t_bytes.sum',0)>0 for row in values.values())
            row=dict(capture_history_protocol='resident_prefill_budget4096_selected_v1',selected_condition_only=True,status='physical_capture_passed_pending_external_review' if passed else 'failed_counter_or_replay',acquisition=acquisition,condition=condition,gpu_uuid=worker.uuid,source_identity=worker.settings['frozen_source_identity'],producer=produced,replays=replay,ranges=values,report=str(actual_report) if actual_report else None,report_sha256=sha(actual_report) if actual_report else None,counter_reader_error=error,context=context,selected_interval='complete prefill plus first selected token',selected_input_prompt_tokens=context,selected_first_tokens=1,raw_monitor=str(root/'results/monitors'/(label+'.jsonl')),ordinary_latency=None,bandwidth_GB_s=None,primary_J_per_token=None,quantitative_performance_qualified=False,scope='Physical selected-range DRAM/L2 totals only; native output/prefix/replay and supervisor checks required. Clock variability and profiler/event intrusion prevent clean timing or causal bandwidth inference. Cold means no KV/prefix reuse, not cold weights. Selected-condition-only warmup/trial history is a distinct cohort; no pooling with legacy whole-plus-chunk captures.')
            records.append(row)
            write(root/'results'/(label+'.json'),row)
            complete=len(records)==6 and all(x['status']=='physical_capture_passed_pending_external_review' for x in records)
            write(root/'results/prefill_traffic.json',dict(status='complete_capture_pending_external_review' if complete else 'partial_capture',records=records,physical_comparison_complete=complete,ordinary_latency=None,bandwidth_GB_s=None,primary_J_per_token=None,three_independent_acquisitions_per_arm=complete))
            with (root/'analysis/report.md').open('a') as stream:stream.write('\n## '+label+'\n\n'+row['status']+'. '+row['scope']+' Evidence: results/'+label+'.json.\n')
            if not passed:limitation(root,label,'Physical app-range counter/replay/output gate failed','results/'+label+'.json','Fresh strictHF, original full outputs and every per-pass selected range; no analytical-byte substitution','Inspect exact failed pass/NCU permission/range evidence before a distinct bounded repair; preserve completed arms')
            journal(root,'H200 context-specific physical-prefill '+label+': publish actual counter/replay disposition')
            if not passed:return dict(status='prefill_physical_counter_or_replay_failed',performance_qualified=False)
    return dict(status='prefill_physical_complete_pending_external_review',performance_qualified=False,independent_acquisitions=3,conditions=list(CONDITIONS))
