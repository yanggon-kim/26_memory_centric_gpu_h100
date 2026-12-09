"""Terminal-only retained failure audit. Never qualifies a physical contrast."""
import json
from pathlib import Path
from read_common import HERE, NUM, begin, finish, load, sha, process, reference
from read_startup import cleanup
from read_prefill_budget import selected_command, complete_pairs

def main():
    root=HERE.parents[1]/'20261208_job16807382_paired_pipeline_prefill_budget/c16384_chunk1024'
    ctx=begin(root,'prefill_budget');root=ctx['root'];session=ctx['session']
    from h200_prefill_budget_replay_review import qualify
    from h200_ncu_read import parse_csv,resolve_report
    anchor,ref=reference(ctx,'P4a_prefill_c16384_smoke','h200_prefill_budget_resident.py')
    recorded=load(root/'results/prefill_traffic.json');rows=recorded['records']
    assert len(rows)==2 and [(r['acquisition'],r['condition']) for r in rows]==[(0,'whole'),(0,'chunk1024')]
    assert not complete_pairs(rows) and recorded['physical_comparison_complete'] is False
    assert recorded['status']=='partial_capture'
    assert load(root/'results/worker_outcome.json')['status']=='prefill_physical_counter_or_replay_failed'
    startup=load(HERE/'results/startup_audit.json')
    assert startup['job_id']=='16807382' and startup['serialized_NCU_launch_verified'] is True
    result=[]
    for row in rows:
        label='P4a_prefill_c16384_a0_'+row['condition']
        proc=load(root/'results/processes'/(label+'.json'))
        assert proc==row['producer'] and proc['source_freeze_identity']==NUM
        assert row['source_identity']==NUM and row['gpu_uuid']==session['gpu_uuid']
        assert load(selected_command(proc,row,session,root,label))==anchor['config']
        assert proc['allocation_verification']['job_id']=='16807382'
        assert proc['allocation_verification']['state']=='RUNNING'
        scripts={Path(k).name:v for k,v in ctx['files'].items() if Path(k).parent==Path('scripts') and Path(k).suffix=='.py'}
        assert proc['script_sha256']==scripts
        assert proc['actual_loaded_supervisor_source_sha256']==ctx['files']['scripts/h200_session.py']
        for name,digest in scripts.items():assert sha(root/'environment/source_snapshots'/(digest+'.py'))==digest
        proof=cleanup(proc,root/proc['log'])
        if row['condition']=='whole':
            assert row['status']=='physical_capture_passed_pending_external_review'
            process(ctx,label,'h200_prefill_budget_replay.py',proc['command'])
        else:
            assert row['status']=='failed_counter_or_replay' and proc['status']=='rejected' and proc['exit_code']==0
            assert proc['monitor']['failure']=='isolation monitor did not stop within bound'
        report=resolve_report(root/'profiles'/(label+'.ncu-rep'))
        assert str(report)==row['report'] and sha(report)==row['report_sha256']
        command=[Path(session['cuda_home'])/'bin/ncu','--import',report,'--page','raw','--print-units','base','--csv']
        process(ctx,label+'_import',None,command,gpu=False)
        values=parse_csv((root/'logs'/(label+'_import.log')).read_text(),include_l2=True)
        assert values==row['ranges'] and len(values)==1 and row['counter_reader_error'] is None
        assert all(v['dram__bytes_read.sum']>0 and v['lts__t_bytes.sum']>0 for v in values.values())
        replay=qualify(root/'runs'/label,anchor,row['condition'],session['gpu_uuid'])
        assert replay==row['replays'] and replay['passed']
        monitor=Path(proc['monitor']['source']);samples=[json.loads(s) for s in monitor.read_text().splitlines()]
        assert samples and all(s['gpu_uuid']==session['gpu_uuid'] for s in samples)
        gaps=[(b['unix_ns']-a['unix_ns'])/1e9 for a,b in zip(samples,samples[1:])]
        result.append(dict(condition=row['condition'],controller_status=row['status'],supervisor_status=proc['status'],
            monitor_failure=proc['monitor']['failure'],monitor_sha256=sha(monitor),monitor_samples=len(samples),
            first_sample_ns=samples[0]['unix_ns'],last_sample_ns=samples[-1]['unix_ns'],
            maximum_recorded_sample_gap_s=max(gaps,default=0),
            recorded_rejection_rows=sum(bool(s.get('rejection')) for s in samples),
            counter_import_and_replay_reproduced=True,final_log_proof=proof,
            physical_comparison_qualified=False))
    out=finish(ctx,dict(status='terminal_partial_physical_failure_audited',results=result,strict_reference=ref,
        startup_audit_sha256=sha(HERE/'results/startup_audit.json'),complete_physical_comparison=False,
        physical_totals_qualified=False,performance_qualified=False,
        scope='Preserved partial first pair only. Counter import and replay reproduced; rejected monitor shutdown remains binding. No three-pair ratio, clean latency, bandwidth, serving or energy inference. Cause of delayed monitor shutdown remains unresolved.'))
    with (HERE/'results/physical_failure_audit.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps({k:out[k] for k in ('status','complete_physical_comparison','physical_totals_qualified')}))

if __name__=='__main__':main()
