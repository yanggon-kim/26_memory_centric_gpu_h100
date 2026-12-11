"""Read-only R46 failure audit. Exact terminal accounting precedes all run reads."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'compiler_cache32K_review_preparation_16915213'))
import physical_common as c

def review():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',c.JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    accounting=c.terminal(raw)
    parent=REPO/'h200/20261211_job16951498_compiler4096'
    root=parent.with_name(parent.name+'_compilerOrigin')
    recovery=PREP/'compiler_thermal_recovery_16951498'
    seal=c.module('R46_thermal_strict_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py').seal
    archiver=c.module('R46_thermal_strict_archive',PREP/'allocation_closeout_16473859/review.py')
    archives={};inputs={}
    for owned in (parent,root,recovery):
        archive,proof=seal(owned,archiver);archives[str(owned)]=archive;inputs.update(proof)
    for owned in (parent,root):
        receipts=list(owned.rglob('results/publications/*.json'));assert receipts
        for path in receipts:
            row=c.load(path)
            assert row['status']=='completed' and row['returncode']==0
            assert row['cleanup_complete'] and not row['remaining_pids']
    declaration=c.load(c.DECLARATION)
    actual={str(p.relative_to(REPO)):c.sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    private={name:c.sha(c.DECLARATION.parent.parent/name) for name in declaration['orchestration_files']}
    files=c.source_contract(declaration,actual,private)
    session=c.load(root/'session.json');admission=c.load(parent/'environment/admission.json')
    assert session['slurm_job_id']==admission['job_id']==c.JOB
    assert session['frozen_source_identity']==admission['numerical_source_identity']==c.NUM
    assert session['protocol']=='independent_compiler_cache_prefill4096_v1'
    assert admission['orchestration_files']==private
    assert admission['uuid_roles']['compilerOrigin']==session['gpu_uuid']
    outcome=c.load(parent/'results/worker_outcome.json');assert outcome['safe_to_archive'] is True
    child=[r for r in outcome['children'] if r['kind']=='compilerOrigin']
    assert len(child)==1 and child[0]['exit_code']!=0 and Path(child[0]['root'])==root
    thermal=[r for r in outcome['thermal_qualification'] if r['gpu_uuid']==session['gpu_uuid']]
    assert len(thermal)==1 and thermal[0]['passed'] is False
    proc=c.load(root/'results/processes/compiler_origin_native.json')
    assert proc['status']=='failed' and proc['exit_code']==-15 and proc['pid']==1131121
    assert proc['source_freeze_identity']==c.NUM
    assert proc['actual_loaded_supervisor_source_sha256']==files['scripts/h200_session.py']
    scripts={Path(k).name:v for k,v in files.items() if Path(k).parent==Path('scripts') and Path(k).suffix=='.py'}
    assert proc['script_sha256']==scripts
    for name,digest in scripts.items():assert c.sha(root/'environment/source_snapshots'/(digest+'.py'))==digest
    assert c.sha(root/proc['log'])==proc['log_sha256']
    assert proc['monitor']['failure'] is None
    # This is a failure audit: retain exit-15 instead of invoking the success-only spool gate.
    monitor=proc['monitor'];publication=monitor['publication']
    path=Path(monitor['source'])
    assert path==root/'results/monitors/compiler_origin_native.jsonl'
    assert publication['protocol']=='node_local_jsonl_v1'
    assert publication['status']=='closed_writer_bytes_verified'
    assert publication['writer_stopped_before_copy'] is True
    assert Path(publication['local_source']).is_relative_to(Path(session['workspace'])/'monitor_spool')
    assert path.stat().st_size==publication['bytes']>0 and c.sha(path)==publication['sha256']
    samples=[json.loads(line) for line in path.read_text().splitlines()]
    assert samples and any(proc['pid'] in row['pids'] for row in samples)
    assert all(row['gpu_uuid']==session['gpu_uuid'] and not row.get('rejection') and all(v is True for v in row['owned_ancestry'].values()) for row in samples)
    spool=dict(scope='Closed monitor bytes/owned ancestry only; intentional exit-15 remains failed.',publication=publication,samples=len(samples),process_status=proc['status'],exit_code=proc['exit_code'])
    stop_path=parent/'environment/thermal_compilerOrigin/stopped_1131121.json'
    stop=c.load(stop_path);blocked=c.load(stop_path.with_name('blocked.json'))
    assert stop['pid']==proc['pid'] and stop['signal']=='SIGTERM'
    assert stop['reason']==blocked and blocked['reason']=='thermal_active_during_case'
    assert blocked['sample']['gpu_uuid']==session['gpu_uuid']
    assert blocked['sample']['thermal_active'] is True and blocked['sample']['temperature_c']==86
    assert blocked['sample']['clock_event_reasons']==32
    assert proc['timeout_s']==1800 and 0<proc['elapsed_s']<1800
    ledger=c.load(root/'runs/compiler_origin_native/compiler_origin.json')
    native=c.load(root/'runs/compiler_origin_native/run.json')
    assert native['status']=='running' and len(native['cases'])==1
    case=native['cases'][0]
    assert (case['batch_size'],case['context_length'],case['generated_tokens'])==(1,1024,64)
    assert case['trials']==[]
    assert ledger['source_identity']==c.NUM and ledger['actor_pid']==proc['pid']
    assert ledger['gpu_uuid']==session['gpu_uuid'] and ledger['status']=='starting'
    assert ledger['compile_cache_policy']['VLLM_DISABLE_COMPILE_CACHE']=='1'
    assert ledger['compile_cache_policy']['VLLM_USE_AOT_COMPILE']=='1'
    assert ledger['actual_compilation']['mode']==3
    assert ledger['actual_compilation']['cudagraph_mode']=='FULL_AND_PIECEWISE'
    ticks=ledger['ticks'];assert len(ticks)==64
    assert [t['tick'] for t in ticks]==list(range(64))
    assert all(t['prefix']=='B1C1024_warmup0' and len(t['output_ids'])==1 and len(t['output_ids'][0])==i+1 for i,t in enumerate(ticks))
    assert not (root/'results/compiler_origin_native_hf.json').exists()
    assert not (root/'profiles/compiler_origin_nsys.nsys-rep').exists()
    rec=c.load(recovery/'results/compiler_partial_recovery.json')
    assert rec['native_exit_code']==-15 and rec['completed_trials']==0
    assert rec['failed_pids_verified_absent']==[1130235,1131121]
    assert rec['thermal_stop']==stop and rec['thermal_stop_sha256']==c.sha(stop_path)
    assert rec['export_helper_sha256']==files['scripts/h200_compiler_artifacts.py']
    assert rec['parent_owned_files_modified'] is False
    for row in rec['artifacts']['rows']:
        if row.get('disposition')=='copied':
            path=recovery/'raw/compiler_partial_artifacts'/row['preserved']
            assert path.stat().st_size==row['bytes'] and c.sha(path)==row['sha256']
    assert all(c.sha(Path(path))==digest for path,digest in inputs.items())
    return dict(status='terminal_thermal_stop_and_partial_recovery_verified_not_qualified',job_id=c.JOB,source_identity=c.NUM,accounting=accounting,archives=archives,thermal_stop=stop,monitor_proof=spool,recorded_warmup_ticks=64,accepted_measured_trials=0,actual_compilation=ledger['actual_compilation'],recovered_copied_bytes=rec['artifacts']['copied_bytes'],semantic_associations_verified=False,clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None,scope='Verified parent thermal safety stop, not intrinsic compiler failure. No restriction/semantic/latency qualification.',observed_utc=dt.datetime.now(dt.timezone.utc).isoformat())

if __name__=='__main__':
    result=review()
    assert not (HERE/'results/review.json').exists() and not (HERE/'analysis/report.md').exists()
    for folder in ('results','analysis'):(HERE/folder).mkdir(exist_ok=True)
    with (HERE/'results/review.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    with (HERE/'analysis/report.md').open('x') as stream:stream.write('# R46 thermal failure audit\n\n'+result['scope']+' Evidence: results/review.json.\n')
    print(result['status'])
