"""Owned context-specific prefill physical traffic; clean timing and bandwidth remain separate."""
import time
import hashlib
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import traceback

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import config,load,write,sha,valid_tokens,publish,limitation,strict_reference_record

from h200_prefill_budget4096_replay_review import qualify
from h200_ncu_read import parse_csv,resolve_report

CONDITIONS=('whole','chunk4096')
MANAGER=None


def journal(root,message):
    assert MANAGER is not None
    MANAGER.publish(root,message)


def cpu_import(worker,label,command,timeout):
    """CPU-only report export with positive process-group closure on interruption."""
    from h200_process_group import stop
    path=worker.root/'logs'/(label+'.log')
    state=dict(status='starting',command=list(map(str,command)),GPU_execution=False,
        private_driver_sha256=hashlib.sha256(SOURCE_AT_IMPORT).hexdigest())
    process=None
    try:
        with path.open('x') as stream:
            env=worker.hs.environment();env['CUDA_VISIBLE_DEVICES']=''
            process=subprocess.Popen(state['command'],cwd=REPO,env=env,stdout=stream,
                stderr=subprocess.STDOUT,start_new_session=True)
            state['pid']=process.pid
            process.wait(timeout=timeout)
            state.update(status='complete' if process.returncode==0 else 'failed',returncode=process.returncode)
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        if process is not None:
            state['cleanup']=stop(process,grace_s=5,kill_grace_s=5)
            state['returncode']=process.returncode
        state['log_sha256']=sha(path)
        write(worker.root/'results/processes'/(label+'.json'),state)
    return state


def cleanup_current(root,session):
    """Close a direct numerical child before this driver can publish or exit."""
    import signal
    from h200_process_group import members
    from thermal_guard import validate_target,target_gpu_matches
    path=root/'results/current_process.json'
    if not path.exists():return dict(status='no_child_record',cleanup_complete=True)
    record=load(path)
    if record.get('status')=='idle':return dict(status='already_idle',cleanup_complete=True)
    pid=record['pid'];proc=Path('/proc')/str(pid)
    try:
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        assert int(fields[1])==os.getpid(),'Numerical child ownership is unresolved'
        args=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
        env=dict(x.decode().split('=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
        assert target_gpu_matches(args,session['gpu_uuid'])
        validate_target(record,args,env,proc.stat().st_uid,os.getpgid(pid),session['slurm_job_id'],root,os.getuid())
    except (FileNotFoundError,ProcessLookupError):
        assert not members(pid),'Detached numerical descendants remain unresolved'
        return dict(status='child_already_missing',cleanup_complete=True,pid=pid)
    signals=[]
    for number,grace in ((signal.SIGTERM,15),(signal.SIGKILL,5)):
        if members(pid):
            os.killpg(pid,number);signals.append(int(number))
        deadline=time.monotonic()+grace
        while members(pid) and time.monotonic()<deadline:time.sleep(.05)
        if not members(pid):break
    assert not members(pid),'Numerical group still has live writers'
    try:os.waitpid(pid,os.WNOHANG)
    except ChildProcessError:pass
    return dict(status='owned_numerical_group_stopped',pid=pid,signals=signals,cleanup_complete=True)






def own_idle(worker):
    """Independent physical counters: only the target owned UUID must be idle."""
    import pynvml as nv
    from h200_process_group import members
    current=load(worker.root/'results/current_process.json')
    assert current['status']=='idle'
    for record in (worker.root/'results/processes').glob('*.json'):
        value=load(record)
        if value.get('pid'):assert not members(value['pid']), 'own preceding group remains live'
    nv.nvmlInit()
    try:assert not nv.nvmlDeviceGetComputeRunningProcesses(nv.nvmlDeviceGetHandleByUUID(worker.uuid))
    finally:nv.nvmlShutdown()
    write(worker.root/'results'/('own_idle_'+str(time.time_ns())+'.json'),dict(gpu_uuid=worker.uuid,
        own_groups_stopped=True,other_allocated_GPU_may_run_independent_case=True,
        scope='Same-device isolation only; physical counts, no clean timing/BW or cross-device pooling.'))


def cache_namespace(settings):
    assert settings['flashinfer_cache_protocol'] == 'per_worker_node_local_flashinfer_v1'
    workspace = Path(settings['workspace'])
    assert workspace.is_absolute() and workspace.parent == Path('/tmp')
    assert workspace.name.startswith('h200_prefill_cache_recovery_')
    expected = workspace / 'cache/flashinfer_base'
    assert Path(settings['flashinfer_workspace_base']) == expected
    assert workspace.resolve() == workspace, 'Workspace must not traverse symlinks'
    assert expected.resolve() == expected, 'FlashInfer namespace must not traverse symlinks'
    expected.mkdir(parents=True, exist_ok=True)
    assert expected.resolve() == expected
    os.environ['FLASHINFER_WORKSPACE_BASE'] = str(expected)
    return expected


def compiler_preflight(worker):
    """Compile the actual sampling extension with CUDA hidden, before any model."""
    target = worker.root / 'results/flashinfer_compile_preflight.json'
    code = '''import os,sys,json,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['FLASHINFER_CUDA_ARCH_LIST']='9.0a'
os.environ['MAX_JOBS']='2'
from flashinfer.jit import env as e
from flashinfer.jit.sampling import gen_sampling_module
base=Path(os.environ['FLASHINFER_WORKSPACE_BASE']).resolve()
assert e.FLASHINFER_JIT_DIR.resolve().is_relative_to(base)
spec=gen_sampling_module()
assert not spec.is_aot, 'Explicit fresh sampling-extension compilation required'
spec.build(verbose=True)
library=spec.jit_library_path
assert library.is_file() and library.stat().st_size>0
assert os.environ['CC'] in spec.ninja_path.read_text()
record=dict(status='isolated_sampling_extension_CPU_compile_passed',base=str(base),
  JIT_directory=str(e.FLASHINFER_JIT_DIR),library=str(library),library_bytes=library.stat().st_size,
  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
  ninja=str(spec.ninja_path),ninja_sha256=hashlib.sha256(spec.ninja_path.read_bytes()).hexdigest(),
  host_compiler=os.environ['CC'],CUDA_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
  compiler_arch_list=os.environ['FLASHINFER_CUDA_ARCH_LIST'],GPU_execution=False,
  scope='Allocated staged-runtime CPU extension compile only; no GPU/model/replay qualification')
Path(sys.argv[1]).write_text(json.dumps(record,indent=2)+'\\n')
print(json.dumps(record))
'''
    record = cpu_import(worker, 'flashinfer_compile_preflight', [worker.py, '-c', code, str(target)], timeout=300)
    assert record['status'] == 'complete' and record['cleanup']['cleanup_complete']
    result = load(target)
    assert result['status'] == 'isolated_sampling_extension_CPU_compile_passed'
    assert result['CUDA_visible_devices'] == '' and result['GPU_execution'] is False
    base = Path(worker.settings['flashinfer_workspace_base']).resolve()
    assert result['base'] == str(base)
    assert result['compiler_arch_list'] == '9.0a'
    assert Path(result['JIT_directory']).resolve().is_relative_to(base)
    library = Path(result['library'])
    ninja = Path(result['ninja'])
    assert library.resolve().is_relative_to(base) and ninja.resolve().is_relative_to(base)
    assert library.stat().st_size == result['library_bytes'] > 0
    assert sha(library) == result['library_sha256'] and sha(ninja) == result['ninja_sha256']
    assert result['host_compiler'] in ninja.read_text()
    write(worker.root / 'environment/flashinfer_cache_namespace.json', result)
    return result


def main(root):
    global MANAGER
    from publication import Publications
    from thermal_guard import Guard
    from h200_priority_campaign import Worker
    from h200_resident_campaign import build_environment
    settings = load(root / 'session.json')
    cache_namespace(settings)
    worker=Worker(root,root/'session.json')
    assert sha(__file__)==worker.settings['private_driver_sha256']
    MANAGER=Publications(REPO,root)
    guard=Guard(worker.settings,root/'environment/thermal')
    guard.case=root
    outcome=dict(status='starting',clean_timing_qualified=False,serving_qualified=False,primary_J_per_token=None)
    failure=None
    try:
        worker.hs.verify_allocation()
        guard.start()
        build_environment(worker)
        proc=worker.execute('inventory',[worker.py,worker.script/'inventory.py','--gpu-uuid',worker.uuid,
            '--check-cuda','--output',root/'environment/inventory.json'],timeout=180)
        assert proc['status']=='complete' and not guard.blocked
        # Inventory runs through the unchanged supervisor, which proves ten seconds
        # of owned-device idleness and closes its process/monitor before this check.
        own_idle(worker)
        compiler_preflight(worker)
        own_idle(worker)
        outcome.update(capture(worker,1024))
        assert not guard.blocked,'Thermal guard rejected this case'
    except BaseException as error:
        failure=error
        outcome.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc())
        limitation(root,'prefill1K4096_continuation',repr(error),'results/worker_outcome.json; logs; runs',
            'Fresh child/session, exact UUIDs/source, strict full64reference, closed process monitors, thermal guard and protected budget',
            'Review actual failed stage before a distinct repair; retain completed arms without crossUUID pooling')
        raise
    finally:
        guard.close()
        outcome['numerical_cleanup']=cleanup_current(root,worker.settings)
        MANAGER.assert_stopped()
        outcome['thermal_block']=guard.blocked
        write(root/'results/worker_outcome.json',outcome);write(root/'STATUS.json',outcome)
        # Writers are stopped before the fixed receipt snapshot and final checkpoint.
        bundle=MANAGER.snapshot_closed(root.with_name(root.name+'_publication_evidence'))
        outcome['closed_publication_evidence']=str(bundle)
        write(root/'results/worker_outcome.json',outcome)
        if not isinstance(failure,(SystemExit,KeyboardInterrupt)) and available(worker)>330:
            MANAGER.publish(root,'H2001K whole/chunk4096: actual terminal worker disposition, external review pending')
        MANAGER.assert_stopped()

def counter_command(worker,cfg,output,report,acquisition,condition):
    assert condition in CONDITIONS and acquisition in range(3)
    return [worker.cuda/'bin/ncu','--replay-mode','app-range','--clock-control','none',
        '--cache-control','none','--nvtx','--nvtx-include','prefill_selected/',
        '--metrics','dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_bytes.sum',
        '--export',report,worker.py,'-X','faulthandler',worker.script/'h200_prefill_budget4096_replay.py','--config',cfg,
        '--gpu-uuid',worker.uuid,'--output',output,'--acquisition',str(acquisition),
        '--profile-condition',condition,'--external-profiler','--selected-condition-only']


def available(worker):return worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()


def capture(worker,context):
    assert context == 1024
    root=worker.root;cfg=config(root,'graph',context,3,1)
    assert available(worker)>=1860
    label='P4a_prefill_c'+str(context)+'_smoke';output=root/'runs'/label
    proc=worker.execute(label,[worker.py,worker.script/'h200_prefill_budget4096_resident.py','--config',cfg,
        '--gpu-uuid',worker.uuid,'--output',output,'--acquisition','0','--pilot'],timeout=600)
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
    # Each profile has its own allocated UUID; its own smoke/oracle groups
    # close before profiling. Peer activity does not supply a timing denominator.
    own_idle(worker)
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
            own_idle(worker)
            label='P4a_prefill_c'+str(context)+'_a'+str(acquisition)+'_'+condition
            target=root/'runs'/label;report=root/'profiles'/(label+'.ncu-rep')
            began=time.monotonic()
            produced=worker.execute(label,counter_command(worker,cfg,target,report,acquisition,condition),timeout=min(900,int(estimate)))
            observed.append(time.monotonic()-began)
            replay=qualify(target,expected,condition,worker.uuid)
            values={};error=None;actual_report=None
            try:
                actual_report=resolve_report(report)
                imported=cpu_import(worker,label+'_import',[worker.cuda/'bin/ncu','--import',actual_report,'--page','raw','--print-units','base','--csv'],timeout=180)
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


if __name__=='__main__':
    import signal
    def interrupted(number,frame):raise SystemExit(128+number)
    signal.signal(signal.SIGTERM,interrupted)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
