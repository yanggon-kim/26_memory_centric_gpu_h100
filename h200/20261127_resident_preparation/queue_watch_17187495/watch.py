"""Read-only five-minute observer for the single submitted campaign job."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
JOB='17187495'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}

def main():
    with (ROOT/'results/watcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        due=float(os.environ.get('H200_OBSERVER_FIRST_QUERY_UNIX_S',time.time()))
        while True:
            time.sleep(max(0,due-time.time()))
            cmd=['timeout','25s','squeue','-h','-j',JOB,'-o','%i|%T|%l|%Q|%M|%R']
            print('$ '+shlex.join(cmd),flush=True)
            result=subprocess.run(cmd,text=True,capture_output=True)
            print(result.stdout.rstrip() or ('(no rows)' if result.returncode==0 else '(query unsuccessful; returncode='+str(result.returncode)+')'),flush=True)
            record=dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id=JOB,squeue=dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
            for root in sorted((REPO/'h200').glob('*_job'+JOB+'*')):
                if root.name.endswith('_archive_handoff'):continue
                for relative in ('results/current_process.json','results/functional_controller.json','results/connector_controller.json','results/physical_controller.json','results/locality_receipt.json','STATUS.json','results/worker_outcome.json','results/stages.json','results/captures.json','results/acquisitions.json','results/pilot_admission.json','results/quant_admission.json','results/children.json','results/outcome.json','results/producer_compute_phase_pilot.json','results/contention_pilot.json','results/finite_policy_comparison.json','results/prefill_traffic.json','results/prefill_smoke.json','results/flashinfer_compile_preflight.json','results/compiler_origin_pilot.json'):
                    p=root/relative
                    if not p.exists():continue
                    try:
                        value=json.loads(p.read_text())
                        if isinstance(value,list):
                            value=[{k:row[k] for k in ('name','kind','budget','pid','exit_code','root') if k in row} for row in value]
                        else:
                            value={k:value[k] for k in ('status','stage','label','pid','error','started_utc','elapsed_s','passed','admitted','performance_qualified','serving_qualified','safe_to_archive_parent','safe_to_archive','mode','planned_acquisitions','warmups','timed') if k in value}
                            original=json.loads(p.read_text())
                            if isinstance(original.get('captures'),list):value['capture_count']=len(original['captures'])
                            if isinstance(original.get('acquisitions'),list):value['acquisition_count']=len(original['acquisitions'])
                            if isinstance(original.get('rows'),list):value['treatment_count']=len(original['rows'])
                            if isinstance(original.get('records'),list):value['capture_count']=len(original['records'])
                        print(str(p.relative_to(REPO))+': '+json.dumps(value),flush=True)
                    except (OSError,ValueError,TypeError) as error:print('Transient observer read: '+repr(error),flush=True)
            for parent in sorted((REPO/'h200').glob('*_job'+JOB+'_connector32K')):
                core=parent/(parent.name.removesuffix('_connector32K')+'_native_functional_c32704')
                targets=[core/'STATUS.json',core/'results/worker_outcome.json',parent/'connector_semantic/STATUS.json',
                    parent/'connector_semantic/results/worker_outcome.json',
                    parent/'post_connector_prefill/c16384_chunk1024/results/prefill_traffic.json',
                    parent/'post_connector_prefill/c16384_chunk1024/results/current_process.json']
                targets += [core/role/'results/current_process.json' for role in ('gpu0','gpu1','transport/producer','transport/consumer','model/producer','model/consumer')]
                targets += [parent/'connector_semantic'/role/'results/current_process.json' for role in ('producer','consumer')]
                for path in targets:
                    try:
                        if not path.exists():continue
                        data=json.loads(path.read_text())
                        view={k:data[k] for k in ('status','stage','label','pid','error','performance_qualified','serving_qualified') if k in data}
                        if isinstance(data.get('records'),list):view['records']=len(data['records'])
                        print(str(path.relative_to(REPO))+': '+json.dumps(view),flush=True)
                    except (OSError,ValueError,TypeError) as error:print('Transient nested observer read: '+repr(error),flush=True)
            for pipeline in sorted((REPO/'h200').glob('*_job'+JOB+'_paired_pipeline_*')):
                if pipeline.name.endswith('_archive_handoff'):continue
                for case in sorted(p for p in pipeline.iterdir() if p.is_dir() and (p.name.startswith('c') or p.name=='model_phase')):
                    if not case.is_dir():continue
                    for name in ('model_phase_pilot','current_process','contention_pilot','clean_comparison','prefill_traffic','worker_outcome'):
                        path=case/'results'/(name+'.json')
                        if not path.exists():continue
                        try:
                            data=json.loads(path.read_text())
                            view=dict(status=data.get('status'),label=data.get('label'),pid=data.get('pid'),arms=len(data.get('captures',data.get('rows',data.get('records',[])))))
                            print(str(path.relative_to(REPO))+': '+json.dumps(view),flush=True)
                        except (OSError,ValueError,TypeError) as error:print('Transient nested observer read: '+repr(error),flush=True)
            # Native worker controls are nested beneath their owning parent.
            for owned in sorted((REPO/'h200').glob('*_job'+JOB+'_native_functional*')):
                for path in sorted(owned.rglob('results/current_process.json')):
                    try:
                        data=json.loads(path.read_text())
                        view={k:data[k] for k in ('label','pid','status','started_utc','error') if k in data}
                        print(str(path.relative_to(REPO))+': '+json.dumps(view),flush=True)
                    except (OSError,ValueError,TypeError) as error:print('Transient native worker read: '+repr(error),flush=True)
            with (ROOT/'results/observations.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            snapshot=REPO/'h200/20261127_resident_preparation/results'/('live_scheduler_'+JOB+'.json')
            temporary=snapshot.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(snapshot)
            if result.returncode==0 and not result.stdout.strip():
                account=subprocess.run(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],capture_output=True,text=True)
                print(account.stdout,flush=True)
                parents=[line.split('|') for line in account.stdout.splitlines() if line.split('|')[0]==JOB]
                if account.returncode==0 and len(parents)==1 and parents[0][1].split()[0].rstrip('+') in TERMINAL:
                    print('Terminal parent: inspect completed/failed evidence, archive writers and closeout before replacement.',flush=True)
                    return
            due=time.time()+300
            print('Next visible query '+dt.datetime.fromtimestamp(due,dt.timezone.utc).isoformat(),flush=True)

if __name__=='__main__':
    import sys
    class Visible:
        def __init__(self,terminal,log):self.terminal,self.log=terminal,log
        def write(self,value):self.terminal.write(value);self.log.write(value);return len(value)
        def flush(self):self.terminal.flush();self.log.flush()
    with (ROOT/'results/visible.log').open('a',buffering=1) as log:
        sys.stdout=Visible(sys.stdout,log)
        main()

