"""CPU-only recovery of archived rejected connector captures.

The original monitor rejection and archives remain unchanged. Literal request
contracts and launch/copy/clock diagnostics do not qualify isolation, clean
performance, deployment latency, goodput, energy or physical link traffic.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import valid_tokens,strict_reference_record
from h200_review_native_model import check_pair_trials
from h200_review_connector_capture import checked_gate,paired_barrier_consistency,method_associations
from h200_connector_timeline import read
from h200_connector_clock_bounds import read as clock_bounds


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def main(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    assert root.parent==REPO/'h200' and root.name.endswith('_connector_capture')
    assert output.is_relative_to(PREP) and not output.exists()
    pair=load(root/'pair.json')
    processes={role:load(root/role/'results/processes/native_model_KV_functional.json') for role in ('producer','consumer')}
    assert processes['consumer']['status']=='rejected'
    assert processes['consumer']['reason']=='GPU process ancestry unavailable'
    assert all(p['exit_code']==0 for p in processes.values())
    receipts=list((root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    archive=load(receipts[0]);assert archive['status']=='archive_transfer_verified' and archive['every_archive_member_verified']
    assert sha(archive['archive'])==archive['archive_sha256']==archive['destination_sha256']
    assert sha(archive['source_manifest'])==archive['manifest_sha256']
    manifest=load(archive['source_manifest']);members={r['path']:r for r in manifest['files']}
    relative=['pair.json']
    for role in ('producer','consumer'):
        relative += [role+'/'+p for p in ('session.json','runs/model/run.json',
            'runs/model/profiler_capture_gate.json','runs/model/connector_host_spans.json',
            'results/processes/native_model_KV_functional.json',
            'results/monitors/native_model_KV_functional.jsonl',
            'logs/native_model_KV_functional.log','profiles/connector.nsys-rep')]
    pinned=[]
    with tarfile.open(archive['archive'],'r:gz') as bundle:
        for name in relative:
            expected=members[name]['sha256']
            assert sha(root/name)==expected
            archived=bundle.extractfile(root.name+'/'+name).read()
            assert hashlib.sha256(archived).hexdigest()==expected
            pinned.append({'path':str(root/name),'sha256':expected,'archived_member_verified':True})
    source=load(pair['reference_run']);assert sha(pair['reference_run'])==pair['reference_run_sha256'] and valid_tokens(source)
    hf=load(pair['strict_HF_reference']);assert sha(pair['strict_HF_reference'])==pair['strict_HF_reference_sha256']
    assert strict_reference_record(hf,pair['reference_run_sha256'])
    runs={role:load(root/role/'runs/model/run.json') for role in ('producer','consumer')}
    source_case=source['cases'][0]
    literal=check_pair_trials(runs['producer']['trials'],runs['consumer']['trials'],
        source_case['trials'][0]['output_ids'][0],source_case['prompt_ids'][0],pair)
    output.mkdir()
    result={'classification':'Diagnostic recovery of a rejected-isolation capture; never a qualified measurement',
        'source_root':str(root),'job_id':pair['job_id'],'original_consumer_status':'rejected',
        'original_consumer_monitor_failure':'GPU process ancestry unavailable',
        'source_archive':archive['archive'],'source_archive_sha256':archive['archive_sha256'],
        'archived_inputs':pinned,'literal_12request_contract_passed':len(literal)==12,
        'literal_contract_scope':'Output/query/layer/payload rows only; not full source/isolation/functional certificate acceptance',
        'isolation_qualified':False,'scientific_performance_qualified':False,
        'serving_goodput':None,'primary_J_per_token':None,'physical_link_bytes':None,
        'CPU_recovery_only':True,'GPU_execution':False,'rows':[],
        'implementation_sha256':sha(__file__),'status':'recovering_rejected_reports'}
    write(output/'recovery.json',result)
    try:
        for role in ('producer','consumer'):
            base=root/role;session=load(base/'session.json');gate=load(base/'runs/model/profiler_capture_gate.json')
            assert session['gpu_uuid']==pair['roles'][role]['gpu_uuid']==runs[role]['gpu_uuid']
            assert session['frozen_source_identity']==runs[role]['source_identity']
            selected=checked_gate(gate,runs[role])
            nsys=Path(session['cuda_home'])/'bin/nsys'
            database=output/(role+'.sqlite');report=base/'profiles/connector.nsys-rep'
            command=[str(nsys),'export','--type=sqlite','--output='+str(database),str(report)]
            started=time.monotonic()
            with (output/(role+'_export.log')).open('x') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            assert database.stat().st_size>0
            timeline=read(database,gate['actor_pid'],'h200_connector_metadata_request/'+selected['request_id'])
            spans=load(base/'runs/model/connector_host_spans.json');methods,errors=method_associations(timeline,spans)
            clocks=clock_bounds(database,gate['actor_pid'],base/'runs/model/connector_host_spans.json')
            summary={k:v for k,v in timeline.items() if k!='selected_kernels'}
            row={'role':role,'gpu_uuid':session['gpu_uuid'],'actor_pid':gate['actor_pid'],
                'selected_request_id':selected['request_id'],'peer_barriers':gate['peer_barriers'],
                'selected_submit_unix_ns':selected['submit_unix_ns'],'next_submit_unix_ns':runs[role]['trials'][4]['submit_unix_ns'],
                'original_process_status':processes[role]['status'],'original_monitor_failure':processes[role]['monitor']['failure'],
                'pair_isolation_qualified':False,'CPU_export_command':command,'CPU_export_elapsed_s':time.monotonic()-started,
                'database':str(database),'database_sha256':sha(database),'report_sha256':sha(report),
                'timeline':summary,'method_associations':methods,'association_errors':errors,
                'conditional_clock_bounds':clocks,'scientific_performance_qualified':False}
            result['rows'].append(row);write(output/'recovery.json',result)
        result['paired_capture_barriers_consistent']=paired_barrier_consistency(result['rows'])
        result['status']='rejected_isolation_CPU_diagnostics_recovered'
    except BaseException as error:
        result.update(status='partial_or_failed_CPU_recovery',error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        result['updated_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        write(output/'recovery.json',result)
    print(json.dumps({'status':result['status'],'roles':len(result['rows']),'isolation_qualified':False,
        'output':str(output)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.root,args.output)
