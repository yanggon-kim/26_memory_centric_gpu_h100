"""CPU recovery after R14 export setup failure; archived GPU inputs immutable.

Actual strict functional/source/monitor/completion proof must pass first.
SQLite activity remains instrumented API attribution, never clean performance.
"""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import sha,load,write
from h200_review_native_model import verified_process
from h200_review_connector_capture import checked_gate,paired_barrier_consistency,method_associations
from h200_connector_timeline import read
from h200_connector_clock_bounds import read as clock_bounds


def main():
    root=REPO/'h200/20261128_job16295410_native_functional_c16384_connector_capture'
    output=PREP/'connector_export_recovery_16295410'
    functional=output/'results/functional_CPU_review.json'
    cert=load(functional)
    assert cert['status']=='native_model_functional_review_passed' and not cert['errors']
    assert cert['job_id']=='16295410' and len(cert['requests'])==12
    pair=load(root/'pair.json');assert pair['job_id']=='16295410'
    receipt=next(root.glob('results/archive_transfer_*.json'));archive=load(receipt)
    assert archive['status']=='archive_transfer_verified' and archive['every_archive_member_verified']
    assert sha(Path(archive['archive']))==archive['archive_sha256']==archive['destination_sha256']
    assert sha(Path(archive['source_manifest']))==archive['manifest_sha256']
    members={r['path']:r for r in load(archive['source_manifest'])['files']}
    names=['pair.json']
    for role in ('producer','consumer'):
        names += [role+'/'+p for p in ('session.json','runs/model/run.json',
            'runs/model/profiler_capture_gate.json','runs/model/connector_host_spans.json',
            'results/processes/native_model_KV_functional.json',
            'results/monitors/native_model_KV_functional.jsonl',
            'logs/native_model_KV_functional.log','profiles/connector.nsys-rep')]
        names += [role+'/results/actor_completion_native_model_KV_functional/'+f+'.json' for f in ('spec','ready','ack')]
    pinned=[]
    with tarfile.open(archive['archive'],'r:gz') as bundle:
        for name in names:
            expected=members[name]['sha256'];assert sha(root/name)==expected
            archived=bundle.extractfile(root.name+'/'+name).read()
            assert hashlib.sha256(archived).hexdigest()==expected
            pinned.append({'path':str(root/name),'sha256':expected,'archive_member_verified':True})
    result={'job_id':'16295410','classification':'CPU recovery of archived successful instrumented actors after export setup failure',
        'original_controller_status':'blocked_or_partial_connector_capture','original_failure_preserved':True,
        'functional_certificate':str(functional),'functional_certificate_sha256':sha(functional),
        'source_archive':archive['archive'],'source_archive_sha256':archive['archive_sha256'],'archived_inputs':pinned,
        'CPU_only':True,'GPU_execution':False,'scientific_performance_qualified':False,
        'deployed_TTFT_ms':None,'serving_goodput':None,'primary_J_per_token':None,
        'physical_HBM_bytes':None,'physical_link_bytes':None,'GPU_layer_compute_attributed':False,
        'implementation_sha256':sha(Path(__file__)),'rows':[],'status':'recovering',
        'limits':'One metadata request per role; instrumented serialized functional route. Host API-associated GPU activity is not semantic layer compute, wire time, calibrated latency or deployment goodput. Unmatched kernels and request IDs stay explicit; method unions are not additive.'}
    try:
        for role in ('producer','consumer'):
            base=root/role;session=load(base/'session.json')
            provenance=verified_process(base,'native_model_KV_functional','h200_native_connector_capture.py',session)
            run=load(base/'runs/model/run.json');gate=load(base/'runs/model/profiler_capture_gate.json')
            selected=checked_gate(gate,run)
            assert run['source_identity']==session['frozen_source_identity']
            assert session['gpu_uuid']==pair['roles'][role]['gpu_uuid']==run['gpu_uuid']
            database=output/'results'/(role+'.sqlite');assert not database.exists()
            report=base/'profiles/connector.nsys-rep';nsys=Path(session['cuda_home'])/'bin/nsys'
            command=[str(nsys),'export','--type=sqlite','--output='+str(database),str(report)]
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
            for key in ('H200_SESSION_CONFIG','LD_PRELOAD','CUDA_INJECTION64_PATH','NVBIT_INSTRUMENTATION_ENABLED'):env.pop(key,None)
            started=time.monotonic()
            with (output/'results'/(role+'_export.log')).open('x') as log:
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            assert database.stat().st_size>0
            timeline=read(database,gate['actor_pid'],'h200_connector_metadata_request/'+selected['request_id'])
            spans_path=base/'runs/model/connector_host_spans.json';spans=load(spans_path)
            methods,errors=method_associations(timeline,spans)
            structure=bool(timeline['nonempty_selected_launch_coverage'] and not timeline['foreign_kernel_globalPids']
                and not timeline['missing_or_ambiguous_API_kernel_records'] and not timeline['outside_selected_launch_window_kernel_rowids'] and not errors)
            result['rows'].append({'role':role,'gpu_uuid':session['gpu_uuid'],'actor_pid':gate['actor_pid'],
                'selected_request_id':selected['request_id'],'peer_barriers':gate['peer_barriers'],
                'selected_submit_unix_ns':selected['submit_unix_ns'],'next_submit_unix_ns':run['trials'][4]['submit_unix_ns'],
                'verified_original_GPU_process':provenance,'actor_completion_verified':True,
                'CPU_export_command':command,'CPU_export_elapsed_s':time.monotonic()-started,
                'database':str(database),'database_sha256':sha(database),'report_sha256':sha(report),
                'timeline':{k:v for k,v in timeline.items() if k!='selected_kernels'},
                'method_associations':methods,'association_errors':errors,'structure_passed':structure,
                'conditional_clock_bounds':clock_bounds(database,gate['actor_pid'],spans_path)})
            write(output/'results/recovery.json',result)
        result['paired_capture_barriers_consistent']=paired_barrier_consistency(result['rows'])
        result['structure_passed']=all(r['structure_passed'] for r in result['rows'])
        assert all(sha(Path(r['path']))==r['sha256'] for r in pinned)
        result['original_inputs_rehashed_after_export']=True
        result['status']='CPU_recovered_instrumented_structure_passed' if result['structure_passed'] else 'CPU_recovered_structure_partial'
    except BaseException as error:
        result.update(status='partial_or_failed_CPU_recovery',error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        result['updated_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        write(output/'results/recovery.json',result)
    print(json.dumps({'status':result['status'],'roles':len(result['rows']),'scientific_performance_qualified':False}))


if __name__=='__main__':main()
