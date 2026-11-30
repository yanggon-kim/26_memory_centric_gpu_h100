"""Same allocated GPU0, frozen canonical producers; independent8Kphysical counts."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[2]
NUM='187a4a9b2c351d6cbbc8dc8a75409e209a603bf2dbdc4110a1cf6297134bdbe9'
UUID='GPU-0bdf7212-2710-025c-fc88-afa915109e32'


def command(args, timeout=30):
    return subprocess.run(list(map(str,args)),cwd=REPO,capture_output=True,text=True,check=True,timeout=timeout).stdout.strip()


def main(root):
    assert os.getuid()==3449576 and os.environ['SLURM_JOB_ID']=='16374593'
    core=REPO/'h200/20261130_job16374593_native_functional_c16384_eagerref_finite_distinct'
    assert len(list((core/'results').glob('archive_transfer_*.json')))==1, 'native core must be closed and sealed'
    external=REPO/'h200/20261127_resident_preparation/native_finite_review_preparation_16374593/results/external_review.json'
    assert json.loads(external.read_text())['status']=='external_functional_review_passed'
    prior=core/'finite/pair/producer'
    old=json.loads((prior/'session.json').read_text())
    assert old['frozen_source_identity']==NUM and old['gpu_uuid']==UUID
    assert old['expected_hostname']==socket.gethostname()
    assert json.loads((prior/'results/current_process.json').read_text())['status']=='idle'
    continuation=core.with_name(core.name+'_continuation')
    assert json.loads((continuation/'STATUS.json').read_text())['status']=='awaiting_reviewed_continuation'
    assert not list((continuation/'control').glob('*.task.json')), 'preserve reviewed queued tasks'
    state=command(['scontrol','show','job','-o','16374593'])
    fields=dict(v.split('=',1) for v in state.split() if '=' in v)
    assert fields['JobState']=='RUNNING' and '(3449576)' in fields['UserId']
    assert 'gres/gpu:h200=2' in fields['AllocTRES'].split(',')
    assert fields['NodeList']==socket.gethostname().split('.')[0]
    cutoff=min(dt.datetime.fromisoformat(fields['EndTime']).astimezone().timestamp()-900,
        dt.datetime.fromisoformat(old['launch_cutoff']).timestamp())
    assert cutoff-time.time()>=2400,'staged pilot/full-lengthHF/acquisition budget below40minutes'
    assert not command(['nvidia-smi','--id='+UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'])
    checked={}
    for name in ('h200_priority_campaign.py','h200_session.py','controlled_vllm_experiments.py',
                 'hf_full_reference.py','h200_clock_conditioning_pilot.py','decode_precondition.py'):
        live=(REPO/'scripts'/name).read_bytes();assert live==(Path(old['frozen_source_root'])/'scripts'/name).read_bytes()
        checked[name]=hashlib.sha256(live).hexdigest()
    root=root.resolve();assert root.parent==PREP.parent and not root.exists();root.mkdir()
    for name in ('environment','results','logs','analysis','configs','runs','profiles'):(root/name).mkdir()
    (root/'analysis/report.md').write_text((PREP/'analysis/report.md').read_text())
    session=dict(old)
    for key in ('frozen_source_root','frozen_source_identity'):session.pop(key)
    session.update(workspace='/tmp/h200_priority_3449576_16374593_0_traffic8k_v1',
        source_commit=command(['git','--no-optional-locks','rev-parse','HEAD']),resumed_from=str(prior/'session.json'))
    Path(session['workspace']).mkdir(exist_ok=False)
    path=root/'session.json';path.write_text(json.dumps(session,indent=2)+'\n')
    os.environ.update(H200_SESSION_CONFIG=str(path),CUDA_HOME=session['cuda_home'],CUDA_INSTALL_PATH=session['cuda_home'],
        PYTHONNOUSERSITE='1',OMP_NUM_THREADS='4',MAX_JOBS='4',TORCHINDUCTOR_COMPILE_THREADS='4')
    os.environ['PATH']=session['cuda_home']+'/bin:'+os.environ['PATH']
    command([sys.executable,'-B',REPO/'scripts/h200_quota_guard.py','--output',root/'environment/quota_admission.json'])
    command([sys.executable,'-B',REPO/'scripts/freeze_shoreline.py','--session',path,'--activate'],120)
    assert json.loads(path.read_text())['frozen_source_identity']==NUM
    sys.path.insert(0,str(REPO/'scripts'))
    from h200_priority_campaign import Worker,load,write,sha,valid_tokens,publish,limitation
    worker=Worker(root,path)
    write(root/'environment/controller_admission.json',{'source_identity':NUM,'available_s':cutoff-time.time(),
        'controller_sha256':sha(Path(__file__)),'live_source_equal_frozen':checked,'GPU_pids_before_launch':[],
        'prior_native_external_review':str(external),'prior_native_external_review_sha256':sha(external),
        'scope':'Independent8Kconditioned graph physical-traffic replication only; native functional capture transfers no timing qualification. No cleanBW or context ratio.'})
    result=dict(status='initializing',GPU_uuid=UUID,source_identity=NUM,context=8192,
        complete_counter_acquisition_set=False,scientific_timing_qualified=False,
        clean_bandwidth_GB_s=None,primary_J_per_token=None,acquisitions=[],
        scope='Physical DRAM/L2counts for conditioned optimized fullGPUticks4-6only. No matched clean3tick denominator,intrusion/clock-qualified BW,energy or causal context comparison.')
    try:
        from types import SimpleNamespace
        from h200_native_counter_campaign import main as native_counter
        from h200_short_traffic_campaign import replay_receipts
        native_counter(SimpleNamespace(root=root,session=path))
        native=load(root/'results/native_counter_disposition.json')
        assert native['status']=='permission_functional_counter_pilot_passed'
        limitation(root,'traffic8k_timing_join_pending',
            'Raw3tick physical byte counts have no matched clean3tick wall/clock endpoints and measured intrusion calibration; cleanGB/s and energy stayNA.',
            'results/P2a_graph_b1_c8192_a*.json',
            'Fresh currentUUID/source known-byte control, actual graph placement proof, full64strict dualHF and3independent raw ranges. Prior single8Kcapture and rejected timing cohorts retained separately.',
            'Versioned exact-window timing/clock/intrusion adapter at safe source boundary; no63tick/profiler denominator or crossUUID/source pooling.')
        pilot=worker.case('graph',1.,0,pilot=True,stock=True,suffix='_traffic8k_pilot',context=8192,conditioned=True)
        assert pilot['qualified'] and worker.reference(pilot['run'],'traffic8k_pilot')
        reference=load(pilot['run']);expected=reference['cases'][0]
        assert expected['context_length']==8192 and expected['generated_tokens']==64
        worker.expected=expected['trials'][0]['output_ids']
        result['current_reference']=dict(run=pilot['run'],sha256=sha(pilot['run']),actual_graph_placement=pilot['placement_passed'])
        publish(root,'H200 R24traffic8K: preserve known-byte permission, actual graph placement and full64dualHF gates')
        observed=[]
        for acquisition in range(3):
            available=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
            estimate=max(600,max(observed)*1.25+180) if observed else 900
            write(root/'results/acquisition_budget.json',dict(acquisition=acquisition,available_s=available,
                estimated_next_s=estimate,observed_s=observed,admitted=available>=estimate+120,
                scope='Scheduling estimate only; incomplete captures retained under preemption or deadline.'))
            if available<estimate+120:break
            began=time.monotonic()
            worker.traffic(engine='graph',context=8192,batch=1,acquisitions=[acquisition],
                reference_case=expected,include_l2=True,conditioned=True)
            source=root/'results'/f'P2a_graph_b1_c8192_a{acquisition}.json'
            value=load(source);assert value['status']=='complete'
            receipts=replay_receipts(worker,value,expected,reference['engine_settings'])
            row=dict(acquisition=acquisition,counter_result=str(source),sha256=sha(source),
                exact_replay_receipts=receipts,ranges=value['ranges'],elapsed_s=time.monotonic()-began,
                clean_bandwidth_GB_s=None)
            result['acquisitions'].append(row);observed.append(row['elapsed_s'])
            write(root/'results/traffic8k_capture.json',result)
            publish(root,f'H200 R24traffic8K: checkpoint independent physical acquisition{acquisition}; exact scope only')
        result.update(status='complete_capture_pending_independent_review' if len(observed)==3 else 'partial_budget',
            complete_counter_acquisition_set=len(observed)==3)
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,'traffic8k_controller',repr(error),'results/worker_outcome.json; logs and results/processes',
            'Frozen canonical counter/graph/HFproducers on assignedGPU0; independent actual source/output/phase/placement/permission and owned-process gates',
            'Review preserved first failure and partials before bounded repair; no cleanBW,timing or energy admission')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as f:f.write('\nActual disposition: '+json.dumps({k:v for k,v in result.items() if k!='acquisitions'})+'\n')
        publish(root,'H200 R24traffic8K: publish actual complete/partial physical capture; matched timing and energy remain unresolved')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);main(parser.parse_args().root)
