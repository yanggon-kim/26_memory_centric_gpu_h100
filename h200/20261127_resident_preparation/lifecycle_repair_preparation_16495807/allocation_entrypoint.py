"""Fresh two-H20016K prerequisites, bounded conditioned pilot, then fixed3x10."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

REPO=next(p for p in Path(__file__).resolve().parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import load,write,sha,publish,limitation
from thermal_guard import Guard

EXPECTED_NUM='199e840985ab8df83af4000f60b4b269ca5f2e663426fd6d26fabf7cbcd01a3e'
CONTEXT=16384

def allocation_gate(fields,job,hostname,uid,now):
    assert job.isdigit() and fields['JobId']==job and fields['JobState']=='RUNNING'
    assert uid==3449576 and fields['UserId'].endswith('('+str(uid)+')')
    assert fields['NodeList']==hostname.split('.')[0]
    tres=dict(p.split('=',1) for p in fields['AllocTRES'].split(',') if '=' in p)
    assert int(tres['gres/gpu'])==int(tres['gres/gpu:h200'])==2
    cutoff=dt.datetime.fromisoformat(fields['EndTime']).timestamp()-900
    assert cutoff-now>=4800,'fresh functional controls and complete bounded pilot do not fit'
    return cutoff

def pilot_gate(review):
    return (review.get('status')=='pilot_review_passed' and review.get('capture_complete_and_correct') is True
            and review.get('clock_gate_passed') is True and review.get('errors')==[]
            and review.get('same_GPU_stock_before_after_drift_ratio',float('inf'))<=1.05)

def quant_gate(estimate,available):
    return estimate['all_bounds_within_existing660second_watchdog'] and available>=estimate['required_s']+120

def source_identity():
    files={str(p.relative_to(REPO)):sha(p) for name in ('scripts','configs','patches') for p in (REPO/name).rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    assert identity==EXPECTED_NUM,'queued numerical source changed'
    return identity

def main(args):
    job=os.environ.get('SLURM_JOB_ID','');hostname=socket.gethostname()
    raw=subprocess.check_output(['timeout','25s','scontrol','show','job','-o',job],text=True)
    fields=dict(x.split('=',1) for x in raw.split() if '=' in x)
    cutoff=allocation_gate(fields,job,hostname,os.getuid(),time.time());identity=source_identity()
    progress=load(REPO/'h200/20261127_resident_preparation/results/campaign_progress.json')
    assert args.preceding_job in progress['closed_job_ids']
    visibility=load(os.environ['H200_VISIBILITY_MANIFEST'])
    assert visibility['slurm_job_id']==job and visibility['hostname']==hostname
    uuids=visibility['gpu_uuids'];assert len(set(uuids))==2
    date=f'{dt.datetime.now():%Y%m%d}'
    root=REPO/'h200'/f'{date}_job{job}_conditioned_producer'
    core=REPO/'h200'/f'{date}_job{job}_native_functional_c{CONTEXT}'
    pilot=root.with_name(root.name+'_pilot');quant=root.with_name(root.name+'_quant')
    for name in ('results','environment','logs','analysis'):(root/name).mkdir(parents=True,exist_ok=False)
    (root/'analysis/report.md').write_text('# Conditioned producer comparison\n\nFresh16KBF16/full64functional gates precede a bounded stock-before/realKVnative/stock-after pilot. Fixed1s/256MiBproducer-only prequeue conditioning is outside primary timing and raw-energy brackets. This is a distinct cache-history treatment, not an ordinary producer penalty, calibrated energy or serving goodput result. Only a fully passing pilot and measured complete3x10budget admit quantitative expansion. Original correctness/source/UUID/clock/isolation/drift/thermal gates remain. No unchanged favourable-clock retries or system changes.\n')
    write(root/'environment/admission.json',dict(job_id=job,slurm=raw,cutoff_unix_s=cutoff,numerical_source_identity=identity,
        preceding_job=args.preceding_job,uuid_roles=dict(producer=uuids[0],consumer=uuids[1]),
        orchestration_source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
    guards=[];stages=[];active=None;safe_to_seal=True
    outcome=dict(status='preparing',job_id=job,scientific_complete=False,performance_qualified=False,serving_qualified=False)
    def interrupted(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    def run_child(name,command,case,limit):
        nonlocal active,safe_to_seal
        assert all(g.blocked is None for g in guards)
        for guard in guards:guard.case=case
        env=os.environ.copy();env.pop('H200_SESSION_CONFIG',None)
        record=dict(name=name,root=str(case),command=list(map(str,command)),started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        stages.append(record);write(root/'results/stages.json',stages)
        with (root/'logs'/(name+'.log')).open('x') as stream:
            active=subprocess.Popen(record['command'],cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            record['pid']=active.pid;write(root/'results/stages.json',stages)
            deadline=min(cutoff,time.time()+limit)
            try:
                while active.poll() is None:
                    assert all(g.blocked is None for g in guards),'thermal monitor rejected active case'
                    assert time.time()<deadline,'protected controller deadline reached'
                    time.sleep(1)
                record['exit_code']=active.returncode
                assert active.returncode==0,name+' controller failed'
            finally:
                if active.poll() is None:
                    safe_to_seal=False
                    for guard in guards:guard.stop_numerical()
                    if os.getpgid(active.pid)==active.pid:os.killpg(active.pid,signal.SIGTERM)
                    try:active.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        if active.poll() is None and os.getpgid(active.pid)==active.pid:os.killpg(active.pid,signal.SIGKILL)
                        active.wait(timeout=10)
                record['exit_code']=active.returncode
                write(root/'results/stages.json',stages);active=None
    try:
        for i,uuid in enumerate(uuids):
            guard=Guard(dict(gpu_uuid=uuid,slurm_job_id=job),root/'environment'/('thermal_guard_gpu'+str(i)))
            guards.append(guard);guard.start()
        publish(root,'H200 conditioned producer: pin source, actual pair, treatment and pilot-first plan')
        run_child('functional',[sys.executable,REPO/'scripts/h200_native_functional_campaign.py','--context',str(CONTEXT),
            '--reference-engine','graph','--preceding-job',args.preceding_job],core,3200)
        assert load(core/'results/worker_outcome.json')['status']=='functional_prerequisites_passed'
        for index in range(2):assert load(core/f'gpu{index}/session.json')['frozen_source_identity']==identity
        receipts=list((core/'results').glob('archive_transfer_*.json'));assert len(receipts)==1 and load(receipts[0])['status']=='archive_transfer_verified'
        run_child('pilot',[sys.executable,REPO/'scripts/h200_producer_timing_followup.py','--functional-root',core,
            '--root',pilot,'--condition-producer-prequeue'],pilot,2400)
        reviewed=load(pilot/'results/producer_timing_CPU_review.json')
        write(root/'results/pilot_admission.json',dict(passed=pilot_gate(reviewed),review=str(pilot/'results/producer_timing_CPU_review.json'),review_sha256=sha(pilot/'results/producer_timing_CPU_review.json')))
        if not pilot_gate(reviewed):
            outcome.update(status='blocked_conditioned_pilot_gate',pilot_review=reviewed['status'])
            limitation(root,'conditioned_producer_pilot_gate','Original pilot correctness/clock/drift gates did not all pass',
                str(pilot/'results/producer_timing_CPU_review.json'),'One bounded distinct cache-history treatment; original pilot all-trial gates unchanged',
                'Preserve rejection; no unchanged favourable-clock retry or quantitative expansion. Advance another eligible comparison at terminal boundary.')
            return
        from h200_producer_quant_budget import budget
        estimate=budget(pilot);available=cutoff-time.time()
        write(root/'results/quant_admission.json',dict(estimate=estimate,available_s=available,admitted=quant_gate(estimate,available)))
        if not quant_gate(estimate,available):
            outcome.update(status='pilot_passed_quant_deferred_budget',runtime_estimate=estimate)
            limitation(root,'conditioned_producer_quant_budget','Complete3x10cohort does not fit remaining protected time or existing role watchdog',
                'results/quant_admission.json','Measured fresh pilot costs with full repetition count and120second parent margin',
                'Reuse only qualified pilot runtime bounds under exact source/settings gates in a fresh allocation; no performance sample transfer or shortened cohort.')
            return
        run_child('quant',[sys.executable,REPO/'scripts/h200_producer_quant_campaign.py','--functional-root',core,
            '--pilot-root',pilot,'--root',quant],quant,estimate['required_s']+120)
        reviewed=load(quant/'results/producer_quant_CPU_review.json')
        outcome.update(status='quant_complete_pending_external_review',performance_qualified=reviewed['performance_qualified'],
            quantitative_review=str(quant/'results/producer_quant_CPU_review.json'),quantitative_review_sha256=sha(quant/'results/producer_quant_CPU_review.json'))
    except BaseException as error:
        if isinstance(error,(SystemExit,KeyboardInterrupt)):safe_to_seal=False
        outcome.update(status='failed_or_partial',error=repr(error))
        limitation(root,'conditioned_producer_parent',repr(error),'logs; results/stages.json',
            'Fresh actual pair/source/functional controls, fixed treatment, unchanged correctness/clock/isolation/drift and thermal gates',
            'Inspect first failure and preserve partials at terminal allocation boundary; no unchanged favourable retry or successful measurement inference from exit code')
        raise
    finally:
        for guard in guards:guard.close()
        thermal=[dict(gpu_uuid=g.session['gpu_uuid'],passed=g.blocked is None,blocked=g.blocked,samples_sha256=sha(g.root/'samples.jsonl') if (g.root/'samples.jsonl').exists() else None) for g in guards]
        outcome.update(thermal_qualification=thermal,safe_to_archive_parent=safe_to_seal,stages=stages)
        if any(not row['passed'] for row in thermal):outcome['performance_qualified']=False
        write(root/'results/worker_outcome.json',outcome);write(root/'STATUS.json',outcome)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\nActual disposition: '+outcome['status']+'. See results/stages.json and each separate child review.\n')
        publish(root,'H200 conditioned producer: publish actual completed/blocked/partial stages')
        if safe_to_seal:
            from h200_sealed_handoff import archive_and_handoff
            archive_and_handoff(root)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preceding-job',required=True)
    main(parser.parse_args())
