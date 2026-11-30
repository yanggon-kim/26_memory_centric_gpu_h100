"""Same allocated GPU1, frozen canonical producers; new explicit output length."""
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
UUID='GPU-49116497-5f1d-d130-c01b-e2e19509e8d6'


def command(args, timeout=30):
    return subprocess.run(list(map(str,args)),cwd=REPO,capture_output=True,text=True,check=True,timeout=timeout).stdout.strip()


def main(root):
    assert os.getuid()==3449576 and os.environ['SLURM_JOB_ID']=='16374593'
    core=REPO/'h200/20261130_job16374593_native_functional_c16384_eagerref_finite_distinct'
    assert len(list((core/'results').glob('archive_transfer_*.json')))==1, 'native core must be closed and sealed'
    external=REPO/'h200/20261127_resident_preparation/native_finite_review_preparation_16374593/results/external_review.json'
    assert json.loads(external.read_text())['status']=='external_functional_review_passed'
    prior=core/'finite/pair/consumer'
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
    assert cutoff-time.time()>=3000,'staged pilot/full-lengthHF/acquisition budget below50minutes'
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
    session.update(workspace='/tmp/h200_priority_3449576_16374593_1_longoutput2048_v1',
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
    from h200_priority_campaign import Worker,config,load,write,sha,valid_tokens,strict_reference_record,publish,limitation
    from h200_clock_conditioning_pilot import conditioning_gate
    from shoreline_campaign import clock_qualification
    from shoreline_statistics import hierarchical_interval
    worker=Worker(root,path)
    write(root/'environment/controller_admission.json',{'source_identity':NUM,'available_s':cutoff-time.time(),
        'controller_sha256':sha(Path(__file__)),'live_source_equal_frozen':checked,'GPU_pids_before_launch':[],
        'prior_native_external_review':str(external),'prior_native_external_review_sha256':sha(external),
        'scope':'Independent new2048-output eager baseline; native functional capture transfers no timing qualification. Older512cohort remains separate byUUID/source.'})
    rows=[];expected=None;pilot_elapsed=None;anchor={};result={'status':'initializing','complete_acquisition_set':False,'qualified_timing_baseline':False}
    def produce(label,trials):
        cfg=load(config(root,'eager',4096,trials,1));cfg.update(generated_tokens=2048,
            decode_conditioning={'protocol':'memory_settle_v3','seconds':1.0,'buffer_bytes':268435456,'scope':'conditioned_decode_only'})
        cfg_path=root/'configs'/(label+'.json');write(cfg_path,cfg);out=root/'runs'/label
        proc=worker.execute(label,[worker.py,worker.script/'controlled_vllm_experiments.py','--config',cfg_path,
            '--gpu-uuid',UUID,'--mode','timing','--generated-tokens','2048','--output',out],timeout=900)
        source=out/'run.json';data=load(source)
        assert proc['status']=='complete' and not proc['monitor']['failure']
        assert proc['source_freeze_identity']==NUM and data['hardware']['uuid']==UUID
        assert valid_tokens(data,expected) and conditioning_gate(data,True,trials)
        c=data['cases'][0];assert (c['batch_size'],c['context_length'],c['generated_tokens'])==(1,4096,2048)
        assert len(c['trials'])==trials and all(t['decode_iterations']==2047 for t in c['trials'])
        assert data['config']['precision']=='BF16' and data['config']['seed']==20261013
        assert data['engine_settings']['enforce_eager'] is True and data['engine_settings']['compilation_config']=={'mode':0}
        identity={'prompt_ids':c['prompt_ids'],'engine_settings':data['engine_settings'],'versions':data['versions'],
            'revision':data['config']['model_revision'],'model_config_sha256':data['config']['config_sha256']}
        if anchor:assert identity==anchor, 'pilot/acquisition input or effective runtime settings changed'
        else:anchor.update(identity)
        clock=clock_qualification(data,proc['monitor']['source'])
        row={'id':label,'gpu_uuid':UUID,'source_identity':NUM,'run':str(source),'run_sha256':sha(source),
            'process':str(root/'results/processes'/(label+'.json')),'clock':clock,'generated_tokens':2048,
            'timed_decode_ticks':2047,'timed_trials':trials,'step_ms':[t['wall_ms']/2047 for t in c['trials']],
            'gpu_event_step_ms':[t['cuda_event_ms']/2047 for t in c['trials']],
            'tokens_s':[t['tokens_per_s'] for t in c['trials']],'producer_elapsed_s':proc['elapsed_s']}
        write(root/'results'/(label+'.json'),row);return row,data
    try:
        inventory=worker.execute('inventory',[worker.py,worker.script/'inventory.py','--gpu-uuid',UUID,'--check-cuda','--output',root/'environment/inventory.json'],timeout=180)
        assert inventory['status']=='complete'
        pilot,data=produce('P4b_eager2048_pilot',3);pilot_elapsed=pilot['producer_elapsed_s'];expected=data['cases'][0]['trials'][0]['output_ids']
        hf_path=root/'results/P4b_eager2048_pilot_hf.json'
        hf_proc=worker.execute('P4b_eager2048_pilot_hf',[worker.py,worker.script/'hf_full_reference.py','--source-run',pilot['run'],
            '--gpu-uuid',UUID,'--output',hf_path],timeout=1200)
        assert hf_proc['status']=='complete' and strict_reference_record(load(hf_path),pilot['run_sha256'])
        assert load(hf_path)['generated_tokens']==2048 and load(hf_path)['gpu_uuid']==UUID
        write(root/'results/pilot_gate.json',{'strict_full2048_dualHF':'passed','clock':pilot['clock'],'run':pilot['run'],
            'scope':'New output length2048; full-length original reference/clock gate, no old64-output reference substitution.'})
        publish(root,'H200 R24 new2048-output eager pilot: preserve full-length strictHF and unchanged clock disposition')
        if not pilot['clock']['passed']:
            limitation(root,'longoutput2048_pilot_clock','Original whole2047tick clock envelope failed; no quantitative expansion',
                'results/pilot_gate.json','Separate new output-length treatment with fixed memory_settle_v3 and full2048dynamic/unchangedStaticCache reference',
                'Retain failed pilot; no favorable-clock resampling or transfer to ordinary/optimized timing')
            result['status']='blocked_pilot_clock';return
        observed=[]
        for acquisition in range(3):
            available=worker.hs.verify_allocation()['effective_launch_cutoff_unix_s']-time.time()
            estimate=max(300,(max(observed)*1.25+60) if observed else pilot_elapsed*(13/6)*1.25+60)
            write(root/'results/acquisition_budget.json',{'acquisition':acquisition,'available_s':available,
                'estimated_next_s':estimate,'publication_margin_s':120,'admitted':available>=estimate+120,'observed_s':observed,
                'scope':'Staged analytical admission; all3independent acquisitions required, no guarantee against preemption.'})
            if available<estimate+120:break
            row,_=produce(f'P4b_eager2048_a{acquisition}',10);row['acquisition']=acquisition
            rows.append(row);observed.append(row['producer_elapsed_s']);write(root/'results/acquisitions.json',rows)
            publish(root,f'H200 R24 eager2048 acquisition{acquisition}: persist complete2047tick trials and original clock gate')
            if not row['clock']['passed']:break
        complete=len(rows)==3
        pooled={k:max(r['clock']['clocks'][k]['maximum'] for r in rows)/min(r['clock']['clocks'][k]['minimum'] for r in rows)
                for k in ('sm_clock_mhz','memory_clock_mhz')} if rows and all('clocks' in r['clock'] for r in rows) else {}
        qualified=complete and all(r['clock']['passed'] for r in rows) and len(pooled)==2 and all(v<=1.05 for v in pooled.values())
        result.update(status='completed' if qualified else 'partial_or_clock_unqualified',complete_acquisition_set=complete,
            qualified_timing_baseline=qualified,acquisitions=len(rows),pooled_clock_ratios=pooled,
            generated_tokens=2048,timed_ticks_per_trial=2047,conditioning='memory_settle_v3',rows=rows,
            scope='Aggregate fullGPU conditioned eager decode only. No per-token tails,8Kprompt injection,other512/4096outputs,cleanserving,physicalBW or primaryenergy qualification.')
        if qualified:
            result.update(ms_per_tick=hierarchical_interval([r['step_ms'] for r in rows]),tokens_per_s=hierarchical_interval([r['tokens_s'] for r in rows]))
        if not qualified:limitation(root,'longoutput2048_cohort','Three-acquisition and pooled original clock qualification did not all pass',
            'results/acquisitions.json; results/acquisition_budget.json','Fresh output2048cohort, full-length strict dualHF and unchanged3x10/clock/source/UUID/isolation rules',
            'Preserve partials and rejected clocks; no interpolation, resampling or crossUUID/source pooling')
    except BaseException as error:
        result.update(status='failed_or_partial',error=repr(error))
        limitation(root,'longoutput2048_controller',repr(error),'logs and results/processes',
            'Canonical frozen producers and original full-length output/phase/source/clock/isolation gates; own new output length',
            'Inspect actual first failure and retain partials before a bounded identified repair')
        raise
    finally:
        write(root/'results/worker_outcome.json',result)
        with (root/'analysis/report.md').open('a') as stream:stream.write('\n## Actual disposition\n\n'+json.dumps({k:v for k,v in result.items() if k!='rows'})+'\n')
        publish(root,'H200 R24 eager2048: publish actual completed or blocked baseline and remaining tail/injection scope')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
