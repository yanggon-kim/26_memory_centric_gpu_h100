"""Prospective bounded one-request reference orchestration; not wired to a job.

Caller supplies its freshly allocated, frozen Worker and owns its run root.
No Slurm submission, source promotion or publication occurs here. Parent must
publish/archive the returned completed, failed or deferred evidence unit.
"""
import datetime as dt
import json
import os
from pathlib import Path
import socket
import time
import traceback
from h200_portable_reference_config import build
from h200_portable_reference_plan import digest
from h200_full_reference_contract import read_reference
from h200_priority_campaign import PACKAGE,load,write,sha,valid_tokens,limitation

REQUIRED=('controlled_vllm_experiments.py','hf_full_reference.py',
    'h200_portable_reference_config.py','h200_portable_prompt_contract.py',
    'h200_full_reference_contract.py','h200_portable_serving_trace.py',
    'h200_portable_reference_capture.py','h200_portable_reference_plan.py',
    'h200_amd_trace_source.py','h200_session.py','h200_priority_campaign.py')


def capture_one(worker,template,trace_path,request_id,source_timeout_s,hf_timeout_s,cutoff_unix_s):
    root=Path(worker.root).resolve();session=worker.settings
    assert root.is_relative_to(PACKAGE/'h200')
    assert load(root/'session.json')==session
    job=os.environ.get('SLURM_JOB_ID','');assert job.isdigit() and session['slurm_job_id']==job
    assert session['expected_hostname']==socket.gethostname()
    assert worker.uuid==session['gpu_uuid'] and worker.uuid.startswith('GPU-')
    assert Path(worker.script).resolve()==Path(session['frozen_source_root']).resolve()/'scripts'
    # The current queued source lacks these promoted adapters: reject before
    # modifying its root or launching anything. Future freezes must pin all.
    for name in REQUIRED:
        assert sha(PACKAGE/'scripts'/name)==sha(Path(worker.script)/name), 'unpromoted or changed frozen adapter'
    assert sha(Path(__file__))==sha(Path(worker.script)/Path(__file__).name), 'loaded collector differs from frozen source'
    assert all(type(v) is int and 1<=v<=3600 for v in (source_timeout_s,hf_timeout_s))
    cutoff=min(cutoff_unix_s,dt.datetime.fromisoformat(session['launch_cutoff']).timestamp())
    config,selection=build(template,trace_path,request_id)
    trace=load(Path(trace_path))
    assert sha(Path(trace_path))==selection['selection']['file_sha256'], 'trace changed before capture'
    request=next(q for q in trace['requests'] if q['id']==request_id)
    contract={'model':trace['model'],'seed':20261013,
        'prompt_ids':request['prompt_ids'],
        'max_tokens':config['generated_tokens'],'greedy':True,'ignore_eos':True,
        'repetition_penalty':1.,'prefix_cache':False,'split':selection['selection']['split']}
    label='portable_reference_'+digest(contract)[:16]
    result_path=root/'results'/(label+'_capture.json');assert not result_path.exists(), 'immutable attempt label already exists'
    result={'status':'checking_complete_case_budget','job_id':job,'gpu_uuid':worker.uuid,
        'input_contract_sha256':digest(contract),'selection':selection,'source_timeout_s':source_timeout_s,
        'hf_timeout_s':hf_timeout_s,'cutoff_unix_s':cutoff,'GPU_controller_invoked':False,
        'reference_qualified':False,'performance_qualified':False,'serving_qualified':False,
        'implementation_sha256':sha(Path(__file__))}
    try:
        assert cutoff-time.time()>=source_timeout_s+hf_timeout_s+60, 'complete source and both-reference-route budget does not fit'
        cfg=root/'configs'/(label+'.json')
        with cfg.open('x') as stream:json.dump(config,stream,indent=2);stream.write('\n')
        source=root/'runs'/label/'run.json';hf=root/'results'/(label+'_hf.json')
        source_cmd=[worker.py,worker.script/'controlled_vllm_experiments.py','--config',cfg,
            '--gpu-uuid',worker.uuid,'--output',source.parent,'--mode','timing',
            '--generated-tokens',str(config['generated_tokens'])]
        result.update(status='running_full_source',config=str(cfg),config_sha256=sha(cfg),
            source_command=list(map(str,source_cmd)),GPU_controller_invoked=True)
        write(result_path,result)
        process=worker.execute(label,source_cmd,gpu=True,timeout=source_timeout_s)
        assert process['status']=='complete' and valid_tokens(load(source)), 'full source failed or incomplete'
        assert cutoff-time.time()>=hf_timeout_s+30, 'complete independent reference budget no longer fits'
        hf_cmd=[worker.py,worker.script/'hf_full_reference.py','--source-run',source,
            '--gpu-uuid',worker.uuid,'--output',hf]
        result.update(status='running_full_independent_references',HF_command=list(map(str,hf_cmd)))
        write(result_path,result)
        process=worker.execute(label+'_hf',hf_cmd,gpu=True,timeout=hf_timeout_s)
        assert process['status']=='complete', 'independent reference process failed or incomplete'
        review=read_reference(contract,source,sha(source),hf,sha(hf))
        assert review['full_output_contract_passed'] is True
        assert sha(Path(trace_path))==selection['selection']['file_sha256'], 'original trace changed during capture'
        result.update(status='full_output_reference_passed',reference_qualified=True,review=review)
    except Exception as error:
        result.update(status='reference_blocked_or_partial',error=str(error),traceback=traceback.format_exc())
        write(result_path,result)
        limitation(root,label,str(error),str(result_path.relative_to(root)),
            'Original full portable request, explicit bounded source/HF processes, fresh session and strict full-token/provenance reader; retained all partial outputs',
            'Inspect the failed gate; preserve original lengths/outputs and qualify complete source/default dynamic/unchanged StaticCache on an allocated device before serving. No reference-only timing or goodput acceptance.')
    finally:
        result['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat();write(result_path,result)
        with (root/'analysis/report.md').open('a') as stream:
            stream.write('\nPortable full-request reference '+label+': '+result['status']+
                '; full output count='+str(config['generated_tokens'])+
                '; performance/serving qualification remains false. Evidence: results/'+result_path.name+'.\n')
    return result
