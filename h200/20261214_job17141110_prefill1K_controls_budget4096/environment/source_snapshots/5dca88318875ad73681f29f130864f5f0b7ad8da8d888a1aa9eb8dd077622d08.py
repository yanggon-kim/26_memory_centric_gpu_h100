#!/usr/bin/env python3
"""Unsubmitted bounded concurrent native functional pilot, not performance.

Run only after safe promotion and source freezing, through the owning campaign
at an idle case boundary. No Slurm submission or source modification occurs.
"""
import argparse
import datetime as dt
import json
import importlib.util
import os
from pathlib import Path
import socket
import subprocess
import time
import traceback


"""Prospective eager functional arm scope, reference reuse and publication."""


def eager_arm(args):
    arm = getattr(args, 'eager_control_arm', None)
    semantic = getattr(args, 'finite_semantic_protocol', None)
    assert semantic in (None, 'native_finite_eager_module_NVTX_v2_outer_forward')
    reuse = getattr(args, 'reuse_eager_reference_root', None)
    if arm is None:
        assert reuse is None and semantic is None
        return None
    assert arm in ('stock', 'green132', 'green112')
    assert list(args.contexts) == [4096, 4096] and args.generated_tokens == 64
    plan = dict(arm=arm, requested_consumer_sm_count={'stock':None,'green132':132,'green112':112}[arm],
        scope='Intrusive all-eager B1/C4096 two-distinct-document/full64 real-KV functional control; stock full producer and one-seat consumer. No optimized, clean timing, loaded capacity, goodput or energy admission.')

    if semantic is not None:
        plan['finite_semantic_protocol'] = semantic
    return plan


def eager_workload_paths(script):
    import hashlib
    root = Path(script).resolve().parents[1]
    paths = [root/'configs/workloads'/('h200_eager_document'+str(i)+'.json') for i in (0,1)]
    expected = ['d4d233fd6dcc5f35391b1efb0d23e350bf13596dff43ee45f66dfb374a2da56f',
                '17a84c9fe56b0d702e33e23584f81ef655dc898fae374c0104ec7e6aaea2d139']
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==digest for path,digest in zip(paths,expected))
    return paths


def reuse_eager_references(root, sessions, configs):
    from h200_priority_campaign import load, sha, valid_tokens, strict_reference_record
    assert set(sessions)=={'producer','consumer'}
    root = Path(root).resolve()
    disposition = load(root/'reference_disposition.json')
    assert disposition['status']=='passed' and not disposition['errors']
    roles = ('producer','consumer')
    assert set(disposition['outcomes'])==set(roles)
    preflight = load(root/'eager_workload_preflight.json')
    assert preflight['status']=='CPU_tokenized_distinct_complete_inputs'
    assert preflight['GPU_execution'] is False and preflight['CUDA_initialized'] is False
    assert preflight['config_sha256']==sha(root/'eager_preflight_configs.json')
    assert load(root/'eager_preflight_configs.json')==configs
    assert len(preflight['rows'])==2
    results, prompts = [], []
    for role, config in zip(roles, configs):
        certificate = disposition['outcomes'][role]
        assert set(certificate)=={'reference_run','reference_run_sha256','HF_reference','HF_reference_sha256','reference_session','reference_session_sha256'}
        for name in ('reference_run','HF_reference','reference_session'):
            path = Path(certificate[name]).resolve()
            assert path.is_relative_to(root/role), 'reference escaped declared role root'
            assert sha(path)==certificate[name+'_sha256']
        reference = load(certificate['reference_run'])
        old = load(certificate['reference_session'])
        current = sessions[role]
        for key in ('slurm_job_id','expected_hostname','gpu_uuid','frozen_source_identity','python'):
            assert old[key]==current[key], 'reference belongs to a different allocation/runtime/source'
        assert reference['config']==config, 'reference inputs/settings differ'
        assert valid_tokens(reference)
        assert strict_reference_record(load(certificate['HF_reference']),certificate['reference_run_sha256'])
        case = reference['cases'][0]
        assert case['batch_size']==1 and case['context_length']==4096 and case['generated_tokens']==64
        expected = preflight['rows'][roles.index(role)]
        assert case['prompt_ids']==expected['prompt_ids'] and case['prompt_sha256']==expected['prompt_sha256']
        assert reference['workload']['file_sha256']==expected['workload_sha256']==config['eager_worker_input']['workload_sha256']
        assert reference['engine_settings']['enforce_eager'] is True
        assert reference['engine_settings']['max_num_seqs']==1
        prompts.append(case['prompt_ids'])
        results.append(dict(certificate))
    assert prompts[0]!=prompts[1]
    return results


def apply_eager_arm(pair, plan):
    pair = dict(pair)
    pair.update(eager_worker_profile='native_eager_client_and_drain_capture_v1',
        finite_completion_protocol='native_eager_finite_v1')
    if plan.get('finite_semantic_protocol') is not None:
        pair['finite_semantic_protocol'] = plan['finite_semantic_protocol']
    if plan['requested_consumer_sm_count'] is not None:
        pair['eager_decoder_allocation']=dict(protocol='native_eager_B1C4096_green_v1',
            requested_sm_count=plan['requested_consumer_sm_count'])
    return pair


def publish_eager_boundary(root, repository, cutoff):
    """Keep publication logs/receipts outside the checkpoint's input tree."""
    import sys
    from h200_priority_campaign import write, sha
    from h200_process_group import members, stop
    assert cutoff-time.time()>330, 'complete publication/cleanup bound does not fit'
    root, repository = Path(root).resolve(), Path(repository).resolve()
    folder = root.parent/(root.name+'_publication_receipts')
    folder.mkdir(exist_ok=False)
    receipt, log = folder/'publication.json', folder/'publication.log'
    command = [sys.executable,'-B',str(repository/'scripts/checkpoint_h200.py'),
        '--root',str(root),'--message','Publish bounded eager decode-worker functional control','--push']
    state = dict(status='starting',command=command,timeout_s=300,checkpoint_root=str(root))
    write(receipt,state)
    process = None
    try:
        with log.open('x') as stream:
            try:
                process=subprocess.Popen(command,cwd=repository,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                state['pid']=process.pid;write(receipt,state)
                assert process.wait(timeout=300)==0, 'checkpoint publication failed'
                assert not members(process.pid), 'publisher exited with live descendants'
            finally:
                if process is not None:state['cleanup']=stop(process,grace_s=5,kill_grace_s=5)
        lines=[line for line in log.read_text().splitlines() if line.strip()]
        result=json.loads(lines[-1])
        assert result['remote_verified'] is True and len(result['commit'])==40
        state.update(status='remote_verified_after_closed_publisher',remote_commit=result['commit'])
        return state
    except BaseException as error:
        state.update(status='partial_or_failed',error=repr(error))
        raise
    finally:
        if log.exists():state['log_sha256']=sha(log)
        if process is not None:state['returncode']=process.returncode
        write(receipt,state)


def main(args):
    plan=eager_arm(args)
    from native_finite_actor import pair_frozen_guard
    sessions={role:json.loads(path.read_text()) for role,path in
              zip(('producer','consumer'),args.source_session)}
    source_admission=pair_frozen_guard(__file__,sessions)
    repository=args.repository.resolve()
    assert args.root.resolve().is_relative_to(repository/'h200')
    # Reuse the byte-identical live reporting helper so its cooperative lock
    # and central register target the real repository, rather than /tmp/frozen.
    reporting_source=repository/'scripts/h200_priority_campaign.py'
    assert reporting_source.read_bytes()==Path(__file__).with_name('h200_priority_campaign.py').read_bytes()
    spec=importlib.util.spec_from_file_location('h200_finite_live_reporting',reporting_source)
    reporting=importlib.util.module_from_spec(spec);spec.loader.exec_module(reporting)
    # Import session module only after binding its actual current role.
    os.environ['H200_SESSION_CONFIG']=str(args.source_session[0])
    from h200_priority_campaign import load, write, sha
    from h200_native_transport_pair import validate_sources, choose_ports
    from h200_locality_bootstrap import relocate_model
    from native_finite_references import acquire
    from native_finite_pair import run
    from h200_native_functional_campaign import copy_role
    state_text=subprocess.check_output(['scontrol','show','job','-o',os.environ['SLURM_JOB_ID']],text=True,timeout=25)
    validate_sources(list(sessions.values()),[load(path.parent/'results/current_process.json')
        for path in args.source_session],os.environ['SLURM_JOB_ID'],socket.gethostname(),os.getuid(),state_text)
    cutoff=min(dt.datetime.fromisoformat(session['launch_cutoff']).timestamp() for session in sessions.values())
    # Actor supervisors independently recheck live Slurm cutoff and isolation.
    # Leave the complete reference + native-pair bounds; never truncate counts.
    required=(1530 if args.reuse_eager_reference_root else 2640) if plan else 1830
    assert cutoff-time.time()>required, 'complete finite functional pilot and publication do not fit'
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=False)
    for name in ('results','logs','analysis'):(root/name).mkdir()
    write(root/'results/controller_source_admission.json',source_admission)
    component_path=args.component_review.resolve();component=load(component_path)
    assert component['status']=='known_data_transport_functional_review_passed'
    assert component['job_id']==os.environ['SLURM_JOB_ID']
    assert set(component['gpu_uuids'])=={session['gpu_uuid'] for session in sessions.values()}
    template=relocate_model(load(args.reference_template))
    outcome=dict(status='acquiring_distinct_references',performance_qualified=False,
        primary_J_per_token=None,clean_decoder_GPU_step_ms=None,
        reference_template=str(args.reference_template),reference_template_sha256=sha(args.reference_template),
        component_review=str(component_path),component_review_sha256=sha(component_path),
        job_id=os.environ['SLURM_JOB_ID'],contexts=args.contexts,generated_tokens=args.generated_tokens,
        scope='One intrusive concurrent functional pilot. No independent timing acquisitions, clean decoder latency, deployed goodput, energy or capacity acceptance.')
    if plan is not None:
        outcome.update(eager_control=plan,scope=plan['scope'])
    report=root/'analysis/report.md'
    report.write_text('# Concurrent native finite functional pilot\n\n'+outcome['scope']+'\n')
    write(root/'results/outcome.json',outcome)
    try:
        bases={role:path.parent for role,path in zip(('producer','consumer'),args.source_session)}
        if plan is None:
            references=acquire(root/'references',bases,template,args.contexts,args.generated_tokens,cutoff)
        else:
            from native_finite_references import eager_control_configs
            workloads=eager_workload_paths(__file__)
            configs=eager_control_configs(template,args.contexts,args.generated_tokens,workloads)
            if args.reuse_eager_reference_root:
                references=reuse_eager_references(args.reuse_eager_reference_root,sessions,configs)
                outcome['reused_reference_root']=str(args.reuse_eager_reference_root.resolve())
                outcome['reused_reference_disposition_sha256']=sha(args.reuse_eager_reference_root/'reference_disposition.json')
            else:
                references=acquire(root/'references',bases,template,args.contexts,args.generated_tokens,cutoff,
                    eager_worker_control=True,workload_files=workloads)
        ports=choose_ports();prefix='h200_distinct_'+os.environ['SLURM_JOB_ID']+'_'+str(time.time_ns())
        from h200_native_pd_contract import request_id
        roles={role:dict(gpu_uuid=session['gpu_uuid'],port=port) for (role,session),port in zip(sessions.items(),ports)}
        requests=[]
        for index,reference in enumerate(references):
            rid=request_id(prefix+'_'+str(index),'127.0.0.1',ports[0],'127.0.0.1',ports[1])
            requests.append(dict(reference,id=rid,offered_s=index*.1))
        pair=dict(protocol='native_distinct_finite_functional_v1',payload_proof=True,
            synthetic_payload=False,job_id=os.environ['SLURM_JOB_ID'],hostname=socket.gethostname(),
            host='127.0.0.1',roles=roles,request_prefix=prefix,requests=requests,
            trace_timeout_s=300,component_review=str(component_path),component_review_sha256=sha(component_path),
            shared_directory=str(root/'pair/shared'))
        if plan is not None:pair=apply_eager_arm(pair,plan)
        paired=root/'pair';paired.mkdir()
        for name in ('results','logs','analysis'):(paired/name).mkdir()
        for role,base in bases.items():copy_role(base,paired/role)
        outcome['status']='running_intrusive_pair';write(root/'results/outcome.json',outcome)
        supervision=run(paired,pair,660,cutoff,profile_eager=True) if plan else run(paired,pair,660,cutoff)
        outcome.update(status=supervision['status'],supervision=str(paired/'results/finite_pair_supervision.json'),
            supervision_sha256=sha(paired/'results/finite_pair_supervision.json'))
        if supervision.get('semantic_diagnostics') is not None:
            outcome['semantic_diagnostics'] = supervision['semantic_diagnostics']
        if plan is not None:
            outcome['publication_receipts']=str(root.parent/(root.name+'_publication_receipts'))
            report.write_text(report.read_text()+'\nCompleted intrusive functional arm '+plan['arm']+'. Actual decoder/helper kernel grants require independent review; clean timing, loaded goodput and energy remain unqualified.\n')
            write(root/'results/outcome.json',outcome)
            publish_eager_boundary(root,repository,cutoff)
    except BaseException as error:
        outcome.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc())
        write(root/'results/outcome.json',outcome)
        reporting.limitation(root,'native_distinct_finite_functional',repr(error),
            'results/outcome.json and child process/run records',
            'Distinct current-allocation strict references, two supervised actors, descriptor-bound ready/start and intrusive per-request payload/phase review; all partial requests retained',
            'Review first failed stage and prepare a bounded repair in a new identified cohort; performance, clock, intrusion and energy gates remain separate')
        raise
    finally:
        write(root/'results/outcome.json',outcome)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--repository',type=Path,required=True)
    parser.add_argument('--source-session',type=Path,action='append',required=True)
    parser.add_argument('--component-review',type=Path,required=True)
    parser.add_argument('--reference-template',type=Path,required=True)
    parser.add_argument('--contexts',type=int,nargs=2,default=[16368,16384])
    parser.add_argument('--generated-tokens',type=int,default=64)
    parser.add_argument('--eager-control-arm',choices=('stock','green132','green112'))
    parser.add_argument('--reuse-eager-reference-root',type=Path)
    args=parser.parse_args();assert len(args.source_session)==2
    main(args)
