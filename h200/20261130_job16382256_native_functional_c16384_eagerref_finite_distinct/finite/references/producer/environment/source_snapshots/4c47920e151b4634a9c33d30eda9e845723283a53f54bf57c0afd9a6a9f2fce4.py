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


def main(args):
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
    assert cutoff-time.time()>1830, 'complete finite functional pilot does not fit'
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
    report=root/'analysis/report.md'
    report.write_text('# Concurrent native finite functional pilot\n\n'+outcome['scope']+'\n')
    write(root/'results/outcome.json',outcome)
    try:
        bases={role:path.parent for role,path in zip(('producer','consumer'),args.source_session)}
        references=acquire(root/'references',bases,template,args.contexts,args.generated_tokens,cutoff)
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
        paired=root/'pair';paired.mkdir()
        for name in ('results','logs','analysis'):(paired/name).mkdir()
        for role,base in bases.items():copy_role(base,paired/role)
        outcome['status']='running_intrusive_pair';write(root/'results/outcome.json',outcome)
        supervision=run(paired,pair,660,cutoff)
        outcome.update(status=supervision['status'],supervision=str(paired/'results/finite_pair_supervision.json'),
            supervision_sha256=sha(paired/'results/finite_pair_supervision.json'))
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
    args=parser.parse_args();assert len(args.source_session)==2
    main(args)
