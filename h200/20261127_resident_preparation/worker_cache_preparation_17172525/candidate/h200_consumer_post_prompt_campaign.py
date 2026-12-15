"""Unactivated future two-H200 pilot for a separately declared consumer component.

Source registration and fresh same-allocation functional proofs are mandatory.
This launches no quantitative cohort and never admits producer/serving results.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback

import consumer_post_prompt_contract as contract

SOURCE_AT_IMPORT=Path(__file__).read_bytes()
EXTRA=('consumer_post_prompt_contract.py','h200_consumer_post_prompt_campaign.py','h200_consumer_post_prompt_review.py',
    'h200_consumer_post_prompt_quant.py','h200_consumer_post_prompt_quant_review.py')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def module(path):
    spec=importlib.util.spec_from_file_location('consumer_scope_'+sha(path),path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def extra_source_gate(repository,admission,sessions):
    files=admission['numerical_files']
    expected={name:files['scripts/'+name] for name in EXTRA}
    assert hashlib.sha256(SOURCE_AT_IMPORT).hexdigest()==expected[Path(__file__).name]
    assert sha(contract.__file__)==expected['consumer_post_prompt_contract.py']
    for name,digest in expected.items():
        assert sha(repository/'scripts'/name)==digest
        for session in sessions.values():
            assert sha(Path(session['frozen_source_root'])/'scripts'/name)==digest
    return expected

def limitation(repository,root,error,base):
    detail=dict(protocol=contract.PROTOCOL,error=repr(error),evidence=str(root/'results/worker_outcome.json'),
        conclusion_limit='No quantitative consumer, producer or serving admission.',
        tried='Predeclared consumer-only scope, registered frozen source, original full artifact reader and consumer clock envelope, synchronized real send completion before every selected call.',
        resume='Preserve original joint rejection and all partial arms; diagnose first failing gate before a distinct bounded repair. Full producer/connector and loaded goodput remain required.')
    base.write(root/'results/limitation.json',detail)
    with (root/'analysis/report.md').open('a') as stream:stream.write('\nLimitation: '+json.dumps(detail)+'\n')
    note='\nConsumer post-prompt pilot limitation: '+json.dumps(detail)+'\n'
    try:
        with (repository/'.git/h200_checkpoint.lock').open('a') as checkpoint:
            fcntl.flock(checkpoint,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (repository/'.git/h200_limitations.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                with (repository/'docs/h200_measurement_limitations_20261125.md').open('a') as stream:stream.write(note)
    except BlockingIOError:(root/'results/pending_central_limitation.txt').write_text(note)

def closed_publishers(root):
    from h200_process_group import members
    receipts=list((root/'pilot_publication/results').glob('publication_*.json'))
    receipts+=list((root.with_name(root.name+'_publication')/'results').glob('publication_*.json'))
    for path in receipts:
        record=load(path)
        assert record['status'] in ('completed','partial_or_failed')
        assert record['cleanup']['cleanup_complete'] and not record['cleanup']['remaining_live_pids']
        assert not members(record['pid']),'Nested publisher still has live writers'

def main(args):
    repository=args.repository.resolve();root=args.root.resolve()
    assert root.is_relative_to(repository/'h200') and not root.exists()
    base=module(repository/'scripts/h200_eager_worker_host_campaign.py')
    proof_paths=dict(item.split('=',1) for item in args.proof)
    assert len(proof_paths)==len(args.proof)==2 and set(proof_paths)=={'green132','green112'}
    proofs={arm:load(path) for arm,path in proof_paths.items()}
    source_paths=dict(item.split('=',1) for item in args.source_session)
    assert len(source_paths)==len(args.source_session)==2 and set(source_paths)=={'producer','consumer'}
    sessions={role:dict(load(path),_base=str(Path(path).parent)) for role,path in source_paths.items()}
    admitted=base.source_admission(repository/'scripts/h200_eager_worker_host_campaign.py',repository,sessions,proofs)
    extras=extra_source_gate(repository,admitted,sessions)
    currents=[load(Path(s['_base'])/'results/current_process.json') for s in sessions.values()]
    allocation=base.live_allocation(sessions,currents)
    assert len({s['gpu_uuid'] for s in sessions.values()})==2
    prospective=dict(protocol=contract.PROTOCOL,status='declared_before_model_launch',created_unix_ns=time.time_ns(),
        job_id=allocation['job_id'],numerical_identity=admitted['numerical_identity'],extra_source_sha256=extras,
        declaration=contract.DECLARATION)
    root.mkdir()
    for name in ('results','environment','analysis','logs'):(root/name).mkdir()
    base.write(root/'environment/consumer_scope.json',prospective)
    (root/'environment/scope_controller_source.py').write_bytes(SOURCE_AT_IMPORT)
    (root/'analysis/report.md').write_text('# Prospective consumer post-prompt host-call pilot\n\n'
        'Two owned H200s; realKV; explicit eager; context4096; green132/green112; two fixed full64reference documents. '
        'One acquisition with3warmup/3timed trials per document/control. Select only the62post-prompt consumer engine calls, '
        'each after synchronized send completion. Keep first handoff and producer clocks/results separate. '
        'Original artifact/output/source/process/monitor/isolation checks and the full consumer5%clock envelope remain mandatory. '
        'Pilot runtime eligibility only; no GPU-event timing, quantitative performance, producer penalty, goodput or energy admission. '
        'Full campaign scope remains required.\n')
    outcome=dict(status='starting_prospective_consumer_pilot',protocol=contract.PROTOCOL,mode='pilot',
        clean_timing_qualified=False,performance_qualified=False,serving_qualified=False,primary_J_per_token=None)
    base.write(root/'results/worker_outcome.json',outcome)
    failure=None
    try:
        child=argparse.Namespace(repository=repository,root=root/'pilot',question='decoder_full_vs_restricted',
            proof=args.proof,source_session=args.source_session)
        base.main(child)
        closed_publishers(root)
        reviewer=module(repository/'scripts/h200_consumer_post_prompt_review.py')
        result=reviewer.review(root,repository)
        base.write(root/'results/consumer_scope_review.json',result)
        assert result['eligible_for_separately_declared_fresh3x10']
        outcome.update(status='prospective_consumer_pilot_runtime_passed_quantitative_pending',
            original_joint_clock_envelopes_passed=result['original_joint_clock_envelopes_passed'],
            original_joint_rejection_changed=False,
            next_required='Versioned fixed3acquisition/10timed consumer-only comparison, with same-device full references and all scientific gates. Producer penalty and loaded serving remain separate required cases.')
    except BaseException as error:
        failure=error;outcome.update(status='partial_or_failed',error=repr(error),traceback=traceback.format_exc())
        limitation(repository,root,error,base)
        raise
    finally:
        base.write(root/'results/worker_outcome.json',outcome)
        closed_publishers(root)
        if allocation['effective_launch_cutoff_unix_s']-time.time()>660 and not isinstance(failure,(SystemExit,KeyboardInterrupt)):
            base.checkpoint(repository,root,'consumer_scope_terminal')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',type=Path,required=True);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--proof',action='append',required=True);parser.add_argument('--source-session',action='append',required=True)
    main(parser.parse_args())
