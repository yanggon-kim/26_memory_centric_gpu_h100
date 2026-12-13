"""Read-only terminal functional review for the exact inactive 353-file proposal.

No source activation or submission. This adapts only the source-epoch contract;
all original terminal/archive/reference/process/monitor/semantic gates remain.
Clean pilot/fixed-cohort admission and serving remain separate.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import traceback
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
PREP=HERE.parent


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def dependencies():
    pins=load(HERE/'results/dependency_pin.json')
    assert len(pins)==5
    assert all(sha(PREP/name)==digest for name,digest in pins.items()),'registered reviewer/proposal changed'
    return pins


def source_contract(declaration,actual,private):
    dependencies()
    proposal=load(PREP/'owner_integration_preparation_17073275/results/source_preview.json')
    assert proposal['returncode']==0 and proposal['actual_canonical_activated'] is False
    assert proposal['GPU_execution'] is False and proposal['submitted_jobs']==0
    assert proposal['temporary_shadow_removed'] is True and proposal['pending_source_unchanged'] is True
    assert declaration['status']=='activated_for_future_submission'
    assert declaration['preceding_job']=='17073275'
    assert len(actual)==353 and actual==declaration['numerical_files']==proposal['numerical_sha256']
    identity=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
    assert identity==declaration['numerical_identity']==proposal['proposed_identity']
    assert len(private)==5 and private==declaration['orchestration_files']==proposal['private_sha256']
    return identity


def adapted_contracts(legacy):
    # Each preserved method retains its original module globals. Only the exact
    # source proposal changes; this is never a fallback for a failed old gate.
    return SimpleNamespace(sha=legacy.sha,load=legacy.load,terminal=legacy.terminal,
        terminal_before_read=legacy.terminal_before_read,closed_monitor=legacy.closed_monitor,
        process_contract=legacy.process_contract,source_contract=source_contract)


def review(parent,owner,job,declaration,arm,closure_record=None):
    assert job.isdigit() and arm in ('stock','green132','green112')
    pins=dependencies();own=sha(__file__);pin_sha=sha(HERE/'results/dependency_pin.json')
    legacy=module('registered_353_legacy_review',PREP/'outer_forward_review_preparation_17061439/review_arm.py')
    legacy.contracts=adapted_contracts(legacy.contracts)
    # The unchanged reviewer calls terminal_before_read before opening run roots.
    result=legacy.review(parent,owner,job,declaration,arm,closure_record)
    closure=module('registered_353_launch_closure',PREP/'outer_forward_launch_closure_preparation_17061439/launch_closure.py')
    joint=module('registered_353_joint_observations',PREP/'outer_forward_launch_closure_preparation_17061439/review_job.py')
    observations={}
    for role,profile in result['profiles'].items():
        evidence=closure.read(profile['export']['database'],profile['actor_pid'],'eager_worker_client_and_drain:'+role)
        observations[role]=dict(exported_record_closure=evidence,
            joint_module_launch_and_context_checks_observed=joint.joint_observations(profile,evidence,role,arm))
    assert all(sha(path)==digest for path,digest in result['input_sha256'].items())
    assert dependencies()==pins and sha(__file__)==own and sha(HERE/'results/dependency_pin.json')==pin_sha
    result.update(status='terminal_353_source_functional_module_and_launch_observations_reviewed',
        source_contract_scope='Exact prospective353numerical/5private proposal after job17073275; every original non-source gate preserved',
        source_adapter_sha256=own,dependency_pin_sha256=pin_sha,source_adapter_dependencies=pins,
        bidirectional_observations=observations,
        actual_decoder_kernel_restriction_qualified=False,trace_completeness_qualified=False,
        clean_timing_qualified=False,performance_qualified=False,serving_qualified=False,primary_J_per_token=None,
        scope='Terminal functional-source/archive/reference/process/closed-monitor/module/context/exported-record observations only. No clean pilot or quantitative sibling, producer penalty, restriction, traffic, TTFT/goodput, energy or complete campaign admission. Actual GPU validation and separate final semantic/intrusion assessment remain required.')
    return result


def record_limitation(output,result):
    import fcntl
    repo=next(p for p in HERE.parents if (p/'.git').is_dir())
    with (repo/'.git/h200_limitations.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (repo/'docs/h200_measurement_limitations_20261125.md').open('a') as stream:
            stream.write('\nProspective353-file terminal functional review: '+str(output.relative_to(repo))
                +' status='+result['status']+'; '+result.get('error',result['scope'])
                +'. Evidence: results/review.json and analysis/report.md. Preserved exact source, terminal, archive, process, correctness and module gates; resume after resolving the rejected or remaining semantic/intrusion/quantitative gates. No scientific qualification.\n')


def main(args):
    output=args.output_root.resolve();assert output.is_relative_to(PREP.resolve()) and not output.exists()
    try:result=review(args.parent,args.owner,args.job,args.declaration,args.arm,args.closure_record)
    except Exception as error:
        result=dict(status='terminal_353_functional_review_rejected',error=repr(error),traceback=traceback.format_exc(),
            scope='Review rejected; preserve original runs and resolve the failed gate before resuming.',
            actual_decoder_kernel_restriction_qualified=False,trace_completeness_qualified=False,
            clean_timing_qualified=False,performance_qualified=False,serving_qualified=False,primary_J_per_token=None)
    for name in ('results','analysis'):(output/name).mkdir(parents=True,exist_ok=False)
    (output/'results/review.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'analysis/report.md').write_text('# Terminal functional observations for prospective353-file epoch\n\n'+result['scope']+'\n\n'+result.get('error','')+'\n\nSee results/review.json for exact source, accounting, archives and observed/rejected gates. All scientific qualification flags remain false.\n')
    record_limitation(output,result)
    print(json.dumps(dict(status=result['status'],job=args.job,arm=args.arm)))
    return 1 if 'error' in result else 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','owner','declaration','output-root'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--job',required=True);p.add_argument('--arm',choices=('stock','green132','green112'),required=True)
    p.add_argument('--closure-record',type=Path)
    raise SystemExit(main(p.parse_args()))
