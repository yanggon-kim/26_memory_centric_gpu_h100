"""Terminal-only audit of R40 rejected model helper; no performance qualification."""
import datetime as dt
import json
from pathlib import Path
import subprocess
from read_common import HERE, REPO, JOB, NUM, load, sha, terminal
from read_startup import stages


def main():
    raw = subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    terminal(raw)
    closeout_path = HERE.parent/'allocation_closeout_16775102/results/partial_terminal_check.json'
    closeout = load(closeout_path)
    assert closeout['status']=='terminal_partial_disposition_archives_verified'
    assert closeout['job_id']==JOB and closeout['local_campaign_writers']==[]
    assert len(closeout['archives'])==3
    preserved_path = HERE.parent/'source_epoch_preservation_579b_16775102/results/preservation.json'
    preserved = load(preserved_path)
    assert preserved['numerical_identity']==NUM
    assert (preserved['numerical_files'],preserved['private_files'])==(333,28)
    for row in preserved['records']:
        assert sha(preserved_path.parents[1]/row['preserved'])==row['sha256']
    startup_path=HERE/'results/startup_audit.json';startup=load(startup_path)
    assert startup['status']=='terminal_startup_protocol_audited' and startup['serialized_NCU_launch_verified']
    for path,digest in startup['evidence_sha256'].items(): assert sha(REPO/path)==digest
    root=REPO/'h200/20261208_job16775102_paired_pipeline_model_clock/model_phase'
    label='stock_model_phase_a0'
    p=root/'results/processes'/(label+'.json');process=load(p)
    assert process['status']=='failed' and process['exit_code']==1
    assert process['source_freeze_identity']==NUM
    assert process['monitor']['failure'] is None
    log=root/process['log'];assert sha(log)==process['log_sha256']
    text=log.read_text(errors='replace')
    events=stages(text);assert any(r['stage']=='llm_init_return' for r in events)
    assert 'assert internal == request_id' in text
    ledger_path=root/'runs'/label/'model_prefill_clock.json';ledger=load(ledger_path)
    assert ledger['status']=='failed_or_partial' and len(ledger['records'])==1
    row=ledger['records'][0]
    assert row['prefix']=='B1C16384_warmup0' and row['status']=='failed_or_partial'
    assert row['raw_conditioning']==[] and 'assert internal == request_id' in row['traceback']
    run_path=root/'runs'/label/'run.json';run=load(run_path)
    assert run['status']=='running' and run['engine_client_class']=='InprocClient'
    assert len(run['cases'])==1 and run['cases'][0]['trials']==[] and run['cases'][0]['warmup_output_ids']==[]
    paths=[closeout_path,preserved_path,startup_path,p,log,ledger_path,run_path]
    out=dict(status='terminal_model_request_identity_failure_audited',job_id=JOB,numerical_identity=NUM,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),engine_initialization_returned=True,
        completed_conditioning_requests=0,completed_target_trials=0,engine_client_class=run['engine_client_class'],
        evidence_sha256={str(p.relative_to(REPO)):sha(p) for p in paths},
        failure='Invalid internal-versus-external request identity equality assertion before first warmup',
        limitation='Internal return value was not logged; pinned source inspection explains invalid equality. No clock rejection or causal startup repair claim.',
        performance_qualified=False,serving_qualified=False,physical_traffic_qualified=False,primary_J_per_token=None,
        source_preservation_verified=True,reviewer_sha256=sha(Path(__file__)),
        next='Version an exact internal-to-external mapping validation with unchanged strict output/prompt/token/drain gates, then bounded fresh pilot')
    with (HERE/'results/model_failure_audit.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=out['status'],completed_target_trials=0,performance_qualified=False)))


if __name__=='__main__':main()
