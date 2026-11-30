"""Verify a sealed full4096 dual-HF reference without accepting timing cohorts."""
import argparse
import datetime as dt
import json
from pathlib import Path
from review_longoutput import (REPO,Reader,terminal,workload,full_hf,validate,
    valid_tokens,conditioning_gate,clock_qualification)


def review(root,job):
    parent=terminal(job);root=root.resolve();reader=Reader()
    session=reader.load(root/'session.json');assert session['slurm_job_id']==str(job)
    outcome=reader.load(root/'results/worker_outcome.json')
    assert outcome['status']=='full_length_reference_captured'
    assert outcome['generated_tokens']==4096 and not outcome['complete_acquisition_set']
    assert outcome['qualified_timing_baseline'] is False
    receipts=list((root/'results').glob('archive_transfer_*.json'));assert len(receipts)==1
    receipt=reader.load(receipts[0]);assert receipt['status']=='archive_transfer_verified'
    assert receipt['every_archive_member_verified']
    label='P4b_eager4096_pilot';pilot=reader.load(root/'results'/(label+'.json'))
    source=reader.load(pilot['run']);assert validate(Path(pilot['run']).parent)==1
    assert reader.inputs[str(Path(pilot['run']).resolve())]==pilot['run_sha256']
    workload(source,4096)
    process=reader.process(root,label,'controlled_vllm_experiments.py',session)
    assets=reader.assets(session)
    assert source['config']['model_path']==source['engine_settings']['model']==assets['model_path']
    expected=full_hf(reader,root,pilot['run'],label,session,4096)
    assert valid_tokens(source,expected) and conditioning_gate(source,True,3)
    assert clock_qualification(source,process['monitor']['source'])==pilot['clock'] and pilot['clock']['passed']
    reader.unchanged()
    return dict(status='full4096_dynamic_and_unchanged_StaticCache_reference_verified',parent=parent,
        reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),gpu_uuid=session['gpu_uuid'],
        source_identity=session['frozen_source_identity'],generated_tokens=4096,
        independent_timing_acquisitions=0,qualified_timing_baseline=False,
        source_run=pilot['run'],source_run_sha256=pilot['run_sha256'],
        input_sha256=reader.inputs,inputs_unchanged=True,
        scope='Full4096 exact functional reference and3trial pilot only. No3x10timing cohort, tail, injection, serving, physicalBW or energy acceptance.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('root','output'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--job',required=True);args=parser.parse_args()
    assert args.output.resolve().is_relative_to(REPO/'h200/20261127_resident_preparation')
    assert not args.output.resolve().is_relative_to(args.root.resolve())
    result=review(args.root,args.job)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2)
    print({k:v for k,v in result.items() if k!='input_sha256'})
