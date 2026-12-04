"""Terminal-only exact original-float trace review; sealed originals read only."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent/'independent_cases_preparation_16530714'
JOB='16567079'

def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode'],text=True)
    parent=[line.split('|') for line in raw.splitlines() if line.split('|')[0]==JOB]
    assert len(parent)==1 and parent[0][1]=='COMPLETED' and parent[0][2]=='0:0'
    path=HERE.parent/'independent_external_review_16567079/review.py'
    spec=importlib.util.spec_from_file_location('original_R32_external',path);external=importlib.util.module_from_spec(spec);spec.loader.exec_module(external)
    declaration=external.load(PREP/'results/activation.json')
    actual={str(p.relative_to(REPO)):external.digest(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    external.verify_declaration(declaration,actual)
    for name,expected in declaration['orchestration_files'].items():assert external.digest(PREP/name)==expected
    original=(PREP/'finite_review.py').read_text();candidate=(HERE/'finite_review.py').read_text()
    old="trace = make_trace(seed, 2, 12, row['phase'])";new="trace = make_trace(seed, 2.0, 12, row['phase'])"
    assert original.count(old)==1 and original.replace(old,new)==candidate
    root=REPO/'h200/20261203_job16567079_independent_cases_serving';parent_root=root.with_name(root.name.rsplit('_',1)[0])
    archive,before=external.sealed_snapshot(root);parent_archive,parent_before=external.sealed_snapshot(parent_root)
    session=external.load(root/'session.json');assert session['slurm_job_id']==JOB and session['frozen_source_identity']==external.NUM
    outcome=external.load(root/'results/worker_outcome.json');assert outcome['status']=='failed_or_partial' and outcome['error']=='AssertionError()'
    assert "finite_review.py" in outcome['traceback'] and "assert data['trace'] == trace" in outcome['traceback']
    parent_outcome=external.load(parent_root/'results/worker_outcome.json');assert parent_outcome['safe_to_archive']
    child=[x for x in parent_outcome['children'] if x['kind']=='serving'];assert len(child)==1 and child[0]['exit_code']==1
    thermal=[x for x in parent_outcome['thermal_qualification'] if x['gpu_uuid']==session['gpu_uuid']];assert len(thermal)==1 and thermal[0]['passed'] and thermal[0]['blocked'] is None
    sys.path.insert(0,str(REPO/'scripts'));sys.path.insert(0,str(HERE))
    from finite_review import review_acquisition
    from h200_review_native_model import verified_process
    source=root/'runs/P3a_finite_a0/run.json';anchor=external.load(source);expected=anchor['cases'][0]['trials'][0]['output_ids'][0]
    reference=external.prerequisite(root,'P3a_finite_a0',source,session)
    process=verified_process(root,'P3a_finite_a0','h200_serving_load.py',session)
    review=review_acquisition(root,source.parent,0,expected)
    assert external.snapshot(root)==before and external.snapshot(parent_root)==parent_before
    record=dict(status='retained_single_acquisition_reviewed_with_exact_float_trace_reproduction',reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id=JOB,source_identity=external.NUM,gpu_uuid=session['gpu_uuid'],reader_derivation=external.load(HERE/'results/reader_derivation.json'),full_reference=reference,process_provenance=process,archive=archive,parent_archive=parent_archive,thermal=thermal[0],acquisition=review,independent_acquisitions_captured=1,required_acquisitions=3,three_acquisition_comparison_qualified=False,ordinary_serving_qualified=False,decoder_step_latency_ms=None,primary_J_per_token=None,original_inputs_unchanged=True,original_controller_failure_retained=True)
    (HERE/'results/retained_acquisition_review.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(status=record['status'],clock=review['clock'],three_acquisition_comparison_qualified=False)))
if __name__=='__main__':main()
