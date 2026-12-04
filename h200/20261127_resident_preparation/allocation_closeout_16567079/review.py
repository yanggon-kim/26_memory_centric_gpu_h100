"""R32 terminal accounting/archive and pinned-source closeout, originals read only."""
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
JOB='16567079'
HELPER=ROOT.parent/'allocation_closeout_16473859/review.py'
spec=importlib.util.spec_from_file_location('R32_archive_helper',HELPER)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);reader.JOB=JOB

def main():
    result=subprocess.run(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],env={**os.environ,'TZ':'UTC'},capture_output=True,text=True,check=True)
    actual=reader.accounting(result.stdout)
    assert actual['terminal_state']=='COMPLETED' and actual['exit_code']=='0:0'
    roots=[REPO/'h200'/('20261203_job'+JOB+'_independent_cases'+suffix) for suffix in ('_competition','_serving','')]
    archives=[reader.verify_archive(root) for root in roots]
    for root,proof in zip(roots,archives):
        receipt=json.loads((REPO/proof['receipt']).read_text())
        for row in json.loads(Path(receipt['source_manifest']).read_text())['files']:
            assert reader.digest(root/row['path'])==row['sha256']
    outcomes=[json.loads((root/'results/worker_outcome.json').read_text()) for root in roots]
    assert outcomes[0]['status']==outcomes[1]['status']=='failed_or_partial'
    assert outcomes[2]['status']=='independent_cases_partial_or_failed' and outcomes[2]['safe_to_archive']
    assert all(x['exit_code']==1 for x in outcomes[2]['children'])
    assert all(x['passed'] and x['blocked'] is None for x in outcomes[2]['thermal_qualification'])
    hf=json.loads((roots[1]/'results/P3a_finite_a0_hf.json').read_text())
    manifest=json.loads((roots[1]/'runs/P3a_finite_a0/serving_load.json').read_text());assert len(manifest['captures'])==39
    declaration=json.loads((ROOT.parent/'independent_cases_preparation_16530714/results/activation.json').read_text())
    files=declaration['numerical_files'];actual_files={str(p.relative_to(REPO)):reader.digest(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
    assert actual_files==files and len(files)==320
    import hashlib
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();assert identity==declaration['numerical_identity']=='c2e241df308e6f9f2c371166a5ee0399c629207e105e723cf92b797e15973813'
    for name,expected in declaration['orchestration_files'].items():assert reader.digest(ROOT.parent/'independent_cases_preparation_16530714'/name)==expected
    record=dict(actual,reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),verified_archives=archives,coordinator_outcomes=outcomes,retained_serving_trace_count=39,independent_acquisitions_captured=1,full_reference=hf,numerical_identity=identity,numerical_file_count=320,original_run_metadata_changed=False,campaign_GPU_hours_updated=False,scientific_qualified=False,limitations=['Contention worker invalid CUDA context; absent per-trial failure directory','Serving reader integer versus float trace hash; clock qualification unresolved','Only one of three independent acquisitions captured'])
    for name in ('results','analysis'):(ROOT/name).mkdir(exist_ok=True)
    (ROOT/'results/final_slurm_accounting.psv').write_text(result.stdout)
    (ROOT/'results/closeout.json').write_text(json.dumps(record,indent=2)+'\n')
    (ROOT/'analysis/report.md').write_text('# R32 terminal allocation and failed-case closeout\n\nSlurm COMPLETED0:0 after '+str(actual['elapsed_s'])+' seconds, '+str(actual['allocated_gpu_hours'])+' allocated GPU-hours. The controller ended after case failures before preemption eligibility; this was not preemption. Three evidence archives and every member/local manifest input independently verified. Both thermal guards passed.\n\nContention native split probe passed, then first warmup worker context setup failed and failure reporting hit an absent directory. No usable NSYS pilot or contention performance qualification.\n\nServing acquisition0 captured all39traces and full64 DynamicCache/unchangedStaticCache reference passed. Its reader regenerated integer2 instead of CLI float2.0 and rejected trace hash identity before clocks. Exact original float trace hashes were reproduced separately; no original evidence changed. One acquisition cannot satisfy the required three. A corrected versioned reader must retain all correctness/provenance/clock/cleanup gates.\n\nSee observer report and central limitations register. Preserve full320-file source epoch before source repair/promotion; account allocation once. No clean decoder latency, sustainable goodput, physical bandwidth or primary energy claim follows. Next: review retained evidence and submit a bounded corrected source comparison after safe pull.\n')
    print(json.dumps(dict(status='terminal_archives_and_source_verified',**actual,archives_verified=3)))
if __name__=='__main__':main()
