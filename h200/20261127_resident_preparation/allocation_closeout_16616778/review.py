"""R33 terminal accounting, archives and independent-result closeout."""
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE=HERE.parent
JOB='16616778'
spec=importlib.util.spec_from_file_location('R33_archive_closeout',BASE/'allocation_closeout_16473859/review.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);reader.JOB=JOB


def load(path):return json.loads(Path(path).read_text())


def main():
    result=subprocess.run(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],
                          env={**os.environ,'TZ':'UTC'},capture_output=True,text=True,check=True)
    actual=reader.accounting(result.stdout)
    assert actual['terminal_state']=='FAILED' and actual['exit_code']=='1:0' and actual['elapsed_s']==2365
    assert all(line.split('|')[1] not in ('RUNNING','PENDING','COMPLETING')for line in result.stdout.splitlines())
    parent=REPO/'h200/20261204_job16616778_contention_prefill'
    roots=[parent.with_name(parent.name+'_competition'),parent.with_name(parent.name+'_prefill_traffic'),parent,
           BASE/'job16616778_clean_contention',BASE/'source_epoch_preservation_676d_16616778']
    archives=[reader.verify_archive(root)for root in roots]
    for root,proof in zip(roots,archives):
        receipt=load(REPO/proof['receipt'])
        for row in load(receipt['source_manifest'])['files']:assert reader.digest(root/row['path'])==row['sha256']
    outcome=load(parent/'results/worker_outcome.json')
    assert outcome['safe_to_archive'] and all(c['exit_code']==0 for c in outcome['children'])
    assert all(r['passed'] and r['blocked'] is None for r in outcome['thermal_qualification'])
    declarations=load(BASE/'contention_prefill_preparation_16567079/results/activation.json')
    files={str(p.relative_to(REPO)):reader.digest(p)for folder in ('scripts','configs','patches')for p in(REPO/folder).rglob('*')
           if p.is_file() and '__pycache__' not in p.parts and p.suffix in('.py','.sh','.cu','.json','.txt','.patch')}
    assert files==declarations['numerical_files'] and len(files)==322
    identity=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    assert identity==declarations['numerical_identity']=='676d8de21e951cc681d6b629203e12c90ed73767708bedde3ed8720860f0bba6'
    for name,digest in declarations['orchestration_files'].items():assert reader.digest(BASE/'contention_prefill_preparation_16567079'/name)==digest
    references={name:BASE/path for name,path in {
        'pilot':'external_review_16616778/results/terminal_competition.json',
        'physical':'external_review_16616778/results/terminal_prefill_traffic.json',
        'physical_summary':'external_review_16616778/results/prefill_physical_summary.json',
        'clean_partial':'clean_contention_review_16616778/results/terminal_review.json'}.items()}
    reviews={name:load(path)for name,path in references.items()}
    assert len(reviews['pilot']['results'])==3 and all(r['clock']['passed']for r in reviews['pilot']['results'])
    assert reviews['physical']['complete_physical_prefill_totals_reproduced'] is True and len(reviews['physical']['results'])==6
    assert reviews['clean_partial']['complete_capture'] is False and reviews['clean_partial']['qualified_clean_timing_comparison'] is False
    assert len(reviews['clean_partial']['rows'])==5 and reviews['clean_partial']['summary'] is None
    for review in [reviews['pilot'],reviews['physical'],reviews['clean_partial']]:
        assert review['original_inputs_unchanged'] is True
        for path,digest in review['input_sha256'].items():assert reader.digest(Path(path))==digest
    record=dict(actual,reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),verified_archives=archives,
        numerical_identity=identity,numerical_file_count=322,parent_outcome=outcome,
        source_epoch_preserved=True,preempted=False,
        terminal_cause='Archive source280636889bytes exceeded default256MiB after completed original cases; recovered with explicit512MiB after storage inspection',
        scientific_disposition={'contention':'three-arm placement/overlap pilot independently reproduced; not quantitative',
            'prefill8K_physical':'three independent whole/chunk256 physical DRAM/L2 captures per arm independently reproduced',
            'clean_idle_memory':'five of six arms;50timed trials; final arm interrupted by parent failure; unqualified'},
        independent_reviews={name:dict(path=str(path.relative_to(REPO)),sha256=reader.digest(path))for name,path in references.items()},
        campaign_GPU_hours_updated=False,original_run_metadata_changed_by_this_review=False,
        qualified_physical_prefill_totals=True,qualified_clean_timing_comparison=False,
        ordinary_TTFT=None,achieved_HBM_GB_s=None,serving_goodput=None,primary_J_per_token=None)
    for name in('results','analysis'):(HERE/name).mkdir(exist_ok=True)
    (HERE/'results/final_slurm_accounting.psv').write_text(result.stdout)
    (HERE/'results/closeout.json').write_text(json.dumps(record,indent=2)+'\n')
    (HERE/'analysis/report.md').write_text('# R33 terminal closeout\n\nSlurm FAILED 1:0 after 2,365 seconds (39 minutes 25 seconds), charging 1.313888889 allocated GPU-hours. This was before first-hour preemption eligibility and was not policy preemption. Both original measurement children completed and thermal checks passed. An undersized archive source allowance failed closeout; the six-report prefill archive was recovered with an inspected 512 MiB allowance and unchanged strict checksum checks. All five evidence/source archives and every local manifest input independently verified.\n\nThe complete 8K whole/chunk256 physical DRAM/L2 comparison independently reproduced across three acquisitions per arm. Median DRAM reads are 672.062 GB and 2,178.543 GB respectively (decimal). These are selected complete-prompt-plus-first-token physical counts; no ordinary TTFT, clean latency, achieved bandwidth, sustainable goodput or primary energy follows. Full-process clocks and instrumented durations remain separate.\n\nAll three 80/52-SM eager contention pilot arms passed actual selected-kernel placement/overlap, full64 output/reference, clock and source checks. The explicit fresh-thread initialization repair passed its native probes. Pilots do not satisfy the quantitative three-acquisition gate.\n\nThe separate clean idle/memory follow-up retained five of six arms (50 timed trials) with reproduced outputs, source, allocation, process isolation, clocks and thermal checks. The parent closeout failure aborted the last arm. This comparison is incomplete and has no qualified final ratio or uncertainty interval. Preserve its partials; a new device requires a fresh complete cohort.\n\nNext: publish/account this closeout once, pull safely, version explicit archive budgets and put follow-up capture under the allocation parent lifecycle, then submit the next eligible two-H200 comparison. Canonical source remains 676d8de2 until all R33 evidence and readers are published.\n')
    print(json.dumps(dict(status='terminal_archives_source_and_reviews_verified',**actual,archives_verified=len(archives),qualified_physical_prefill_totals=True,qualified_clean_timing_comparison=False)))


if __name__=='__main__':main()
