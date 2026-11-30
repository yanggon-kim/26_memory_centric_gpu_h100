"""CPU-only review of the terminal two-acquisition cohort; never promotes it."""
from pathlib import Path
import datetime as dt
import json
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[2]/'scripts'))
from h200_review_allocation import case_records
from h200_priority_campaign import load,write,sha,valid_tokens,strict_reference_record
from shoreline_campaign import clock_qualification

rows,issues,interrupted=case_records(ROOT)
assert not issues and not interrupted,(issues,interrupted)
clean=[r for r in rows if not r['pilot']]
assert len(clean)==18 and {r['acquisition'] for r in clean}=={0,1}
reference=load(ROOT/'results/resident_pilot_hf.json')
assert strict_reference_record(reference,sha(reference['source_run']))
expected=load(reference['source_run'])['cases'][0]['trials'][0]['output_ids']
checks=[]
for row in clean:
    native=load(row['run']);process=load(ROOT/'results/processes'/(row['producer_label']+'.json'))
    assert valid_tokens(native,expected) and len(native['cases'][0]['trials'])==10
    assert row['conditioning_scope_verified'] and row['sm_grant_matches_requested_scope']
    clock=clock_qualification(native,process['monitor']['source'])
    assert clock==row['clock'] and clock['passed'] and row['qualified']
    checks.append({'id':row['id'],'acquisition':row['acquisition'],'actual_SM_count':row['actual_sm_count'],
                   'run_sha256':sha(row['run']),'original_clock_gate_independently_reproduced':True})
for a in (0,1):
    selected=[r for r in clean if r['acquisition']==a]
    assert len(selected)==9 and sum(r['stock'] for r in selected)==1
    assert {r['actual_sm_count'] for r in selected}=={132,112,96,80,56,40}
proofs=[r for r in rows if r['pilot'] and '_proof_' in r['id']]
assert len(proofs)==7 and all(r['qualified'] and r['placement_passed'] and r['exact_outputs'] for r in proofs)
curve=load(ROOT/'results/curve_eager_b1_c16384.json')
assert curve['complete_qualified_curve'] is False
assert all(v['smallest_tested_demonstrated_sm_count'] is None for v in curve['thresholds'].values())
result={'checked_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'status':'closed_partial_two_acquisition_curve',
        'job_id':'16364945','allocation_terminal':'COMPLETED0:0,2026-11-30T09:05:31UTC',
        'independent_acquisitions_completed':2,'required':3,'conditions_per_acquisition':9,
        'timed_trials_per_condition':10,'timed_trials_total':180,'actual_decoder_placement_proofs_passed':7,
        'strict_full64_dynamic_and_unchanged_StaticCache_HF_passed':True,
        'all18point_original_clock_checks_independently_reproduced':True,
        'complete_qualified_curve':False,'thresholds':curve['thresholds'],'checks':checks,
        'budget':load(ROOT/'results/resident_budget.json'),
        'scope':'One UUID/source conditioned16Kresident eager cohort. Two complete broad curves with all point gates passed, but missing third independent acquisition prevents qualified confidence intervals and thresholds. Do not pool older different-UUID/source partials or substitute ordinary/optimized timing.'}
write(ROOT/'results/partial_curve_CPU_review.json',result)
write(ROOT/'STATUS.json',{'status':result['status'],'review':'results/partial_curve_CPU_review.json','complete_qualified_curve':False})
with (ROOT/'analysis/report.md').open('a') as stream:
    stream.write('\n## Terminal partial-cohort review\n\nTwo complete nine-condition acquisitions:180timed trials, all18point output/source/UUID/isolation/conditioning/SM-grant/clock checks passed, with seven actual-decoder placement proofs and strict full64dualHF. Third acquisition was not admitted:270.76s available versus918.26s estimate before protected cutoff. Full cohort and thresholds remain unqualified; no pooling older partials. Evidence: results/partial_curve_CPU_review.json. Parent allocation COMPLETED0:0 at09:05:31UTC.\n')
print({k:result[k] for k in ('status','timed_trials_total','complete_qualified_curve')})
