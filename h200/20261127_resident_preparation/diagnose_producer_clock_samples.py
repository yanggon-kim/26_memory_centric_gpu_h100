"""Read-only diagnosis of the already closed R14 acquisition0 clock samples.

Preserves the original gate; no GPU calls, causal inference, or timing estimator.
All numerical inputs stay in the parent-owned run. Outputs are preparation only.
"""
import datetime as dt
import json
from pathlib import Path
import sys

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]
sys.path.insert(0,str(REPO/'scripts'))
from h200_priority_campaign import sha,write,limitation
from h200_review_producer_quant import read_capture


def bounds(values):
    return [min(values),max(values)] if values else None


def main():
    original=REPO/'h200/20261128_job16295410_native_functional_c16384_producer_quant'
    root=PREP/'producer_clock_diagnostics_16295410'
    root.mkdir(exist_ok=False)
    for folder in ('results','analysis'):(root/folder).mkdir()
    captures=json.loads((original/'results/acquisitions.json').read_text())['captures']
    captures=[c for c in captures if c['acquisition']==0]
    assert len(captures)==4
    rows=[]
    for capture in captures:
        row,run=read_capture(capture)
        path=Path(row['provenance']['monitor']);digest=sha(path)
        assert digest==row['provenance']['monitor_sha256']
        trials=[t for t in run['trials'] if not t['warmup']]
        assert len(trials)==10
        monitor=[json.loads(line) for line in path.read_text().splitlines()]
        interior=[r for r in monitor if any(t['submit_unix_ns']<=r['unix_ns']<=t['final_step_return_unix_ns'] for t in trials)]
        endpoints=[t[e]['sm_clock_mhz'] for t in trials for e in ('hardware_before','hardware_after')]
        clocks=[r['sm_clock_mhz'] for r in interior]
        rows.append({'condition':capture['condition'],'role':capture['role'],'gpu_uuid':row['gpu_uuid'],
            'run':row['run'],'run_sha256':row['run_sha256'],'monitor':str(path),'monitor_sha256':digest,
            'original_clock_gate':row['clock'],'timed_requests':len(trials),'all_interior_samples':len(interior),
            'endpoint_SM_range':bounds(endpoints),'interior_SM_range':bounds(clocks),
            'interior_samples_below_95pct_observed_interior_max':sum(v<.95*max(clocks) for v in clocks),
            'interior_temperature_range_C':bounds([r['temperature_c'] for r in interior]),
            'interior_power_range_W':bounds([r['power_w'] for r in interior]),
            'all_monitor_keys':sorted(set().union(*(set(r) for r in monitor))),
            'all_rows_lack_utilization_and_throttle_reasons':all(not any('util' in k.lower() or 'thrott' in k.lower() for k in r) for r in monitor)})
        assert sha(path)==digest
    result={'observed_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id':'16295410',
        'scope':'CPU diagnosis of all four closed acquisition0 rows only; full cohort remains independently owned/reviewed',
        'implementation_sha256':sha(Path(__file__)),'selection':'All10 timed request windows, inclusive submit through final_step_return, exactly as original reader; all endpoint values retained separately',
        'rows':rows,'performance_qualified':False,'qualified_producer_ratio':None,'causal_conclusion':None,
        'GPU_execution':False,'active_run_modified':False,
        'limits':'Power/temperature samples are device polls, not aligned kernel measurements. No utilization or throttle-reason fields exist in these four monitors. No thermal, power-limit, workload-demand or interference cause is established. No sample is dropped and the original clock gate is unchanged.'}
    write(root/'results/diagnosis.json',result)
    report='# R14 acquisition0 producer clock diagnosis\n\nThe original producer clock rejection remains binding. Low producer clocks are present inside timed request windows, not solely in between-request endpoint reads. All four closed roles retain10timed requests.\n\n'
    report+='| Condition | Role | Interior SM MHz | Samples | Interior temperature C | Interior power W |\n|---|---|---|---:|---|---|\n'
    for r in rows:report+='| '+r['condition']+' | '+r['role']+' | '+str(r['interior_SM_range'])+' | '+str(r['all_interior_samples'])+' | '+str(r['interior_temperature_range_C'])+' | '+str(r['interior_power_range_W'])+' |\n'
    report+='\nThese observations do not identify the cause or qualify performance. See `results/diagnosis.json` for exact original run/monitor hashes and the unchanged gate.\n\nCommand: `/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3 -B h200/20261127_resident_preparation/diagnose_producer_clock_samples.py`.\n'
    (root/'analysis/report.md').write_text(report)
    limitation(root,'R14_acquisition0_clock_cause','Closed acquisition0 monitors establish in-request producer clock variation but lack utilization and throttle-reason fields; cause unresolved',
        'results/diagnosis.json; original monitor hashes and all10timed windows per role retained',
        'Pure CPU verification of all four closed rows, original source/process/output gates and unchanged clock gate; examined every interior device poll and endpoint separately; no GPU/system changes',
        'Preserve current cohort and its original rejection. At a safe terminal boundary, prospectively version any additional diagnostic telemetry and bounded pilot; do not infer a cause, relax gates, discard samples or rerun identically for favorable clocks.')
    print(json.dumps({'root':str(root),'closed_rows':len(rows),'performance_qualified':False,'causal_conclusion':None}))


if __name__=='__main__':main()
