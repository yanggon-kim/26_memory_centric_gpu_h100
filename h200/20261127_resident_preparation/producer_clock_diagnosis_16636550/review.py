"""Read retained R31 clock endpoints; no changes to sealed inputs or queued source."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16530714','-o','JobIDRaw,State,ExitCode'],text=True)
    assert any(line.startswith('16530714|COMPLETED|0:0') for line in raw.splitlines())
    source=HERE.parent/'producer_external_review_preparation_16530714/results/R31_pilot_external_review.json'
    evidence=json.loads(source.read_text());assert evidence['original_inputs_unchanged'] and not evidence['performance_qualified']
    inputs={str(source):sha(source)};rows=[]
    for record in evidence['result']['rows']:
        if record['role']=='consumer':continue
        path=Path(record['run']);assert sha(path)==record['run_sha256'];inputs[str(path)]=sha(path)
        data=json.loads(path.read_text())
        for t in data['trials']:
            c=t['producer_prequeue_conditioning'];before=t['hardware_before'];after=t['hardware_after']
            rows.append(dict(condition=record['condition'],role=record['role'],trial=t['trial'],warmup=t['warmup'],
                condition_end_to_submit_ms=(t['submit_unix_ns']-c['end_unix_ns'])/1e6,
                condition_end_to_energy_ms=(t['raw_energy_counter']['before']['query_start_unix_ns']-c['end_unix_ns'])/1e6,
                before_sm_MHz=before['sm_clock_mhz'],after_sm_MHz=after['sm_clock_mhz'],
                before_power_W=before['power_w'],after_power_W=after['power_w'],power_limit_W=after['power_limit_w'],
                before_temperature_C=before['temperature_c'],after_temperature_C=after['temperature_c'],
                source=str(path),source_sha256=inputs[str(path)]))
    assert len(rows)==18
    assert all(sha(Path(p))==value for p,value in inputs.items())
    result=dict(reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),terminal_accounting=raw,rows=rows,
        all_presubmit_SM_clocks_1980_MHz=all(r['before_sm_MHz']==1980 for r in rows),
        submit_gap_ms=[min(r['condition_end_to_submit_ms'] for r in rows),max(r['condition_end_to_submit_ms'] for r in rows)],
        after_SM_MHz=[min(r['after_sm_MHz'] for r in rows),max(r['after_sm_MHz'] for r in rows)],
        after_power_W=[min(r['after_power_W'] for r in rows),max(r['after_power_W'] for r in rows)],
        original_inputs_unchanged=True,input_sha256=inputs,
        conclusion='Pre-submit idle downclocking is not supported by these18 endpoints: all start at1980MHz. Full-prefill end clocks differ substantially. Near-limit power is consistent with load-dependent power/frequency behavior, but no clock-event reason bits were captured here; causation remains unproved. Moving a few milliseconds of pre-submit file I/O alone is not an evidence-backed repair.',
        scientific_timing_qualified=False,primary_energy_qualified=False,
        next='Keep queued job16636550 unchanged. For producer follow-up, first version a bounded workload-matched clock/phase diagnostic with read-only event-reason samples; do not spend another full producer cohort on unchanged memory conditioning, relax gates, or change power/clocks.')
    target=HERE/'results/retained_clock_diagnosis.json'
    with target.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','input_sha256')}))
if __name__=='__main__':main()
