"""Join sealed R31 thermal event bits to all retained producer windows, read only."""
import collections
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import pynvml as nv
HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()
def main():
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16530714','-o','JobIDRaw,State,ExitCode'],text=True)
    assert any(line.startswith('16530714|COMPLETED|0:0') for line in raw.splitlines())
    parent=(REPO/'h200/20261203_job16530714_conditioned_producer').resolve()
    helper=HERE.parent/'allocation_closeout_16473859/review.py'
    spec=importlib.util.spec_from_file_location('closed_archive_reader',helper)
    archive_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive_reader)
    archive=archive_reader.verify_archive(parent)
    review_path=HERE.parent/'producer_external_review_preparation_16530714/results/R31_pilot_external_review.json'
    review=json.loads(review_path.read_text());assert review['original_inputs_unchanged'] and not review['performance_qualified']
    events=parent/'environment/thermal_guard_gpu0/samples.jsonl'
    receipt=json.loads((REPO/archive['receipt']).read_text());manifest=json.loads(Path(receipt['source_manifest']).read_text())
    recorded=next(row for row in manifest['files'] if row['path']==str(events.relative_to(parent)))
    assert sha(events)==recorded['sha256']
    samples=[json.loads(line) for line in events.read_text().splitlines()]
    assert samples and all(s['gpu_uuid']==review['gpu_roles']['producer'] and not s['thermal_active'] for s in samples)
    reasons={name:int(getattr(nv,name)) for name in ('nvmlClocksThrottleReasonGpuIdle','nvmlClocksThrottleReasonSwPowerCap','nvmlClocksThrottleReasonSwThermalSlowdown','nvmlClocksThrottleReasonHwThermalSlowdown','nvmlClocksThrottleReasonHwPowerBrakeSlowdown')}
    inputs={str(events):sha(events),str(review_path):sha(review_path),str(helper):sha(helper)};rows=[]
    for record in review['result']['rows']:
        if record['role']=='consumer':continue
        run=Path(record['run']);assert sha(run)==record['run_sha256'];inputs[str(run)]=sha(run)
        data=json.loads(run.read_text())
        for trial in data['trials']:
            before=trial['submit_unix_ns'];after=trial['final_step_return_unix_ns'];assert before<after
            selected=[s for s in samples if before<=s['unix_ns']<=after]
            assert selected,'no event-reason sample inside retained primary window'
            clocks=trial['hardware_before']['sm_clock_mhz'],trial['hardware_after']['sm_clock_mhz']
            counts=collections.Counter(s['clock_event_reasons'] for s in selected)
            flags={name:sum(bool(s['clock_event_reasons']&mask) for s in selected) for name,mask in reasons.items()}
            rows.append(dict(condition=record['condition'],role=record['role'],trial=trial['trial'],warmup=trial['warmup'],
                start_unix_ns=before,end_unix_ns=after,read_only_reason_sample_count=len(selected),reason_value_counts=dict(counts),reason_flag_counts=flags,
                before_SM_MHz=clocks[0],after_SM_MHz=clocks[1],source=str(run),source_sha256=inputs[str(run)]))
    assert len(rows)==18 and all(sha(Path(path))==value for path,value in inputs.items())
    result=dict(reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id='16530714',terminal_accounting=raw,
        archive=archive,reason_constants=reasons,pynvml_source=str(Path(nv.__file__).resolve()),pynvml_sha256=sha(Path(nv.__file__).resolve()),
        rows=rows,total_primary_samples=sum(r['read_only_reason_sample_count'] for r in rows),
        windows_with_software_power_cap=sum(r['reason_flag_counts']['nvmlClocksThrottleReasonSwPowerCap']>0 for r in rows),
        windows_with_hardware_power_brake=sum(r['reason_flag_counts']['nvmlClocksThrottleReasonHwPowerBrakeSlowdown']>0 for r in rows),
        original_inputs_unchanged=True,input_sha256=inputs,scientific_timing_qualified=False,
        scope='Read-only sparse event-reason evidence in retained whole-prefill windows; no counterfactual fixed-clock/power attribution, causal connector ratio, serving goodput or primary energy. Original clock rejection remains. No new GPU allocation, system setting or measurement source change.')
    with (HERE/'results/retained_reason_join.json').open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','input_sha256')}))
if __name__=='__main__':main()
