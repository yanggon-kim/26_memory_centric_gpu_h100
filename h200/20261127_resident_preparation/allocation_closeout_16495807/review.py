"""Terminal-only R30 accounting and full-member archive verification."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
JOB='16495807'
HELPER=REPO/'h200/20261127_resident_preparation/allocation_closeout_16473859/review.py'
spec=importlib.util.spec_from_file_location('closed_archive_reader',HELPER)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
reader.JOB=JOB

def main():
    result=subprocess.run(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],env={**__import__('os').environ,'TZ':'UTC'},capture_output=True,text=True,check=True)
    actual=reader.accounting(result.stdout)
    assert actual['terminal_state']=='FAILED' and actual['exit_code']=='1:0'
    roots=[REPO/'h200'/('20261202_job'+JOB+'_'+suffix) for suffix in ('native_functional_c16384','conditioned_producer_pilot','conditioned_producer')]
    archives=[reader.verify_archive(root) for root in roots]
    functional=json.loads((roots[0]/'results/worker_outcome.json').read_text())
    assert functional['status']=='functional_prerequisites_passed'
    failure=json.loads((roots[1]/'results/admission_failure.json').read_text())
    assert failure['GPU_roles_launched']==0 and 'gpu1/results/current_process.json' in failure['error']
    parent=json.loads((roots[2]/'results/worker_outcome.json').read_text())
    assert parent['status']=='failed_or_partial' and parent['performance_qualified'] is False
    assert all(row['passed'] for row in parent['thermal_qualification'])
    record=dict(actual,reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),verified_archives=archives,
        helper_source=str(HELPER.relative_to(REPO)),helper_sha256=reader.digest(HELPER),
        functional_status=functional['status'],pilot_GPU_roles_launched=0,first_failure=failure['error'],
        thermal_qualification=parent['thermal_qualification'],performance_qualified=False,
        original_run_metadata_changed=False,campaign_GPU_hours_updated=False,
        scientific_scope='Fresh functional gates only. Pilot failed before timing roles; no timing/serving/BW/energy comparison.')
    (ROOT/'results/final_slurm_accounting.psv').write_text(result.stdout)
    (ROOT/'results/closeout.json').write_text(json.dumps(record,indent=2)+'\n')
    report=ROOT/'analysis/report.md'
    with report.open('a') as stream:
        stream.write('\nTerminal verification completed: all three scientific roots have independently rehashed archives and every member matches its manifest. Slurm allocated '+str(actual['allocated_gpu_hours'])+' GPU-hours. See results/closeout.json for exact accounting and hashes. Account this job once in closed_job_ids; no scientific percentage increase. Original sealed roots were read only.\n')
    print(json.dumps(dict(status='terminal_archives_and_accounting_verified',**actual,archives_verified=len(archives))))

if __name__=='__main__':main()
