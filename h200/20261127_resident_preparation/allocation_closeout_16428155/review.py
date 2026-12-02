"""Terminal observer review; never change sealed allocation evidence."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
JOB='16428155'

def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):value.update(block)
    return value.hexdigest()

def main():
    for name in ('results','analysis'):(ROOT/name).mkdir(parents=True,exist_ok=True)
    result=subprocess.run(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,Elapsed,AllocTRES'],capture_output=True,text=True,check=True)
    rows=[line.split('|') for line in result.stdout.splitlines() if line.split('|')[0]==JOB]
    assert len(rows)==1 and rows[0][1]=='COMPLETED' and rows[0][2]=='0:0'
    assert rows[0][5]=='00:31:19'
    (ROOT/'results/final_slurm_accounting.psv').write_text(result.stdout)
    archives=[]
    for root in sorted((REPO/'h200').glob('*_job'+JOB+'*')):
        if root.name.endswith('_archive_handoff'):continue
        for receipt_path in (root/'results').glob('archive_transfer_*.json'):
            receipt=json.loads(receipt_path.read_text())
            archive=Path(receipt['archive']);manifest=Path(receipt['source_manifest'])
            assert receipt['status']=='archive_transfer_verified' and receipt['every_archive_member_verified']
            assert digest(archive)==receipt['archive_sha256']
            assert digest(manifest)==receipt['manifest_sha256']
            entries=json.loads(manifest.read_text())['files']
            expected={root.name+'/'+e['path']:e for e in entries}
            expected[root.name+'/'+str(manifest.relative_to(root))]=dict(bytes=manifest.stat().st_size,sha256=digest(manifest))
            with tarfile.open(archive,'r:gz') as tar:
                members=tar.getmembers();assert len(members)==len(expected) and {m.name for m in members}==set(expected)
                for member in members:
                    assert member.isfile()
                    data=tar.extractfile(member).read()
                    assert len(data)==expected[member.name]['bytes']
                    assert hashlib.sha256(data).hexdigest()==expected[member.name]['sha256']
            archives.append(dict(receipt=str(receipt_path.relative_to(REPO)),archive=str(archive),sha256=receipt['archive_sha256'],members_verified=len(expected)))
    assert len(archives)==6
    pilots={}
    for context in (4096,32704):
        root=REPO/'h200'/f'20261202_job{JOB}_guarded_windows_windows_c{context}_pilot'
        outcome=json.loads((root/'results/worker_outcome.json').read_text())
        pilots[str(context)]=dict(status=outcome['status'],error=outcome.get('error'),thermal=outcome['thermal_qualification'],rows=[dict(condition=r['condition'],clock_passed=r['clock_passed'],whole_clock=r['whole_clock'],window_clock_passes={k:v['passed'] for k,v in r['window_clocks'].items()},strict_validation_passed=r['strict_validation_passed'],producer_elapsed_s=r['producer_elapsed_s']) for r in outcome['pilot_rows']])
    assert not pilots['4096']['rows'][-1]['clock_passed']
    assert len(pilots['32704']['rows'])==4 and all(r['clock_passed'] and r['strict_validation_passed'] for r in pilots['32704']['rows'])
    subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor','34c2fbf4a6c86523843e1ef11a652ba9cd2cba28','HEAD'],cwd=REPO,check=True)
    closeout=dict(job_id=JOB,reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),terminal_state='COMPLETED',exit_code='0:0',elapsed_s=1879,allocated_gpu_count=2,allocated_gpu_hours=1879*2/3600,scientific_progress_increment=0,pilots=pilots,verified_archives=archives,publication_failure_scope='Push reported success for34c2fbf4; four subsequent ls-remote reads returned predecessor7e6adcb1. Later published descendant contains34c2fbf4. Exact cause of stale observations unresolved; no push retry or scientific gate waiver.',next_work='Preserve rejected4K cohort; independently review retained32K pilot, repair bounded publication verification, then admit fresh eligible work with allocation/source/UUID prerequisites.')
    (ROOT/'results/closeout.json').write_text(json.dumps(closeout,indent=2)+'\n')
    progress=REPO/'h200/20261127_resident_preparation/results/campaign_progress.json'
    value=json.loads(progress.read_text())
    if JOB not in value['closed_job_ids']:
        value['closed_job_ids'].append(JOB);value['closed_allocated_gpu_hours']+=closeout['allocated_gpu_hours']
    value.update(updated_utc=closeout['reviewed_utc'],current_job_id=JOB,current_state='COMPLETED',current_stage='terminal_closeout',current_actual_end='2026-12-02T06:08:14+00:00',previous_allocation_closeout=str((ROOT/'analysis/report.md').relative_to(REPO)),current_children=[],current_gpu_uuids=[],current_queue_reason=None)
    temporary=progress.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(progress)
    report='''# Allocation16428155 terminal review

Slurm COMPLETED0:0 after31m19s (05:36:55–06:08:14UTC), before preemption eligibility. This was controller closeout, not preemption. Two allocated H200s consumed1.043889GPU-hours; account this allocation once. No new quantitative comparison qualified.

Fresh known-data transport and real-model KV functional reviews passed. Full64-token dynamic and unchanged StaticCache references passed at C128, C4096 and C32704. These are functional prerequisites only.

The4K pilot completed all four3warm/3timed routes, then correctly rejected control_after SM clocks1680–1980MHz (ratio1.17857); earlier routes were1980MHz, memory3201MHz. Positive thermal qualification passed, so do not attribute this clock rejection to thermal throttling without evidence. Preserve the entire rejected pilot; no unchanged favourable-clock retry.

The32K pilot completed all four routes with strict validation and recorded whole/local clock gates passing (whole SM1905–1980 or1935–1980MHz, memory3201MHz). Checkpoint push34c2fbf4 reported success, but four subsequent remote reads showed its predecessor, so the controller failed before pilot admission and actual coverage. Later published descendants contain34c2fbf4. The remote-read discrepancy mechanism remains unresolved. No timing/coverage/goodput/energy qualification follows from these pilot rows.

All six original evidence units remain sealed. This observer independently recomputed destination archive hashes and verified every tar member against each pinned content manifest; details are in results/closeout.json. No sealed input was changed.

Resume by reviewing retained32K rows outside the sealed root, applying a bounded versioned publication-verification repair, and admitting eligible work under fresh actual allocation/source/UUID gates. The rejected4K cohort remains separate. Keep clean decoder latency and end-to-end goodput distinct. Next command: inspect results/closeout.json, then the prospective launch plan; no unchanged resubmission is authorized by this report.
'''
    (ROOT/'analysis/report.md').write_text(report)
    print(json.dumps(dict(status='terminal_review_complete',archives=len(archives),closed_jobs=len(value['closed_job_ids']),gpu_hours=value['closed_allocated_gpu_hours'],scientific_increment=0)))

if __name__=='__main__':main()
