"""Terminal-only accounting/archive review; never modify original run roots."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT=Path(__file__).resolve().parent
REPO=next(p for p in ROOT.parents if (p/'.git').is_dir())
JOB='16473859'
TERMINAL={'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
SUFFIXES=('native_functional_eagerref','continuation','continuation_longoutput4096','continuation_windows_c32704','continuation_windows_c32704_pilot')

def digest_stream(stream):
    value=hashlib.sha256()
    for block in iter(lambda:stream.read(1048576),b''):value.update(block)
    return value.hexdigest()

def digest(path):
    with path.open('rb') as stream:return digest_stream(stream)

def accounting(text):
    rows=[line.split('|') for line in text.splitlines() if line.split('|')[0]==JOB]
    assert len(rows)==1,'exact parent accounting row required'
    row=rows[0];state=row[1].split()[0].rstrip('+')
    assert state in TERMINAL,'parent must be terminal'
    tres=dict(part.split('=',1) for part in row[6].split(',') if '=' in part)
    assert int(tres['gres/gpu'])==int(tres['gres/gpu:h200'])==2
    seconds=int(row[5]);assert seconds>0
    return dict(job_id=JOB,terminal_state=state,exit_code=row[2],start=row[3],end=row[4],elapsed_s=seconds,
                allocated_gpu_count=2,allocated_gpu_hours=seconds*2/3600,alloc_tres=row[6])

def verify_archive(root):
    paths=list((root/'results').glob('archive_transfer_*.json'));assert len(paths)==1,'one verified closed-root archive required: '+str(root)
    receipt_path=paths[0];receipt=json.loads(receipt_path.read_text())
    archive=Path(receipt['archive']);manifest=Path(receipt['source_manifest'])
    assert receipt['status']=='archive_transfer_verified' and receipt['every_archive_member_verified']
    assert digest(archive)==receipt['archive_sha256'] and digest(manifest)==receipt['manifest_sha256']
    entries=json.loads(manifest.read_text())['files']
    expected={root.name+'/'+entry['path']:entry for entry in entries};assert len(expected)==len(entries)
    manifest_name=root.name+'/'+str(manifest.relative_to(root));assert manifest_name not in expected
    expected[manifest_name]=dict(bytes=manifest.stat().st_size,sha256=digest(manifest))
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();assert len(members)==len(expected) and {m.name for m in members}==set(expected)
        for member in members:
            assert member.isfile() and member.size==expected[member.name]['bytes']
            with tar.extractfile(member) as stream:assert digest_stream(stream)==expected[member.name]['sha256']
    return dict(root=str(root.relative_to(REPO)),receipt=str(receipt_path.relative_to(REPO)),archive=str(archive),
                archive_sha256=receipt['archive_sha256'],manifest_sha256=receipt['manifest_sha256'],members_verified=len(expected))

def main():
    result=subprocess.run(['timeout','25s','sacct','-n','-P','-j',JOB,'-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,AllocTRES'],capture_output=True,text=True,check=True)
    actual=accounting(result.stdout)
    roots=[]
    for suffix in SUFFIXES:
        candidates=list((REPO/'h200').glob('*_job'+JOB+'_'+suffix));assert len(candidates)==1
        roots.append(candidates[0])
    archives=[verify_archive(root) for root in roots]
    outcomes={}
    for root in roots:
        path=root/'results/worker_outcome.json';data=json.loads(path.read_text())
        outcomes[root.name]={k:data[k] for k in ('status','error','complete_acquisition_set','qualified_timing_baseline','acquisitions','thermal_qualification') if k in data}
    record=dict(actual,reviewed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),verified_archives=archives,coordinator_outcomes=outcomes,
                scientific_qualification='Separate independent longoutput review required; scheduler success and archives alone do not qualify science.',
                original_run_metadata_changed=False,campaign_GPU_hours_updated=False)
    for name in ('results','analysis'):(ROOT/name).mkdir(exist_ok=True)
    (ROOT/'results/final_slurm_accounting.psv').write_text(result.stdout)
    (ROOT/'results/closeout.json').write_text(json.dumps(record,indent=2)+'\n')
    (ROOT/'analysis/report.md').write_text('# R29 terminal allocation and archive review\n\nSlurm reports '+actual['terminal_state']+' '+actual['exit_code']+' after '+str(actual['elapsed_s'])+'seconds, with two allocated H200s ('+str(actual['allocated_gpu_hours'])+'GPU-hours). All five original evidence archives were independently rehashed and every tar member checked against its pinned manifest. Original roots remain unchanged.\n\nCoordinator outcomes are recorded in results/closeout.json. Longoutput timing qualification requires its separate independent review. The rejected32K pilot remains rejected; recorded power-cap indications are diagnostic evidence. No timing/BW/energy/serving promotion follows from Slurm status or archive success. Account the allocation once only after checking closed_job_ids.\n')
    print(json.dumps(dict(status='terminal_archives_and_accounting_verified',**actual,archives_verified=len(archives))))

if __name__=='__main__':main()
