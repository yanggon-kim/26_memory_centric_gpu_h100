"""Recover only the terminal R33 prefill archive with an inspected512MiB bound."""
import datetime as dt
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(REPO/'scripts'))


def main():
    from archive_h200_priority import archive
    from h200_priority_campaign import load,write,sha,publish
    raw=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16616778','-o','JobIDRaw,State,ExitCode'],text=True)
    rows=[line.split('|')for line in raw.splitlines()if line.split('|')[0]=='16616778']
    assert len(rows)==1 and rows[0][1]=='FAILED' and rows[0][2]=='1:0'
    assert all(line.split('|')[1] not in ('RUNNING','PENDING','COMPLETING')for line in raw.splitlines())
    source=REPO/'h200/20261204_job16616778_contention_prefill_prefill_traffic'
    assert not list((source/'results').glob('archive_transfer_*.json'))
    target=source.with_name(source.name+'_archive_recovery_handoff')
    files=[p for p in source.rglob('*')if p.is_file() and not p.is_symlink()]
    total=sum(p.stat().st_size for p in files);limit=512*1024**2
    destination=Path('/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives')
    free=shutil.disk_usage(destination).free
    assert 256*1024**2 < total <= limit and free > 2*total
    inspected=dict(checked_utc=dt.datetime.now(dt.timezone.utc).isoformat(),source=str(source),
        source_bytes=total,regular_files=len(files),max_source_bytes=limit,destination_free_bytes=free,
        accounting=raw,scope='Bounded source-size allowance only; canonical archive code and strict checks unchanged')
    target.mkdir(exist_ok=False)
    for name in ('results','analysis'):(target/name).mkdir()
    write(target/'results/storage_admission.json',inspected)
    (target/'analysis/report.md').write_text('# R33 physical prefill archive recovery\n\nBoth measurement children completed. The original256MiB source allowance rejected the six-report prefill root. Slurm is terminal FAILED; every step is terminal. Source/storage inventory supports an explicit512MiB allowance. Canonical archive code still verifies every tar member and every destination byte. Original failed handoff is preserved.\n')
    receipt=archive(source,destination,max_bytes=limit)
    # The source is now sealed. Only receipt files are read/staged afterward.
    refs=[]
    for path in sorted((source/'results').glob('archive_*.json')):
        shutil.copyfile(path,target/'results'/path.name)
        refs.append(dict(path=str(path),sha256=sha(path)))
    write(target/'results/sealed_source.json',dict(root=str(source),records=refs,
          scope='Archive recovery and receipt publication only; no measurement or gate changed'))
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(['git','add','--',*[str(Path(r['path']).relative_to(REPO))for r in refs]],cwd=REPO,check=True)
    publish(target,'H200 R33: recover complete prefill archive with inspected512MiB bound')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
