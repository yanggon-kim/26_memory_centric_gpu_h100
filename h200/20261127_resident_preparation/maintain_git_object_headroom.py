"""Pack loose Git objects under the publisher lock, preserving all evidence.

No pruning command, source edit, GPU call, branch/ref update or research-file
deletion. Verify every prior loose object and the complete Git object database.
"""
import datetime as dt
import fcntl
import json
from pathlib import Path
import subprocess
import time

PREP=Path(__file__).resolve().parent
REPO=PREP.parents[1]


def git(*args,**kwargs):
    return subprocess.run(['git','--no-optional-locks',*args],cwd=REPO,text=True,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=120,**kwargs)


def loose_objects():
    return sorted(directory.name+path.name for directory in (REPO/'.git/objects').iterdir()
        if directory.is_dir() and len(directory.name)==2 and all(c in '0123456789abcdef' for c in directory.name)
        for path in directory.iterdir() if path.is_file() and len(path.name)==38
        and all(c in '0123456789abcdef' for c in path.name))


def main():
    from hashlib import sha256
    root=PREP/'git_object_headroom_20261128';root.mkdir(exist_ok=False)
    for folder in ('results','analysis'):(root/folder).mkdir()
    pin_path=PREP/'results/resident_submission_16305398.json';pins=json.loads(pin_path.read_text())
    expected={str(REPO/'scripts'/n):h for n,h in pins['source_sha256'].items()}
    expected.update({str(REPO/n):h for n,h in pins['batch_sha256'].items()})
    def verify_sources():
        assert all(sha256(Path(p).read_bytes()).hexdigest()==h for p,h in expected.items())
    verify_sources()
    result={'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'job_id_preserved':'16305398',
        'status':'starting','GPU_execution':False,'source_pin_count':len(expected),
        'scientific_performance_qualified':False,'prune_command_used':False,
        'research_files_deleted':False,'commands':[]}
    try:
        with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
            deadline=time.monotonic()+30
            while True:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    if time.monotonic()>=deadline:raise TimeoutError('publisher lock busy; no maintenance started')
                    time.sleep(.2)
            refs=git('for-each-ref','--format=%(refname) %(objectname)').stdout
            head=git('rev-parse','HEAD').stdout.strip()
            before=loose_objects();packs_before={p.name for p in (REPO/'.git/objects/pack').iterdir()}
            (root/'results/loose_objects_before.txt').write_text('\n'.join(before)+'\n')
            (root/'results/refs_before.txt').write_text(refs)
            result.update(head_before=head,loose_before=len(before))
            command=['-c','pack.threads=2','repack','-d'];result['commands'].append(['git','--no-optional-locks',*command])
            packed=git(*command)
            (root/'results/repack.log').write_text(packed.stdout+packed.stderr)
            checked=git('cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)',input='\n'.join(before)+'\n')
            lines=checked.stdout.splitlines()
            assert len(lines)==len(before)
            assert all(line.split()[0]==oid and len(line.split())==3 and line.split()[1] in ('blob','tree','commit','tag') and line.split()[2].isdigit()
                for oid,line in zip(before,lines)),'a prior loose object is unavailable'
            (root/'results/prior_object_availability.txt').write_text(checked.stdout)
            result['commands'].append(['git','--no-optional-locks','fsck','--full'])
            checked=git('fsck','--full')
            (root/'results/fsck.log').write_text(checked.stdout+checked.stderr)
            assert git('for-each-ref','--format=%(refname) %(objectname)').stdout==refs
            assert git('rev-parse','HEAD').stdout.strip()==head
            verify_sources()
            after=loose_objects();packs_after={p.name for p in (REPO/'.git/objects/pack').iterdir()}
            result.update(status='packed_and_integrity_verified',loose_after=len(after),
                loose_files_reduced=len(before)-len(after),new_pack_directory_files=sorted(packs_after-packs_before),
                prior_loose_objects_all_readable=True,full_git_fsck_passed=True,refs_and_HEAD_unchanged=True,
                all_queued_source_and_batch_pins_unchanged=True)
    except BaseException as error:
        result.update(status='failed_or_partial_maintenance',error=repr(error))
        raise
    finally:
        result['finished_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        (root/'results/maintenance.json').write_text(json.dumps(result,indent=2)+'\n')
        (root/'analysis/report.md').write_text('# Git object file-count maintenance\n\n'
            'Status: '+result['status']+'.\n\n'
            'Git packed its loose objects under the campaign publisher lock. No prune command, branch/ref change, '
            'numerical source edit, GPU operation or research-file deletion was requested. '
            'The result records every prior loose object, complete Git integrity checking, queued source pins and unchanged refs/HEAD. '
            'This is storage maintenance, not scientific evidence. See `results/maintenance.json` and the raw logs.\n')
    print(json.dumps(result))


if __name__=='__main__':main()
