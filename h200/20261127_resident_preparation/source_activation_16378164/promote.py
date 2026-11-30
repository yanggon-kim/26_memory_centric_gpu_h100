"""Activate checksum-pinned adapters only after the predecessor is terminal."""
import ast
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
BASE=HERE.parent


def digest(data):return hashlib.sha256(data).hexdigest()
def numerical():
    return {str(p.relative_to(REPO)):digest(p.read_bytes())
        for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}


def main():
    assert not (HERE/'results/activation.json').exists(),'do not apply twice'
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for revision in ('7843c845','f2bc4f90'):
            subprocess.run(['git','merge-base','--is-ancestor',revision,'HEAD'],cwd=REPO,check=True)
        # Completed jobs leave scontrol's live cache; persistent accounting is
        # authoritative for the terminal predecessor, alongside the live queue.
        state=subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16378164',
            '-o','JobIDRaw,State,ExitCode'],text=True)
        rows=[line.split('|') for line in state.splitlines() if line.split('|')[0]=='16378164']
        assert len(rows)==1 and rows[0][1:3]==['COMPLETED','0:0']
        queue=subprocess.check_output(['timeout','25s','squeue','-u','jkim4112','-h','-o','%i|%j|%T'],text=True)
        assert not any('|yg-h200-' in row for row in queue.splitlines()),'preserve queued/active campaign job'
        source_epoch=BASE/'source_epoch_preservation_16378164/results/preservation.json'
        epoch=json.loads(source_epoch.read_text());before=numerical()
        assert before==epoch['files'] and digest(json.dumps(before,sort_keys=True).encode())==epoch['identity']
        receipts=list((source_epoch.parent).glob('archive_transfer_*.json'));assert len(receipts)==1
        assert json.loads(receipts[0].read_text())['status']=='archive_transfer_verified'
        plan_path=BASE/'metadata_first_allocation_preparation_16378164/results/launch_plan.json'
        plan=json.loads(plan_path.read_text());assert len(plan['promotions'])==7
        contents=[]
        for row in plan['promotions']:
            data=Path(row['source']).read_bytes();assert digest(data)==row['sha256']
            ast.parse(data);contents.append((row,data))
        for row,data in contents:
            target=REPO/row['destination']
            if target.exists():
                backup=HERE/'environment/pre_promotion'/row['destination']
                backup.parent.mkdir(parents=True,exist_ok=True);backup.write_bytes(target.read_bytes())
            target.write_bytes(data);assert digest(target.read_bytes())==row['sha256']
        after=numerical();identity=digest(json.dumps(after,sort_keys=True).encode())
        result=dict(status='source_activated_CPU_checks_and_GPU_pilots_pending',
            activated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),predecessor='16378164',
            scheduler=state,user_queue=queue,previous_identity=epoch['identity'],
            new_identity=identity,file_count=len(after),files=after,
            promotions=plan['promotions'],plan_sha256=digest(plan_path.read_bytes()),
            model_or_runtime_changed=False,GPU_measurements=False,
            scope='New numerical epoch. Actual paired proof,metadata-only correctness and exact-window GPUcoverage/intrusion remain mandatory. Old timings and references retain original identities.')
        (HERE/'results/activation.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('files','scheduler','promotions','user_queue')}))


if __name__=='__main__':main()
