"""Publish six verified archives, seal closeout, then perform the safe ff-only pull."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent
sys.path.insert(0,str(PREP/'dose50_prefill32k_preparation_16673999/candidate'))
from publication import run_tree

def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    runs=json.loads((HERE/'results/verified_run_archives.json').read_text())
    units=json.loads((HERE/'results/completed_unit_archives.json').read_text())
    assert len(runs)==3 and len(units)==3
    closeout=json.loads((HERE/'results/closeout.json').read_text())
    closeout.update(status='reviewed_closed',completed_unit_archives=units,
        all_six_archives_verified=True,source_epoch_sealed=True,
        review_remote_commit='f5ba165a35bc6f0f716a0e26592f8a6d0ddbee7b',
        next_command='Finish closeout archive handoff, then safe ff-only pull before preparing one successor')
    write(HERE/'results/closeout.json',closeout)
    manifest=PREP/'results/campaign_progress.json';m=json.loads(manifest.read_text())
    m['R36_closed_evidence']=closeout
    m['next_command']='Finish closeout archive handoff and ff-only pull; then prepare16Kcontention and an efficient32Kcompletion protocol without repeating qualified4K'
    write(manifest,m)
    with (HERE/'analysis/report.md').open('a') as f:
        f.write('\nAll six run/source/review/watcher archives are verified; source and review units are sealed. '
                'Scientific review publication: f5ba165a35bc6f0f716a0e26592f8a6d0ddbee7b. '
                'Full campaign remains incomplete. Closeout itself is sealed next.\n')
    selected=[manifest]
    for proof in units:
        root=REPO/proof['root'];selected+=list((root/'results').glob('archive_*.json'))
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
    run_tree(['/usr/bin/python3','-B',REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R36: close reviewed allocation with six verified evidence archives','--push'],
        HERE/'results/publications/final_closeout.json',timeout_s=900)
    # This receipt stays OUTSIDE the source root being archived.
    command=['/usr/bin/python3','-B','-c',
        "import sys;sys.path.insert(0,'scripts');from h200_sealed_handoff import archive_and_handoff;"
        "archive_and_handoff('h200/20261127_resident_preparation/allocation_closeout_16698221',max_source_bytes=268435456,timeout_s=600)"]
    run_tree(command,PREP/'results/R36_closeout_archive_process.json',timeout_s=900)
    root=HERE.with_name(HERE.name+'_archive_handoff')
    receipt=next((root/'results').glob('archive_transfer_*.json'))
    remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True).split()[0]
    write(PREP/'results/R36_final_handoff.json',dict(status='R36_closeout_archived_and_receipt_published',job_id='16698221',
        closeout_archive=json.loads(receipt.read_text()),handoff_root=str(root.relative_to(REPO)),remote_commit=remote))
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],
        PREP/'results/R36_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    print(json.dumps({'status':'R36_closed_sealed_published_safe_pull_complete','remote_commit':remote}))

if __name__=='__main__':main()
