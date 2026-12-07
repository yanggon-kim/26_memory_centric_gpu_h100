"""Publish six verified R38 archives, seal closeout, then safe ff-only pull."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'producer_clock_activation_16710860/candidate'))
from publication import run_tree
def write(p,d): p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    terminal=json.loads((HERE/'results/terminal_check.json').read_text())
    units=json.loads((HERE/'results/completed_unit_archives.json').read_text())
    assert len(terminal['archives'])==len(units)==3
    publication=json.loads((HERE/'results/publications/review_publication.json').read_text())
    assert publication['status']=='completed' and publication['returncode']==0 and publication['cleanup_complete']
    closeout=json.loads((HERE/'results/closeout.json').read_text())
    closeout.update(status='reviewed_closed',completed_unit_archives=units,all_six_archives_verified=True,
        source_epoch_sealed=True,review_remote_commit='20fca3e8c4470c6ba404a2deb49d36a3a4170b5b',
        next_command='Safe ff-only pull, then prepare a distinct bounded full-model clock/producer pilot and eligible spare-device measurement')
    write(HERE/'results/closeout.json',closeout)
    manifest=PREP/'results/campaign_progress.json';m=json.loads(manifest.read_text())
    m['R38_closed_evidence'].update(closeout)
    m['last_closed_remote_commit']='20fca3e8c4470c6ba404a2deb49d36a3a4170b5b'
    m['next_command']='/usr/bin/python3 -B h200/20261127_resident_preparation/allocation_closeout_16726763/finish_closeout.py'
    m['next_required_action']='Complete closeout handoff and safe ff-only pull, then implement and CPU-validate one distinct bounded full-model clock/producer pilot; reuse qualified controls and use spare GPU for eligible independent work'
    m['current_stage']='reviewed_closed_six_archives_verified_closeout_handoff_pending'
    write(manifest,m)
    (HERE/'analysis').mkdir(exist_ok=True)
    (HERE/'analysis/report.md').write_text('# R38 allocation closeout\n\n'
        'Job16726763 and all steps completed0:0; parent elapsed723s on two H200s, charged once as0.401666667GPU-hours. '
        'Three independent native idle/memory/GEMM acquisitions per board passed source, correctness, process, thermal and archive review. '
        'All54windows/board are retained. The scope is synthetic native clock response, with no model timing or serving qualification. '
        'Scientific report: pipeline_review_16726763/analysis/terminal_report.md; remote20fca3e8c4470c6ba404a2deb49d36a3a4170b5b. '
        'All3runarchives and exactsource/review/watcher archives are verified. Inputs are sealed and immutable. '
        'The campaign is unfinished at about34%qualified subcase coverage; no increment for this prerequisite. '
        'Next: safe ff-only pull, then a distinct bounded full-model producer clock pilot and eligible independent spare-device work. '
        'Do not repeat unchanged memory conditioning or treat synthetic GEMM as a repair. Keep full64 dual-HF, 5%clock and3x10performance gates. '
        'Producer/connector breakdown and full-versus-restricted decode worker remain priorities; decoder step latency and end-to-end goodput stay separate. '
        'Four/eightGPU cases remain deferred. finish_closeout.py is exclusive and already executing; do not rerun.\n')
    selected=[manifest]
    for proof in units: selected+=list((REPO/proof['root']/'results').glob('archive_*.json'))
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
    run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R38: close native clock prerequisite with six verified archives','--push'],
        HERE/'results/publications/final_closeout.json',timeout_s=900)
    code="import sys;sys.path.insert(0,'scripts');from h200_sealed_handoff import archive_and_handoff;archive_and_handoff("+repr(str(HERE.resolve()))+",max_source_bytes=268435456,timeout_s=600)"
    run_tree([sys.executable,'-B','-c',code],PREP/'results/R38_closeout_archive_process.json',timeout_s=900)
    handoff=HERE.with_name(HERE.name+'_archive_handoff')
    receipt=next((handoff/'results').glob('archive_transfer_*.json'))
    remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True).split()[0]
    write(PREP/'results/R38_final_handoff.json',dict(status='R38_closeout_archived_and_receipt_published',job_id='16726763',
        closeout_archive=json.loads(receipt.read_text()),handoff_root=str(handoff.relative_to(REPO)),remote_commit=remote))
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],
        PREP/'results/R38_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    print(json.dumps(dict(status='R38_closed_sealed_published_safe_pull_complete',remote_commit=remote)))

if __name__=='__main__': main()
