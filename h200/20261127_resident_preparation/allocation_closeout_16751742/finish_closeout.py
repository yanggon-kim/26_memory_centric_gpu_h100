"""Publish six strict R39 archives, seal partial closeout and safely update branch."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'producer_model_clock_preparation_16726763/candidate'))
from publication import run_tree

def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def main():
    terminal=json.loads((HERE/'results/partial_terminal_check.json').read_text())
    units=json.loads((HERE/'results/completed_unit_archives.json').read_text())
    publication=json.loads((HERE/'results/publications/partial_review_publication.json').read_text())
    assert publication['status']=='completed' and publication['returncode']==0 and publication['cleanup_complete']
    spec=importlib.util.spec_from_file_location('R39_archive_verify',PREP/'allocation_closeout_16473859/review.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    proofs=[reader.verify_archive(REPO/p['root']) for p in terminal['archives']+units]
    assert len(proofs)==6
    closeout=json.loads((HERE/'results/closeout.json').read_text())
    closeout.update(status='partial_reviewed_closed',completed_unit_archives=units,all_six_archives_verified=True,
        source_epoch_sealed=True,review_remote_commit='bdb9ce5f1b29ff5d51d93f1391822b6d89f6f0ac',
        next_command="sed -n '1,220p' scripts/h200_prefill_budget_replay.py")
    write(HERE/'results/closeout.json',closeout)
    manifest=PREP/'results/campaign_progress.json';m=json.loads(manifest.read_text())
    m['R39_closed_evidence']=closeout
    m.update(last_closed_remote_commit=closeout['review_remote_commit'],current_stage='partial_reviewed_closed_six_archives_verified',next_command=closeout['next_command'],next_exact_command=closeout['next_command'],next_required_action='Diagnose optimized engine startup and NCU timeout cleanup from preserved R39 evidence; implement bounded serialized startup diagnostic, CPU validate, then one successor. Continue full two-H200 campaign; no unchanged retries.')
    write(manifest,m)
    (HERE/'analysis/report.md').write_text('# R39 partial allocation closeout\n\n'
        'Both measurement attempts timed out; no new scientific comparison is qualified. '
        'All four Slurm records completed0:0, model-clock child1 and physical child0 with explicit failed/partial scientific status. '
        'Parent1551seconds on two H200s, charged once as0.861666667GPU-hours. '
        'Six archives strictly verified: three run roots plus exact source, partial review and terminal watcher. '
        'Review remote bdb9ce5f1b29ff5d51d93f1391822b6d89f6f0ac. '
        'See ../pipeline_review_16751742/analysis/terminal_report.md for both startup timeouts and NCU log-hash mismatch. '
        'Clock pilot zero trials is not clock rejection; no NCU ranges were profiled. '
        'Campaign stays active at approximately34%qualified coverage. Next: safe ff-only pull then distinct bounded startup repair; reuse qualified controls and continue producer/connector priorities.\n')
    selected=[manifest]
    for proof in units:selected+=list((REPO/proof['root']/'results').glob('archive_*.json'))
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
    run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R39: close rejected startup attempts with six verified archives','--push'],
        HERE/'results/publications/final_closeout.json',timeout_s=900)
    code="import sys;sys.path.insert(0,'scripts');from h200_sealed_handoff import archive_and_handoff;archive_and_handoff("+repr(str(HERE.resolve()))+",max_source_bytes=268435456,timeout_s=600)"
    run_tree([sys.executable,'-B','-c',code],PREP/'results/R39_closeout_archive_process.json',timeout_s=900)
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],PREP/'results/R39_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    handoff=HERE.with_name(HERE.name+'_archive_handoff');receipt=next((handoff/'results').glob('archive_transfer_*.json'))
    remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True).split()[0]
    write(PREP/'results/R39_final_handoff.json',dict(status='R39_partial_closeout_archived_and_receipt_published',job_id='16751742',closeout_archive=json.loads(receipt.read_text()),remote_commit=remote,next_command=closeout['next_command']))
    print(json.dumps(dict(status='R39_partial_closed_sealed_published_safe_pull_complete',remote_commit=remote)))

if __name__=='__main__':main()
