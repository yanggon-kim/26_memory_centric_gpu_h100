"""Publish six verified R42 archives, seal closeout, and safely sync the branch."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'connector32K_preparation_16807382/candidate'))
from publication import run_tree

def load(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def remote():return subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True).split()[0]

def main():
    sys.path.insert(0,str(PREP/'connector_review_16847329'))
    import contracts as C
    C.terminal(subprocess.check_output(['timeout','25s','sacct','-n','-P','-j','16847329','-o','JobIDRaw,State,ExitCode'],text=True))
    terminal=load(HERE/'results/initial_terminal_gate.json');units=load(HERE/'results/completed_unit_archives.json')
    publication=load(HERE/'results/publications/partial_review_publication.json')
    assert publication['status']=='completed' and publication['returncode']==0 and publication['cleanup_complete'] and not publication['remaining_pids']
    review_commit=remote()
    assert review_commit=='5f1d8280f9824861037ab83dce19b654fcf227ab'
    assert subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()==review_commit
    spec=importlib.util.spec_from_file_location('R42_strict_archive',PREP/'allocation_closeout_16473859/review.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    proofs=[reader.verify_archive(REPO/p['root']) for p in terminal['closed_child_archives']+[load(PREP/'connector_review_16847329/results/terminal_functional_review.json')['archive']]+units];assert len(proofs)==6
    closeout=load(HERE/'results/closeout.json')
    closeout.update(status='reviewed_closed',completed_unit_archives=units,all_six_archives_verified=True,
        source_epoch_sealed=True,review_remote_commit=review_commit)
    write(HERE/'results/closeout.json',closeout)
    manifest=PREP/'results/campaign_progress.json';m=load(manifest);m['R42_closed_evidence']=closeout
    m.update(last_closed_remote_commit=review_commit,latest_remote_progress_commit=review_commit,
        current_stage='reviewed_closed_six_archives_verified',next_command=closeout['next_command'],next_exact_command=closeout['next_command'])
    write(manifest,m)
    with (HERE/'analysis/report.md').open('a') as f:f.write('\nSix archives strictly verified: three run roots, exact source epoch, independent scientific review and terminal watcher. Review remote: '+review_commit+'. 32Kfunctional and instrumented structure passed; semantic coverage is partial. The16Kphysical comparison has five of six arms after preemption. No cleanTTFT/BW/serving/energy inference. Full campaign remains active. Next: safe ff-only pull, then physical-first16Kthree pairs and independent32Ktraffic. Reuse completed controls; stop unchanged priming and callback retries.\n')
    selected=[manifest]
    for proof in units:selected+=list((REPO/proof['root']/'results').glob('archive_*.json'))
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
    run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R42: close verified32Kfunctional and preempted five-arm16Ktraffic with six verified archives','--push'],
        HERE/'results/publications/final_closeout.json',timeout_s=900)
    code="import sys;sys.path.insert(0,'scripts');from h200_sealed_handoff import archive_and_handoff;archive_and_handoff("+repr(str(HERE.resolve()))+",max_source_bytes=268435456,timeout_s=600)"
    run_tree([sys.executable,'-B','-c',code],PREP/'results/R42_closeout_archive_process.json',timeout_s=900)
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],
        PREP/'results/R42_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    proof=reader.verify_archive(HERE)
    write(PREP/'results/R42_final_handoff.json',dict(status='R42_reviewed_closed_archived_remote_verified',job_id='16847329',
        closeout_archive=proof,remote_commit=remote(),next_command=closeout['next_command'],full_campaign_complete=False))
    print(json.dumps(dict(status='R42_closed_sealed_published_safe_pull_complete',remote_commit=remote())))

if __name__=='__main__':main()
