"""Publish six verified R37 archives, seal closeout with an absolute root, then ff-only pull."""
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0,str(PREP/'selected_prefill16k_preparation_16698221/candidate'))
from publication import run_tree

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    terminal=json.loads((HERE/'results/terminal_check.json').read_text())
    units=json.loads((HERE/'results/completed_unit_archives.json').read_text())
    assert len(terminal['archives'])==len(units)==3
    publication=json.loads((HERE/'results/publications/review_publication.json').read_text())
    assert publication['status']=='completed' and publication['returncode']==0 and publication['cleanup_complete']
    closeout=json.loads((HERE/'results/closeout.json').read_text())
    closeout.update(status='reviewed_closed',completed_unit_archives=units,all_six_archives_verified=True,
        source_epoch_sealed=True,review_remote_commit='6746c1379650f7a2e5606e9d3631dc96a1293245',
        next_command='Seal closeout handoff and ff-only pull, then prepare eligible producer/connector and worker measurements')
    write(HERE/'results/closeout.json',closeout)
    manifest=PREP/'results/campaign_progress.json';m=json.loads(manifest.read_text())
    m['R37_closed_evidence']=closeout
    m['next_command']='Seal closeout handoff and ff-only pull; reuse qualified controls then prepare one two-H200 producer/connector and worker successor'
    m['current_stage']='reviewed_closed_six_archives_verified_closeout_handoff_pending'
    write(manifest,m)
    (HERE/'analysis').mkdir(exist_ok=True)
    (HERE/'analysis/report.md').write_text('# R37 allocation closeout\n\n'
        'Job16710860 and all steps completed0:0; parent elapsed3276s on two H200s, charged once as1.82GPU-hours. '
        'The complete16K eager80/52SM contention comparison and32704whole/chunk256physical-prefill comparison '
        'independently pass exact source/output/process/thermal/archive gates. Scientific review: '
        'pipeline_review_16710860/analysis/terminal_report.md; remote6746c1379650f7a2e5606e9d3631dc96a1293245. '
        'All3runarchives plus exactsource/review/watcher archives are verified. Sealed roots remain immutable. '
        'Full campaign is unfinished; reuse these controls, then prioritize producer/connector breakdown and '
        'full-versus-restricted decode workers with decoder-step latency and end-to-end goodput separate. '
        'Four/eightGPU rows remain deferred. Nextcommand: finish_closeout.py (already executing, exclusive archive; do not rerun).\n')
    selected=[manifest]
    for proof in units:
        selected+=list((REPO/proof['root']/'results').glob('archive_*.json'))
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
    run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R37: close qualified controls with six verified evidence archives','--push'],
        HERE/'results/publications/final_closeout.json',timeout_s=900)
    # The archive input is absolute; all later process receipts are outside the sealed root.
    code="import sys;sys.path.insert(0,'scripts');from h200_sealed_handoff import archive_and_handoff;archive_and_handoff("+repr(str(HERE.resolve()))+",max_source_bytes=268435456,timeout_s=600)"
    run_tree([sys.executable,'-B','-c',code],PREP/'results/R37_closeout_archive_process.json',timeout_s=900)
    handoff=HERE.with_name(HERE.name+'_archive_handoff')
    receipt=next((handoff/'results').glob('archive_transfer_*.json'))
    remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True).split()[0]
    write(PREP/'results/R37_final_handoff.json',dict(status='R37_closeout_archived_and_receipt_published',job_id='16710860',
        closeout_archive=json.loads(receipt.read_text()),handoff_root=str(handoff.relative_to(REPO)),remote_commit=remote))
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],
        PREP/'results/R37_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    print(json.dumps(dict(status='R37_closed_sealed_published_safe_pull_complete',remote_commit=remote)))

if __name__=='__main__':main()
