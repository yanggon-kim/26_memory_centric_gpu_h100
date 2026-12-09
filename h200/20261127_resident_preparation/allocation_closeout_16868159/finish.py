"""Publish six verified R43 archives, seal closeout, and safely sync."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
REPO = next(p for p in HERE.parents if (p/'.git').is_dir())
sys.path.insert(0, str(PREP/'physical_first_preparation_16847329/candidate'))
from publication import run_tree


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def remote():
    return subprocess.check_output(['git','--no-optional-locks','ls-remote','origin',
        'refs/heads/codex/h200-phase01'], text=True).split()[0]


def main():
    sys.path.insert(0, str(PREP/'physical_review_16868159'))
    import physical_common as C
    C.terminal(subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',C.JOB,
        '-o','JobIDRaw,State,ExitCode'], text=True))
    closeout = load(HERE/'results/closeout.json')
    units = load(HERE/'results/completed_unit_archives.json')
    publication = load(HERE/'results/publications/physical_review_publication.json')
    assert publication['status']=='completed' and publication['returncode']==0 and publication['cleanup_complete'] and not publication['remaining_pids']
    review_commit = remote()
    assert review_commit == 'b93429d8a0531411b3d5af2fd1096a61a74d2f0a'
    assert subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()==review_commit
    spec = importlib.util.spec_from_file_location('R43_final_archive_reader',PREP/'allocation_closeout_16473859/review.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    proofs = [reader.verify_archive(REPO/p['root']) for p in closeout['archives']+units]
    assert len(proofs)==6
    next_command = "sed -n '1,200p' h200/20261127_resident_preparation/semantic_diagnostic_16868159/analysis/next_probe.md"
    closeout.update(status='reviewed_closed', completed_unit_archives=units, all_six_archives_verified=True,
        source_epoch_sealed=True, review_remote_commit=review_commit, next_command=next_command)
    write(HERE/'results/closeout.json',closeout)
    manifest = PREP/'results/campaign_progress.json'
    campaign = load(manifest)
    campaign['R43_closed_evidence'] = closeout
    campaign.update(last_closed_remote_commit=review_commit, latest_remote_progress_commit=review_commit,
        current_stage='reviewed_closed_six_archives_verified', next_command=next_command,
        next_exact_command=next_command)
    write(manifest,campaign)
    with (HERE/'analysis/report.md').open('a') as stream:
        stream.write('\nSix archives strictly verified: parent and both cases, exact source epoch, '
            'independent scientific review and terminal watcher. Both16K/32K physical contrasts passed. '
            'No cleanTTFT/BW/producer/serving/energy inference. Full campaign remains active. '
            'Next: safe ff-only pull, bounded compiler-attribution preparation, and an independent eligible '
            'chunk4096 case before another sequential two-H200 reservation.\n')
    selected = [manifest]
    for proof in units:
        selected += list((REPO/proof['root']/'results').glob('archive_*.json'))
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    subprocess.run(['git','add','-f','--',*map(str,selected)],check=True)
    run_tree([sys.executable,REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R43: close two qualified physical contrasts with six verified archives','--push'],
        HERE/'results/publications/final_closeout.json',timeout_s=900)
    code = "import sys;sys.path.insert(0,'scripts');from h200_sealed_handoff import archive_and_handoff;archive_and_handoff("+repr(str(HERE.resolve()))+",max_source_bytes=268435456,timeout_s=600)"
    run_tree([sys.executable,'-B','-c',code],PREP/'results/R43_closeout_archive_process.json',timeout_s=900)
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],
        PREP/'results/R43_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    proof = reader.verify_archive(HERE)
    write(PREP/'results/R43_final_handoff.json', dict(status='R43_reviewed_closed_archived_remote_verified',
        job_id=C.JOB, closeout_archive=proof, remote_commit=remote(), next_command=next_command,
        full_campaign_complete=False))
    print(json.dumps(dict(status='R43_closed_sealed_published_safe_pull_complete',remote_commit=remote())))


if __name__ == '__main__':
    main()
