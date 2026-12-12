"""Finalize R47 units, publish closed metadata, then seal this root once."""
import datetime as dt
import fcntl
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def load(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
publication=module('r47_final_pub',PREP/'compiler_prefill4096_preparation_16868159/candidate/publication.py')
archive=module('r47_final_archive',PREP/'allocation_closeout_16473859/review.py')
sealer=module('r47_final_seal',PREP/'pipeline_review_16726763/read_phase_provenance.py')
outside=PREP/'pending_handoff_17002482/results'
def stage_manifest():
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(['git','add','-f','--',str(PREP/'results/campaign_progress.json')],check=True)
def main():
    receipt=load(outside/'R47_review_publication.json')
    assert receipt['status']=='completed' and receipt['returncode']==0 and receipt['cleanup_complete']
    assert not list((HERE/'results').glob('archive_transfer_*.json'))
    proofs=[]
    for name in ('allocation_observer_17002482','eager_output_repair_17002482'):
        root=PREP/name
        assert not list((root/'results').glob('archive_transfer_*.json'))
        publication.run_tree([sys.executable,'-B',str(REPO/'scripts/archive_h200_priority.py'),
            '--root',str(root),'--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
            '--max-source-bytes',str(256*1024**2)],HERE/'results/archive_processes'/(name+'.json'),timeout_s=600)
        proof,_=sealer.seal(root.resolve(),archive);proofs.append(proof)
    closeout=load(HERE/'results/closeout.json')
    assert closeout['status']=='reviewed_closed_pending_final_seals'
    closeout.update(status='reviewed_closed',completed_unit_archives=proofs,
        all_thirteen_underlying_archives_verified=True,remaining_seals=['allocation_closeout_17002482'])
    all_proofs=closeout['archives']+proofs
    assert len({p['root'] for p in all_proofs})==13
    for row in all_proofs:
        proof,_=sealer.seal((REPO/row['root']).resolve(),archive);assert proof==row
    write(HERE/'results/closeout.json',closeout)
    with (HERE/'analysis/report.md').open('a') as f:
        f.write('\nFinal closeout:13underlying units now strictly sealed, including observer and tested repair candidate. This closeout is published before its own14th seal. No further writes to any sealed unit.\n')
    manifest=PREP/'results/campaign_progress.json';campaign=load(manifest)
    campaign.update(updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        R47_closed_evidence=closeout,current_stage='R47_reviewed_closed_final_archive_pending')
    write(manifest,campaign);stage_manifest()
    publication.run_tree([sys.executable,'-B',str(REPO/'scripts/checkpoint_h200.py'),
        '--root',str(HERE),'--message','H200 R47: publish reviewed closeout with thirteen strict underlying archives','--push'],
        outside/'R47_final_closeout_publication.json',timeout_s=600)
    commit=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True,timeout=25).split()[0]
    assert commit==remote
    publication.run_tree([sys.executable,'-B',str(REPO/'scripts/archive_h200_priority.py'),
        '--root',str(HERE),'--destination','/storage/project/r-dmahajan7-0/jkim4112/h200_priority_archives',
        '--max-source-bytes',str(256*1024**2)],outside/'R47_closeout_archive_process.json',timeout_s=600)
    proof,_=sealer.seal(HERE.resolve(),archive)
    final=dict(status='R47_reviewed_closed_archived_remote_verified',job_id='17002482',
        branch='codex/h200-phase01',remote_commit=commit,strict_archive_count=14,
        closeout_archive=proof,underlying_archives=all_proofs,allocation_gpu_hours=.54,
        total_allocated_gpu_hours=closeout['total_GPU_hours'],source_epoch_sealed=True,
        qualified_scientific_progress_estimate_percent=34,
        completed='Two distinct C4096/full64 eager references with original-scope strict dual-HF checks; known-data transport component.',
        blocked='Stock actor/model capture failed before initialization; Green132/112 unstarted; no clean timing, worker placement, serving/goodput or energy qualification.',
        next_command='git pull --ff-only',next_scope=closeout['next_scope'])
    # Only independent observer/handoff paths may change after this root's seal.
    write(PREP/'results/R47_final_handoff.json',final)
    handoff=PREP/'final_handoff_17002482';(handoff/'results').mkdir(parents=True,exist_ok=False)
    (handoff/'analysis').mkdir(exist_ok=False);write(handoff/'results/handoff.json',final)
    (handoff/'analysis/report.md').write_text('# R47 sealed handoff\n\n14strict archives;0.54allocatedGPUh. Original-scope full64references passed; actor capture failed before initialization. Tested exclusive output-directory repair candidate is sealed. Full campaign remains active at approximately34%. Next: safe git pull --ff-only, verify required ancestors, activate/publish repaired342+3source and submit sequential two-H200 continuation.\n')
    campaign=load(manifest);campaign.update(current_stage='R47_reviewed_closed_archived_remote_verified',
        latest_closed_remote_commit=commit,R47_final_handoff=str((PREP/'results/R47_final_handoff.json').relative_to(REPO)))
    write(manifest,campaign)
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    with (REPO/'.git/h200_checkpoint.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        subprocess.run(['git','add','-f','--',str(manifest),str(PREP/'results/R47_final_handoff.json')],check=True)
    publication.run_tree([sys.executable,'-B',str(REPO/'scripts/checkpoint_h200.py'),
        '--root',str(handoff),'--message','H200 R47: publish immutable fourteen-archive handoff and repaired continuation priority','--push'],
        outside/'R47_handoff_publication.json',timeout_s=600)
    print(json.dumps({'status':final['status'],'strict_archive_count':14,'closeout_commit':commit}),flush=True)
if __name__=='__main__':main()
