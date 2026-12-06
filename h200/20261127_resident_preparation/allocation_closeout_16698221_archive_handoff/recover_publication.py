"""Recover receipt publication only; the verified closeout archive stays sealed."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
PREP=HERE.parent
sys.path.insert(0,str(PREP/'dose50_prefill32k_preparation_16673999/candidate'))
from publication import run_tree

def main():
    process=json.loads((PREP/'results/R36_closeout_archive_process.json').read_text())
    assert process['status']=='failed' and process['cleanup_complete'] and not process['remaining_pids']
    source=PREP/'allocation_closeout_16698221'
    spec=importlib.util.spec_from_file_location('strict_reader',PREP/'allocation_closeout_16473859/review.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    proof=reader.verify_archive(source)
    record=dict(status='verified_archive_receipts_recovered_without_source_changes',proof=proof,
        reason='Original caller supplied relative root to helper expecting absolute paths; archive succeeded before receipt git-add failed',
        prior_process=process,original_source_unchanged=True)
    with (HERE/'results/publication_recovery.json').open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    sys.path.insert(0,str(REPO/'scripts'))
    from h200_priority_campaign import limitation
    limitation(HERE,'R36_closeout_receipt_relative_path',record['reason'],
        'results/publication_recovery.json','Independently verified existing archive; normalize receipt paths and publish separate handoff only; never rearchive or edit sealed inputs',
        'Resolved by this receipt-only publication; future callers must pass resolved absolute roots')
    assert not subprocess.check_output(['git','--no-optional-locks','diff','--cached','--name-only'],text=True).strip()
    paths=list((source/'results').glob('archive_*.json'))
    subprocess.run(['git','add','--',*map(str,paths)],check=True)
    run_tree(['/usr/bin/python3','-B',REPO/'scripts/checkpoint_h200.py','--root',HERE,
        '--message','H200 R36: publish verified sealed closeout receipts after path-only recovery','--push'],
        HERE/'results/publications/recovered_publication.json',timeout_s=900)
    remote=subprocess.check_output(['git','--no-optional-locks','ls-remote','origin','refs/heads/codex/h200-phase01'],text=True).split()[0]
    receipt=next((HERE/'results').glob('archive_transfer_*.json'))
    record=dict(status='R36_closeout_archived_and_receipt_published',job_id='16698221',
        closeout_archive=json.loads(receipt.read_text()),handoff_root=str(HERE.relative_to(REPO)),remote_commit=remote)
    (PREP/'results/R36_final_handoff.json').write_text(json.dumps(record,indent=2)+'\n')
    run_tree(['flock','-w60','.git/h200_checkpoint.lock','git','-c','pull.rebase=false','pull','--ff-only'],
        PREP/'results/R36_safe_ff_pull.json',timeout_s=180)
    for commit in ('7843c845','f2bc4f90'):
        subprocess.run(['git','--no-optional-locks','merge-base','--is-ancestor',commit,'HEAD'],check=True)
    print(json.dumps({'status':'R36_sealed_published_safe_pull_complete','remote_commit':remote}))

if __name__=='__main__':main()
