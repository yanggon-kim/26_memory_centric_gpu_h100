"""Reconstruct only terminal owner closure from already closed publisher records.

No original-run writes, Slurm submission, Git publication, archiving, GPU use
or measurement qualification. Archive the completed observer unit separately.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import traceback

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
REPO=next(p for p in HERE.parents if (p/'.git').is_dir())
spec=importlib.util.spec_from_file_location('owner_recovery_contracts',PREP/'eager_terminal_review_preparation_17041196/contracts.py')
contracts=importlib.util.module_from_spec(spec);spec.loader.exec_module(contracts)
sha,load=contracts.sha,contracts.load


def collect_closed(owner,journal):
    assert journal['status']=='publisher_intents_checkpointed_receipts_require_independent_review'
    records=journal['records'];assert records and len({r['root'] for r in records})==len(records)
    sources={};receipts=[]
    for index,record in enumerate(records,1):
        root=Path(record['root']).resolve()
        assert root==owner.with_name(owner.name+'_publisher_'+str(index).zfill(3))
        receipt_path=root/'results/publication.json';log=root/'logs/publication.log'
        assert Path(record['receipt']).resolve()==receipt_path
        assert receipt_path.is_file() and log.is_file(), 'publisher intent has no complete receipt/log'
        raw=receipt_path.read_bytes();value=json.loads(raw)
        assert value['checkpoint_root']==record['checkpoint_root']
        assert value.get('cleanup',{}).get('cleanup_complete') is True, 'publisher closure unresolved'
        assert not value['cleanup']['remaining_live_pids']
        assert type(value.get('returncode')) is int
        assert value['status'] in ('remote_verified_after_closed_publisher','partial_or_failed')
        if value['status']=='remote_verified_after_closed_publisher':
            assert value['returncode']==0 and len(value['remote_commit'])==40
        assert sha(log)==value['log_sha256']
        assert not receipt_path.is_symlink() and not log.is_symlink()
        sources[str(receipt_path)]=hashlib.sha256(raw).hexdigest();sources[str(log)]=value['log_sha256']
        receipts.append(value)
    return records,sources,receipts


def recover(parent,owner,job,declaration_path,output):
    def admitted(accounting):
        parent_root,owner_root=Path(parent).resolve(),Path(owner).resolve()
        assert parent_root.parent==owner_root.parent==REPO/'h200'
        assert parent_root.name.endswith('_job'+job+'_native_functional_c4096_eagerref_finite_eager_workers')
        assert owner_root.name.endswith('_job'+job+'_eager_owner')
        destination=Path(output).resolve();assert destination.is_relative_to(PREP) and not destination.exists()
        source_hashes={}
        def snapshot(path):
            path=Path(path).resolve();raw=path.read_bytes();source_hashes[str(path)]=hashlib.sha256(raw).hexdigest()
            return json.loads(raw)
        declaration_path_resolved=Path(declaration_path).resolve();declaration=snapshot(declaration_path_resolved)
        actual={str(p.relative_to(REPO)):sha(p) for folder in ('scripts','configs','patches') for p in (REPO/folder).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.cu','.json','.txt','.patch')}
        private_root=declaration_path_resolved.parent.parent
        private={str(p.relative_to(private_root)):sha(p) for p in private_root.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and p.suffix in ('.py','.sh')}
        identity=contracts.source_contract(declaration,actual,private)
        outcome_path=owner_root/'results/outcome.json';admission_path=owner_root/'environment/admission.json'
        journal_path=owner_root/'results/publication_journal.json'
        original=snapshot(outcome_path);admission=snapshot(admission_path);journal=snapshot(journal_path)
        assert original['job_id']==job and original['numerical_identity']==identity
        assert admission['source_declaration_sha256']==sha(declaration_path_resolved)
        assert admission['visibility']['slurm_job_id']==job and len(set(admission['visibility']['gpu_uuids']))==2
        assert not all(key in original for key in ('publication_evidence','closed_publisher_roots','final_publication_root')), 'owner already has final closure metadata'
        records,publisher_hashes,receipts=collect_closed(owner_root,journal);source_hashes.update(publisher_hashes)
        assert any(Path(record['checkpoint_root']).resolve()==parent_root for record in records)
        for folder in ('results','analysis','publication_evidence/results','publication_evidence/analysis','publication_evidence/raw'):
            (destination/folder).mkdir(parents=True,exist_ok=False)
        bundle=destination/'publication_evidence';copied=[]
        for index,record in enumerate(records,1):
            for relative in ('results/publication.json','logs/publication.log'):
                source=Path(record['root'])/relative;target=bundle/'raw'/str(index)/relative
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                assert sha(source)==sha(target)==source_hashes[str(source)]
                copied.append(dict(original=str(source),copy=str(target.relative_to(bundle)),sha256=sha(target)))
        evidence=dict(status='closed_publisher_evidence_copied',records=records,files=copied,scientific_qualified=False,
            scope='Terminal recovery snapshot of already closed publisher receipts only. Original owner metadata is untouched.')
        (bundle/'results/evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
        (bundle/'analysis/report.md').write_text('# Recovered closed publisher evidence\n\nNo publication success or measurement result is inferred from an intent.\n')
        assert all(sha(path)==value for path,value in source_hashes.items()), 'recovery source changed during copying'
        assert all(sha(REPO/name)==value for name,value in actual.items())
        assert all(sha(private_root/name)==value for name,value in private.items())
        closure=dict(status='terminal_owner_closure_reconstructed_from_closed_publishers',job_id=job,
            numerical_identity=identity,original_parent=str(parent_root),original_owner=str(owner_root),
            original_owner_status=original['status'],source_declaration_sha256=sha(declaration_path_resolved),
            source_owner_outcome_sha256=sha(outcome_path),source_owner_admission_sha256=sha(admission_path),
            source_publication_journal_sha256=sha(journal_path),terminal_accounting=accounting,
            publication_evidence=str(bundle),publication_evidence_sha256=sha(bundle/'results/evidence.json'),
            closed_publisher_roots=records,final_publication_root=None,
            stopped_failed_publishers=[dict(root=record['root'],status=receipt['status'],error=receipt.get('error'))
                for record,receipt in zip(records,receipts) if receipt['status']!='remote_verified_after_closed_publisher'],
            source_input_sha256=source_hashes,recovery_implementation_sha256=sha(Path(__file__)),
            created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),scientific_qualified=False,
            actual_decoder_kernel_restriction_qualified=False,clean_timing_qualified=False,serving_qualified=False,
            scope='Administrative closure reconstruction only, from already closed receipts after exact terminal accounting. Missing/unfinished publishers reject. Preserve original starting/partial status. Strict archives and all source/reference/payload/monitor/kernel gates remain mandatory.')
        (destination/'results/closure.json').write_text(json.dumps(closure,indent=2)+'\n')
        (destination/'analysis/report.md').write_text('# Terminal owner closure recovery\n\n'+closure['scope']+'\n\nOriginal owner status: '+str(original['status'])+'.\n')
        return closure
    return contracts.terminal_before_read(job,admitted)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--owner',type=Path,required=True)
    parser.add_argument('--job',required=True);parser.add_argument('--declaration',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    args=parser.parse_args()
    try:result=recover(args.parent,args.owner,args.job,args.declaration,args.output_root)
    except Exception as error:
        print(json.dumps(dict(status='owner_recovery_rejected',error=repr(error),traceback=traceback.format_exc(),scientific_qualified=False)))
        raise SystemExit(1)
    print(json.dumps({key:result[key] for key in ('status','job_id','original_owner_status')}))
